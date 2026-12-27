// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Order-0 FSE-family entropy coding for the DP-LZP match side-stream.
//!
//! Uses the existing byte rANS (`RansByteEncoder` / `RansByteDecoder`) as an
//! order-0 tANS/FSE-style coder: one stationary byte distribution over the
//! packed varint blob. The outer codec stores a flag so we can fall back to
//! raw bytes when entropy coding does not shrink the payload.

use crate::entropy::byterans::{
    RansByteDecoder, RansByteEncoder, RansDecTable, RansEncTable, BYTE_SCALE,
};

/// Side-stream stored as raw varint bytes.
pub const FLAG_RAW: u8 = 0;
/// Side-stream entropy-coded with order-0 byte rANS (legacy table layout).
pub const FLAG_FSE: u8 = 1;
/// Side-stream entropy-coded with order-0 byte rANS (compact table layout).
pub const FLAG_FSE_COMPACT: u8 = 2;

/// Build the normalized frequency table and the rANS symbol stream for `data`.
fn encode_symbols(data: &[u8]) -> ([u16; 256], Vec<u8>) {
    let mut counts = [0u32; 256];
    for &b in data {
        counts[usize::from(b)] += 1;
    }
    let freqs = normalize_freqs(&counts);
    let table = RansEncTable::new(&freqs);
    let mut enc = RansByteEncoder::new();
    for &b in data {
        enc.encode_symbol_t(b, &table);
    }
    (freqs, enc.finish())
}

/// Compress `data` with order-0 rANS using the legacy table layout.
///
/// Payload layout:
/// `[orig_len:u32 LE][present_bitmap: 32 bytes][freq:u16 LE per present symbol][rANS]`.
///
/// Kept for decode compatibility and tests; [`pack_side_stream`] now emits the
/// compact layout.
pub(crate) fn compress_order0(data: &[u8]) -> Vec<u8> {
    let (freqs, stream) = encode_symbols(data);
    let mut bitmap = [0u8; 32];
    let mut sparse = Vec::new();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            bitmap[sym / 8] |= 1 << (sym % 8);
            sparse.extend_from_slice(&f.to_le_bytes());
        }
    }

    let mut out = Vec::with_capacity(4 + 32 + sparse.len() + stream.len());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&bitmap);
    out.extend_from_slice(&sparse);
    out.extend_from_slice(&stream);
    out
}

/// Inverse of the legacy [`compress_order0`] frame.
fn decompress_order0(payload: &[u8], max_out: usize) -> Result<Vec<u8>, ()> {
    if payload.len() < 4 + 32 {
        return Err(());
    }
    let orig_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    // The length prefix is attacker-controlled; bound it before allocating.
    if orig_len > max_out {
        return Err(());
    }
    let bitmap = &payload[4..36];
    let mut freqs = [0u16; 256];
    let mut pos = 36usize;
    for sym in 0..256 {
        if bitmap[sym / 8] & (1 << (sym % 8)) != 0 {
            if pos + 2 > payload.len() {
                return Err(());
            }
            freqs[sym] = u16::from_le_bytes([payload[pos], payload[pos + 1]]);
            pos += 2;
        }
    }
    let stream = &payload[pos..];
    let table = RansDecTable::new(&freqs);
    let mut dec = RansByteDecoder::new(stream)?;
    let mut out = Vec::with_capacity(orig_len);
    for _ in 0..orig_len {
        out.push(dec.decode_symbol_t(&table));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Compact table frame (FLAG_FSE_COMPACT)
// ---------------------------------------------------------------------------

/// Write an unsigned LEB128 varint.
fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

/// Read an unsigned LEB128 varint, rejecting truncated/overlong encodings.
fn get_varint(buf: &[u8], pos: &mut usize) -> Result<u64, ()> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*pos).ok_or(())?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && (b & 0x7f) > 1) {
            return Err(());
        }
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            // Reject non-canonical trailing zero groups.
            if b == 0 && shift != 0 {
                return Err(());
            }
            return Ok(v);
        }
        shift += 7;
    }
}

fn varint_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// Encode frequencies (for the present symbols, in ascending symbol order) as
/// varints with an optional repeat marker (`0` followed by the repeat count).
fn encode_freqs(freqs: &[u16]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < freqs.len() {
        let f = freqs[i];
        let mut run = 1usize;
        while i + run < freqs.len() && freqs[i + run] == f {
            run += 1;
        }
        let plain_cost = run * varint_len(u64::from(f));
        let marker_cost = if run >= 2 {
            // First occurrence is written normally, then marker + extra count.
            varint_len(u64::from(f)) + 1 + varint_len((run - 1) as u64)
        } else {
            usize::MAX
        };
        if marker_cost < plain_cost {
            put_varint(&mut out, u64::from(f));
            out.push(0); // repeat marker (frequencies are always >= 1)
            put_varint(&mut out, (run - 1) as u64);
        } else {
            for _ in 0..run {
                put_varint(&mut out, u64::from(f));
            }
        }
        i += run;
    }
    out
}

/// Compress `data` with order-0 rANS using the compact table layout.
///
/// Payload layout:
/// `[orig_len varint][symbol-set tag][symbol set][freq varints][rANS]`
/// where the symbol set is one of:
/// - tag 0: 32-byte presence bitmap
/// - tag 1: dense list of present symbols (count varint + symbol bytes)
/// - tag 2: dense list of absent symbols (count varint + symbol bytes)
///
/// The encoder always picks the smallest representation (tie-break: bitmap,
/// then present list, then absent list) so the frame is canonical.
fn compress_order0_compact(data: &[u8]) -> Vec<u8> {
    let (freqs, stream) = encode_symbols(data);
    let present: Vec<u8> = (0..=255u8).filter(|&s| freqs[usize::from(s)] > 0).collect();
    let absent: Vec<u8> = (0..=255u8)
        .filter(|&s| freqs[usize::from(s)] == 0)
        .collect();

    // Select the smallest symbol-set encoding.
    let bitmap_cost = 1 + 32;
    let present_cost = 1 + varint_len(present.len() as u64) + present.len();
    let absent_cost = 1 + varint_len(absent.len() as u64) + absent.len();
    let tag = if bitmap_cost <= present_cost && bitmap_cost <= absent_cost {
        0u8
    } else if present_cost <= absent_cost {
        1u8
    } else {
        2u8
    };

    let mut out = Vec::new();
    put_varint(&mut out, data.len() as u64);
    if tag == 0 {
        out.push(0);
        let mut bitmap = [0u8; 32];
        for &sym in &present {
            bitmap[usize::from(sym) / 8] |= 1 << (sym % 8);
        }
        out.extend_from_slice(&bitmap);
    } else if tag == 1 {
        out.push(1);
        put_varint(&mut out, present.len() as u64);
        out.extend_from_slice(&present);
    } else {
        out.push(2);
        put_varint(&mut out, absent.len() as u64);
        out.extend_from_slice(&absent);
    }
    let present_freqs: Vec<u16> = present.iter().map(|&s| freqs[usize::from(s)]).collect();
    out.extend_from_slice(&encode_freqs(&present_freqs));
    out.extend_from_slice(&stream);
    out
}

/// Inverse of [`compress_order0_compact`]. Rejects any non-canonical or
/// malformed table before decoding symbols.
fn decompress_order0_compact(payload: &[u8], max_out: usize) -> Result<Vec<u8>, ()> {
    let mut pos = 0usize;
    let orig_len_u64 = get_varint(payload, &mut pos)?;
    if orig_len_u64 > max_out as u64 {
        return Err(());
    }
    let orig_len = orig_len_u64 as usize;

    let tag = *payload.get(pos).ok_or(())?;
    pos += 1;
    let mut present: Vec<u8> = Vec::new();
    match tag {
        0 => {
            if pos + 32 > payload.len() {
                return Err(());
            }
            for bit in 0..256usize {
                if payload[pos + bit / 8] & (1 << (bit % 8)) != 0 {
                    present.push(bit as u8);
                }
            }
            pos += 32;
        }
        1 => {
            let k = get_varint(payload, &mut pos)?;
            if k > 256 {
                return Err(());
            }
            let k = k as usize;
            if pos + k > payload.len() {
                return Err(());
            }
            present.extend_from_slice(&payload[pos..pos + k]);
            pos += k;
            if present.windows(2).any(|w| w[0] >= w[1]) {
                return Err(());
            }
        }
        2 => {
            let k = get_varint(payload, &mut pos)?;
            if k > 256 {
                return Err(());
            }
            let k = k as usize;
            if pos + k > payload.len() {
                return Err(());
            }
            let absent = &payload[pos..pos + k];
            pos += k;
            if absent.windows(2).any(|w| w[0] >= w[1]) {
                return Err(());
            }
            let mut ai = 0usize;
            for sym in 0..=255u8 {
                if ai < absent.len() && absent[ai] == sym {
                    ai += 1;
                } else {
                    present.push(sym);
                }
            }
            if ai != absent.len() {
                return Err(());
            }
        }
        _ => return Err(()),
    }

    let mut freqs = [0u16; 256];
    let mut idx = 0usize;
    let mut last_freq: Option<u16> = None;
    while idx < present.len() {
        let v = get_varint(payload, &mut pos)?;
        if v == 0 {
            // Repeat marker: repeat the previous frequency `count` times.
            let prev = last_freq.ok_or(())?;
            let count = get_varint(payload, &mut pos)?;
            if count == 0 || count > (present.len() - idx) as u64 {
                return Err(());
            }
            for _ in 0..count {
                freqs[usize::from(present[idx])] = prev;
                idx += 1;
            }
        } else {
            if v > u64::from(BYTE_SCALE as u16) {
                return Err(());
            }
            let f = v as u16;
            freqs[usize::from(present[idx])] = f;
            last_freq = Some(f);
            idx += 1;
        }
    }
    let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
    if sum != BYTE_SCALE {
        return Err(());
    }

    let stream = &payload[pos..];
    let table = RansDecTable::new(&freqs);
    let mut dec = RansByteDecoder::new(stream)?;
    let mut out = Vec::with_capacity(orig_len);
    for _ in 0..orig_len {
        out.push(dec.decode_symbol_t(&table));
    }
    Ok(out)
}

/// Normalize histogram to sum exactly [`BYTE_SCALE`], with every observed
/// symbol getting at least frequency 1.
fn normalize_freqs(counts: &[u32; 256]) -> [u16; 256] {
    let total: u32 = counts.iter().sum();
    if total == 0 {
        // Unused empty path — uniform so rANS stays well-defined.
        return [BYTE_SCALE as u16 / 256; 256];
    }
    let mut freqs = [0u16; 256];
    let mut present = 0u32;
    for &c in counts {
        if c > 0 {
            present += 1;
        }
    }
    // Reserve 1 slot per present symbol, distribute the rest by share.
    let rest = (BYTE_SCALE as u32).saturating_sub(present);
    let mut assigned = 0u32;
    let mut max_i = 0usize;
    let mut max_c = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        if c > max_c {
            max_c = c;
            max_i = i;
        }
        let share = 1 + ((u64::from(c) * u64::from(rest)) / u64::from(total)) as u32;
        freqs[i] = share as u16;
        assigned += share;
    }
    // Fix rounding so frequencies sum to BYTE_SCALE.
    let target = BYTE_SCALE as u32;
    if assigned < target {
        freqs[max_i] = freqs[max_i].saturating_add((target - assigned) as u16);
    } else if assigned > target {
        let over = assigned - target;
        freqs[max_i] = freqs[max_i].saturating_sub(over as u16).max(1);
        // If clamp left the sum high, peel from other present symbols.
        let mut sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
        if sum > target {
            for f in freqs.iter_mut() {
                if sum <= target {
                    break;
                }
                if *f > 1 {
                    let take = ((*f as u32) - 1).min(sum - target);
                    *f -= take as u16;
                    sum -= take;
                }
            }
        }
    }
    freqs
}

/// Pack a varint side-stream blob: try order-0 entropy coding, fall back to raw
/// when it is not smaller.
///
/// Returns `(flag, payload)` where `payload` is either the raw bytes or the
/// FSE/rANS frame from [`compress_order0`].
#[must_use]
pub fn pack_side_stream(data: &[u8]) -> (u8, Vec<u8>) {
    if data.is_empty() {
        return (FLAG_RAW, Vec::new());
    }
    let compressed = compress_order0_compact(data);
    if compressed.len() < data.len() {
        (FLAG_FSE_COMPACT, compressed)
    } else {
        (FLAG_RAW, data.to_vec())
    }
}

/// Unpack a side-stream payload produced by [`pack_side_stream`].
///
/// # Errors
///
/// Returns `Err(())` on unknown flag or corrupt FSE payload.
pub fn unpack_side_stream(flag: u8, payload: &[u8], max_out: usize) -> Result<Vec<u8>, ()> {
    match flag {
        FLAG_RAW => {
            if payload.len() > max_out {
                return Err(());
            }
            Ok(payload.to_vec())
        }
        FLAG_FSE => decompress_order0(payload, max_out),
        FLAG_FSE_COMPACT => decompress_order0_compact(payload, max_out),
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_raw_preferred_on_random() {
        let mut data = vec![0u8; 64];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ 0xA5) as u8;
        }
        let (flag, payload) = pack_side_stream(&data);
        let back = unpack_side_stream(flag, &payload, 1 << 26).expect("unpack");
        assert_eq!(back, data);
    }

    #[test]
    fn round_trip_fse_on_repetitive() {
        let data = vec![1u8, 2, 3, 1, 2, 3, 1, 2, 3]
            .into_iter()
            .cycle()
            .take(512)
            .collect::<Vec<_>>();
        let (flag, payload) = pack_side_stream(&data);
        assert_eq!(flag, FLAG_FSE_COMPACT, "repetitive data should prefer FSE");
        let back = unpack_side_stream(flag, &payload, 1 << 26).expect("unpack");
        assert_eq!(back, data);
    }

    #[test]
    fn legacy_fse_frame_still_decodes() {
        let data: Vec<u8> = (0..200).map(|i| (i % 7) as u8).collect();
        let packed = compress_order0(&data);
        let back = unpack_side_stream(FLAG_FSE, &packed, 1 << 26).expect("legacy unpack");
        assert_eq!(back, data);
    }

    fn frame_tag(payload: &[u8]) -> (usize, u8) {
        let mut pos = 0usize;
        let _ = get_varint(payload, &mut pos).expect("orig_len varint");
        (pos, payload[pos])
    }

    #[test]
    fn compact_all_256_symbols_round_trip() {
        let data: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
        // Uniform data is incompressible so pack_side_stream would pick raw;
        // exercise the compact frame directly.
        let payload = compress_order0_compact(&data);
        // All symbols present -> the absent list is empty and smallest.
        let (_, tag) = frame_tag(&payload);
        assert_eq!(tag, 2);
        let back = unpack_side_stream(FLAG_FSE_COMPACT, &payload, 1 << 26).expect("unpack");
        assert_eq!(back, data);
    }

    #[test]
    fn compact_dense_list_round_trip() {
        // Only a handful of distinct symbols -> dense present-symbol list.
        let data: Vec<u8> = [b'a', b'b', b'c']
            .iter()
            .copied()
            .cycle()
            .take(1024)
            .collect();
        let (flag, payload) = pack_side_stream(&data);
        assert_eq!(flag, FLAG_FSE_COMPACT);
        let (_, tag) = frame_tag(&payload);
        assert_eq!(tag, 1, "expected present-symbol list encoding");
        let back = unpack_side_stream(flag, &payload, 1 << 26).expect("unpack");
        assert_eq!(back, data);
    }

    #[test]
    fn compact_absent_list_round_trip() {
        // Nearly all 256 symbols present -> dense absent-symbol list.
        let mut data: Vec<u8> = Vec::with_capacity(4000);
        for i in 0..4000u32 {
            // Skewed toward low symbols so the rANS stream shrinks; includes
            // all of 0..=255.
            if i < 256 {
                data.push(i as u8);
            } else {
                data.push((i % 7) as u8);
            }
        }
        let payload = compress_order0_compact(&data);
        // Present list still has all 256 entries (tag 2, absent list empty).
        let (_, tag) = frame_tag(&payload);
        assert_eq!(tag, 2, "expected absent-symbol list encoding");
        let back = unpack_side_stream(FLAG_FSE_COMPACT, &payload, 1 << 26).expect("unpack");
        assert_eq!(back, data);
    }

    #[test]
    fn compact_frame_is_deterministic() {
        let data = b"the quick brown fox jumps over the lazy dog".repeat(40);
        let a = compress_order0_compact(&data);
        let b = compress_order0_compact(&data);
        assert_eq!(a, b);
        // Canonical prefix: orig_len varint (1720 -> B8 0D), tag 1 (present
        // symbol list), list count 27.
        assert_eq!(&a[..4], &[0xB8, 0x0D, 0x01, 27]);
    }

    #[test]
    fn compact_rejects_malformed_frames() {
        // Empty payload / truncated varint.
        assert!(decompress_order0_compact(&[], 1 << 20).is_err());
        assert!(decompress_order0_compact(&[0x80], 1 << 20).is_err());
        // Huge orig_len is rejected before allocation.
        assert!(decompress_order0_compact(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F], 1024).is_err());
        // Unknown symbol-set tag.
        assert!(decompress_order0_compact(&[0x01, 0x07], 1 << 20).is_err());
        // Dense list with duplicate/unsorted symbols.
        let mut p = vec![1, 1, 2];
        p.extend_from_slice(&[5, 5]);
        assert!(decompress_order0_compact(&p, 1024).is_err());
        // Repeat marker with no previous frequency.
        let p = vec![1, 1, 1, 1, 0, 1, 0, 0, 0, 0];
        assert!(decompress_order0_compact(&p, 1024).is_err());
        // Frequencies that do not sum to BYTE_SCALE.
        let mut p = vec![1, 1, 1, 1];
        p.extend_from_slice(&[1, 1, 1, 1]);
        assert!(decompress_order0_compact(&p, 1024).is_err());
    }

    #[test]
    fn empty_is_raw() {
        let (flag, payload) = pack_side_stream(&[]);
        assert_eq!(flag, FLAG_RAW);
        assert!(payload.is_empty());
        assert_eq!(
            unpack_side_stream(flag, &payload, 1 << 26).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn order0_direct_round_trip() {
        let data: Vec<u8> = (0..200).map(|i| (i % 7) as u8).collect();
        let packed = compress_order0(&data);
        let back = decompress_order0(&packed, 1 << 26).expect("decompress");
        assert_eq!(back, data);
    }
}
