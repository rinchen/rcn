// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Level `-1` / `-1` wire engine: hash-chain LZ77 + optional order-0 rANS.
//!
//! Token stream is LZ4-style (`token`, extra lengths, literals, `u16` offset).
//! [`crate::entropy::side_fse::pack_side_stream`] wraps the tokens when that
//! shrinks the payload. The encoder falls back to a raw copy at a higher layer
//! when the whole block does not shrink.
//!
//! The match finder is a real position chain (`head` + `prev` links) over a
//! 64 KiB window. Table width scales with the block so small blocks do not pay
//! for a full-size zeroing pass, and the scratch buffers are reused across
//! blocks by the caller (`WireScratch`). The sizing strategy follows misa77's
//! `hash_tables.h` (MIT, © Shreyas Ghildiyal).
//!
//! Decoding copies matches with a doubling `copy_nonoverlapping` loop instead
//! of a byte-at-a-time push. That is safe for overlapping matches and does not
//! need a format-level padding guarantee.

use crate::entropy::side_fse;
use crate::error::{RcnError, Result};

/// Minimum hash-table width. Blocks smaller than this still zero 16 KiB.
const MIN_TABLE_BITS: u32 = 12;
/// Maximum hash-table width (262,144 buckets, the old fixed `HASH_LOG`).
const MAX_TABLE_BITS: u32 = 18;
/// Maximum chain probes per position.
const CHAIN_DEPTH: usize = 12;
/// A match at least this long stops the chain walk early.
const NICE_MATCH: usize = 32;
const MIN_MATCH: usize = 4;
const WINDOW: usize = 65_535;
const MAX_MATCH: usize = 65_535;
/// Sentinel for an empty chain link.
const EMPTY: u32 = u32::MAX;

/// Payload flag: raw LZ tokens.
const FLAG_RAW: u8 = 0;
/// Payload flag: order-0 rANS over the token stream (legacy table layout).
const FLAG_FSE: u8 = 1;
/// Payload flag: order-0 rANS over the token stream (compact table layout).
const FLAG_FSE_COMPACT: u8 = 2;

/// Reusable encoder scratch. The codec keeps one per worker thread so wire
/// blocks do not allocate and zero fresh tables for every block.
#[derive(Default)]
pub struct WireScratch {
    head: Vec<u32>,
    /// Chain links as *distances* indexed by `position & 0xFFFF`, so the whole
    /// link table is 128 KiB and stays in L2 no matter the block size. This is
    /// the lz4hc chain layout; a 4-byte-per-position link table was slower than
    /// the hash it was meant to accelerate.
    prev: Vec<u16>,
    table_bits: u32,
}

impl WireScratch {
    /// Empty scratch; tables are sized on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            head: Vec::new(),
            prev: Vec::new(),
            table_bits: 0,
        }
    }

    fn prepare(&mut self, n: usize) {
        let bits = table_bits_for(n);
        let rows = 1usize << bits;
        self.head.clear();
        self.head.resize(rows, EMPTY);
        // One link slot per position in the 64 KiB window. A zero link means
        // "no older occurrence of this hash".
        self.prev.clear();
        self.prev.resize(WINDOW + 1, 0);
        self.table_bits = bits;
    }
}

/// Roughly one bucket per 4 input bytes, clamped to `[2^12, 2^18]`.
fn table_bits_for(n: usize) -> u32 {
    let mut bits = MIN_TABLE_BITS;
    while bits < MAX_TABLE_BITS && (1usize << bits) < n / 4 {
        bits += 1;
    }
    bits
}

#[inline]
fn hash4(data: &[u8], i: usize, bits: u32) -> usize {
    // MurmurHash3-inspired 32-bit mix for better distribution on structured data
    let v = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
    let h = v.wrapping_mul(0xC2B2AE3D);
    let h = (h ^ (h >> 16)).wrapping_mul(0xC2B2AE3D);
    (h >> (32 - bits)) as usize
}

/// Scalar byte-by-byte match length (portable fallback).
#[inline(always)]
fn match_len_scalar(data: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut n = 0usize;
    while n < max && data[a + n] == data[b + n] {
        n += 1;
    }
    n
}

/// AVX2-accelerated match length comparison (x86_64 only).
/// Compares up to 32 bytes per iteration using AVX2 vector operations.
/// Compiled when `target_arch = "x86_64"` and AVX2 is available at runtime.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn match_len_avx2(data: &[u8], a: usize, b: usize, max: usize) -> usize {
    use std::arch::x86_64::*;

    let mut i = 0usize;
    while i + 32 <= max {
        let v1 = _mm256_loadu_si256(data.as_ptr().add(a + i) as *const __m256i);
        let v2 = _mm256_loadu_si256(data.as_ptr().add(b + i) as *const __m256i);
        // _mm256_cmpeq_epi8 returns 0xFF per matching byte.
        let eq = _mm256_cmpeq_epi8(v1, v2);
        // Move mask to get a 32-bit bitmask of matching bytes.
        let mask = _mm256_movemask_epi8(eq) as u32;
        // If mask == 0xFFFFFFFF, all 32 bytes equal.
        if mask == 0xFFFF_FFFFu32 {
            i += 32;
        } else {
            // Find first zero bit = first differing byte.
            let first_diff = (!mask).trailing_zeros() as usize;
            return i + first_diff;
        }
    }
    // Remaining bytes (< 32) — scalar fallback.
    match_len_scalar(data, a + i, b + i, max - i) + i
}

/// NEON-accelerated match length comparison (aarch64 only).
/// Compares up to 16 bytes per iteration using NEON vector operations.
/// On Apple aarch64 macOS, NEON is always available — this path is compiled
/// unconditionally when `target_arch = "aarch64"`.
#[inline]
#[cfg(target_arch = "aarch64")]
unsafe fn match_len_neon(data: &[u8], a: usize, b: usize, max: usize) -> usize {
    use std::arch::aarch64::*;

    let mut i = 0usize;
    while i + 16 <= max {
        let v1 = vld1q_u8(data.as_ptr().add(a + i));
        let v2 = vld1q_u8(data.as_ptr().add(b + i));
        let eq = vceqq_u8(v1, v2);
        let lane_low = vgetq_lane_u64(vreinterpretq_u64_u8(eq), 0);
        let lane_high = vgetq_lane_u64(vreinterpretq_u64_u8(eq), 1);
        // Both 8-byte lanes all-FF means all 16 bytes equal.
        if lane_low == 0xFFFF_FFFF_FFFF_FFFFu64 && lane_high == 0xFFFF_FFFF_FFFF_FFFFu64 {
            i += 16;
        } else {
            // Mismatch somewhere in this 16-byte window — scalar fallback.
            let n = match_len_scalar(data, a + i, b + i, 16.min(max - i));
            return i + n;
        }
    }
    // Remaining bytes (less than 16) — scalar.
    match_len_scalar(data, a + i, b + i, max - i) + i
}

/// Match length: AVX2 on x86_64, NEON on aarch64, scalar elsewhere.
#[inline]
fn match_len(data: &[u8], a: usize, b: usize, max: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage -- safe wrapper checks CPU support and bounds
            unsafe { match_len_avx2(data, a, b, max) }
        } else {
            match_len_scalar(data, a, b, max)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage -- safe wrapper around SIMD
        unsafe { match_len_neon(data, a, b, max) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        match_len_scalar(data, a, b, max)
    }
}

/// Compress `data` to a METHOD_WIRE payload (never larger-path; caller may copy).
#[must_use]
pub fn compress(data: &[u8]) -> Vec<u8> {
    let mut scratch = WireScratch::new();
    compress_with(data, &mut scratch)
}

/// Compress using caller-owned scratch (avoids per-block table allocation).
#[must_use]
pub fn compress_with(data: &[u8], scratch: &mut WireScratch) -> Vec<u8> {
    if data.is_empty() {
        return vec![FLAG_RAW];
    }
    let tokens = lz_encode(data, scratch);
    let (flag, packed) = side_fse::pack_side_stream(&tokens);
    let mut out = Vec::with_capacity(1 + packed.len());
    let wire_flag = match flag {
        side_fse::FLAG_FSE => FLAG_FSE,
        side_fse::FLAG_FSE_COMPACT => FLAG_FSE_COMPACT,
        _ => FLAG_RAW,
    };
    out.push(wire_flag);
    out.extend_from_slice(&packed);
    out
}

/// Inverse of [`compress`]. `orig_len` is the original block length.
///
/// # Errors
///
/// Returns [`RcnError::CorruptBlock`] on a truncated or inconsistent stream.
pub fn decompress(src: &[u8], orig_len: usize) -> Result<Vec<u8>> {
    if orig_len == 0 {
        return Ok(Vec::new());
    }
    if src.is_empty() {
        return Err(RcnError::corrupt_block("wire: empty payload"));
    }
    let tokens = match src[0] {
        FLAG_RAW | FLAG_FSE | FLAG_FSE_COMPACT => {
            // Wire flags mirror the side-stream flags 1:1 (0 raw, 1 legacy FSE,
            // 2 compact FSE).
            side_fse::unpack_side_stream(src[0], &src[1..], orig_len.saturating_mul(8).max(1024))
                .map_err(|()| RcnError::corrupt_block("wire: token entropy"))?
        }
        other => {
            return Err(RcnError::corrupt_block(format!(
                "wire: unknown flag {other}"
            )))
        }
    };
    lz_decode(&tokens, orig_len)
}

fn lz_encode(data: &[u8], scratch: &mut WireScratch) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    if n < MIN_MATCH + 1 {
        emit_literals_only(&mut out, data);
        return out;
    }

    scratch.prepare(n);
    let bits = scratch.table_bits;
    let mut lit_start = 0usize;
    let mut i = 0usize;

    while i + MIN_MATCH + 1 < n {
        let (best_len, best_off) = find_match(data, i, &scratch.head, &scratch.prev, bits);
        if best_len < MIN_MATCH {
            insert(data, i, &mut scratch.head, &mut scratch.prev, bits);
            i += 1;
            continue;
        }

        // One-step lazy: a longer match at i+1 wins. Skip the second search
        // once the current match is already long enough to be worth taking.
        let mut take_len = best_len;
        let mut take_off = best_off;
        let mut take_at = i;
        if best_len < NICE_MATCH && i + 1 + MIN_MATCH < n {
            let (lazy_len, lazy_off) = find_match(data, i + 1, &scratch.head, &scratch.prev, bits);
            if lazy_len > best_len {
                take_len = lazy_len;
                take_off = lazy_off;
                take_at = i + 1;
            }
        }

        emit_seq(&mut out, &data[lit_start..take_at], take_off, take_len);
        let match_end = take_at + take_len;
        while i < match_end && i + MIN_MATCH <= n {
            insert(data, i, &mut scratch.head, &mut scratch.prev, bits);
            i += 1;
        }
        lit_start = match_end;
        i = match_end;
    }

    emit_literals_only(&mut out, &data[lit_start..]);
    out
}

fn find_match(data: &[u8], i: usize, head: &[u32], prev: &[u16], bits: u32) -> (usize, usize) {
    let n = data.len();
    if i + MIN_MATCH > n {
        return (0, 0);
    }
    let max = (n - i).min(MAX_MATCH);
    let mut best_len = 0usize;
    let mut best_off = 0usize;
    let mut probes = 0usize;
    let mut cand = head[hash4(data, i, bits)];

    while cand != EMPTY && probes < CHAIN_DEPTH {
        let j = cand as usize;
        // The chain only ever points backwards and inside the window.
        let dist = i.saturating_sub(j);
        if dist == 0 || dist > WINDOW {
            break;
        }
        probes += 1;
        if data[j] == data[i] {
            let ml = match_len(data, j, i, max);
            if ml > best_len {
                best_len = ml;
                best_off = dist;
                // Long matches are expensive to beat: stop early instead of
                // walking the whole chain for a marginal gain.
                if ml >= 64 || (ml >= NICE_MATCH && probes >= 4) {
                    break;
                }
            }
        }
        let link = usize::from(prev[j & WINDOW]);
        if link == 0 {
            break;
        }
        cand = (j - link) as u32;
    }
    (best_len, best_off)
}

fn insert(data: &[u8], i: usize, head: &mut [u32], prev: &mut [u16], bits: u32) {
    if i + MIN_MATCH > data.len() {
        return;
    }
    let h = hash4(data, i, bits);
    let older = head[h];
    let dist = if older == EMPTY {
        0
    } else {
        i - older as usize
    };
    // Distances beyond the window collapse to 0, which terminates the chain.
    prev[i & WINDOW] = if dist == 0 || dist > WINDOW {
        0
    } else {
        dist as u16
    };
    head[h] = i as u32;
}

fn emit_seq(out: &mut Vec<u8>, lits: &[u8], offset: usize, match_len: usize) {
    debug_assert!(offset > 0 && match_len >= MIN_MATCH);
    let extra_match = match_len - MIN_MATCH;
    let lit_code = lits.len().min(15) as u8;
    let match_code = extra_match.min(15) as u8;
    out.push((lit_code << 4) | match_code);
    write_extra_len(out, lits.len());
    out.extend_from_slice(lits);
    out.extend_from_slice(&(offset as u16).to_le_bytes());
    write_extra_len(out, extra_match);
}

fn emit_literals_only(out: &mut Vec<u8>, lits: &[u8]) {
    if lits.is_empty() && !out.is_empty() {
        return;
    }
    let lit_code = lits.len().min(15) as u8;
    out.push(lit_code << 4);
    write_extra_len(out, lits.len());
    out.extend_from_slice(lits);
}

fn write_extra_len(out: &mut Vec<u8>, len: usize) {
    if len < 15 {
        return;
    }
    let mut rem = len - 15;
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn lz_decode(src: &[u8], orig_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(orig_len);
    let mut p = 0usize;
    while out.len() < orig_len {
        if p >= src.len() {
            return Err(RcnError::corrupt_block("wire: truncated token"));
        }
        let token = src[p];
        p += 1;
        let mut lit_len = usize::from(token >> 4);
        p = read_extra_len(src, p, &mut lit_len)?;
        if p + lit_len > src.len() {
            return Err(RcnError::corrupt_block("wire: truncated literals"));
        }
        if out.len() + lit_len > orig_len {
            return Err(RcnError::corrupt_block("wire: literal overrun"));
        }
        out.extend_from_slice(&src[p..p + lit_len]);
        p += lit_len;
        if out.len() == orig_len {
            break;
        }
        if p + 2 > src.len() {
            return Err(RcnError::corrupt_block("wire: truncated offset"));
        }
        let offset = u16::from_le_bytes([src[p], src[p + 1]]);
        p += 2;
        if offset == 0 {
            return Err(RcnError::corrupt_block("wire: zero offset"));
        }
        let mut extra = usize::from(token & 0x0F);
        p = read_extra_len(src, p, &mut extra)?;
        let ml = extra + MIN_MATCH;
        let off = usize::from(offset);
        if off > out.len() || out.len() + ml > orig_len {
            return Err(RcnError::corrupt_block("wire: bad match"));
        }
        copy_match(&mut out, off, ml);
    }
    if out.len() != orig_len {
        return Err(RcnError::corrupt_block("wire: length mismatch"));
    }
    Ok(out)
}

/// Copy a (possibly self-overlapping) LZ match by doubling the already written
/// prefix. Each copy is non-overlapping, so `copy_nonoverlapping` is sound and
/// the result matches the byte-at-a-time forward definition.
#[inline]
fn copy_match(out: &mut Vec<u8>, off: usize, len: usize) {
    debug_assert!(off > 0 && off <= out.len() && len > 0);
    let start = out.len();
    out.reserve(len);
    // SAFETY: `reserve` guarantees `start + len` bytes of capacity. `src`
    // points into initialized output; every destination byte is written before
    // `set_len` exposes it, and `u8` has no invalid bit patterns.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage -- audited copy into reserved buffer
    unsafe {
        let base = out.as_mut_ptr();
        let dst = base.add(start);
        let src = base.add(start - off);
        let mut filled = off.min(len);
        std::ptr::copy_nonoverlapping(src, dst, filled);
        while filled < len {
            let chunk = filled.min(len - filled);
            // [dst, dst+filled) is initialized; copying it forward is the
            // periodic extension the format defines.
            std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk);
            filled += chunk;
        }
        out.set_len(start + len);
    }
}

fn read_extra_len(src: &[u8], mut p: usize, len: &mut usize) -> Result<usize> {
    if *len < 15 {
        return Ok(p);
    }
    loop {
        if p >= src.len() {
            return Err(RcnError::corrupt_block("wire: truncated extra length"));
        }
        let b = src[p];
        p += 1;
        *len += usize::from(b);
        if b != 255 {
            return Ok(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(data: &[u8]) {
        let c = compress(data);
        let back = decompress(&c, data.len()).expect("decompress");
        assert_eq!(back, data);
    }

    #[test]
    fn empty_and_tiny() {
        rt(b"");
        rt(b"a");
        rt(b"abcd");
        rt(b"abcde");
    }

    #[test]
    fn redundant_round_trip() {
        let data = b"rcnrcnrcn".repeat(8_000);
        rt(&data);
        let c = compress(&data);
        assert!(
            c.len() < data.len() / 4,
            "got {} vs {}",
            c.len(),
            data.len()
        );
    }

    #[test]
    fn mixed_round_trip() {
        let mut v = Vec::new();
        for i in 0..4000u32 {
            v.extend_from_slice(format!("the quick brown fox {i}\n").as_bytes());
        }
        rt(&v);
    }

    #[test]
    fn overlapping_match() {
        let data = b"aaaa".repeat(200);
        rt(&data);
    }

    #[test]
    fn incompressible_round_trip() {
        let mut buf = vec![0u8; 4096];
        let mut x = 0x1234_5678u32;
        for b in &mut buf {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = x as u8;
        }
        rt(&buf);
    }

    #[test]
    fn corrupt_flag_errors() {
        let err = decompress(&[99], 8).unwrap_err();
        assert!(matches!(err, RcnError::CorruptBlock(_)));
    }

    #[test]
    fn randomized_round_trips() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for case in 0..64 {
            let len = match case {
                0..=15 => case * 7,
                16..=31 => 1 << (case - 16),
                _ => 64 + (case * 977) % 65_536,
            };
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Alternate entropy levels so both literal-only and
                // match-heavy paths get exercised.
                buf.push(if case % 3 == 0 {
                    (x & 0x03) as u8
                } else {
                    x as u8
                });
            }
            rt(&buf);
        }
    }

    #[test]
    fn truncation_never_panics() {
        let data = b"the quick brown fox jumps over the lazy dog ".repeat(300);
        let c = compress(&data);
        for cut in 0..c.len().min(400) {
            if let Ok(v) = decompress(&c[..cut], data.len()) {
                assert_eq!(v, data, "cut {cut}");
            }
        }
    }

    #[test]
    fn reject_bad_lengths_and_offsets() {
        // Token with a literal run that overruns the declared original length.
        assert!(decompress(&[0x10, 16], 8).is_err());
        // Zero offset is never valid.
        assert!(decompress(&[0x00, 0x00, 0x00], 4).is_err());
    }

    #[test]
    fn legacy_fse_flag_still_decodes() {
        let data = b"rcnrcnrcn".repeat(500);
        let mut scratch = WireScratch::new();
        let tokens = lz_encode(&data, &mut scratch);
        let legacy = side_fse::compress_order0(&tokens);
        let mut frame = vec![FLAG_FSE];
        frame.extend_from_slice(&legacy);
        let back = decompress(&frame, data.len()).expect("legacy FSE decode");
        assert_eq!(back, data);
    }

    #[test]
    fn copy_match_matches_byte_semantics() {
        for off in 1..=40usize {
            for len in 1..=200usize {
                let mut out = vec![0u8; off + 7];
                for (i, b) in out.iter_mut().enumerate() {
                    *b = i.wrapping_mul(37) as u8;
                }
                let mut expected = out.clone();
                for _ in 0..len {
                    let b = expected[expected.len() - off];
                    expected.push(b);
                }
                copy_match(&mut out, off, len);
                assert_eq!(out, expected, "off={off} len={len}");
            }
        }
    }
}
