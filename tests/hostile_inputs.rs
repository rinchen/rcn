// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Hostile-input regression suite.
//!
//! Runs in normal CI (no nightly, no cargo-fuzz): mutated containers must
//! return `Ok` or `Err`, never panic, and bounded decode must never exceed its
//! limit. The cargo-fuzz targets in `fuzz/` go deeper when run explicitly.

use rcn::bwt::BwtPipeline;
use rcn::codec::{
    compress_archive, compress_mode, decompress, decompress_archive_bounded, decompress_bounded,
    CodecMode,
};
use rcn::error::RcnError;

fn sample_input() -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..400u32 {
        v.extend_from_slice(
            format!("the quick brown fox {i} jumps over the lazy dog\n").as_bytes(),
        );
    }
    v.extend_from_slice(&[0u8, 1, 2, 3, 0x55, 0x89, 0xE5, 0xFF, 0xD0]);
    v
}

fn container(mode: CodecMode) -> Vec<u8> {
    compress_mode(&sample_input(), mode).expect("compress")
}

#[test]
fn mutated_containers_never_panic() {
    let bases = [container(CodecMode::Wire), container(CodecMode::General)];
    let mut x = 0x1234_5678_9abc_def0u64;

    // Keep debug CI fast; release/local runs go deeper.
    let iters = if cfg!(debug_assertions) { 100 } else { 1_000 };
    for base in &bases {
        for _ in 0..iters {
            let mut c = base.clone();
            let flips = 1 + (x % 4) as usize;
            for _ in 0..flips {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                if c.is_empty() {
                    break;
                }
                let i = (x as usize) % c.len();
                x >>= 17;
                c[i] ^= (x as u8) | 1;
            }
            // Must not panic; bounded decode must respect the cap. Never call
            // the unbounded API on a mutated header here: that is the DoS.
            if let Ok(out) = decompress_bounded(&c, 64 * 1024) {
                assert!(out.len() <= 64 * 1024, "bounded decode exceeded limit");
            }
            let _ = decompress_archive_bounded(&c, 64 * 1024);
        }
    }
}

fn tiny_input() -> Vec<u8> {
    let mut v = b"rcnrcnrcnrcn the quick brown fox\n".repeat(4);
    v.extend_from_slice(&[0u8, 1, 2, 3, 0x55, 0x89, 0xE5, 0xFF, 0xD0]);
    v
}

#[test]
fn truncated_containers_never_panic() {
    let tiny = tiny_input();
    let modes = [
        CodecMode::Wire,
        CodecMode::General,
        CodecMode::Fast,
        CodecMode::Hybrid,
        CodecMode::Slow,
    ];
    for mode in modes {
        let base = compress_mode(&tiny, mode).expect("compress");
        for n in 0..=base.len() {
            if let Ok(out) = decompress_bounded(&base[..n], tiny.len() + 64) {
                assert!(out.len() <= tiny.len() + 64);
            }
            if let Ok(members) = decompress_archive_bounded(&base[..n], tiny.len() + 64) {
                let total: usize = members.iter().map(|(_, b)| b.len()).sum();
                assert!(total <= tiny.len() + 64);
            }
        }
    }

    // Named-member (v2) archive with one non-empty and one empty member.
    let empty: &[u8] = b"";
    let members: [(&str, &[u8]); 2] = [("a.txt", tiny.as_slice()), ("empty", empty)];
    let arc = compress_archive(&members, CodecMode::Hybrid).expect("archive compress");
    for n in 0..=arc.len() {
        if let Ok(out) = decompress_bounded(&arc[..n], tiny.len() + 64) {
            assert!(out.len() <= tiny.len() + 64);
        }
        if let Ok(got) = decompress_archive_bounded(&arc[..n], tiny.len() + 64) {
            let total: usize = got.iter().map(|(_, b)| b.len()).sum();
            assert!(total <= tiny.len() + 64);
        }
    }
}

#[test]
fn single_byte_flip_sweep_never_panics() {
    let tiny = tiny_input();
    for mode in [
        CodecMode::Wire,
        CodecMode::General,
        CodecMode::Fast,
        CodecMode::Hybrid,
    ] {
        let base = compress_mode(&tiny, mode).expect("compress");
        for i in 0..base.len() {
            for flip in [0x01u8, 0x80u8] {
                let mut c = base.clone();
                c[i] ^= flip;
                if let Ok(out) = decompress_bounded(&c, 64 * 1024) {
                    assert!(out.len() <= 64 * 1024, "bounded decode exceeded limit");
                }
                let _ = decompress_archive_bounded(&c, 64 * 1024);
            }
        }
    }
}

#[test]
fn crafted_transform_lengths_fail_before_allocation() {
    // JSON split payload declaring a 4 GiB original length with empty streams.
    let mut json = Vec::new();
    json.extend_from_slice(&u32::MAX.to_le_bytes()); // orig_len
    json.push(0); // selector
    for _ in 0..3 {
        json.extend_from_slice(&0u32.to_le_bytes()); // 3 length prefixes
    }
    assert!(BwtPipeline::JsonSplit
        .decode_bounded(&json, json.len(), None, 1024)
        .is_err());

    // XML split payload declaring a 4 GiB original length.
    let mut xml = Vec::new();
    xml.extend_from_slice(&u32::MAX.to_le_bytes());
    xml.push(0);
    for _ in 0..2 {
        xml.extend_from_slice(&0u32.to_le_bytes());
    }
    assert!(BwtPipeline::XmlSplit
        .decode_bounded(&xml, xml.len(), None, 1024)
        .is_err());

    // XWRT payload declaring a 4 GiB original length with an empty body.
    let mut xwrt = Vec::new();
    xwrt.extend_from_slice(&u32::MAX.to_le_bytes()); // orig_len
    xwrt.extend_from_slice(&0u32.to_le_bytes()); // encoded_len
    assert!(BwtPipeline::XwrtBwtMtfRle
        .decode_bounded(&xwrt, xwrt.len(), None, 1024)
        .is_err());

    // CSV payload declaring a 4 GiB original length.
    let mut csv = Vec::new();
    csv.extend_from_slice(&u32::MAX.to_le_bytes());
    csv.push(b',');
    csv.push(1);
    csv.extend_from_slice(&0u16.to_le_bytes()); // ncols
    csv.extend_from_slice(&0u32.to_le_bytes()); // nrows
    assert!(BwtPipeline::CsvSplit
        .decode_bounded(&csv, csv.len(), None, 1024)
        .is_err());

    // CSV row field count > ncols must be rejected before building output.
    let mut csv_bad = Vec::new();
    csv_bad.extend_from_slice(&64u32.to_le_bytes()); // orig_len (under cap)
    csv_bad.push(b',');
    csv_bad.push(1);
    csv_bad.extend_from_slice(&1u16.to_le_bytes()); // ncols = 1
    csv_bad.extend_from_slice(&1u32.to_le_bytes()); // nrows = 1
    csv_bad.extend_from_slice(&2u16.to_le_bytes()); // fields_per_row = 2 (> ncols)
    csv_bad.push(0); // selector (1 byte for 1 col)
    csv_bad.extend_from_slice(&4u32.to_le_bytes()); // column length
    csv_bad.extend_from_slice(&0u32.to_le_bytes()); // one empty cell
    assert!(BwtPipeline::CsvSplit
        .decode_bounded(&csv_bad, csv_bad.len(), None, 1024)
        .is_err());

    // CSV payload whose declared orig_len disagrees with the merged output.
    let mut csv_short = Vec::new();
    csv_short.extend_from_slice(&8u32.to_le_bytes()); // claims 8 bytes
    csv_short.push(b',');
    csv_short.push(1);
    csv_short.extend_from_slice(&1u16.to_le_bytes());
    csv_short.extend_from_slice(&2u32.to_le_bytes()); // 2 rows
    csv_short.extend_from_slice(&1u16.to_le_bytes());
    csv_short.extend_from_slice(&1u16.to_le_bytes());
    csv_short.push(0); // selector
    csv_short.extend_from_slice(&8u32.to_le_bytes()); // column length
    csv_short.extend_from_slice(&0u32.to_le_bytes()); // empty cell
    csv_short.extend_from_slice(&0u32.to_le_bytes()); // empty cell
    assert!(BwtPipeline::CsvSplit
        .decode_bounded(&csv_short, csv_short.len(), None, 1024)
        .is_err());
}

#[test]
fn crafted_headers_fail_closed() {
    assert!(decompress(&[]).is_err());
    assert!(decompress(b"RCN1").is_err());
    assert!(decompress(b"XXXX\x01\x00\x10\x00\x00\x00\x00").is_err());

    // Unsupported version.
    let mut v = b"RCN1".to_vec();
    v.extend_from_slice(&[9, 0, 16, 0, 0, 0, 0]);
    assert!(matches!(
        decompress(&v).expect_err("bad version"),
        RcnError::UnsupportedVersion(9)
    ));

    // Absurd block count.
    let mut v = b"RCN1".to_vec();
    v.extend_from_slice(&[1, 0, 16]);
    v.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(decompress(&v).is_err());

    // v2 with an absurd member count and nothing behind it.
    let mut v = b"RCN1".to_vec();
    v.extend_from_slice(&[2, 0, 16, 0, 0, 0, 0]);
    v.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(decompress(&v).is_err());
}

#[test]
fn fuzz_rans32_run_base_overflow_fails_closed() {
    // Found by cargo-fuzz: `run_len` sums overflowed and lane_advance could
    // renormalize forever. Must return an error, never panic or hang.
    let data = include_bytes!("../testdata/hostile/rans32-run-base-overflow.rcn");
    assert!(decompress_bounded(data, 1 << 20).is_err());
    assert!(decompress_archive_bounded(data, 1 << 20).is_err());
}

#[test]
fn fuzz_side_stream_oom_fails_closed() {
    // Found by cargo-fuzz: an attacker-controlled run count and side-stream
    // length prefix could ask for ~21 GiB. Must fail before allocating.
    let data = include_bytes!("../testdata/hostile/side-stream-oom.rcn");
    assert!(decompress_bounded(data, 1 << 20).is_err());
    assert!(decompress_archive_bounded(data, 1 << 20).is_err());
}

#[test]
fn fuzz_member_range_panic_fails_closed() {
    // Found by cargo-fuzz: a member byte range could slice past the decoded
    // output. It may now decode successfully; the requirement is no panic and
    // no output above the cap.
    let data = include_bytes!("../testdata/hostile/member-range-panic.rcn");
    if let Ok(members) = decompress_archive_bounded(data, 1 << 20) {
        for (_, bytes) in members {
            assert!(bytes.len() <= 1 << 20);
        }
    }
}

#[test]
fn bounded_decode_rejects_oversize_and_accepts_exact() {
    let data = sample_input();
    let c = container(CodecMode::Wire);

    assert_eq!(decompress_bounded(&c, data.len()).expect("exact"), data);
    assert!(matches!(
        decompress_bounded(&c, data.len() - 1).expect_err("over limit"),
        RcnError::LimitExceeded { .. }
    ));
}
