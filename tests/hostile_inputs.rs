//! Hostile-input regression suite.
//!
//! Runs in normal CI (no nightly, no cargo-fuzz): mutated containers must
//! return `Ok` or `Err`, never panic, and bounded decode must never exceed its
//! limit. The cargo-fuzz targets in `fuzz/` go deeper when run explicitly.

use rcn::codec::{
    compress_mode, decompress, decompress_archive_bounded, decompress_bounded, CodecMode,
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

#[test]
fn truncated_containers_never_panic() {
    let base = container(CodecMode::Wire);
    for n in 0..base.len().min(80) {
        let _ = decompress_bounded(&base[..n], 1024);
        let _ = decompress_archive_bounded(&base[..n], 1024);
    }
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
