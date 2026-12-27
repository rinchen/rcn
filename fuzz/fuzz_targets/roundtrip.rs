#![no_main]
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford

use libfuzzer_sys::fuzz_target;
use rcn::codec::{
    compress_archive, compress_mode, decompress_archive_bounded, decompress_bounded, CodecMode,
};

// Fuzz both directions: arbitrary input must round-trip through every codec
// mode (encode -> decode), produce deterministic encode bytes, and respect the
// bounded-decode cap. Inputs are capped so the heavy CM modes stay fast.
fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let (selector, rest) = (data[0], &data[1..]);
    let mode = match selector % 5 {
        0 => CodecMode::Wire,
        1 => CodecMode::General,
        2 => CodecMode::Fast,
        3 => CodecMode::Hybrid,
        _ => CodecMode::Slow,
    };
    let cap = match mode {
        CodecMode::Slow | CodecMode::Hybrid => 2048,
        _ => 8192,
    };
    let payload = &rest[..rest.len().min(cap)];

    let encoded = compress_mode(payload, mode).expect("compress must succeed");
    let decoded = decompress_bounded(&encoded, payload.len()).expect("round-trip decode");
    assert_eq!(decoded, payload, "round-trip mismatch for mode {mode:?}");

    // Encoder output must be deterministic.
    let encoded_again = compress_mode(payload, mode).expect("second compress must succeed");
    assert_eq!(encoded, encoded_again, "non-deterministic encode for {mode:?}");

    // A cap one byte below the output size must fail closed.
    if !payload.is_empty() {
        assert!(
            decompress_bounded(&encoded, payload.len() - 1).is_err(),
            "bounded decode accepted output over cap"
        );
    }

    // Every fourth selector also exercises named-member archives.
    if selector & 0x80 != 0 {
        let names = ["a", "b", "c", "d"];
        let n = 1 + usize::from(selector % 4);
        let mut members: Vec<(&str, &[u8])> = Vec::new();
        if payload.is_empty() {
            members.push((names[0], &payload[..0]));
        } else {
            let chunk = payload.len().div_ceil(n);
            for (i, part) in payload.chunks(chunk).take(4).enumerate() {
                members.push((names[i], part));
            }
        }
        let archive = compress_archive(&members, mode).expect("archive compress");
        let decoded_archive =
            decompress_archive_bounded(&archive, payload.len()).expect("archive decode");
        assert_eq!(decoded_archive.len(), members.len());
        for ((name, expected), (got_name, got)) in
            members.iter().zip(decoded_archive.iter())
        {
            assert_eq!(got_name, name);
            assert_eq!(got.as_slice(), *expected);
        }
    }
});
