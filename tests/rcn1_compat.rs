// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! RCN1 readability: containers produced before the persistent-cascade flag
//! (2026-12) must still decode byte-exactly.

#[test]
fn legacy_slow_container_still_decodes() {
    let container = include_bytes!("../testdata/rcn1/legacy-slow.rcn");
    let out = rcn::codec::decompress(container).expect("legacy -19 container must decode");
    assert_eq!(out.len(), 163_890);
    assert!(out.starts_with(b"line 0: the quick brown fox jumps over the lazy dog\n"));
}
