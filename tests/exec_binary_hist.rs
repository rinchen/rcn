// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Regression: the fast/General byte path must round-trip across an
//! Exec -> Binary block transition.
//!
//! The encoder used to carry `match_hist` (prior same-kind bytes) across an
//! Exec->Binary transition without clearing it, while the decoder cleared it
//! (`hist_kind` check). Any DP-LZP match that reached into the stale history
//! then decoded from the wrong bytes, and the block failed CRC. Silesia
//! `ooffice` reproduced this on its third 1 MiB block.

use rcn::codec::{self, CodecMode};

const BLOCK: usize = 1024 * 1024;

fn build_input() -> Vec<u8> {
    let pre = [0x11u8, 0x22, 0x33, 0x44];
    let uniq: Vec<u8> = (1u8..=64).collect();

    // Block 0: x86-exec-like (prologue markers), low entropy, no 0xE8/0xE9
    // bytes so the E8E9 transform is a no-op and the match stays intact.
    let mut b0 = vec![0u8; BLOCK];
    for (i, b) in b0.iter_mut().enumerate() {
        *b = (i % 64) as u8;
    }
    b0[0..3].copy_from_slice(&[0x55, 0x89, 0xE5]);
    b0[10..13].copy_from_slice(&[0x55, 0x89, 0xE5]);
    b0[1000..1004].copy_from_slice(&pre);
    b0[1004..1068].copy_from_slice(&uniq);

    // Block 1: binary (low printable fraction, no exec markers), no injected
    // sequence. This is the transition block that makes the decoder drop the
    // Exec history.
    let mut b1 = vec![0u8; BLOCK];
    for (i, b) in b1.iter_mut().enumerate() {
        *b = (i % 128) as u8;
    }

    // Block 2: binary with the same `pre || uniq` sequence as block 0. The
    // encoder's stale history still contains block 0, so DP-LZP reaches ~2 MiB
    // back into it; the decoder's history was cleared at block 1.
    let mut b2 = vec![0u8; BLOCK];
    for (i, b) in b2.iter_mut().enumerate() {
        *b = ((i + 99) % 128) as u8;
    }
    b2[5000..5004].copy_from_slice(&pre);
    b2[5004..5068].copy_from_slice(&uniq);

    let mut data = b0;
    data.extend_from_slice(&b1);
    data.extend_from_slice(&b2);
    data
}

#[test]
fn general_roundtrips_across_exec_binary_history() {
    let data = build_input();
    let compressed =
        codec::compress_mode(&data, CodecMode::General).expect("compress should succeed");
    let restored = codec::decompress(&compressed).expect("decompress should succeed");

    assert_eq!(restored.len(), data.len());
    if let Some(i) = restored.iter().zip(&data).position(|(a, b)| a != b) {
        panic!(
            "first mismatch at byte {i} ({:#04x} != {:#04x})",
            restored[i], data[i]
        );
    }
}
