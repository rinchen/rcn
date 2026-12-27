#![no_main]
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford

use libfuzzer_sys::fuzz_target;

/// Hostile peers control every byte of a container. Bound the output the way
/// the host does (per-artifact max) so a fuzz finding is a real decoder defect
/// rather than an intentional decompression bomb.
const MAX_OUT: usize = 8 * 1024 * 1024;

fuzz_target!(|data: &[u8]| {
    let _ = rcn::codec::decompress_bounded(data, MAX_OUT);
    let _ = rcn::codec::decompress_archive_bounded(data, MAX_OUT);
});
