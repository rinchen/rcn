// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
// rcn library root

// The bit-probability / entropy math performs deliberate numeric casts (u16/u32 <-> f32/f64,
// usize position -> u32 table index). These are exact at our magnitudes (12-bit probs,
// bounded counts, <4 GiB inputs) and clippy's numeric-cast lints are noise here, not risk.
#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

/// Codec behaviour version (crate semver), not the container layout version.
///
/// Hosts should record this in a signed manifest as `codec_version`. A 1.5
/// decoder reads 1.0-1.3 files; 1.3 decoders fail closed on 1.5 bit-model
/// blocks (container flag bit 1).
pub const CODEC_VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod bwt;
pub mod bytecodec;
pub mod classify;
pub mod codec;
pub mod container;
pub mod csv_split;
pub mod entropy;
pub mod error;
pub mod json_split;
pub mod level;
pub mod model;
pub mod split_common;
pub mod stacks;
pub mod wire;
pub mod xml_split;
