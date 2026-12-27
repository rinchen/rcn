// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Research probe: compare the bit-CM model stacks on one file.
//!
//! Slow mode (-19) is currently worse than -9 on text, so this isolates
//! whether the stack choice (PpmdSsm+Word vs PPM3 vs baseline) is responsible.
//! Uses the public `compress_with`/`decompress_with` hooks and asserts
//! round-trip before reporting.

use std::time::Instant;

use rcn::codec::{compress_with, decompress_with};
use rcn::model::lzp::Lzp;
use rcn::model::mixer_bank::MixerBank;
use rcn::model::order::OrderN;
use rcn::model::stack_enum::StackModel;
use rcn::stacks::{BaselineBuilder, HybridPpm3Builder, PpmBuilder, PpmdSsmBuilder};

type Stack = (Vec<StackModel>, MixerBank, Option<usize>);

fn run(name: &str, data: &[u8], build: impl Fn() -> Stack) {
    let mut enc_build = |_kind: rcn::classify::BlockKind| build();
    let t = Instant::now();
    let comp = compress_with(data, &mut enc_build).expect("compress");
    let enc_s = t.elapsed().as_secs_f64();

    let mut dec_build = |_kind: rcn::classify::BlockKind| build();
    let t = Instant::now();
    let back = decompress_with(&comp, &mut dec_build).expect("decompress");
    let dec_s = t.elapsed().as_secs_f64();

    assert_eq!(back, data, "{name} round-trip mismatch");
    println!(
        "{name:<10} ratio={:.4} enc={:>7.3} MB/s dec={:>7.3} MB/s bytes={}",
        comp.len() as f64 / data.len() as f64,
        data.len() as f64 / 1e6 / enc_s,
        data.len() as f64 / 1e6 / dec_s,
        comp.len()
    );
}

fn order_stack(orders: &[usize], with_lzp: bool) -> Stack {
    let mut models: Vec<StackModel> = orders
        .iter()
        .map(|&o| StackModel::Order(OrderN::new(o)))
        .collect();
    let lzp_idx = if with_lzp {
        models.push(StackModel::Lzp(Lzp::new()));
        Some(models.len() - 1)
    } else {
        None
    };
    let n = models.len();
    (models, MixerBank::new(n), lzp_idx)
}

fn main() {
    // nosemgrep: rust.lang.security.args.args -- CLI argument is diagnostic input only
    let path = std::env::args().nth(1).expect("usage: stack_probe FILE");
    let data = std::fs::read(&path).expect("read");
    println!("file={path} bytes={}", data.len());
    run("baseline", &data, BaselineBuilder::build);
    run("ppm3", &data, || PpmBuilder::new(3).build());
    run("hybridppm3", &data, HybridPpm3Builder::build);
    run("ppmdssm", &data, PpmdSsmBuilder::build);
    // Isolate model count vs. the mixer.
    run("o0", &data, || order_stack(&[0], false));
    run("o1", &data, || order_stack(&[1], false));
    run("o2", &data, || order_stack(&[2], false));
    run("o0+1", &data, || order_stack(&[0, 1], false));
    run("o0+1+2", &data, || order_stack(&[0, 1, 2], false));
    run("o0+1+2+lzp", &data, || order_stack(&[0, 1, 2], true));
}
