// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Research probe: isolate the bit-CM framework components.
//!
//! The full bit stacks all score ~0.675 on a 64 KiB text slice, while the
//! empirical H0 is 0.576 and the byte path reaches ~0.56. This codes a single
//! order-N model with the components added one at a time (model → mixer →
//! SSE/APM) and asserts round-trip, so the regression can be attributed.

use rcn::entropy::range::{BitDecoder, BitEncoder};
use rcn::model::mixer_bank::MixerBank;
use rcn::model::order::OrderN;
use rcn::model::sse_apm::SseApmCascade;
use rcn::model::BitModel;

fn encode(data: &[u8], order: usize, use_mixer: bool, use_sse: bool) -> Vec<u8> {
    let mut model = OrderN::new(order);
    model.prepare_block(data);
    let mut mixer = MixerBank::new(1);
    let mut sse = SseApmCascade::new();
    let mut enc = BitEncoder::with_capacity(data.len() * 2);
    let mut prev = 0u8;

    for &byte in data {
        if use_sse {
            sse.set_context(prev);
        }
        for bit_idx in (0..8).rev() {
            let bit = (byte >> bit_idx) & 1 == 1;
            let bit_pos = bit_idx as u8;
            let p_model = model.predict();
            let mixed = if use_mixer {
                let (pm, acc) = mixer.mix_acc(&[p_model], bit_pos, 2048);
                Some((pm, acc))
            } else {
                None
            };
            let p = match mixed {
                Some((pm, _)) if use_sse => sse.refine(pm, bit_pos),
                Some((pm, _)) => pm,
                None => p_model,
            };
            enc.encode_bit(bit, p);
            if let Some((pm, acc)) = mixed {
                mixer.update_acc(&[p_model], bit, bit_pos, acc);
                if use_sse {
                    sse.update(bit, pm, bit_pos);
                }
            }
            model.update(bit);
        }
        prev = byte;
    }
    enc.finish()
}

fn decode(comp: &[u8], n: usize, order: usize, use_mixer: bool, use_sse: bool) -> Vec<u8> {
    let mut model = OrderN::new(order);
    let mut mixer = MixerBank::new(1);
    let mut sse = SseApmCascade::new();
    let mut dec = BitDecoder::new(comp).expect("bit stream");
    let mut out = Vec::with_capacity(n);
    let mut prev = 0u8;

    while out.len() < n {
        if use_sse {
            sse.set_context(prev);
        }
        let mut byte = 0u8;
        for bit_idx in (0..8).rev() {
            let bit_pos = bit_idx as u8;
            let p_model = model.predict();
            let mixed = if use_mixer {
                let (pm, acc) = mixer.mix_acc(&[p_model], bit_pos, 2048);
                Some((pm, acc))
            } else {
                None
            };
            let p = match mixed {
                Some((pm, _)) if use_sse => sse.refine(pm, bit_pos),
                Some((pm, _)) => pm,
                None => p_model,
            };
            let bit = dec.decode_bit(p).expect("decode bit");
            if let Some((pm, acc)) = mixed {
                mixer.update_acc(&[p_model], bit, bit_pos, acc);
                if use_sse {
                    sse.update(bit, pm, bit_pos);
                }
            }
            model.update(bit);
            if bit {
                byte |= 1 << bit_idx;
            }
        }
        out.push(byte);
        prev = byte;
    }
    out
}

fn run(label: &str, data: &[u8], order: usize, use_mixer: bool, use_sse: bool) {
    let comp = encode(data, order, use_mixer, use_sse);
    let back = decode(&comp, data.len(), order, use_mixer, use_sse);
    assert_eq!(back, data, "{label} round-trip mismatch");
    println!(
        "{label:<16} order={order} mixer={use_mixer} sse={use_sse} ratio={:.4} bytes={}",
        comp.len() as f64 / data.len() as f64,
        comp.len()
    );
}

fn main() {
    // nosemgrep: rust.lang.security.args.args -- CLI argument is diagnostic input only
    let path = std::env::args().nth(1).expect("usage: bit_probe FILE");
    let data = std::fs::read(&path).expect("read");
    println!("file={path} bytes={}", data.len());
    run("direct-o0", &data, 0, false, false);
    run("direct-o1", &data, 1, false, false);
    run("mixer-o0", &data, 0, true, false);
    run("mixer-o1", &data, 1, true, false);
    run("mixer+sse-o0", &data, 0, true, true);
    run("mixer+sse-o1", &data, 1, true, true);
}
