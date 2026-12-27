// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Throughput benches for the hot paths that are easy to regress silently:
//! the wire LZ engine, its entropy wrapper, and the byte rANS coder.
//!
//! Run with `cargo bench`. Parseable numbers also land in
//! `target/criterion/*/new/estimates.json`.

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::hint::black_box;
use rcn::entropy::byterans::{RansByteDecoder, RansByteEncoder, RansDecTable, RansEncTable};
use rcn::entropy::side_fse;
use rcn::wire::{self, WireScratch};

/// Deterministic, text-like data: repeated phrases with a little noise so the
/// matcher sees both long matches and fresh literals.
fn text_fixture(len: usize) -> Vec<u8> {
    let phrases: [&[u8]; 4] = [
        b"the quick brown fox jumps over the lazy dog. ",
        b"compression is a tradeoff between ratio and speed. ",
        b"0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ ",
        b"{\"key\":\"value\",\"n\":12345,\"list\":[1,2,3,4,5]}\n",
    ];
    let mut out = Vec::with_capacity(len);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut i = 0usize;
    while out.len() < len {
        out.extend_from_slice(phrases[i & 3]);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if x & 0xFF < 24 {
            out.push(x as u8);
        }
        i += 1;
    }
    out.truncate(len);
    out
}

fn bench_wire(c: &mut Criterion) {
    let data = text_fixture(1 << 20);
    let compressed = wire::compress(&data);

    let mut group = c.benchmark_group("wire");
    group.throughput(Throughput::Bytes(data.len() as u64));
    group.bench_function("compress/1MiB", |b| {
        let mut scratch = WireScratch::new();
        b.iter(|| {
            let out = wire::compress_with(black_box(&data), &mut scratch);
            black_box(out.len())
        });
    });
    group.bench_function("decompress/1MiB", |b| {
        b.iter(|| {
            let out = wire::decompress(black_box(&compressed), data.len()).expect("round-trip");
            black_box(out.len())
        });
    });
    group.finish();
}

fn bench_side_fse(c: &mut Criterion) {
    // A token blob with a skewed symbol distribution, like real wire output.
    let mut data = Vec::with_capacity(1 << 20);
    let mut x = 0x1234_5678u32;
    for _ in 0..(1 << 20) {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        data.push(if x & 7 == 0 {
            (x >> 8) as u8
        } else {
            (x % 5) as u8
        });
    }
    let (flag, packed) = side_fse::pack_side_stream(&data);

    let mut group = c.benchmark_group("side_fse");
    group.throughput(Throughput::Bytes(data.len() as u64));
    group.bench_function("pack/1MiB", |b| {
        b.iter(|| black_box(side_fse::pack_side_stream(black_box(&data)).1.len()));
    });
    group.bench_function("unpack/1MiB", |b| {
        b.iter(|| {
            let out = side_fse::unpack_side_stream(flag, black_box(&packed), 16 * 1024 * 1024)
                .expect("unpack");
            black_box(out.len())
        });
    });
    group.finish();
}

fn bench_rans(c: &mut Criterion) {
    let mut freqs = [0u16; 256];
    for (i, f) in freqs.iter_mut().enumerate() {
        *f = u16::try_from(1 + (i * 7) % 41).expect("small");
    }
    // Normalize to the 12-bit scale.
    let total: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
    let mut scale_sum = 0u32;
    for i in 0..256 {
        let f = u32::from(freqs[i]) * 4096 / total;
        freqs[i] = u16::try_from(f.max(1)).expect("fits");
        scale_sum += u32::from(freqs[i]);
    }
    freqs[0] = u16::try_from(u32::from(freqs[0]) + (4096 - scale_sum)).expect("fits");

    let symbols: Vec<u8> = (0..(1u32 << 20))
        .map(|i| (i.wrapping_mul(37).wrapping_add(i >> 5) & 0xFF) as u8)
        .collect();

    let enc_table = RansEncTable::new(&freqs);
    let dec_table = RansDecTable::new(&freqs);
    let mut enc = RansByteEncoder::new();
    for &s in &symbols {
        enc.encode_symbol_t(s, &enc_table);
    }
    let stream = enc.finish();

    let mut group = c.benchmark_group("rans");
    group.throughput(Throughput::Bytes(symbols.len() as u64));
    group.bench_function("encode/1MiB", |b| {
        b.iter(|| {
            let mut enc = RansByteEncoder::new();
            for &s in black_box(&symbols) {
                enc.encode_symbol_t(s, &enc_table);
            }
            black_box(enc.finish().len())
        });
    });
    group.bench_function("decode/1MiB", |b| {
        b.iter(|| {
            let mut dec = RansByteDecoder::new(black_box(&stream)).expect("stream");
            let mut n = 0usize;
            for _ in 0..symbols.len() {
                n += usize::from(dec.decode_symbol_t(&dec_table));
            }
            black_box(n)
        });
    });
    group.finish();
}

criterion_group!(benches, bench_wire, bench_side_fse, bench_rans);
criterion_main!(benches);
