// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! Spike measurement harness for the rcn -> P2P adoption decision.
//!
//! Temporary by design: this seeds the future `rcn bench --json` surface
//! (backlog C9) and should be folded into it once the format work starts.
//!
//! Emits JSONL on stdout, one record per measurement, with a leading `env`
//! record. Every record carries enough metadata to be reproducible on its own.
//!
//! Usage:
//!   cargo run --release --bin spike -- ratio --corpus corpus/silesia --mode -3 --runs 3
//!   cargo run --release --bin spike -- frames --file corpus/silesia/dickens --mode -9
//!   cargo run --release --bin spike -- small --ops corpus/ci/small/ops.bin --mode -3
//!   cargo run --release --bin spike -- mem --corpus corpus/silesia --mode -9 --limit 2

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use clap::{Parser, Subcommand};
use rcn::codec::{self, CodecMode};
use rcn::container::{read_global_dict, read_members, BlockEntry, Header};

// ---------------------------------------------------------------------------
// Counting allocator: gives per-region peak heap, which is what the 32 MiB
// decode-ceiling claim needs. Timings include a fetch_add per allocation;
// the overhead is small relative to compression and is recorded in `env`.
// ---------------------------------------------------------------------------

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

#[inline]
fn bump(n: usize) {
    let now = CUR.fetch_add(n, Ordering::Relaxed) + n;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

#[inline]
fn unbump(n: usize) {
    CUR.fetch_sub(n, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            bump(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        unbump(layout.size());
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            bump(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            if new_size >= layout.size() {
                bump(new_size - layout.size());
            } else {
                unbump(layout.size() - new_size);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Start a measurement region; returns the live bytes at entry.
fn region_reset() -> usize {
    let base = CUR.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    base
}

/// Peak heap above the region baseline, in MiB.
fn region_peak_mb(base: usize) -> f64 {
    let peak = PEAK.load(Ordering::Relaxed);
    peak.saturating_sub(base) as f64 / (1024.0 * 1024.0)
}

// ---------------------------------------------------------------------------
// Tiny JSON builder (no serde dependency for a throwaway bin).
// ---------------------------------------------------------------------------

struct Json {
    fields: Vec<(String, String)>,
}

impl Json {
    fn new() -> Self {
        Self { fields: Vec::new() }
    }

    fn raw(mut self, k: &str, v: String) -> Self {
        self.fields.push((k.to_string(), v));
        self
    }

    fn s(self, k: &str, v: &str) -> Self {
        self.raw(k, format!("\"{}\"", esc(v)))
    }

    fn f(self, k: &str, v: f64) -> Self {
        self.raw(k, format!("{v:.4}"))
    }

    fn u(self, k: &str, v: usize) -> Self {
        self.raw(k, v.to_string())
    }

    fn b(self, k: &str, v: bool) -> Self {
        self.raw(k, v.to_string())
    }

    fn render(&self) -> String {
        let mut out = String::from("{");
        for (i, (k, v)) in self.fields.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(k);
            out.push_str("\":");
            out.push_str(v);
        }
        out.push('}');
        out
    }
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn emit(line: &str) {
    println!("{line}");
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "spike", about = "rcn P2P adoption spike harness (JSONL)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Whole-file round-trip ratio, throughput, per-file latency, peak heap.
    Ratio {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value = "-3", allow_hyphen_values = true)]
        mode: String,
        #[arg(long, default_value_t = 1)]
        runs: u32,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Independent-frame cost curve: chunk the file, compress each chunk alone.
    Frames {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value = "-3", allow_hyphen_values = true)]
        mode: String,
        #[arg(long, default_value = "16384,65536,262144,1048576")]
        sizes: String,
    },
    /// One-shot per-object measurements from a length-prefixed object stream.
    Small {
        #[arg(long)]
        ops: PathBuf,
        #[arg(long, default_value = "-3", allow_hyphen_values = true)]
        mode: String,
        #[arg(long, default_value_t = 1)]
        runs: u32,
    },
    /// Peak heap per mode (encode and decode) for the 32 MiB ceiling question.
    Mem {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value = "-9", allow_hyphen_values = true)]
        mode: String,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Decode a container block-by-block and report the first mismatching byte.
    Blocks {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value = "-3", allow_hyphen_values = true)]
        mode: String,
    },
}

fn parse_mode(s: &str) -> CodecMode {
    match s {
        "-1" | "wire" => CodecMode::Wire,
        "-3" | "general" => CodecMode::General,
        "-9" | "hybrid" => CodecMode::Hybrid,
        "-19" | "slow" => CodecMode::Slow,
        "fast" => CodecMode::Fast,
        other => panic!("unknown mode {other}: use -1|-3|-9|-19|fast"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    emit(&env_json().render());
    match cli.cmd {
        Cmd::Ratio {
            corpus,
            mode,
            runs,
            limit,
        } => ratio(&corpus, parse_mode(&mode), runs, limit)?,
        Cmd::Frames { file, mode, sizes } => {
            let sizes: Vec<usize> = sizes
                .split(',')
                .map(|s| s.trim().parse::<usize>())
                .collect::<Result<_, _>>()?;
            frames(&file, parse_mode(&mode), &sizes)?;
        }
        Cmd::Small { ops, mode, runs } => small(&ops, parse_mode(&mode), runs)?,
        Cmd::Mem {
            corpus,
            mode,
            limit,
        } => mem(&corpus, parse_mode(&mode), limit)?,
        Cmd::Blocks { file, mode } => blocks(&file, parse_mode(&mode))?,
    }
    Ok(())
}

fn mode_name(m: CodecMode) -> &'static str {
    match m {
        CodecMode::Slow => "-19",
        CodecMode::Fast => "fast",
        CodecMode::Hybrid => "-9",
        CodecMode::Wire => "-1",
        CodecMode::General => "-3",
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

fn env_json() -> Json {
    let cpu = if cfg!(target_os = "macos") {
        cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
    }
    .unwrap_or_else(|| "unknown".to_string());

    let dirty = cmd_out("git", &["status", "--porcelain"]).is_some_and(|s| !s.trim().is_empty());

    Json::new()
        .s("kind", "env")
        .s("cpu", &cpu)
        .s("os", std::env::consts::OS)
        .s("arch", std::env::consts::ARCH)
        .s(
            "rustc",
            &cmd_out("rustc", &["-V"]).unwrap_or_else(|| "unknown".to_string()),
        )
        .s(
            "commit",
            &cmd_out("git", &["rev-parse", "--short", "HEAD"])
                .unwrap_or_else(|| "unknown".to_string()),
        )
        .b("dirty", dirty)
        .u(
            "rayon_threads",
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                }),
        )
        .s("allocator", "counting")
        .b("release", !cfg!(debug_assertions))
}

fn cmd_out(bin: &str, args: &[&str]) -> Option<String> {
    std::process::Command::new(bin)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

// ---------------------------------------------------------------------------
// Corpus helpers
// ---------------------------------------------------------------------------

fn corpus_files(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let mut v = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        // Skip our own containers and the provenance-less .nyx fixtures.
        if path.extension().is_some_and(|e| e == "rcn" || e == "nyx") {
            continue;
        }
        v.push(path);
    }
    v.sort();
    Ok(v)
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn pcts(mut us: Vec<f64>) -> (f64, f64, f64) {
    if us.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (pct(&us, 0.50), pct(&us, 0.95), pct(&us, 0.99))
}

fn cv(xs: Vec<f64>) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    if mean == 0.0 {
        return 0.0;
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (xs.len() as f64 - 1.0);
    var.sqrt() / mean * 100.0
}

// ---------------------------------------------------------------------------
// ratio
// ---------------------------------------------------------------------------

fn ratio(
    corpus: &Path,
    mode: CodecMode,
    runs: u32,
    limit: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut files = corpus_files(corpus)?;
    if let Some(n) = limit {
        files.truncate(n);
    }
    if files.is_empty() {
        return Err(format!("no files in {}", corpus.display()).into());
    }

    let runs = runs.max(1);
    let mut sum_in = 0usize;
    let mut sum_out = 0usize;
    let mut sum_enc_s = 0.0;
    let mut sum_dec_s = 0.0;
    let mut file_us: Vec<f64> = Vec::new();
    let mut enc_peak_max = 0.0f64;
    let mut dec_peak_max = 0.0f64;
    let mut enc_samples: Vec<f64> = Vec::new();

    for path in &files {
        let data = fs::read(path)?;
        if data.is_empty() {
            continue;
        }

        let mut best_enc = f64::INFINITY;
        let mut best_dec = f64::INFINITY;
        let mut out_len = 0usize;
        let mut enc_peak = 0.0f64;
        let mut dec_peak = 0.0f64;

        for _ in 0..runs {
            let base = region_reset();
            let t = Instant::now();
            let compressed = codec::compress_mode(&data, mode)?;
            let enc = t.elapsed().as_secs_f64();
            enc_peak = enc_peak.max(region_peak_mb(base));
            out_len = compressed.len();

            let base = region_reset();
            let t = Instant::now();
            let restored = codec::decompress(&compressed)?;
            let dec = t.elapsed().as_secs_f64();
            dec_peak = dec_peak.max(region_peak_mb(base));

            if restored != data {
                return Err(format!("round-trip mismatch on {}", path.display()).into());
            }
            best_enc = best_enc.min(enc);
            best_dec = best_dec.min(dec);
        }

        let in_len = data.len();
        sum_in += in_len;
        sum_out += out_len;
        sum_enc_s += best_enc;
        sum_dec_s += best_dec;
        file_us.push(best_dec * 1e6);
        enc_samples.push(best_enc * 1e6);
        enc_peak_max = enc_peak_max.max(enc_peak);
        dec_peak_max = dec_peak_max.max(dec_peak);

        emit(
            &Json::new()
                .s("kind", "ratio_file")
                .s("mode", mode_name(mode))
                .s("file", &path.file_name().unwrap().to_string_lossy())
                .u("bytes_in", in_len)
                .u("bytes_out", out_len)
                .f("ratio", out_len as f64 / in_len as f64)
                .f("enc_mbps", in_len as f64 / 1e6 / best_enc)
                .f("dec_mbps", in_len as f64 / 1e6 / best_dec)
                .f("enc_us", best_enc * 1e6)
                .f("dec_us", best_dec * 1e6)
                .f("enc_peak_mb", enc_peak)
                .f("dec_peak_mb", dec_peak)
                .render(),
        );
    }

    let (p50, p95, p99) = pcts(file_us);
    emit(
        &Json::new()
            .s("kind", "ratio_summary")
            .s("mode", mode_name(mode))
            .s("corpus", &corpus.display().to_string())
            .u("files", files.len())
            .u("runs", runs as usize)
            .u("bytes_in", sum_in)
            .u("bytes_out", sum_out)
            .f("ratio", sum_out as f64 / sum_in as f64)
            .f("enc_mbps", sum_in as f64 / 1e6 / sum_enc_s)
            .f("dec_mbps", sum_in as f64 / 1e6 / sum_dec_s)
            .f("p50_dec_us", p50)
            .f("p95_dec_us", p95)
            .f("p99_dec_us", p99)
            .f("enc_cv_pct", cv(enc_samples))
            .f("enc_peak_mb", enc_peak_max)
            .f("dec_peak_mb", dec_peak_max)
            .render(),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// frames
// ---------------------------------------------------------------------------

/// Total bytes occupied by a container's global dictionary (prefix included),
/// or 0 when absent. Layout: MAGIC(4) version flags block_size_log num_blocks(4).
fn container_dict_bytes(container: &[u8]) -> usize {
    const HEADER: usize = 11;
    if container.len() < HEADER || &container[0..4] != b"RCN1" {
        return 0;
    }
    let flags = container[5];
    if flags & 0x01 == 0 || container.len() < HEADER + 4 {
        return 0;
    }
    let n = u32::from_le_bytes([
        container[HEADER],
        container[HEADER + 1],
        container[HEADER + 2],
        container[HEADER + 3],
    ]) as usize;
    4 + n
}

fn frames(file: &Path, mode: CodecMode, sizes: &[usize]) -> Result<(), Box<dyn std::error::Error>> {
    let data = fs::read(file)?;
    if data.is_empty() {
        return Err("empty file".into());
    }

    let base = region_reset();
    let t = Instant::now();
    let whole = codec::compress_mode(&data, mode)?;
    let whole_enc = t.elapsed().as_secs_f64();
    let whole_peak = region_peak_mb(base);
    let t = Instant::now();
    let restored = codec::decompress(&whole)?;
    let whole_dec = t.elapsed().as_secs_f64();
    if restored != data {
        return Err("whole-file round-trip mismatch".into());
    }

    emit(
        &Json::new()
            .s("kind", "frame_whole")
            .s("mode", mode_name(mode))
            .s("file", &file.file_name().unwrap().to_string_lossy())
            .u("bytes_in", data.len())
            .u("bytes_out", whole.len())
            .f("ratio", whole.len() as f64 / data.len() as f64)
            .f("enc_mbps", data.len() as f64 / 1e6 / whole_enc)
            .f("dec_mbps", data.len() as f64 / 1e6 / whole_dec)
            .f("enc_peak_mb", whole_peak)
            .render(),
    );

    for &size in sizes {
        let mut raw = 0usize;
        let mut dict_total = 0usize;
        let mut dict_max = 0usize;
        let mut enc_s = 0.0;
        let mut dec_s = 0.0;
        let mut chunk_us = Vec::new();
        let mut chunks = 0usize;

        for chunk in data.chunks(size) {
            let t = Instant::now();
            let compressed = codec::compress_mode(chunk, mode)?;
            enc_s += t.elapsed().as_secs_f64();
            raw += compressed.len();
            let d = container_dict_bytes(&compressed);
            dict_total += d;
            dict_max = dict_max.max(d);

            let t = Instant::now();
            let restored = codec::decompress(&compressed)?;
            let dec = t.elapsed().as_secs_f64();
            dec_s += dec;
            chunk_us.push(dec * 1e6);
            if restored != chunk {
                return Err(format!("chunk round-trip mismatch at size {size}").into());
            }
            chunks += 1;
        }

        // A real shared format stores one dictionary, not one per frame.
        // Per-chunk dictionaries are also slightly worse than a bundle-wide one,
        // so `adjusted` is a pessimistic upper bound on the frame cost.
        let adjusted = raw.saturating_sub(dict_total.saturating_sub(dict_max));
        let (p50, p95, p99) = pcts(chunk_us);
        emit(
            &Json::new()
                .s("kind", "frame_point")
                .s("mode", mode_name(mode))
                .s("file", &file.file_name().unwrap().to_string_lossy())
                .u("frame_size", size)
                .u("frames", chunks)
                .u("bytes_in", data.len())
                .u("bytes_out_raw", raw)
                .u("dict_total", dict_total)
                .u("bytes_out_adjusted", adjusted)
                .f("ratio_raw", raw as f64 / data.len() as f64)
                .f("ratio_adjusted", adjusted as f64 / data.len() as f64)
                .f(
                    "delta_pt",
                    (adjusted as f64 - whole.len() as f64) / data.len() as f64 * 100.0,
                )
                .f("enc_mbps", data.len() as f64 / 1e6 / enc_s)
                .f("dec_mbps", data.len() as f64 / 1e6 / dec_s)
                .f("frame_p50_us", p50)
                .f("frame_p95_us", p95)
                .f("frame_p99_us", p99)
                .render(),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// small objects (length-prefixed [u32 LE len][bytes] stream)
// ---------------------------------------------------------------------------

fn read_ops(path: &Path) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let raw = fs::read(path)?;
    let mut ops = Vec::new();
    let mut i = 0usize;
    while i + 4 <= raw.len() {
        let n = u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]) as usize;
        i += 4;
        if i + n > raw.len() {
            return Err("truncated ops stream".into());
        }
        ops.push(raw[i..i + n].to_vec());
        i += n;
    }
    Ok(ops)
}

fn bucket_label(n: usize) -> &'static str {
    match n {
        0..=4096 => "1-4k",
        4097..=16384 => "4-16k",
        16385..=65536 => "16-64k",
        _ => "64k+",
    }
}

fn small(ops_path: &Path, mode: CodecMode, runs: u32) -> Result<(), Box<dyn std::error::Error>> {
    let ops = read_ops(ops_path)?;
    if ops.is_empty() {
        return Err("no ops".into());
    }
    let runs = runs.max(1);
    let mut buckets: Vec<(&'static str, Vec<f64>, usize, usize, usize)> = vec![
        ("1-4k", Vec::new(), 0, 0, 0),
        ("4-16k", Vec::new(), 0, 0, 0),
        ("16-64k", Vec::new(), 0, 0, 0),
        ("64k+", Vec::new(), 0, 0, 0),
    ];
    let mut all_us: Vec<f64> = Vec::new();
    let mut sum_in = 0usize;
    let mut sum_out = 0usize;
    let mut dec_peak_max = 0.0f64;

    for op in &ops {
        let mut best = f64::INFINITY;
        let mut out_len = 0usize;
        let mut dec_peak = 0.0f64;
        for _ in 0..runs {
            let compressed = codec::compress_mode(op, mode)?;
            out_len = compressed.len();
            let base = region_reset();
            let t = Instant::now();
            let restored = codec::decompress(&compressed)?;
            let dec = t.elapsed().as_secs_f64();
            dec_peak = dec_peak.max(region_peak_mb(base));
            if restored != *op {
                return Err("op round-trip mismatch".into());
            }
            best = best.min(dec);
        }
        let us = best * 1e6;
        all_us.push(us);
        sum_in += op.len();
        sum_out += out_len;
        dec_peak_max = dec_peak_max.max(dec_peak);

        let label = bucket_label(op.len());
        for b in &mut buckets {
            if b.0 == label {
                b.1.push(us);
                b.2 += 1;
                b.3 += op.len();
                b.4 += out_len;
            }
        }
    }

    for (label, us, n, bin, bout) in &buckets {
        if *n == 0 {
            continue;
        }
        let (p50, p95, p99) = pcts(us.clone());
        emit(
            &Json::new()
                .s("kind", "small_bucket")
                .s("mode", mode_name(mode))
                .s("bucket", label)
                .u("objects", *n)
                .u("bytes_in", *bin)
                .u("bytes_out", *bout)
                .f("ratio", *bout as f64 / *bin as f64)
                .f("p50_us", p50)
                .f("p95_us", p95)
                .f("p99_us", p99)
                .render(),
        );
    }

    let (p50, p95, p99) = pcts(all_us);
    emit(
        &Json::new()
            .s("kind", "small_summary")
            .s("mode", mode_name(mode))
            .s("ops", &ops_path.display().to_string())
            .u("objects", ops.len())
            .u("runs", runs as usize)
            .u("bytes_in", sum_in)
            .u("bytes_out", sum_out)
            .f("ratio", sum_out as f64 / sum_in as f64)
            .f("p50_us", p50)
            .f("p95_us", p95)
            .f("p99_us", p99)
            .f("dec_peak_mb", dec_peak_max)
            .render(),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// mem
// ---------------------------------------------------------------------------

fn mem(
    corpus: &Path,
    mode: CodecMode,
    limit: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut files = corpus_files(corpus)?;
    if let Some(n) = limit {
        files.truncate(n);
    }
    let mut max_enc = 0.0f64;
    let mut max_dec = 0.0f64;

    for path in &files {
        let data = fs::read(path)?;
        if data.is_empty() {
            continue;
        }
        let base = region_reset();
        let compressed = codec::compress_mode(&data, mode)?;
        let enc_peak = region_peak_mb(base);

        let base = region_reset();
        let restored = codec::decompress(&compressed)?;
        let dec_peak = region_peak_mb(base);
        if restored != data {
            return Err("round-trip mismatch".into());
        }

        max_enc = max_enc.max(enc_peak);
        max_dec = max_dec.max(dec_peak);
        emit(
            &Json::new()
                .s("kind", "mem_file")
                .s("mode", mode_name(mode))
                .s("file", &path.file_name().unwrap().to_string_lossy())
                .u("bytes", data.len())
                .f("enc_peak_mb", enc_peak)
                .f("dec_peak_mb", dec_peak)
                .render(),
        );
    }

    emit(
        &Json::new()
            .s("kind", "mem_summary")
            .s("mode", mode_name(mode))
            .f("max_enc_peak_mb", max_enc)
            .f("max_dec_peak_mb", max_dec)
            .render(),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// blocks: block-by-block decode diagnostic for round-trip isolation
// ---------------------------------------------------------------------------

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn blocks(file: &Path, mode: CodecMode) -> Result<(), Box<dyn std::error::Error>> {
    let data = fs::read(file)?;
    let (container, diags) = codec::compress_mode_diag(&data, mode)?;

    let mut cur = Cursor::new(&container[..]);
    let header = Header::read(&mut cur)?;
    let (_dict, dict_end) = read_global_dict(&container, cur.position() as usize, header.flags)?;
    let (_members, table_end) = if header.version == 2 {
        read_members(&container, dict_end)?
    } else {
        (Vec::new(), dict_end)
    };
    cur.set_position(table_end as u64);
    let mut entries = Vec::new();
    for _ in 0..header.num_blocks {
        entries.push(BlockEntry::read(&mut cur)?);
    }
    let payloads = &container[cur.position() as usize..];

    let mut pos = 0usize;
    let mut orig_off = 0usize;
    let mut hist: Vec<u8> = Vec::new();

    for (bi, e) in entries.iter().enumerate() {
        let clen = e.comp_len as usize;
        if pos + clen > payloads.len() {
            return Err("payload overrun".into());
        }
        let comp = &payloads[pos..pos + clen];
        pos += clen;

        let in_len = diags
            .get(bi)
            .map_or(e.orig_len as usize, |d| d.size_in)
            .min(data.len().saturating_sub(orig_off));
        let expected = &data[orig_off..orig_off + in_len];

        let decoded = match e.method {
            codec::METHOD_COPY => comp.to_vec(),
            codec::METHOD_WIRE => rcn::wire::decompress(comp, e.orig_len as usize)?,
            codec::METHOD_BYTE_CM => {
                let d = rcn::bytecodec::decompress_block_with_matches(
                    comp,
                    e.orig_len as usize,
                    &hist,
                    true,
                )?;
                hist.extend_from_slice(&d);
                d
            }
            codec::METHOD_BYTE_EXEC_E8E9 => {
                let d = rcn::bytecodec::decompress_block_with_matches(
                    comp,
                    e.orig_len as usize,
                    &hist,
                    true,
                )?;
                hist.extend_from_slice(&d);
                rcn::model::e8e9::e8e9_inverse(&d)
            }
            m => {
                emit(
                    &Json::new()
                        .s("kind", "block_unsupported")
                        .u("block", bi)
                        .u("method", m as usize)
                        .s("label", codec::method_label(m))
                        .render(),
                );
                return Ok(());
            }
        };

        if decoded != expected {
            let n = decoded.len().min(expected.len());
            let first = (0..n).find(|&i| decoded[i] != expected[i]).unwrap_or(n);
            let start = first.saturating_sub(4);
            let end = (first + 8).min(n);
            emit(
                &Json::new()
                    .s("kind", "block_mismatch")
                    .u("block", bi)
                    .s("method", codec::method_label(e.method))
                    .u("expected_len", expected.len())
                    .u("got_len", decoded.len())
                    .u("first_diff", first)
                    .u("hist_len", hist.len().saturating_sub(decoded.len()))
                    .s("expected_hex", &hex(&expected[start..end]))
                    .s("got_hex", &hex(&decoded[start..end]))
                    .render(),
            );
            return Ok(());
        }

        emit(
            &Json::new()
                .s("kind", "block_ok")
                .u("block", bi)
                .s("method", codec::method_label(e.method))
                .u("len", in_len)
                .render(),
        );
        orig_off += in_len;
    }

    emit(
        &Json::new()
            .s("kind", "blocks_summary")
            .u("blocks", entries.len())
            .s("result", "all_ok")
            .render(),
    );
    Ok(())
}
