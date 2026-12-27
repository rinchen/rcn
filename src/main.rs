// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! `rcn` command-line interface.
//!
//! Subcommands: `compress`, `decompress`, `bench` (vs a corpus directory), and
//! `self-test` (runs the library's `#[test]` suite). The codec is currently
//! rANS-backed end-to-end; the `--backend` flag validates that (only `rans` is built in).

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::fs;
use std::path::{Path, PathBuf};

// Use mimalloc as the global allocator for reduced BWT trial allocation
// overhead. Only the CLI enables it; the library never installs an allocator.
#[cfg(feature = "cli")]
use mimalloc::MiMalloc;

#[cfg(feature = "cli")]
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

use std::process::Command;
use std::time::Instant;

use clap::{Parser, Subcommand};
use rcn::codec::{self, decompress_archive, CodecMode};
use rcn::container::validate_member_name;
use rcn::level::Level;

#[derive(Parser)]
#[command(
    name = "rcn",
    version,
    about = "Rcn: leveled compressor (win ratio and compress speed vs each peer class)",
    long_about = "Rcn is a leveled compressor. Each level owns a peer class on \
both ratio and compress throughput: -1 vs lz4-9/zstd-1, -3 vs gzip-9, \
-9 (default, hybrid) vs zstd-19, -19 vs archival peers. It stages BWT, LZP, \
hash-chain LZ, and context mixing, then entropy-codes with rANS. \
Subcommands compress and decompress .rcn (RCN1) containers, bench a corpus, \
or run the library self-test.",
    after_help = "See also: man rcn (if installed), or man/rcn.1 in the source tree.",
    arg_required_else_help = true,
    propagate_version = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum ModeArg {
    /// Level -9: Fast for Text, Slow for Binary/Exec.
    Hybrid,
    /// Level -19: bit-level CM on every block.
    Slow,
    /// Byte-level CM with BWT trials (not a numbered level).
    Fast,
    /// Level -1: hash-chain LZ + optional order-0 rANS.
    Wire,
    /// Level -3: byte CM + DP-LZP, no BWT trials.
    General,
}

impl ModeArg {
    fn to_mode(self) -> CodecMode {
        match self {
            Self::Slow => CodecMode::Slow,
            Self::Fast => CodecMode::Fast,
            Self::Hybrid => CodecMode::Hybrid,
            Self::Wire => CodecMode::Wire,
            Self::General => CodecMode::General,
        }
    }
}

fn parse_level(s: &str) -> Result<Level, String> {
    let n: i32 = s
        .parse()
        .map_err(|_| format!("invalid level '{s}' (use 1, 3, 9, 19 or -1, -3, -9, -19)"))?;
    Level::from_i32(n).ok_or_else(|| {
        format!("unsupported level {n} (use 1, 3, 9, 19 or -1, -3, -9, -19)")
    })
}

fn resolve_engine(level: Option<Level>, mode: Option<ModeArg>) -> Result<CodecMode, String> {
    match (level, mode) {
        (Some(level), Some(mode)) => {
            let from_level = level.mode();
            let from_mode = mode.to_mode();
            if from_level != from_mode {
                return Err(format!(
                    "--level {} maps to {:?}, which conflicts with --mode",
                    level.number(),
                    from_level
                ));
            }
            Ok(from_level)
        }
        (Some(level), None) => Ok(level.mode()),
        (None, Some(mode)) => Ok(mode.to_mode()),
        (None, None) => Ok(CodecMode::Hybrid),
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Compress a file or folder into a .rcn (RCN1) container.
    Compress {
        /// Path to the input file or directory.
        #[arg(value_name = "INPUT")]
        input: PathBuf,
        /// Path for the compressed .rcn output.
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,
        /// Entropy backend (only `rans` is built in).
        #[arg(long, default_value = "rans")]
        backend: String,
        /// Level: 1 (wire), 3 (general), 9 (hybrid, default), 19 (max).
        /// Also accepts -1 / -3 / -9 / -19.
        #[arg(short = 'L', long = "level", value_parser = parse_level, allow_hyphen_values = true)]
        level: Option<Level>,
        /// Engine alias: `hybrid` (-9), `slow` (-19), `fast` (BWT byte CM),
        /// `wire` (-1), or `general` (-3). Default hybrid when `--level` omitted.
        #[arg(long, value_enum)]
        mode: Option<ModeArg>,
        /// Print per-block kind, method, and sizes to stderr.
        #[arg(long, short = 'v')]
        verbose: bool,
    },
    /// Decompress a .rcn (RCN1) container to the stored file or folder.
    Decompress {
        /// Path to the .rcn container.
        #[arg(value_name = "INPUT")]
        input: PathBuf,
        /// Optional restore path (file for one member, directory for an archive).
        #[arg(value_name = "OUTPUT")]
        output: Option<PathBuf>,
        /// Overwrite existing files.
        #[arg(long, short = 'f')]
        force: bool,
    },
    /// Benchmark rcn over every file in a corpus directory.
    Bench {
        /// Directory of files to compress for timing and ratio.
        #[arg(value_name = "CORPUS")]
        corpus: PathBuf,
        /// Reserved for SOTA comparison (see `scripts/bench_vs_sota.sh`).
        #[arg(long)]
        vs: Option<String>,
        /// Level: 1 / 3 / 9 / 19 (or negative aliases). Default 9.
        #[arg(short = 'L', long = "level", value_parser = parse_level, allow_hyphen_values = true)]
        level: Option<Level>,
        /// Use the byte-level BWT (fast) entropy mode.
        #[arg(long)]
        fast: bool,
        /// Use Hybrid mode (Text→fast, Binary→slow). Default when no flags set.
        #[arg(long)]
        hybrid: bool,
        /// Use the level -1 wire engine.
        #[arg(long)]
        wire: bool,
        /// Use the level -3 general engine.
        #[arg(long)]
        general: bool,
        /// Use Slow bit CM (level -19).
        #[arg(long)]
        slow: bool,
        /// Emit JSONL: one env record, one per file, one summary.
        #[arg(long)]
        json: bool,
    },
    /// Run the library test suite and report PASS/FAIL.
    SelfTest,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("rcn: error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Compress {
            input,
            output,
            backend,
            level,
            mode,
            verbose,
        } => cmd_compress(&input, &output, &backend, level, mode, verbose),
        Cmd::Decompress {
            input,
            output,
            force,
        } => cmd_decompress(&input, output.as_deref(), force),
        Cmd::Bench {
            corpus,
            vs,
            level,
            fast,
            hybrid,
            wire,
            general,
            slow,
            json,
        } => cmd_bench(
            &corpus,
            vs.as_deref(),
            level,
            fast,
            hybrid,
            wire,
            general,
            slow,
            json,
        ),
        Cmd::SelfTest => cmd_selftest(),
    }
}

fn cmd_compress(
    input: &PathBuf,
    output: &PathBuf,
    backend: &str,
    level: Option<Level>,
    mode: Option<ModeArg>,
    verbose: bool,
) -> Result<(), String> {
    if backend != "rans" {
        return Err(format!(
            "unsupported backend '{backend}' (only 'rans' is built in)"
        ));
    }
    let mode = resolve_engine(level, mode)?;
    let (owned, orig_len) = collect_compress_members(input, output)?;
    let refs: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let (compressed, diags) = codec::compress_archive_diag(&refs, mode)
        .map_err(|e| format!("compress failed: {e}"))?;
    if verbose {
        for (i, d) in diags.iter().enumerate() {
            eprintln!(
                "block {i}: kind={} method={} ({}) in={} out={}",
                d.kind,
                d.method,
                codec::method_label(d.method),
                d.size_in,
                d.size_out
            );
        }
    }
    fs::write(output, &compressed).map_err(|e| format!("write {}: {e}", output.display()))?;
    let ratio = compressed.len() as f64 / (orig_len as f64).max(1.0);
    eprintln!(
        "compressed {} -> {} ({:.3}x, {} bytes, {} file{})",
        input.display(),
        output.display(),
        ratio,
        compressed.len(),
        owned.len(),
        if owned.len() == 1 { "" } else { "s" }
    );
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn collect_compress_members(
    input: &Path,
    output: &Path,
) -> Result<(Vec<(String, Vec<u8>)>, u64), String> {
    let meta = fs::symlink_metadata(input).map_err(|e| format!("stat {}: {e}", input.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing to compress symlink {}", input.display()));
    }
    if meta.is_file() {
        let name = input
            .file_name()
            .ok_or_else(|| format!("{} has no file name", input.display()))?
            .to_string_lossy()
            .into_owned();
        validate_member_name(&name).map_err(|e| e.to_string())?;
        let data = fs::read(input).map_err(|e| format!("read {}: {e}", input.display()))?;
        let len = data.len() as u64;
        return Ok((vec![(name, data)], len));
    }
    if meta.is_dir() {
        let root_label = input
            .file_name()
            .ok_or_else(|| format!("{} has no directory name", input.display()))?
            .to_string_lossy()
            .into_owned();
        validate_member_name(&root_label).map_err(|e| e.to_string())?;
        let mut members = Vec::new();
        let mut total = 0u64;
        collect_dir(input, input, &root_label, output, &mut members, &mut total)?;
        if members.is_empty() {
            return Err("nothing to compress".into());
        }
        members.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok((members, total));
    }
    Err(format!(
        "{} is not a regular file or directory",
        input.display()
    ))
}

fn collect_dir(
    dir: &Path,
    root: &Path,
    root_label: &str,
    output: &Path,
    members: &mut Vec<(String, Vec<u8>)>,
    total: &mut u64,
) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("read dir {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        if same_path(&path, output) {
            continue;
        }
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            eprintln!("rcn: skipping symlink {}", path.display());
            continue;
        }
        if meta.is_dir() {
            collect_dir(&path, root, root_label, output, members, total)?;
            continue;
        }
        if !meta.is_file() {
            eprintln!("rcn: skipping special file {}", path.display());
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .map_err(|_| format!("{} is not under {}", path.display(), root.display()))?;
        let mut name = root_label.to_string();
        for c in rel.components() {
            match c {
                std::path::Component::Normal(p) => {
                    name.push('/');
                    name.push_str(&p.to_string_lossy());
                }
                _ => {
                    return Err(format!("unsupported path component in {}", path.display()));
                }
            }
        }
        validate_member_name(&name).map_err(|e| format!("{}: {e}", path.display()))?;
        let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        *total += data.len() as u64;
        members.push((name, data));
    }
    Ok(())
}

fn dest_from_stored(root: &Path, stored: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    for part in stored.split('/') {
        p.push(part);
    }
    p
}

fn strip_rcn_name(input: &Path) -> Option<PathBuf> {
    let name = input.file_name()?.to_str()?;
    let stripped = name.strip_suffix(".rcn")?;
    if stripped.is_empty() {
        return None;
    }
    Some(input.with_file_name(stripped))
}

fn write_restored_file(dest: &Path, data: &[u8], force: bool) -> Result<(), String> {
    if dest.exists() && !force {
        return Err(format!("{} exists (use --force)", dest.display()));
    }
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(dest, data).map_err(|e| format!("write {}: {e}", dest.display()))
}

fn cmd_decompress(input: &Path, output: Option<&Path>, force: bool) -> Result<(), String> {
    let data = fs::read(input).map_err(|e| format!("read {}: {e}", input.display()))?;
    let members =
        decompress_archive(&data).map_err(|e| format!("decompress failed: {e}"))?;
    if members.is_empty() {
        return Err("archive has no members".into());
    }

    let is_tree = members.len() > 1 || members.iter().any(|(n, _)| n.contains('/'));
    if !is_tree {
        let (name, bytes) = &members[0];
        let dest = if let Some(out) = output {
            out.to_path_buf()
        } else if !name.is_empty() {
            input.with_file_name(name)
        } else {
            strip_rcn_name(input).ok_or_else(|| {
                "v1 container has no stored name; pass OUTPUT or use a .rcn input".to_string()
            })?
        };
        write_restored_file(&dest, bytes, force)?;
        eprintln!(
            "decompressed {} -> {} ({} bytes)",
            input.display(),
            dest.display(),
            bytes.len()
        );
        return Ok(());
    }

    let dest_root = output.unwrap_or_else(|| Path::new("."));
    let mut total = 0usize;
    for (name, bytes) in &members {
        if name.is_empty() {
            return Err("archive member has an empty name".into());
        }
        validate_member_name(name).map_err(|e| e.to_string())?;
        let dest = dest_from_stored(dest_root, name);
        write_restored_file(&dest, bytes, force)?;
        total += bytes.len();
    }
    eprintln!(
        "decompressed {} -> {} ({} file{}, {} bytes)",
        input.display(),
        dest_root.display(),
        members.len(),
        if members.len() == 1 { "" } else { "s" },
        total
    );
    Ok(())
}

fn cmd_bench(
    corpus: &PathBuf,
    vs: Option<&str>,
    level: Option<Level>,
    fast: bool,
    hybrid: bool,
    wire: bool,
    general: bool,
    slow: bool,
    json: bool,
) -> Result<(), String> {
    if !corpus.is_dir() {
        return Err(format!(
            "corpus path {} is not a directory",
            corpus.display()
        ));
    }
    let flag_count = [fast, hybrid, wire, general, slow]
        .iter()
        .filter(|b| **b)
        .count();
    if flag_count > 1 {
        return Err("use only one of --fast / --hybrid / --wire / --general / --slow".into());
    }
    let mode_from_flag = if fast {
        Some(ModeArg::Fast)
    } else if hybrid {
        Some(ModeArg::Hybrid)
    } else if wire {
        Some(ModeArg::Wire)
    } else if general {
        Some(ModeArg::General)
    } else if slow {
        Some(ModeArg::Slow)
    } else {
        None
    };
    let mode = resolve_engine(level, mode_from_flag)?;
    if json {
        println!("{}", bench_env_json());
    } else {
        println!(
            "{:<28} {:>10} {:>10} {:>9} {:>11} {:>11}",
            "name", "orig_kb", "comp_kb", "ratio%", "cmp_MBps", "dec_MBps"
        );
        println!("{}", "-".repeat(82));
    }
    let mut sum_in = 0usize;
    let mut sum_out = 0usize;
    let mut sum_enc_ms = 0.0f64;
    let mut sum_dec_ms = 0.0f64;
    let mut dec_us: Vec<f64> = Vec::new();

    let mut entries: Vec<_> = fs::read_dir(corpus)
        .map_err(|e| format!("read dir {}: {e}", corpus.display()))?
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);

    for entry in entries {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Skip our own container output so re-running against a corpus dir that
        // accidentally contains .rcn files doesn't benchmark the wrapper.
        if path.extension().is_some_and(|e| e == "rcn") {
            continue;
        }
        let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if data.is_empty() {
            continue;
        }

        let enc_start = Instant::now();
        let compressed = codec::compress_mode(&data, mode)
            .map_err(|e| format!("compress {}: {e}", path.display()))?;
        let enc_ms = enc_start.elapsed().as_secs_f64() * 1000.0;

        let dec_start = Instant::now();
        let restored = codec::decompress(&compressed)
            .map_err(|e| format!("decompress {}: {e}", path.display()))?;
        let dec_ms = dec_start.elapsed().as_secs_f64() * 1000.0;

        if restored != data {
            // Never skip this: a silent round-trip failure hides codec bugs and
            // drops files from published tables.
            return Err(format!("round-trip mismatch on {}", path.display()));
        }

        let orig_kb = data.len() as f64 / 1024.0;
        let comp_kb = compressed.len() as f64 / 1024.0;
        let ratio = compressed.len() as f64 / data.len() as f64 * 100.0;
        let enc_mbps = (data.len() as f64 / 1e6) / (enc_ms / 1000.0);
        let dec_mbps = (data.len() as f64 / 1e6) / (dec_ms / 1000.0);
        sum_in += data.len();
        sum_out += compressed.len();
        sum_enc_ms += enc_ms;
        sum_dec_ms += dec_ms;
        dec_us.push(dec_ms * 1000.0);

        let name = path.file_name().unwrap().to_string_lossy();
        if json {
            println!(
                "{{\"kind\":\"bench\",\"mode\":\"{}\",\"file\":\"{}\",\"bytes_in\":{},\"bytes_out\":{},\"ratio\":{:.6},\"enc_mbps\":{:.4},\"dec_mbps\":{:.4},\"enc_us\":{:.1},\"dec_us\":{:.1}}}",
                mode_arg_name(mode),
                json_escape(&name),
                data.len(),
                compressed.len(),
                compressed.len() as f64 / data.len() as f64,
                enc_mbps,
                dec_mbps,
                enc_ms * 1000.0,
                dec_ms * 1000.0
            );
        } else {
            println!(
                "{:<28} {:>10.1} {:>10.1} {:>8.1}% {:>11.2} {:>11.2}",
                name, orig_kb, comp_kb, ratio, enc_mbps, dec_mbps
            );
        }
    }

    if json {
        dec_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| -> f64 {
            if dec_us.is_empty() {
                0.0
            } else {
                dec_us[((dec_us.len() - 1) as f64 * p).round() as usize]
            }
        };
        println!(
            "{{\"kind\":\"summary\",\"mode\":\"{}\",\"files\":{},\"bytes_in\":{},\"bytes_out\":{},\"ratio\":{:.6},\"enc_mbps\":{:.4},\"dec_mbps\":{:.4},\"p50_dec_us\":{:.1},\"p95_dec_us\":{:.1},\"p99_dec_us\":{:.1}}}",
            mode_arg_name(mode),
            dec_us.len(),
            sum_in,
            sum_out,
            sum_out as f64 / sum_in.max(1) as f64,
            sum_in as f64 / 1e6 / (sum_enc_ms / 1000.0),
            sum_in as f64 / 1e6 / (sum_dec_ms / 1000.0),
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
    }

    if vs.is_some() {
        eprintln!("note: SOTA comparison is provided by scripts/bench_vs_sota.sh");
    }
    Ok(())
}

fn mode_arg_name(m: CodecMode) -> &'static str {
    match m {
        CodecMode::Slow => "-19",
        CodecMode::Fast => "fast",
        CodecMode::Hybrid => "-9",
        CodecMode::Wire => "-1",
        CodecMode::General => "-3",
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn cmd_stdout(bin: &str, args: &[&str]) -> Option<String> {
    Command::new(bin)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn bench_env_json() -> String {
    let cpu = if cfg!(target_os = "macos") {
        cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
    }
    .unwrap_or_else(|| "unknown".to_string());
    let dirty = cmd_stdout("git", &["status", "--porcelain"]).is_some_and(|s| !s.trim().is_empty());
    format!(
        "{{\"kind\":\"env\",\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"cpu\":\"{}\",\"rustc\":\"{}\",\"commit\":\"{}\",\"dirty\":{}}}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        json_escape(&cpu),
        json_escape(&cmd_stdout("rustc", &["-V"]).unwrap_or_else(|| "unknown".into())),
        json_escape(&cmd_stdout("git", &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into())),
        dirty
    )
}

fn cmd_selftest() -> Result<(), String> {
    eprintln!("running cargo test --lib ...");
    let status = Command::new("cargo")
        .args(["test", "--lib"])
        .status()
        .map_err(|e| format!("failed to spawn cargo: {e}"))?;
    if status.success() {
        println!("SELF-TEST: PASS");
        Ok(())
    } else {
        println!("SELF-TEST: FAIL");
        Err("self-test failed".to_string())
    }
}
