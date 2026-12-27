// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Joey Stanford
//! CLI surface: `rcn bench --json` emits env/bench/summary records, and
//! negative levels parse.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_corpus() -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "rcn-bench-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    // Text-like input so the classifier has something real to do.
    let mut body = String::new();
    for i in 0..2000 {
        body.push_str(&format!(
            "the quick brown fox {i} jumps over the lazy dog\n"
        ));
    }
    fs::write(dir.join("sample.txt"), body).expect("write sample");
    dir
}

fn run_bench(dir: &PathBuf, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_rcn"))
        .arg("bench")
        .arg(dir)
        .args(args)
        .output()
        .expect("spawn rcn");
    assert!(
        out.status.success(),
        "rcn bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn bench_json_emits_env_file_and_summary() {
    let dir = temp_corpus();
    let stdout = run_bench(&dir, &["--wire", "--json"]);
    let lines: Vec<&str> = stdout.lines().filter(|l| l.starts_with('{')).collect();
    assert_eq!(
        lines.len(),
        3,
        "expected env + one file + summary: {stdout}"
    );
    assert!(lines[0].contains("\"kind\":\"env\""));
    assert!(lines[0].contains("\"rustc\""));
    assert!(lines[1].contains("\"kind\":\"bench\""));
    assert!(lines[1].contains("\"file\":\"sample.txt\""));
    assert!(lines[1].contains("\"mode\":\"-1\""));
    assert!(lines[2].contains("\"kind\":\"summary\""));
    assert!(lines[2].contains("\"files\":1"));
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn bench_accepts_negative_levels() {
    let dir = temp_corpus();
    let stdout = run_bench(&dir, &["-L", "-3", "--json"]);
    assert!(
        stdout.lines().any(|l| l.contains("\"mode\":\"-3\"")),
        "expected -3 mode: {stdout}"
    );
    fs::remove_dir_all(&dir).ok();
}
