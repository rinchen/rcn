#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""S4: small CRDT-like objects — rcn vs zstd with a trained dictionary.

Trains a zstd dictionary on the train half, then measures the held-out half
against:
  - zstd -19 -D dict  (the host doc's stated baseline for CRDT batches)
  - zstd -3  -D dict
  - zstd -19 (no dict)
  - brotli -q11 and xz -9e on a sample
  - rcn -1 / -3 cold (no dictionary; the dictionary prototype is the next step)

Writes spikes/results/<today>/s4-small.json and s4-small.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SMALL = HERE / "corpus" / "small"
TRAIN = SMALL / "train"
TEST = SMALL / "test"
OPS = TEST / "ops.bin"
DICT = SMALL / "dict64.zdict"
SPIKE = REPO / "target" / "release" / "spike"
OUTDIR = HERE / "results" / dt.date.today().isoformat()

SAMPLE = 800  # brotli/xz are slow; sample for those two only


def comp(cmd: list[str], data: bytes) -> int:
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return len(r.stdout)


def spike_small(mode: str) -> dict:
    r = subprocess.run(
        [str(SPIKE), "small", "--ops", str(OPS), "--mode", mode, "--runs", "1"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"spike small {mode} failed:\n{r.stderr[-2000:]}")
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    buckets = {x["bucket"]: x for x in recs if x["kind"] == "small_bucket"}
    summary = next(x for x in recs if x["kind"] == "small_summary")
    return {"buckets": buckets, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTDIR))
    outdir = Path(ap.parse_args().out)
    tests = sorted(TEST.glob("op-*.bin"))
    if not tests:
        raise SystemExit("no test objects; run spikes/gen_corpus.py")
    print(f"train dict from {TRAIN} ...", flush=True)
    r = subprocess.run(
        ["zstd", "--train", "-r", str(TRAIN), "-o", str(DICT), "--maxdict=65536", "-q"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"zstd --train failed:\n{r.stderr[-2000:]}")
    dict_size = DICT.stat().st_size
    print(f"dict = {dict_size} bytes", flush=True)

    plain = 0
    z19d = z3d = z19 = 0
    sample_plain = sample_brotli = sample_xz = sample_gzip = 0

    for i, p in enumerate(tests):
        b = p.read_bytes()
        plain += len(b)
        z19d += comp(["zstd", "-19", "-D", str(DICT), "-q", "-c"], b)
        z3d += comp(["zstd", "-3", "-D", str(DICT), "-q", "-c"], b)
        z19 += comp(["zstd", "-19", "-q", "-c"], b)
        if i < SAMPLE:
            sample_plain += len(b)
            sample_brotli += comp(["brotli", "-q", "11", "-c"], b)
            sample_xz += comp(["xz", "-9e", "-q", "-c"], b)
            sample_gzip += comp(["gzip", "-9", "-c"], b)
        if i % 500 == 0:
            print(f"  {i}/{len(tests)}", flush=True)

    rcn = {m: spike_small(m) for m in ("-1", "-3")}

    def pct(a: float, b: float) -> str:
        return f"{(a / b - 1) * 100:+.2f}%"

    # Brotli/xz are on a sample; scale to the full test set for the table only if
    # the sample is representative. We report both the sample ratio and note it.
    data = {
        "dict_size": dict_size,
        "objects": len(tests),
        "plain": plain,
        "zstd19_dict": z19d,
        "zstd3_dict": z3d,
        "zstd19": z19,
        "sample": {
            "objects": SAMPLE,
            "plain": sample_plain,
            "brotli": sample_brotli,
            "xz": sample_xz,
            "gzip": sample_gzip,
        },
        "rcn": rcn,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "s4-small.json").write_text(json.dumps(data, indent=1))

    lines = [
        "# S4 — small CRDT-like objects",
        "",
        f"Test objects: {len(tests)} (1–64 KiB, log-uniform), plaintext {plain/1e6:.1f} MB.",
        f"zstd dictionary: {dict_size} bytes, trained on the held-out train half.",
        "",
        "## Aggregate bytes",
        "",
        "| config | bytes | ratio | vs zstd-19 -D |",
        "|---|---:|---:|---:|",
        f"| zstd -19 -D dict | {z19d} | {z19d/plain*100:.2f}% | — |",
        f"| zstd -3 -D dict | {z3d} | {z3d/plain*100:.2f}% | {pct(z3d, z19d)} |",
        f"| zstd -19 (no dict) | {z19} | {z19/plain*100:.2f}% | {pct(z19, z19d)} |",
    ]
    for m in ("-1", "-3"):
        s = rcn[m]["summary"]
        lines.append(
            f"| rcn {m} (cold, no dict) | {s['bytes_out']} | {s['ratio']*100:.2f}% "
            f"| {pct(s['bytes_out'], z19d)} |"
        )
    lines += [
        "",
        f"Sample (first {SAMPLE} objects, {sample_plain/1e6:.1f} MB): "
        f"brotli -q11 {sample_brotli/sample_plain*100:.2f}% ratio, "
        f"xz -9e {sample_xz/sample_plain*100:.2f}% ratio, "
        f"gzip -9 {sample_gzip/sample_plain*100:.2f}% ratio. Sample only; not scaled.",
        "",
        "## rcn per-object latency (full test set)",
        "",
        "| config | p50 | p95 | p99 |",
        "|---|---:|---:|---:|",
    ]
    for m in ("-1", "-3"):
        s = rcn[m]["summary"]
        lines.append(
            f"| rcn {m} | {s['p50_us']/1000:.3f} ms | {s['p95_us']/1000:.3f} ms "
            f"| {s['p99_us']/1000:.3f} ms |"
        )
    lines += [
        "",
        "Note: rcn rows are **cold** (no dictionary, one-shot per object) — the "
        "warm-up baseline. The wire+dictionary prototype is the next experiment.",
        "",
        "## Size buckets (rcn)",
        "",
        "| config | bucket | objects | ratio | p50 | p99 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in ("-1", "-3"):
        for label, b in rcn[m]["buckets"].items():
            lines.append(
                f"| rcn {m} | {label} | {b['objects']} | {b['ratio']*100:.2f}% "
                f"| {b['p50_us']/1000:.3f} ms | {b['p99_us']/1000:.3f} ms |"
            )
    (outdir / "s4-small.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
