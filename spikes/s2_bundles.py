#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""S2: single-file site bundles — rcn vs per-file / whole-file baselines.

Benchmarks every bundle in spikes/corpus/web as one artifact (single frame, per
the S3 result that framed CM is not viable), against the baseline the host doc
specifies: brotli -q11 per asset, summed.

Writes spikes/results/<today>/s2-bundles.json and s2-bundles.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEB = HERE / "corpus" / "web"
MEMBERS = WEB / "_members"
SPIKE = REPO / "target" / "release" / "spike"
OUTDIR = HERE / "results" / dt.date.today().isoformat()
MODES = ["-1", "-3", "-9"]

BROTLI = ["brotli", "-q", "11", "-c"]
ZSTD19 = ["zstd", "-19", "-q", "-c"]
ZSTD19LONG = ["zstd", "-19", "--long", "-q", "-c"]


def comp(cmd: list[str], data: bytes) -> int:
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return len(r.stdout)


def spike_mode(mode: str) -> dict[str, dict]:
    r = subprocess.run(
        [str(SPIKE), "ratio", "--corpus", str(WEB), "--mode", mode, "--runs", "1"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"spike {mode} failed:\n{r.stderr[-2000:]}")
    recs = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    return {x["file"]: x for x in recs if x["kind"] == "ratio_file"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTDIR))
    outdir = Path(ap.parse_args().out)
    bundles = sorted(WEB.glob("bundle-*.bundle"))
    if not bundles:
        raise SystemExit(f"no bundles in {WEB}; run spikes/gen_corpus.py")

    rcn = {m: spike_mode(m) for m in MODES}

    rows = []
    agg = {
        "plain": 0,
        "brotli_pf": 0,
        "brotli_whole": 0,
        "zstd_pf": 0,
        "zstd_whole": 0,
        **{f"rcn{m}": 0 for m in MODES},
        **{f"dec{m}": 0.0 for m in MODES},
    }

    for b in bundles:
        name = b.name
        data = b.read_bytes()
        members = json.loads((MEMBERS / f"{b.stem}.members.json").read_text())
        slices = [data[m["offset"] : m["offset"] + m["len"]] for m in members]

        brotli_pf = sum(comp(BROTLI, s) for s in slices)
        zstd_pf = sum(comp(ZSTD19, s) for s in slices)
        brotli_whole = comp(BROTLI, data)
        zstd_whole = comp(ZSTD19LONG, data)

        row = {
            "bundle": name,
            "plain": len(data),
            "members": len(members),
            "brotli_pf": brotli_pf,
            "brotli_whole": brotli_whole,
            "zstd_pf": zstd_pf,
            "zstd_whole": zstd_whole,
        }
        for m in MODES:
            rec = rcn[m].get(name)
            if rec is None:
                raise SystemExit(f"{name} missing from spike {m} output")
            row[f"rcn{m}"] = rec["bytes_out"]
            row[f"dec{m}"] = rec["dec_mbps"]
            agg[f"rcn{m}"] += rec["bytes_out"]
            agg[f"dec{m}"] += rec["dec_mbps"]

        agg["plain"] += len(data)
        agg["brotli_pf"] += brotli_pf
        agg["brotli_whole"] += brotli_whole
        agg["zstd_pf"] += zstd_pf
        agg["zstd_whole"] += zstd_whole
        rows.append(row)
        print(f"{name}: plain={len(data)} brotli_pf={brotli_pf} rcn-3={row['rcn-3']}", flush=True)

    n = len(rows)
    agg["dec-1"] /= n
    agg["dec-3"] /= n
    agg["dec-9"] /= n

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "s2-bundles.json").write_text(json.dumps({"rows": rows, "aggregate": agg}, indent=1))

    def pct(a: float, b: float) -> str:
        return f"{(a / b - 1) * 100:+.2f}%"

    lines = [
        "# S2 — single-file site bundles (single frame)",
        "",
        f"Host: Apple M3 Pro, one run, `spike ratio`. Bundles: {n}, "
        f"plaintext {agg['plain']/1e6:.1f} MB.",
        "",
        "| config | bytes | vs brotli/q11 per-file | vs brotli/q11 whole | vs zstd-19 --long |",
        "|---|---:|---:|---:|---:|",
        f"| brotli/q11 per-file (host baseline) | {agg['brotli_pf']} | — | — | — |",
        f"| brotli/q11 whole bundle | {agg['brotli_whole']} | {pct(agg['brotli_whole'], agg['brotli_pf'])} | — | — |",
        f"| zstd -19 per-file | {agg['zstd_pf']} | {pct(agg['zstd_pf'], agg['brotli_pf'])} | — | — |",
        f"| zstd -19 --long whole | {agg['zstd_whole']} | {pct(agg['zstd_whole'], agg['brotli_pf'])} | {pct(agg['zstd_whole'], agg['brotli_whole'])} | — |",
    ]
    for m in MODES:
        lines.append(
            f"| rcn {m} | {agg[f'rcn{m}']} | {pct(agg[f'rcn{m}'], agg['brotli_pf'])} "
            f"| {pct(agg[f'rcn{m}'], agg['brotli_whole'])} "
            f"| {pct(agg[f'rcn{m}'], agg['zstd_whole'])} |"
        )

    lines += [
        "",
        "## Decode floor and link break-even",
        "",
        "| config | ratio | decode MB/s | decode hidden up to | note |",
        "|---|---:|---:|---:|---|",
    ]
    for m in MODES:
        r = agg[f"rcn{m}"] / agg["plain"]
        d = agg[f"dec{m}"]
        hidden_mbps = d * r * 8
        note = "pass floor" if d >= 10 else ("bytes-first only" if d >= 3 else "reject as bundle codec")
        lines.append(f"| rcn {m} | {r*100:.2f}% | {d:.1f} | {hidden_mbps:.0f} Mbps | {note} |")

    # Time-to-load at fixed link rates, decode overlapped with transfer.
    lines += [
        "",
        "## Time-to-load (decode overlapped with transfer)",
        "",
        "| config | 20 Mbps | 50 Mbps | 100 Mbps |",
        "|---|---:|---:|---:|",
    ]
    for m in MODES:
        cells = []
        for mbps in (20, 50, 100):
            bps = mbps * 1_000_000 / 8
            download = agg[f"rcn{m}"] / bps
            decode = agg["plain"] / (agg[f"dec{m}"] * 1_000_000)
            cells.append(f"{max(download, decode):.1f} s")
        lines.append(f"| rcn {m} | " + " | ".join(cells) + " |")

    (outdir / "s2-bundles.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
