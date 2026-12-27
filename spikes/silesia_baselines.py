#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""Silesia baselines: xz -9e and zstd -19 per file, summed. Optional brotli."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SILESIA = REPO / "corpus" / "silesia"


def size(cmd: list[str], data: bytes) -> int:
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"failed: {cmd}")
    return len(r.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "silesia"))
    ap.add_argument("--brotli", action="store_true", help="also run brotli -q11 (slow)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plain = xz = zstd = brotli = 0
    for p in sorted(SILESIA.iterdir()):
        if not p.is_file():
            continue
        b = p.read_bytes()
        plain += len(b)
        xz += size(["xz", "-9e", "-q", "-c"], b)
        zstd += size(["zstd", "-19", "-q", "-c"], b)
        if args.brotli:
            brotli += size(["brotli", "-q", "11", "-c"], b)

    rec = {"plain": plain, "xz9e": xz, "zstd19": zstd}
    if brotli:
        rec["brotli11"] = brotli
    (out / "silesia-baselines.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))
    print(f"xz -9e {xz/plain*100:.3f}%  zstd -19 {zstd/plain*100:.3f}%")


if __name__ == "__main__":
    main()
