#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""Verify spikes/corpus against its MANIFEST.json.

Missing, mismatched or extra files make the corpus unreproducible; exit 1.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent / "corpus"
man = json.loads((ROOT / "MANIFEST.json").read_text())
declared = {f["path"]: f for f in man["files"]}

problems = 0
for path, meta in declared.items():
    p = ROOT / path
    if not p.is_file():
        print(f"MISSING  {path}")
        problems += 1
        continue
    b = p.read_bytes()
    if len(b) != meta["size"] or hashlib.sha256(b).hexdigest() != meta["sha256"]:
        print(f"MISMATCH {path}")
        problems += 1

for p in ROOT.rglob("*"):
    if not p.is_file() or p.name == "MANIFEST.json":
        continue
    rel = str(p.relative_to(ROOT))
    if rel not in declared:
        print(f"EXTRA    {rel}")
        problems += 1

if problems:
    sys.exit(f"{problems} corpus problem(s)")
print(f"OK: {len(declared)} files, seed {man['seed']}")
