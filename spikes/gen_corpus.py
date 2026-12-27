#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""Deterministic P2P-workload corpus generator (spike S1).

Produces, under --out:
  web/bundle-XX.bundle + _members/bundle-XX.members.json   single-file site bundles
  small/train/op-*.bin                          5,000 CRDT-like objects (1-64 KiB)
  small/test/op-*.bin                           5,000 held-out objects
  small/test/ops.bin                            length-prefixed test stream for `spike small`
  incompressible/*.bin                          8 x 4 MiB
  MANIFEST.json                                 seed, sizes, sha256

Sources are the repository's own assets (node_modules JS/CSS/JSON, docs, test
fixtures), so the corpus is offline and reproducible. Web bundles intentionally
share ~30% of their bytes (vendored libraries) across all bundles.

Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import string
import struct
from pathlib import Path

SEED = 20261212
WEB_BUNDLES = 24
SMALL_TRAIN = 5000
SMALL_TEST = 5000
MIN_OBJ = 1024
MAX_OBJ = 65536

ALPHABET = "ABCDEFGHIJKLMNOP"  # 16 symbols, no JSON escaping needed
B64 = string.ascii_letters + string.digits + "+/"
KINDS = ["insert", "delete", "update", "move", "merge", "undo", "sync", "ack"]
OP_KEYS = [
    f"/rooms/{room}/{area}/{name}"
    for room in (7, 42, 1337, 9001)
    for area in ("messages", "docs", "presence", "files")
    for name in ("title", "body", "cursor", "acl", "meta", "blob", "state")
]


def rng_for(tag: str) -> random.Random:
    h = hashlib.sha256(f"{SEED}:{tag}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def rnd_text(rng: random.Random, n: int) -> str:
    if n <= 0:
        return ""
    # Short repeated building blocks, like real JSON payloads with repeated ids.
    blocks = ["".join(rng.choice(ALPHABET) for _ in range(8)) for _ in range(16)]
    out = []
    total = 0
    while total < n:
        b = rng.choice(blocks)
        out.append(b)
        total += len(b)
    return "".join(out)[:n]


# ---------------------------------------------------------------------------
# small objects
# ---------------------------------------------------------------------------

def build_vocab(repo: Path) -> list[str]:
    words: set[str] = set()
    for name in ("README.md", "DEVELOPMENT.md", "BENCHMARKS.md"):
        p = repo / name
        if p.is_file():
            for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,11}", p.read_text(errors="replace")):
                words.add(w.lower())
    return sorted(words)[:2048] or ["alpha", "beta", "gamma", "delta"]


def make_op(rng: random.Random, target: int, ids: list[str], vocab: list[str]) -> bytes:
    """Approximately `target` bytes of JSON with shared schema and text-ish values.

    Values are word sequences plus occasional base64-ish blobs, so objects are
    internally compressible (~30-50%) but a cross-object dictionary still has
    shared keys, names and vocabulary to learn.
    """
    op = {
        "id": rng.choice(ids),
        "actor": rng.randrange(64),
        "lamport": rng.randrange(1, 10_000_000),
        "kind": rng.choice(KINDS),
        "path": rng.choice(OP_KEYS),
        "value": "",
    }
    base = json.dumps(op, separators=(",", ":")).encode()
    budget = max(0, target - len(base) - 2)

    parts: list[str] = []
    used = 0
    while used < budget:
        w = rng.choice(vocab)
        parts.append(w)
        used += len(w) + 1
    if rng.random() < 0.25 and budget > 64:
        n = min(256, budget // 4)
        parts.append("".join(rng.choice(B64) for _ in range(n)))
    op["value"] = " ".join(parts)[:budget]
    return json.dumps(op, separators=(",", ":")).encode()


def gen_small(root: Path, repo: Path) -> list[tuple[str, int, str]]:
    rng = rng_for("small")
    ids = [rnd_text(rng, 32) for _ in range(512)]
    vocab = build_vocab(repo)
    entries: list[tuple[str, int, str]] = []
    for split, count in (("train", SMALL_TRAIN), ("test", SMALL_TEST)):
        d = root / "small" / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            size = int(MIN_OBJ * (MAX_OBJ / MIN_OBJ) ** rng.random())
            blob = make_op(rng, size, ids, vocab)
            p = d / f"op-{i:05d}.bin"
            p.write_bytes(blob)
            entries.append((str(p.relative_to(root)), len(blob), sha256(blob)))

    # Length-prefixed test stream for `spike small`.
    stream = bytearray()
    d = root / "small" / "test"
    for p in sorted(d.glob("op-*.bin")):
        b = p.read_bytes()
        stream += struct.pack("<I", len(b)) + b
    out = root / "small" / "test" / "ops.bin"
    out.write_bytes(stream)
    entries.append((str(out.relative_to(root)), len(stream), sha256(bytes(stream))))
    return entries


# ---------------------------------------------------------------------------
# web bundles
# ---------------------------------------------------------------------------

def collect_assets(repo: Path) -> list[tuple[str, bytes]]:
    assets: list[tuple[str, bytes]] = []
    nm = repo / "node_modules"
    if nm.is_dir():
        for p in sorted(nm.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".js", ".mjs", ".cjs", ".css", ".json"):
                continue
            if p.name.endswith(".map"):
                continue
            try:
                n = p.stat().st_size
            except OSError:
                continue
            if not (2048 <= n <= 400_000):
                continue
            assets.append((str(p.relative_to(repo)), p.read_bytes()))
    # Documentation as HTML, a man page as text, and a structured fixture.
    for name in ("README.md", "DEVELOPMENT.md", "BENCHMARKS.md"):
        p = repo / name
        if p.is_file():
            body = p.read_text(errors="replace")
            html = f"<!doctype html><html><head><title>{name}</title></head><body><pre>{body}</pre></body></html>"
            assets.append((f"docs/{name}.html", html.encode()))
    man = repo / "man" / "rcn.1"
    if man.is_file():
        assets.append(("docs/rcn.1", man.read_bytes()))
    xml = repo / "corpus" / "silesia" / "xml"
    if xml.is_file():
        assets.append(("fixtures/sample.xml", xml.read_bytes()[:300_000]))
    return assets


def gen_web(root: Path, repo: Path) -> list[tuple[str, int, str]]:
    rng = rng_for("web")
    assets = collect_assets(repo)
    if len(assets) < 20:
        raise SystemExit(f"not enough assets: {len(assets)}")
    total = sum(len(b) for _, b in assets)

    # Core: ~30% of a 2 MiB bundle, the same assets in every bundle.
    core_target = int(0.30 * 2 * 1024 * 1024)
    core: list[tuple[str, bytes]] = []
    acc = 0
    for a in assets:
        if acc >= core_target:
            break
        core.append(a)
        acc += len(a[1])

    outdir = root / "web"
    outdir.mkdir(parents=True, exist_ok=True)
    mdir = outdir / "_members"
    mdir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, int, str]] = []

    for bi in range(WEB_BUNDLES):
        target = int(rng.uniform(1.6, 2.6) * 1024 * 1024)
        picked = list(core)
        used = acc
        # Unique-ish tail: sample with replacement (vendored libraries recur).
        while used < target:
            a = rng.choice(assets)
            picked.append(a)
            used += len(a[1])
        rng.shuffle(picked)

        manifest = {
            "format": "site-bundle-spike",
            "bundle": bi,
            "assets": [{"name": n, "size": len(b)} for n, b in picked],
        }
        mbytes = json.dumps(manifest, separators=(",", ":")).encode()
        parts = [("bundle.json", mbytes)] + picked
        blob = bytearray()
        members = []
        for name, data in parts:
            members.append({"name": name, "offset": len(blob), "len": len(data)})
            blob += data
        side = json.dumps(members, separators=(",", ":")).encode()

        p = outdir / f"bundle-{bi:02d}.bundle"
        p.write_bytes(blob)
        sp = mdir / f"bundle-{bi:02d}.members.json"
        sp.write_bytes(side)
        entries.append((str(p.relative_to(root)), len(blob), sha256(bytes(blob))))
        entries.append((str(sp.relative_to(root)), len(side), sha256(side)))

    print(f"web: {len(assets)} asset pool, ~{total/1e6:.1f} MB, core={acc} bytes")
    return entries


# ---------------------------------------------------------------------------
# incompressible
# ---------------------------------------------------------------------------

def xorshift_bytes(rng: random.Random, n: int) -> bytes:
    x = rng.getrandbits(32) or 0x12345678
    out = bytearray(n)
    for i in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out[i] = x & 0xFF
    return bytes(out)


def gen_incompressible(root: Path, repo: Path) -> list[tuple[str, int, str]]:
    rng = rng_for("incompressible")
    d = root / "incompressible"
    d.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, int, str]] = []
    blobs: list[tuple[str, bytes]] = [
        ("random-a.bin", xorshift_bytes(rng, 4 * 1024 * 1024)),
        ("random-b.bin", xorshift_bytes(rng, 4 * 1024 * 1024)),
    ]
    import gzip

    blobs.append(("gzip-random.bin", gzip.compress(xorshift_bytes(rng, 4 * 1024 * 1024), 9)))
    for name in ("random-c.bin", "random-d.bin"):
        blobs.append((name, xorshift_bytes(rng, 4 * 1024 * 1024)))
    # Any real image already in the tree.
    for cand in sorted((repo / "testdata").rglob("*")) if (repo / "testdata").is_dir() else []:
        if cand.is_file() and cand.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic"):
            blobs.append((f"image-{cand.name}", cand.read_bytes()))
            break
    while len(blobs) < 8:
        blobs.append((f"random-{len(blobs)}.bin", xorshift_bytes(rng, 4 * 1024 * 1024)))
    for name, data in blobs[:8]:
        p = d / name
        p.write_bytes(data)
        entries.append((str(p.relative_to(root)), len(data), sha256(data)))
    return entries


# ---------------------------------------------------------------------------

def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def scan_entries(root: Path) -> list[tuple[str, int, str]]:
    """Hash every generated file so the manifest stays correct after --only."""
    out: list[tuple[str, int, str]] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            b = p.read_bytes()
            out.append((str(p.relative_to(root)), len(b), sha256(b)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="spikes/corpus")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--keep", action="store_true", help="do not clear the output tree")
    ap.add_argument("--only", choices=("small", "web", "incompressible"), help="regenerate one set only")
    args = ap.parse_args()

    root = Path(args.out).resolve()
    repo = Path(args.repo).resolve()
    if not args.keep and args.only is None and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "small"):
        gen_small(root, repo)
    if args.only in (None, "web"):
        gen_web(root, repo)
    if args.only in (None, "incompressible"):
        gen_incompressible(root, repo)

    # Always rescan the whole tree: a partial regeneration must not leave the
    # manifest pointing at stale hashes (or old file names).
    entries = scan_entries(root)

    manifest = {
        "generator": "spikes/gen_corpus.py",
        "seed": SEED,
        "counts": {"small_train": SMALL_TRAIN, "small_test": SMALL_TEST, "web_bundles": WEB_BUNDLES},
        "files": [{"path": p, "size": n, "sha256": h} for p, n, h in entries],
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    total = sum(n for _, n, _ in entries)
    print(f"wrote {len(entries)} files, {total/1e6:.1f} MB -> {root}")


if __name__ == "__main__":
    main()
