#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
# Regenerate every published spike number with one command.
set -euo pipefail
cd "$(dirname "$0")/.."
D="${1:-spikes/results/$(date +%F)-$(git rev-parse --short HEAD)}"
mkdir -p "$D"

if [ ! -d spikes/corpus ]; then
    python3 spikes/gen_corpus.py --out spikes/corpus
fi
cargo build --release --bin spike --bin rcn

./target/release/spike ratio --corpus corpus/silesia --mode -1 > "$D/silesia-1.jsonl"
./target/release/spike ratio --corpus corpus/silesia --mode -3 > "$D/silesia-3.jsonl"
for m in -1 -3 -9; do
    ./target/release/spike frames --file corpus/silesia/dickens --mode "$m" > "$D/frames-dickens$m.jsonl"
done
./target/release/spike mem --corpus corpus/silesia --mode -1 --limit 4 > "$D/mem-1.jsonl"
./target/release/spike mem --corpus corpus/silesia --mode -3 --limit 4 > "$D/mem-3.jsonl"
./target/release/spike ratio --corpus spikes/corpus/incompressible --mode -1 > "$D/incompressible-1.jsonl"
./target/release/spike ratio --corpus spikes/corpus/incompressible --mode -3 > "$D/incompressible-3.jsonl"
python3 spikes/verify_corpus.py spikes/corpus > "$D/corpus-verify.txt"

python3 spikes/silesia_baselines.py --out "$D" > "$D/silesia-baselines.txt"
python3 spikes/s2_bundles.py --out "$D"
python3 spikes/s4_small.py --out "$D"
./spikes/determinism.sh "$D/determinism.txt"

echo "wrote results to $D"
