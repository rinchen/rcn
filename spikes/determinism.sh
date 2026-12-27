#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
# Verify encoder determinism across rayon thread counts.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-}"
FILE="${FILE:-corpus/silesia/xml}"
BIN=./target/release/rcn
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

sha() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

{
    for mode in general wire; do
        ref=""
        for t in 1 2 4 8 16; do
            RAYON_NUM_THREADS=$t "$BIN" compress "$FILE" "$tmp/$mode-$t.rcn" --mode "$mode" >/dev/null 2>&1
            h="$(sha "$tmp/$mode-$t.rcn")"
            echo "mode=$mode threads=$t sha256=$h"
            if [ -z "$ref" ]; then
                ref="$h"
            elif [ "$h" != "$ref" ]; then
                echo "MISMATCH mode=$mode threads=$t"
                exit 1
            fi
        done
    done
    echo "determinism: OK"
} | if [ -n "$OUT" ]; then tee "$OUT"; else cat; fi
