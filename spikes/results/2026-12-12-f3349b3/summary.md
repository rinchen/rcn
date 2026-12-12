# Spike results — 2026-12-12 (commit f3349b3 + dirty working tree)

Reference host. All numbers are single-thread decode, one measured run, on an
Apple M3 Pro (`aarch64`, NEON), rustc 1.100.1, `--release`, counting allocator.
Encode uses rayon (12 workers here).

Corpus: `corpus/silesia` (12 files, 211,938,580 bytes). The provenance-less
`corpus/*.nyx` fixtures are excluded.

## Silesia whole-file baseline

| Mode | Ratio | bytes out | Enc MB/s | Dec MB/s | Peak dec heap |
|---|---:|---:|---:|---:|---:|
| `-1` wire (LZ) | 34.54% | 73,203,285 | 248.1 | **309.6** | 65.6 MB |
| `-3` general (LZ+byte-CM) | **29.39%** | 62,281,896 | 7.5 | 5.8 | 105.0 MB |

`-3` is ~15% smaller than `-1` on Silesia and ~54× slower to decode.

Per-file `-3` decode peaks range 21–105 MB; only `sao` (21 MB) and `ooffice`
(31 MB) fall under 32 MiB. The 32 MiB ceiling cannot apply to whole-artifact
decode; it must be a per-frame/range bound.

## Frame-independence cost (`dickens`, 10,192,446 bytes)

Independent frames, each compressed as its own container; the per-container
XWRT dictionary is subtracted so the number is the model/LZ reset cost.
`delta_pt` is percentage points of ratio versus whole-file.

| Frame | `-1` delta | `-3` delta | `-9` delta | `-1` dec | `-3`/`-9` dec |
|---:|---:|---:|---:|---:|---:|
| 64 KiB | +4.48 pt | +17.70 pt | +18.13 pt | 191 MB/s | ~4.0 MB/s |
| 256 KiB | +0.94 pt | +15.15 pt | +13.83 pt | 196 MB/s | ~4.2 MB/s |
| 1 MiB | **+0.001 pt** | +12.11 pt | +11.72 pt | 190 MB/s | ~4.2 MB/s |

**Finding (H3 falsified):** CM's ratio advantage is ~global, not local. Framing
at any useful size destroys 12–18 points for `-3`/`-9`, far beyond the 0.5 pt
budget. The LZ tier is nearly frame-free at 1 MiB and costs < 1 pt at 256 KiB.

Consequence: `.bundle` bundles are cold, whole-artifact downloads in the host
design, so they can stay single-frame and let CM compete on bytes. Any
range/partial-asset path belongs to the LZ tier. CM must not be framed.

## Correctness bug found and fixed

`-3`/`fast` failed to round-trip `ooffice` (block 2 CRC) and any Exec→Binary
block transition where DP-LZP matched into the Exec block's history.

Cause: the encoder carried `match_hist` across an Exec→Binary transition, while
the decoder cleared it (`hist_kind` check), so a match could reference bytes the
decoder had dropped.

Fix: `src/codec.rs` — the fastish encode loop now tracks `last_fast_kind` and
clears `match_hist` on a kind change, mirroring the decoder.
Regression: `tests/exec_binary_hist.rs` (fails before, passes after).

`cargo test --release`: 216 passed.

Note: `rcn bench` silently `continue`s on a round-trip mismatch, so this bug made
`ooffice` disappear from `-3` benchmark tables rather than fail the run. Filed as
backlog **C15** (measurement integrity).

## Mode notes observed during the pass

- `-9` on binary/Exec blocks routes to the bit-CM `Slow` path. `ooffice`
  (5.9 MB) did not finish compress+decompress in 300 s, consistent with the
  previously published `mr` `-9` figure of 0.03 MB/s. The archive profile needs
  a per-kind speed budget or must avoid `-9` on binary.
- `-3` encode peak on Silesia reached **891 MB** (rayon × 4 MiB text blocks ×
  per-block match arrays). Encode is offline, so this is not gated, but it is a
  worker-pool sizing input.
- `-1` whole-file decode peak is 65.6 MB on 48 MB `mozilla` — dominated by the
  output buffer, not the codec.

## What this changes in the plan

1. **S3 is effectively answered:** archive bundles are single-frame; range
   access is LZ-only. Do not build CM framing.
2. **S6 is partially answered:** 32 MiB is a per-frame/range bound. Document
   per-profile memory classes instead.
3. **S2 should use single-frame bundles** for the CM comparison, and report the
   LZ tier's 256 KiB/1 MiB framed ratio separately.
4. **Priority:** `-9` on binary is a red flag for the archive lane; measure it
   on a time-boxed subset before assigning it a gate.

## Reproduction

```bash
D=spikes/results/2026-12-12-f3349b3
./target/release/spike ratio  --corpus corpus/silesia --mode -1 > $D/silesia-1.jsonl
./target/release/spike ratio  --corpus corpus/silesia --mode -3 > $D/silesia-3.jsonl
./target/release/spike frames --file corpus/silesia/dickens --mode -1 > $D/frames-dickens-1.jsonl
./target/release/spike frames --file corpus/silesia/dickens --mode -3 > $D/frames-dickens-3.jsonl
./target/release/spike frames --file corpus/silesia/dickens --mode -9 > $D/frames-dickens-9.jsonl
./target/release/spike mem    --corpus corpus/silesia --mode -1 --limit 4 > $D/mem-1.jsonl
./target/release/spike mem    --corpus corpus/silesia --mode -3 --limit 4 > $D/mem-3.jsonl
cargo test --release --test exec_binary_hist
```

---

## S2 — `.bundle` bundles (single frame), 24 bundles, 54,685,724 bytes

| config | bytes | ratio | vs brotli/q11 per-file | vs brotli/q11 whole | dec MB/s |
|---|---:|---:|---:|---:|---:|
| brotli -q11 per-file (sum) | 11,441,485 | 20.92% | — | — | fast |
| brotli -q11 whole bundle | 7,812,346 | **14.29%** | -31.7% | — | fast |
| zstd -19 per-file (sum) | 12,524,775 | 22.90% | +9.5% | — | fast |
| zstd -19 --long whole | 8,193,681 | 14.98% | -28.4% | +4.9% | fast |
| rcn `-1` | 14,582,889 | 26.67% | +27.5% | +86.7% | 359 |
| rcn `-3` | 10,106,273 | **18.48%** | **-11.7%** | **+29.4%** | 7.1 |
| rcn `-9` | 10,292,803 | 18.82% | -10.0% | +31.8% | 7.1 |

`rcn -19` on mixed bundles is unusable: one 2.87 MB bundle took 116 s each way
(0.025 MB/s) and produced 22.97% — *worse* than `-3` and ~286× slower.

**Fair baseline is brotli on the whole bundle**, because a `.bundle` is one
cold-download artifact. Against it, rcn loses by 29.4%. The only win is against
per-file brotli, which is not how a single-file bundle is published.

## S4 — 5,000 held-out CRDT-like objects, 77.1 MB

| config | bytes | ratio | vs zstd-19 -D | p99 |
|---|---:|---:|---:|---:|
| zstd -19 -D (64 KiB dict) | 21,613,828 | **28.02%** | — | n/a |
| zstd -3 -D | 24,280,143 | 31.48% | +12.3% | n/a |
| zstd -19 (no dict) | 27,393,849 | 35.52% | +26.7% | n/a |
| rcn `-1` cold | 35,779,829 | 46.39% | +65.5% | 0.244 ms |
| rcn `-3` cold | 39,211,508 | 50.84% | +81.4% | 15.6 ms |

Sample: brotli 32.79%, xz 36.27%, gzip 37.75%. The dictionary is worth 7.5
points to zstd, so the corpus does exercise cross-object redundancy.

`-1` is fast enough (p99 244 µs) but ~18 points behind on bytes. A dictionary
plus order-1 literals cannot plausibly close an 18-point gap; the wire+dictionary
prototype was therefore not run. `-3` is both slower and larger on small objects.

## Lane C — Silesia archive (per-file sums)

| codec | bytes | ratio |
|---|---:|---:|
| xz -9e | 48,456,100 | **22.86%** |
| zstd -19 | 52,895,306 | 24.96% |
| rcn `-3` | 62,281,896 | 29.39% |
| rcn `-1` | 73,203,285 | 34.54% |

rcn loses to `xz -9e` by 6.5 points (28.6% larger). The Canterbury margins in
`BENCHMARKS.md` did not generalize to Silesia.

## Verdict

| lane | rcn best | fair baseline | result |
|---|---|---|---|
| A small objects | `-1` 46.39% | zstd -19 -D 28.02% | lose (+65.5% bytes) |
| B bundles | `-3` 18.48% @ 7.1 MB/s | brotli-11 whole 14.29% | lose (+29.4%) |
| C archive | `-3` 29.39% | xz -9e 22.86% | lose (+28.6%) |

**Outcome C: do not adopt rcn as the host's storage/bundle codec.** The host
document's current default (zstd for framing, brotli for `.bundle`) is correct, and
rcn is not currently the best archive codec either.

Caveats: corpora are synthetic (repo-derived). A real CRDT trace or HTTP Archive
sample could move the numbers, but the gaps are 18–29 points, not noise. The
per-file-brotli comparison is the only rcn win and it is not the fair baseline.
