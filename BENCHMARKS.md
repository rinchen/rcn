# Rcn measured benches

## 2026-12-12 status: full-Silesia and P2P measurements

Codec **1.5.0** (`CODEC_VERSION`).

The Canterbury-only numbers below predate the full-Silesia and P2P-workload
measurements and should not be read as general wins. Reference host: Apple
M3 Pro, single-thread decode, repo-derived deterministic corpora.

| corpus | rcn best | fair baseline | result |
|---|---|---|---|
| Silesia total (212 MB) | `-3` 29.39% | `xz -9e` 22.86% | +28.6% bytes |
| Site bundles (55 MB) | `-3` 18.48% | `brotli -q11` whole bundle 14.29% | +29.4% bytes |
| CRDT-like objects, 1-64 KiB | `-1` 46.39% | `zstd -19 -D` 28.02% | +65.5% bytes |

Notes from the same pass:

- `rcn -3` beats *per-file* `brotli -q11` by 11.7% on bundles, but a site bundle is
  published as one cold artifact, so whole-bundle brotli is the fair baseline.
- `-9` on binary/Exec blocks was effectively unusable (0.03 MB/s class). After
  B20 it is ~0.3 MB/s on a 1 MiB `ooffice` slice (ratio 0.650 vs `-3` 0.520), so
  it is faster but still not competitive; `-3` remains the binary choice.
- `-19` is not usable at all on text: after the 2026-12 persistent-cascade fix
  a 1 MiB `dickens` slice measures **0.13 MB/s** and **51.0% ratio** (it was
  0.0098 MB/s before), versus `-9` at 4.0 MB/s / 40.1%. On a 2.9 MB site bundle
  it was 0.025 MB/s with a worse ratio than `-3`. The bit model stack is still
  both slower and larger; do not publish `-19` as the max-ratio mode.
- Memory (whole-file, Silesia): decode peak `-1` 65.6 MB, `-3` 105 MB; `-3`
  encode peak 891 MB with 12 rayon workers. The 32 MiB ceiling is a
  per-frame/range bound, not a whole-artifact one.
- Incompressible media (33.5 MB): `-1` copies at **5.2 GB/s** (was 0.19 GB/s
  because it ran the matcher before falling back), ratio 1.0000; `-3` 1.8 GB/s,
  1.0002. R7's >=2 GB/s stored-frame target is met by `-1`. Trade: Silesia
  `-1` moves 34.54% -> 34.68% (+0.14 pt) because Random-classified blocks now
  copy directly; `-3` is unchanged.
- Codec version: **1.5.0** (`CODEC_VERSION`). Container layout is still v1/v2;
  1.5 bit-model blocks set flag bit 1 (persistent cascade) and are rejected by
  1.3 decoders (CRC), while 1.5 reads 1.0-1.3 files.
- **Post-measurement writer note (2026-12-15):** the tables above were measured
  before the compact side-stream table frame (`FLAG_FSE_COMPACT`, flag 2) and
  bounded-transform-decode hardening. Wire token streams and DP-LZP match
  side-streams now emit smaller canonical rANS table headers when order-0
  coding is chosen; raw side-streams and all modeling/matching decisions are
  unchanged, so ratios can only improve slightly on FSE-coded blocks and
  throughput is expected to be unchanged. These totals were **not re-run**;
  re-benchmark before publishing updated scorecards. Old flag-1 files still
  decode; pre-change decoders fail closed on flag 2.
- Raw data, method, and caveats:
  `spikes/results/2026-12-12-aa64042/summary.md` (reproduced by
  `spikes/run_all.sh`); earlier hand-run: `2026-12-12-f3349b3/`.

Changes that came out of the pass: an Exec->Binary match-history divergence
that broke `-3` round-trips; a byte-rANS overflow/infinite-renormalization and
two allocation/slicing bugs on hostile input; the 1.5 persistent-cascade fix
(`-19` 0.0098 -> 0.13 MB/s, RCN1 legacy path preserved); and the R7 Random
fast path (`-1` 0.19 -> 5.2 GB/s on media). `rcn bench` now aborts on a
round-trip mismatch instead of silently dropping the file.

## Historical: 1.3.0, 5-file Canterbury set (2026-12-03)

> Everything below this line is kept for continuity. It predates the 1.5.0
> fixes and the full-Silesia/P2P measurements above; do not treat it as the
> current scorecard.

Raw ratio and throughput numbers. Win/lose charts live in
[README.md](README.md#historical-scorecards-2026-12-03-130).

Host: release `rcn` 1.3.0 (HEAD `perf/wire-rans-benches`), macOS,
Apple Silicon (ARM64, NEON `walk_dist`), 2026-12-03, `.work/bench5/`.
Rcn columns use the best of three runs; peer columns are one run each.
All numbers below were measured in the same pass on the same machine.

This refresh follows a correctness/perf pass: byte-rANS lookup tables,
a real position-chain wire matcher, chunked wire match copies, bounded
classification sampling (the old code rescanned the whole remaining input per
block, which was quadratic on large files), and a Text/byte-CM method-byte fix.
Levels `-19` and `--mode fast` were not re-measured in this pass and are marked
stale.

```bash
rcn bench .work/bench5
rcn bench --level 1 .work/bench5
rcn bench --level 3 .work/bench5
scripts/bench_vs_sota.sh .work/bench5
SKIP_RCN=1 scripts/bench_vs_sota.sh .work/bench5
```

`ratio%` is compressed size as a percentage of the original (lower is
better). Speed is MB/s of original bytes (higher is better).

A/B history: [DEVELOPMENT.md](DEVELOPMENT.md).

## Level `-1` (`--mode wire`)

Position-chain LZ77 (64 KiB window, lazy matching, 12-deep chain) + optional
order-0 rANS over the token stream.

| file | orig (KB) | rcn-1 ratio% | cmp MB/s | dec MB/s |
|------|----------:|-------------:|---------:|---------:|
| dickens | 9953.6 | 42.2 | 171.7 | 193.6 |
| webster | 40487.0 | 32.6 | 266.9 | 259.5 |
| nci | 32767.0 | 10.8 | 598.5 | 665.5 |
| mr | 9736.9 | 37.9 | 250.8 | 233.5 |
| json | 478.5 | 0.1 | 99.6 | 150.6 |

`-1` now beats `lz4 -9` on both ratio and compress speed on all headline files
except `json`, where the 478 KB file is dominated by process start-up.

## Level `-3` (`--mode general`)

Byte CM + DP-LZP, no BWT trials under 1 MiB.

| file | orig (KB) | rcn-3 ratio% | cmp MB/s | dec MB/s |
|------|----------:|-------------:|---------:|---------:|
| dickens | 9953.6 | 26.9 | 8.5 | 3.7 |
| webster | 40487.0 | 20.3 | 17.7 | 4.6 |
| nci | 32767.0 | 5.1 | 46.0 | 8.7 |
| mr | 9736.9 | 31.5 | 2.9 | 5.0 |
| json | 478.5 | 0.5 | 1.2 | 48.4 |

`-3` wins ratio against `gzip -9` on every headline file. Its remaining gap is
encode speed (see the [README](README.md#historical-scorecards-2026-12-03-130)).

## Level `-9` (`--mode hybrid`, default)

Text/Random → Fast byte CM (global XWRT + DP-LZP literal-skip); Binary/Exec →
Slow bit CM + DP-LZP.

| file | orig (KB) | rcn-9 ratio% | cmp MB/s | dec MB/s | zstd -19 ratio% |
|------|----------:|-------------:|---------:|---------:|----------------:|
| dickens | 9953.6 | 26.5 | 3.1 | 4.6 | 28.0 |
| webster | 40487.0 | 20.1 | 6.4 | 5.9 | 20.9 |
| nci | 32767.0 | 5.0 | 9.3 | 10.0 | 5.0 |
| mr | 9736.9 | 27.3 | 0.03 | 0.03 | 31.2 |
| json | 478.5 | 0.1 | 11.5 | 55.6 | 0.0 |

The `mr` speed (0.03 MB/s) predates the 1.5 persistent-cascade fix; B20 brings
that path to ~0.3 MB/s. Ratio is unchanged.

## Fast path (`--mode fast`, not a numbered level)

**Stale:** last measured 2026-11-03; not re-run in this pass.

| file | orig (KB) | rcn ratio% | cmp MB/s | dec MB/s | zstd -19 ratio% |
|------|----------:|-----------:|---------:|---------:|---------------:|
| dickens | 9953.6 | 26.5 | 3.26 | 5.10 | 28.0 |
| webster | 40487.0 | 20.1 | 6.67 | 6.75 | 20.9 |
| nci | 32767.0 | 5.0 | 8.29 | 11.95 | 5.0 |
| mr | 9736.9 | 31.5 | 4.31 | 5.23 | 31.2 |
| json | 478.5 | 0.1 | 14.14 | 116.74 | 0.0 |

## Level `-19` (`--mode slow`)

Not competitive; see the 2026-12-12 status. After the 1.5 persistent-cascade
fix it measures ~0.13 MB/s and 51.0% on a 1 MiB `dickens` slice (was
0.0098 MB/s), versus `-9` at 4.0 MB/s / 40.1%. Do not publish it as the
max-ratio mode.

## Historical peer CLI ratio% (2026-12-03)

Measured on the v1.3 Canterbury run. These columns were previously shifted
(`gzip -9` held brotli's values and `lz4 -9` held gzip's), so the scorecards
derived from them were wrong. Re-run `scripts/bench_vs_sota.sh` before editing
this table by hand.

| file | rcn-1 | rcn-3 | rcn-9 | zstd -19 | xz -9 | brotli -11 | gzip -9 | lz4 -9 | zstd -1 |
|------|------:|------:|------:|---------:|------:|-----------:|--------:|-------:|--------:|
| dickens | 42.2 | 26.9 | 26.5 | 28.0 | 27.8 | 27.7 | 37.8 | 43.6 | 41.8 |
| webster | 32.6 | 20.3 | 20.1 | 20.9 | 20.2 | 20.3 | 29.1 | 33.8 | 33.0 |
| nci | 10.8 | 5.1 | 5.0 | 5.0 | 5.2 | 4.5 | 8.9 | 11.0 | 8.5 |
| mr | 37.9 | 31.5 | 27.3 | 31.2 | 27.6 | 28.3 | 36.7 | 42.6 | 38.3 |
| json | 0.1 | 0.5 | 0.1 | 0.0 | 0.1 | 0.0 | 0.4 | 0.4 | 0.0 |

## Historical peer CLI compress MB/s (2026-12-03)

Measured with the same CLI invocations as
`scripts/bench_vs_sota.sh` (file in/out, process start-up included).

| file | zstd -19 | xz -9 | brotli -11 | gzip -9 | lz4 -9 | zstd -1 |
|------|---------:|------:|-----------:|--------:|-------:|--------:|
| dickens | 2.3 | 2.1 | 0.8 | 22.0 | 61.8 | 658.8 |
| webster | 3.1 | 2.0 | 0.8 | 31.0 | 251.5 | 1144.8 |
| nci | 3.6 | 5.8 | 0.9 | 23.0 | 332.2 | 1873.7 |
| mr | 3.8 | 3.2 | 0.7 | 11.4 | 50.4 | 746.2 |
| json | 95.7 | 62.9 | 45.7 | 125.5 | 156.1 | 120.3 |
