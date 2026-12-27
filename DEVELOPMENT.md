# Rcn development notes

Optimization tickets, A/B history, CI/testing notes, and roadmaps.
For product overview and win/lose charts, see [README.md](README.md).
Measured numbers: [BENCHMARKS.md](BENCHMARKS.md).
Ticket tables also live in [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).

Last updated: 2026-12-15. Test status: 247 green (`cargo test --release`).
Headline benches: W1–W7 on 2026-09-11; levels `-1`/`-3` + dual scorecards on
2026-09-12; T1–T3 2026-11-03; correctness + wire/entropy pass on 2026-12-03;
P2P measurement + hardening pass on 2026-12-12 (see
[BENCHMARKS.md](BENCHMARKS.md) and the status block in README).

---

## Completed optimization checklist

Closed through C12 / S12 (C10 tried and reverted), plus V1–V3 / R1–R2
(2026-09-11). See [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).

### Compression - beat zstd -19

- ✅ **Promote Order-8 PPMd with SEE + sparse de Bruijn to default** – WordModel + banks + 32MB window + XWRT
- ✅ **Compress the match side-stream (varint)** – delta_pos/len/dist varints
- ✅ **Global XWRT dictionary (top-128)** – corpus-wide; C5 measured dickens −4.6pt, webster −4.0pt
- ✅ **C6 — Global XWRT 128 → 512 with ESC tokens** – `0x80..=0xFE` for ids 0..126; `0xFF || u16_le(id)` for 127..511
- ✅ **C7 — Adaptive DP LZP threshold** – Text ≥12; Binary/Exec/Random stay 16
- ✅ **C8 — 16k banks** – `NUM_MIXERS=16384`; Indirect left out of default Text stack
- ✅ **C9 — FSE-family match side-stream** – order-0 byte rANS on the varint blob when smaller
- ❌ **C10 — Order-12 Text PPMd** – reverted (−0.003pt)
- ✅ **C11 — CSV/XML stream splitting** – detectors + BWT trial wiring
- ✅ **C12 — Compact side-stream table frame** – canonical varint bitmap/list + freq RLE; legacy flag 1 still decoded
- ✅ **R1 — Hybrid mode** – Fast Text/Random, Slow Binary/Exec; mixed methods in one container
- ✅ **R2 — Fast nci** – global XWRT on Fast trials + DP-LZP on byte path → nci **4.97%**
- ✅ **Default → hybrid** after full headline gate cleared
- ✅ **L1 / L3 / L9 / L19** — numbered levels + wire/general engines (2026-09-12)
- ✅ **D1** — dual ratio + cmp-speed + both scorecards

### Speed

- ✅ **S1–S4, S7, S8–S12** – SIMD walk_dist, SoA, stretch, mimalloc, interleaved rANS, libsais optional, classify-ahead, prefetch, parallel trials
- ✅ **V1 — BWT trial payload cache** – no double-encode of winner
- ✅ **V2 — aarch64 NEON `walk_dist`** – parity tests vs scalar
- ✅ **V3 — `release-prof` + enum `StackModel`** – symbol-friendly profile; Slow hot path without `dyn BitModel`
- ✅ **W1 — Binary 1 MiB + cross-block match hist** – hybrid mr 27.3%
- ✅ **W2 — Fast Binary order-3** – fast mr 35.1%→31.5%
- ✅ **W3 — Parallel Fast Text/Random encode** – large Text cmp MB/s uplift
- ✅ **W4 — XWRT-1024** – nci ~4.99%
- ✅ **W5 — Binary-only Indirect** — Added to Binary/Exec stacks (default after A/B); kept out of Text
- ✅ **W6 — Kind-specific DP costs** – Binary/Exec avg_bits 5.0
- ✅ **W7 — libsais default + PGO recipe + cold error helpers**

Apple Silicon (arm64) uses the NEON `walk_dist` path by default. CI still runs
`no_avx2` for the x86_64 scalar gate. `bwt_libsais` is on by default.

---

## CI / testing

GitHub Actions runs on `ubuntu-latest` (x86_64). The AVX2 SIMD path in
`bytecodec` is compiled there, but CI runs tests with the `no_avx2` feature
(scalar path only) for a stable Linux gate. Local builds still use AVX2 by
default on x86_64. Apple Silicon (arm64) uses NEON `walk_dist` by default.
AVX2↔scalar and NEON↔scalar bit-identity are covered by unit tests.

```bash
cargo test --release                      # lib + integration tests (+ RCN1 fixture)
cargo test --features no_avx2             # CI-like scalar path
cargo build --all-targets                 # catches bench/example signature breaks
cargo build --profile release-prof        # symbols for sample/Instruments
rcn self-test                             # wraps cargo test --lib
```

Pre-commit: `.pre-commit-config.yaml` runs formatting, clippy, build, tests,
and Markdown lint. See [`docs/TESTING.md`](docs/TESTING.md) for the full test,
coverage, fuzzing, and CI check reference.

### Profile-guided optimization (W7)

Release builds already use fat LTO + `codegen-units=1`. For an extra ~5–15% on
hot loops, build with PGO (keep CI non-PGO):

```bash
# Requires cargo-pgo: cargo install cargo-pgo
# On macOS, llvm-profdata ships with the rustup toolchain; ensure it's on PATH:
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin:$PATH"
cargo pgo build -- --release --bin rcn
# Instrument / run a short corpus, then:
./target/aarch64-apple-darwin/release/rcn compress --mode hybrid path/to/dickens /tmp/out.rcn
./target/aarch64-apple-darwin/release/rcn decompress /tmp/out.rcn /tmp/out.bin
cargo pgo optimize -- --release --bin rcn
```

`bwt_libsais` is now a **default** feature (W7); disable with
`--no-default-features --features cli` (keeps rayon/mimalloc) if needed.

**Status:** PGO build verified working on Apple Silicon (stable-aarch64-apple-darwin).
The `llvm-profdata` binary in the rustup toolchain resolves the previous
Apple llvm-profdata v10 vs Rust profraw v11 mismatch (T4 — unblocked).

## Dual-axis backlog (2026-09-12)

> Historical v1.3 planning notes; superseded by the 2026-12-12 verdict.

North star is no longer ratio-only. Each level must beat its peer class on
**ratio and compress MB/s**. See [README.md](README.md#historical-goal-130-canterbury-5-file-set).

| Level | Status on headline set |
|------:|------------------------|
| `-9` vs `zstd -19` | both-win text/`nci`; **split** `mr` (ratio win, 0.03 MB/s) and json |
| `-1` vs `lz4 -9` / `zstd -1` | both-win json/`mr` vs lz4; **lose cmp** vs `zstd -1` almost everywhere |
| `-3` vs `gzip -9` | no both-win yet (ratio or speed splits) |
| `-19` | Slow text still loses `-19` on ratio; `mr` leads peers on ratio |

Do not reopen Text Indirect / Binary DP≥24 / Order-12 without ≥0.3pt evidence.
Binary-only Indirect was A/B'd (W5) and **killed** (mr regression); re-measured
and now default in Binary/Exec stacks.

Next levers: `-3` encode speed (8.5 MB/s vs gzip's 22.0 on dickens — the
largest remaining gap in the repo; modelling change, not an LZ change); PGO
build for `-9` binary (**T4 unblocked — Apple llvm-profdata mismatch resolved**);
binary DP window tuning (**T2 done**); LZP MAX_CHAIN 4→8 (**done**);
DP-LZP binary min-match 16→12 (**done**); Binary Indirect W5 default (**done**).

**History correction:** T1/T5 previously claimed wire chain depth 4→16 and a
hash-log bump. The code never probed more than two candidates (`prev` was
indexed by *hash*, and `chain[h]` was probed twice). That is now actually
implemented as a 12-deep position chain (2026-12-03).

---

## 2026-12-12 P2P measurement + hardening pass

The P2P adoption question was settled by measurement rather than by building
the proposed RCN2 format. Corpora and raw data: `spikes/results/`.

### Verdict

| lane | rcn best | fair baseline | result |
|---|---|---|---|
| small objects (1–64 KiB) | `-1` 46.39% | `zstd -19 -D` 28.02% | lose |
| Site bundles (single frame) | `-3` 18.48% | whole-bundle `brotli -q11` 14.29% | lose |
| Silesia archive | `-3` 29.39% | `xz -9e` 22.86% | lose |

The only win is against *per-file* brotli on bundles (−11.7%), which is not the
baseline for a single-file artifact. `-19` is not competitive: after B20 it is
0.13 MB/s and 51.0% on a 1 MiB text slice (was 0.0098), versus `-9` at 4.0 MB/s
/ 40.1%.

### Versioning

Crate **1.5.0** (`CODEC_VERSION`). Container layout stays v1/v2; 1.5 bit-model
containers set flag bit 1 (persistent cascade). 1.5 decoders read 1.0-1.3
files; 1.3 decoders fail closed on 1.5 bit-model files. The new error variants
and `decompress_bounded` are part of this release.

**Post-1.5.0 writer changes (2026-12-15):** order-0 rANS side-stream table
frames emit `FLAG_FSE_COMPACT` (2); legacy flag 1 still decodes, and pre-change
decoders fail closed on flag 2 (raw flag 0 unchanged). Decoder transform
payloads validate their inner `orig_len`/`nrows`/`ncols` against the remaining
`max_out` budget before allocation (`BwtPipeline::decode_bounded`, JSON/XML/CSV,
XWRT/LZP/RLE0/BWT). Container layout stays v1/v2; bump the crate/`CODEC_VERSION`
when releasing these writer changes.

### Bugs fixed

| id | where | bug | fix |
|---|---|---|---|
| B11 | `codec.rs` | encoder carried DP-LZP history across an Exec→Binary transition while the decoder cleared it → `-3`/`fast` CRC failures (`ooffice` block 2) | track `last_fast_kind`; clear on change; `tests/exec_binary_hist.rs` |
| B12 | `entropy/byterans.rs` | hostile input overflowed `freq * (state >> 12)` (debug panic, release garbage) and a truncated stream could renormalize zeros forever | wrapping arithmetic; stop when input is exhausted |
| B13 | `main.rs` | `bench` silently skipped files whose round-trip failed, hiding B11 and dropping rows from published tables | abort with the file name |
| B14 | `main.rs` | `-L -1` / `-L -3` rejected by clap | `allow_hyphen_values` |
| B15 | `container.rs` | `read_members` allocated from an unvalidated `u32` count (6-byte file → ~128 GiB request) | bound count by remaining bytes |
| B16 | `codec.rs` | whole-artifact decode had no output bound | `decompress_bounded` / `decompress_archive_bounded`, `LimitExceeded` |
| B17 | `entropy/byterans.rs` | interleaved rANS `run_base` sum and `lane_advance` arithmetic overflowed on hostile input; a truncated run could renormalize zeros forever | checked/wrapping arithmetic, bounded renormalization |
| B18 | `bytecodec.rs`, `codec.rs`, `side_fse.rs`, `wire.rs` | attacker-controlled run count and side-stream length prefix asked for ~21 GiB; match runs could overrun the output | run count/length/distance validation, bounded side-stream decode, capped preallocation |
| B19 | `codec.rs` | v2 member slicing used `orig_len` (the *transformed* length for BWT/split blocks) and could index past the decoded output | track actual block ends, bounds-check member ranges, transformed-member regression test |
| B20 | `codec.rs`, `model/sse_apm.rs` | Slow/bit blocks rebuilt `SseApmCascade` per literal byte (6,144 allocations + ~384 KiB zeroing each) and the SSE context was asymmetric | one cascade per block behind `FLAG_PERSISTENT_CASCADE`; legacy per-byte path retained for old files; `QuantTable` flattened to `Vec<f32>`; legacy fixture test |
| B21 | `codec.rs` | `-1` ran the hash-chain matcher on Random blocks before falling back to COPY (0.19 GB/s on media) | classifier-aware COPY fast path; 5.2 GB/s, ratio 1.0000; Silesia `-1` +0.14 pt |
| B22 | `bwt.rs`, `model/word.rs`, `json_split.rs`, `xml_split.rs`, `csv_split.rs` | transform payloads trusted inner `orig_len`/`nrows`/`ncols` for `Vec::with_capacity` (4 GiB request from a tiny payload) | validate inner lengths against the remaining `max_out` budget before allocating; `BwtPipeline::decode_bounded` threads the budget through every stage |
| B23 | `csv_split.rs`, `bwt.rs` | CSV merge ignored the declared `orig_len`, accepted `fields_per_row > ncols`, and could expand without limit; per-column cell allocation was unguarded | reject oversized field counts and short columns before allocating; `join_bounded` stops at the declared/limited length and verifies exact output size |
| B24 | `bwt.rs` | out-of-range BWT primary index could panic; LZP decode trusted its embedded length and padded truncated streams with zeros instead of failing | bounds-check primary index; bounded `lzp_decode` returns `CorruptBlock` on truncation/bad tokens, with legacy wrapper preserved |
| B25 | `split_common.rs`, `bwt.rs` | split header parsing used unchecked `+`/`*` and `usize` sums that could overflow on 32-bit or hostile lengths | checked/saturating arithmetic throughout marked-fragment, length-prefixed, and stream-header parsing |

### Findings

- **Framing CM is not viable:** independent 64/256 KiB/1 MiB frames cost `-3`
  +17.7/+15.2/+12.1 ratio points and `-9` +18.1/+13.8/+11.7. LZ (`-1`) costs
  +4.5/+0.94/+0.001. Random access belongs to an LZ tier, not the CM stack.
- **32 MiB is a per-frame bound:** whole-file decode peaks are 65.6 MB (`-1`)
  and 105 MB (`-3`) on Silesia; `-3` encode peaked at 891 MB with 12 workers.
- **Slow text is still weak on ratio:** after B20, every bit-CM stack runs at
  0.14-0.42 MB/s on a 256 KiB text slice (was ~0.01), but ratio stays
  0.556-0.668 versus `-9` byte-CM at 0.442 / 4 MB/s. Baseline, hybrid and
  PPMd+SSE differ by <0.2 pt, so model selection is not the lever; the
  bit-coding framework is. Reproduce with
  `cargo run --release --bin stack_probe -- FILE`.
- **Bit-model context bug (research, not fixed):** `OrderN` (and Ppm/Sparse)
  keyed context on completed bytes + bit position only, never the partial byte.
  Direct order-0 coding was 0.732 versus H0 0.576 on a 64 KiB slice; adding the
  partial byte to `OrderN` gives 0.584 (order-0) and 0.546 full-stack on 64 KiB,
  0.423 on 256 KiB — versus `-9` at 0.560/0.442 and `-3` at 0.416. Ppm/Sparse
  need tuned contexts (a blind add was neutral). This is format-affecting:
  it needs a versioned model-context flag plus legacy models. Details:
  `spikes/results/2026-12-12-aa64042/bit-cm-research.md`; probe:
  `src/bin/bit_probe.rs`.
- **Slow slowdown fixed behind a flag:** the match encoder/decoder used to
  rebuild `SseApmCascade` per literal byte (6,144 allocations + ~384 KiB
  zeroing), and SSE/APM never adapted. New output now uses one cascade per block
  (`FLAG_PERSISTENT_CASCADE`) and a flattened `QuantTable`; old containers keep
  the legacy per-byte path. Measured: 256 KiB text 25 s -> 1.4 s, 1 MiB slice
  106 s -> 8.3 s (~0.13 MB/s). Ratio is unchanged (0.510) and still worse than
  `-9`, so the CPU-DoS is reduced (~13-18x) but not gone: a 4 MiB block still
  takes ~30 s. `-9` on binary/Exec (same bit decoder) went from ~0.03 MB/s to
  ~0.3 MB/s on a 1 MiB `ooffice` slice (ratio 0.650 vs `-3` 0.520).
- **Determinism holds:** 1/2/4/8/16 rayon threads and the serial fallback are
  byte-identical (`spikes/determinism.sh`).
- **Library hygiene:** rayon and mimalloc are now `cli`-only.
- **Incompressible fast path:** `-1` copies random blocks at 5.2 GB/s without
  entering the matcher (was 0.19 GB/s); `-3` at 1.8 GB/s. Ratio 1.0000/1.0002.
  The trade is +0.14 pt on the Silesia `-1` ratio (34.54% -> 34.68%) because
  borderline Random blocks are copied; `-3` is unchanged.

### Fuzzing

`fuzz/fuzz_targets/decode.rs` (bounded decode, 8 MiB cap) found B17-B19 within
one minute of the first run. After the fixes, 19,356 execs in 195 s were clean.
A guarded run also produced resource-exhaustion inputs: a 496-byte container
with a 4 MiB `METHOD_EXEC` block keeps the bit decoder busy for tens of seconds
(`testdata/hostile/slow-decode.rcn`). `max_out` bounds memory, not CPU. B20 cut
that by ~13-18x, but a 4 MiB block is still ~30 s, so untrusted callers must
enforce a wall-clock deadline. Long fuzz runs use `-timeout=10
-ignore_timeouts=1`; the slow reproducer stays out of the seed corpus. A
10-minute guarded soak completed **8,439 executions in 602 s with no crash**
(timeouts were the known slow-decode class), and a 30-minute run was stopped
early at 23:49 with no crash. No longer soak is planned: the 24 h figure was the adoption-brief
gate, not part of the outcome-C decision. That soak covered bounded decode
only; the new `roundtrip` target has not been soaked yet.

### Fuzz targets

- `fuzz/fuzz_targets/decode.rs` fuzzes hostile containers through the bounded
  decode APIs.
- `fuzz/fuzz_targets/roundtrip.rs` fuzzes the encode direction: every
  `CodecMode` round-trips arbitrary input (capped at 2–8 KiB), encode output is
  deterministic, a cap one byte below the output errors, and selector bit 7
  exercises named-member archives. Seeds live in `fuzz/corpus/roundtrip/`.
- `tests/hostile_inputs.rs` runs the full prefix-truncation matrix over one
  container per mode, a v2 archive (with an empty member), a single-byte flip
  sweep, and crafted transform payloads with inflated inner lengths.

### Bounded transform decode (Puffin-style length validation)

Transform payloads carry their own `orig_len` / `nrows` / `ncols` fields. These
are now validated against the caller's remaining `max_out` budget before any
`Vec::with_capacity`: BWT/LZP/RLE0/MTF stages, XWRT inverse, JSON/XML merges and
CSV join all fail closed on inflated or inconsistent lengths. CSV rows with
`fields_per_row > ncols` are rejected, and `BwtPipeline::decode_bounded`
propagates the budget through every stage (intermediate RLE/MTF buffers get the
+4-byte primary-index slack; XWRT intermediates are capped at 2× the final cap
while the dictionary inverse enforces the exact limit).

### Compact side-stream table frame

`entropy/side_fse.rs` now emits `FLAG_FSE_COMPACT` (2):
`[orig_len varint][symbol-set tag: bitmap / present list / absent list][freq varints with repeat marker 0][rANS]`.
The symbol-set form with the smallest encoded size is chosen canonically. The
legacy flag `1` layout is still decoded; pre-change decoders fail closed on
flag `2`. See the compatibility note in `README.md`; bump `CODEC_VERSION` on
release.

### Open

- 24 h `cargo-fuzz` runs against `fuzz/fuzz_targets/decode.rs` and
  `fuzz/fuzz_targets/roundtrip.rs`.
- Lane C ratio research only: start with the bit-coding framework's ratio
  ceiling (the stack probe shows model choice changes <0.2 pt), not the cascade.
  `-19` is 0.13 MB/s after B20 and still worse than `-3`/`-9`. Time-boxed; no
  lane attached.

---

## 2026-12-03 correctness + wire/entropy pass

### Bugs fixed

| id | where | bug | fix |
|---|---|---|---|
| B1 | `BENCHMARKS.md` peer table, README scorecards | `gzip-9` column held brotli's values, `lz4-9` held gzip's, `rcn-3` was stale | regenerated all headline numbers; corrected scorecards |
| B2 | `entropy/byterans.rs` | decode did a linear 256-symbol search per byte; encode summed 256 freqs **and copied `[u16;256]` by value** per symbol | `RansDecTable` 4096-entry LUT + `RansEncTable` |
| B3 | `wire.rs` | “chain” indexed by hash; `chain[h]` probed twice; `CHAIN=16` bounded a 3-element array; docs claimed depth 16 | position chain (`head` + 16-bit window-distance `prev`), 12-deep |
| B4 | `wire.rs` | `cand == 0` conflated empty slot with position 0 | `u32::MAX` sentinel |
| B5 | `wire.rs` | two 1 MiB tables allocated + zeroed per 4 MiB block per rayon task | `WireScratch` reused via `map_init`; table scaled to block |
| B6 | `wire.rs` | match copy pushed one byte at a time | doubling `copy_nonoverlapping` |
| B7 | `Cargo.toml` | `two_pass` feature declared, zero `cfg` usage | removed |
| B8 | `benches/throughput.rs` | placeholder only | wire / side_fse / rANS throughput benches |
| B9 | `codec.rs` | `classify(&buf[offset..])` rescanned the whole remaining input per block → **O(n²)** segmentation | 64 KiB bounded sample |
| B10 | `codec.rs` | Text block whose BWT trial fell back to raw byte CM wrote `METHOD_BYTE_CM` (decoder: deep Binary/Exec + history) → `CrcMismatch` | Text raw CM writes `METHOD_BYTE_TEXT` |

### Measured effect (`-1`, `.work/bench5`, best of 3)

| file | before ratio% / cmp / dec | after ratio% / cmp / dec |
|---|---:|---:|
| dickens | 45.21 / 81.5 / 51.6 | **42.20 / 171.7 / 193.6** |
| webster | 34.98 / 170.4 / 74.5 | **32.63 / 266.9 / 259.5** |
| nci | 11.93 / 121.7 / 203.0 | **10.81 / 598.5 / 665.5** |
| mr | 39.56 / 65.9 / 60.5 | **37.93 / 250.8 / 233.5** |

`-1` now both-wins `lz4 -9` on dickens/webster/nci/mr. The classify fix also
lifted `-9` compress speed (dickens 3.1, webster 6.4, nci 9.3 MB/s).

### A/B decisions

| change | result | action |
|---|---|---|
| `CHAIN_DEPTH` 16 → 12 | ~1% ratio cost, little speed gain after caching fixes | kept 12 with `NICE_MATCH=32` |
| lazy search skipped when `best_len ≥ 32` | ~0.3 pt ratio cost, ~5% speed | kept |
| `prev` links as `u32` positions (4 MiB/thread) vs `u16` window distances | 128 KiB fits L2; ratio identical | kept `u16` |
| wire block 4 MiB → 1 MiB | ratio −0.2 pt, 2–3× wall speed on 10 MB files via parallelism | kept 1 MiB |
| classify whole remaining input → 64 KiB sample | 134 MB `-1`: 14.2 s → 1.1 s single-thread | kept |

### Open

- `-3` encode speed (8.5 vs gzip 22.0 on dickens) is untouched. It is the next
  real scorecard gap and needs CM work, not wire work.
- `-9` vs `zstd -19` on nci is a 0.03 pt ratio loss (4.99 vs 4.96); treat the
  previous “tie/win” as noise and re-check after any `-9` change.
- `-19` and `--mode fast` numbers in `BENCHMARKS.md` are stale (not re-run).

## DP-optimal LZP parse (historical measure)

DP optimal LZP parse runs a forward LZP match pre-pass and emits `(len, dist)`
records for matches ≥ 16 bytes (Text now gates at ≥12). Matched bytes are
skipped in the rANS stream — only literals are CM-encoded. The match side-stream
uses varint-encoded records (delta_pos + len + dist), optionally entropy-coded (C9).

| file | orig (KB) | rcn ratio% | vs default | zstd -1 ratio% | beats zstd-1? |
|------|----------:|-----------:|-----------:|---------------:|:------------:|
| dickens | 9953.6 | 41.9 | 46.2→41.9 (**−4.3pt**) | 41.7 | ~parity |
| webster (10MB) | 10000.0 | 31.4 | 35.1→31.4 (**−3.7pt**) | 33.0 | ✅ |
| nci | 32767.0 | 8.2 | 9.0→8.2 (**−0.8pt**) | 85.2 | ✅ |
| mr | 9736.9 | 29.1 | 27.5→29.1 (**+1.6pt**) | 38.3 | ✅ (vs default) |
| json | 478.5 | 0.1 | 0.1 (same) | 0.3 | ✅ |
| huge_json | 5641.7 | 1.3 | 2.7→1.3 (**−1.4pt**) | 2.5 | ✅ |
| massive_json | 22885.9 | 0.97 | 0.81→0.97 (**+0.16pt**) | 2.48 | ✅ |

**Key insight:** DP optimal parse with literal-skipping rANS is a net win on most
files. `mr` and `massive_json` regressed slightly when SSM was co-introduced; DP
is default and SSM is isolated from DP.

---

## A/B history (2026-09)

### Architecture & modeling

| change | files tested | result | action |
|---|---|---|---|
| Per-bit-position mixer context | mr, dickens, json, webster, nci | **improved all 5** | kept as default |
| Classifier-aware method bytes | mr, dickens, json, webster, nci | neutral | kept as infrastructure |
| Word/string model (case-folded, bigram prefix) | dickens, json, webster, nci | +0.1pt on 4/5 | kept as default (text blocks) |
| Refined word model (trigram + char-class + 21-bit table) | json | regressed 5.6%→5.8% | reverted to simple word model |
| Record segmentation model (JSON key/value parser) | dickens, json, webster, nci | neutral json/dickens/mr; regressed webster/nci | reverted |
| ICM (22-state PAQ8) | mr, dickens, json, webster, nci | regressed on 4/5 | reverted |
| ICM (256-state probability-quantized) | mr, dickens, json, webster, nci | regressed on all 5 | reverted |
| Order-4 PPM with word-boundary-aware context masking | mr, dickens, json, webster, nci | regressed dickens +0.1pt, webster +0.5pt, nci +0.1pt, json +3.6pt | reverted |
| Lazy multi-context LZP (hash chains + longest-match) | mr, dickens, json, webster, nci | neutral (−0.1pt) | kept in place, not adopted |
| Two-pass CM residual (match records + CM literals) | mr, dickens, json, webster, nci | nci +2.7pt, json/webster regressed | reverted; match overhead too high at 64 KiB |
| Literal bypass hint model (high-entropy byte bypass) | mr, dickens, json, webster, nci | regressed dickens 56.3%→57.1% | reverted |
| **Context-selected 8k mixer banks** (8192 per-context LogisticMixer instances selected by byte-class + order-1/order-2 + word-hash, blended with global + master) | mr, dickens, json, webster, nci | **improved**: json 3.9%→3.0%, dickens 51.7%→51.2% | **kept as default** — later expanded to 16k banks (C8) |
| **Indirect context + DMC models** | mr, dickens, json, webster, nci | regressed dickens +0.7pt, webster +0.4pt; json improved | reverted; IndirectModel remains in-tree, not default |
| **Cross-block persistence + real 4MB LDM window** | json, mr, dickens, nci, webster | **improved**: json 5.5%→3.9%, mr 28.6%→27.3%, dickens 56.0%→51.7%, nci 26.6%→20.9%, webster 50.4%→45.1% | **kept as default** |
| LZP ring buffer performance fix (O(n) drain→O(1) ring) | all files | performance fix, no ratio change | kept |
| Micro SSM mixer (16-dim recurrent state replacing logistic mixer) | json, mr | **regressed**: json 3.9%→10.7%, mr 27.3%→37.2% | reverted; SSM too large for 64KB blocks, gradient issues |
| Second-order mixer training (Adam + per-model lr_scale) | dickens, mr, json | **neutral** (Adam) / **neutral** (SGD + lr_scale) | kept as default; Adam never measurably better on default stacks |
| BWT text trial (RawCm vs BWT→MTF→RLE0→CM vs LZP→BWT→MTF→CM) | dickens, json, webster | **improved**: json 3.0%→0.1%, dickens 51.2%→46.2%, **webster 50.4%→35.1%** | **kept as default** |
| JSON stream splitting + per-stream pipeline selection | json (478KB–22MB) | **improved**; beats zstd-1 and zstd-19 on large JSON | **kept as default** |
| Order-8 PPMd with SEE + sparse de Bruijn | webster, dickens, json | mixed; config now matches hybrid_ppm3 | **promoted to default** |
| DP optimal LZP parse (now default) | dickens, webster, nci, mr, json, huge_json, massive_json | **improved** on 5/7 (dickens −4.3pt, webster −3.7pt); **regressed** mr +1.6pt, massive_json +0.16pt | **kept as default** — SSM isolated to avoid regression |
| **Exec E8E9 transform** | Exec executables | Converts x86 relative offsets to absolute (3-5pt on Exec corpora) | **kept as default** |
| **XWRT dictionary before BWT** | Text blocks | Build top 2k words per block, replace with tokens, then BWT→MTF→RLE0→CM | **per-block superseded by global** |
| **Global XWRT dictionary** | dickens, webster, nci, mr, json | Top-128 then C6 top-512 with ESC; measured C5 dickens −4.6pt, webster −4.0pt; C6 ≈−1.1pt dickens vs HEAD | **kept as default** |
| **SSE/APM/APM2 cascade** | mr, dickens, json, webster, nci | **improved all 5** | **wired into codec** |
| **AVX2 SIMD walk_dist** | All | 5-10x fast path speedup, zero ratio loss | **completed** |
| **C10 Order-12 PpmdSsm (Text)** | dickens 2MB | −0.003pt (990101→990035 B) | **reverted**; API `with_max_order` kept |
| **C11 CSV/XML stream split** | `testdata/structured/sample.csv` (701KB), `sample.xml` (586KB) | CSV: trial picks `CsvSplit` (payload 156KB vs RawCm 702KB / BWT 201KB); slow **1.02%**, fast **0.95%** (methods 15/17). XML: payload trial prefers `XmlSplit`; slow often lands global XWRT (method 13, **1.52%**); fast XML-split **2.09%**. Need ≥256KB for trials. | **kept** |
| **S11 MixerAcc stretch + bank prefetch** | dickens 200KB | deterministic compress; ratio-neutral by design | **kept** |
| **S12 parallel_map_sizes BWT trials** | (infra) | RawCm/XWRT/JSON/CSV/XML size jobs via nested `rayon::join` | **kept**; ratio unchanged |
| **V1 BWT trial payload cache** | dickens/text | winner payload returned; no re-encode | **kept** |
| **R1 Hybrid mode** | headline 5 | clears zstd -19 on all five | **default** |
| **R2 Fast XWRT + DP-LZP** | nci | 5.1%→4.97% | **kept** |
| **V2 NEON walk_dist** | aarch64 | bit-identical to scalar | **kept** |
| **V3 StackModel enum** | slow path | removes `dyn BitModel` in hot loop | **kept** |
| **T1 Wire LZ chain depth 3→4** | wire test data | historical entry; the link table was keyed by hash, so this never added probes. Superseded by the 2026-12-03 position chain. | superseded |
| **T2 Binary DP-LZP window 4→8 MiB** | mr, nci, binary blobs | small ratio lift | kept |
| **T3 General mode (-3) BWT trial ≥256KB** | large text | ratio lift vs plain byte CM | kept |

### Speed passes

| pass | description | files tested | result | status |
|---|---|---|---|---|
| #1 | LazyLzp removal (O(n²) memmove per byte over 1MB; match-extension loop dead). Model rewritten with fixed-capacity ring buffer + causal extension loop. | dickens, webster | **3× encode speedup on text, zero ratio change** (dickens 2MB: 10.9s→3.3s, byte-identical) | removed from all default stacks |
| #2 | Byte-level "fast" path (`--mode fast`): PPM-style single-context count coder (deterministic order-0/1/2 selector + fused 256-symbol cumulative walk_dist + byte rANS). No mixer/softmax. | dickens 2MB | **2.6× encode speedup vs slow with ~1.7× better ratio on BWT+MTF streams** | kept as `--mode fast` |
| #3 | Single-pass acc-merge across the mixer chain + Q16 fixed-point mixer | dickens 2MB (slow) | **~10% encode speedup, ratio flat** | kept as default |
| #4 | 32-way interleaved byte rANS | dickens 2MB (fast) | **no measurable speedup** while serial `walk_dist` dominated; later wired + re-benched after AVX2 `walk_dist` | **wired into the fast path** |
| #5 | macOS `sample` (release, stripped) | dickens | Slow: bit CM/mixer call chain dominates; S11 prefetch not a separate frame. Fast: BWT/`walk_dist` — next speed lever there. | note only |

### Code-quality / correctness notes

| change | files tested | result | action |
|---|---|---|---|
| round-trip verification | all 5 | lossless | every pass round-trip verified |
| test suite | all | 198+ green (`cargo test --lib`) | kept |
| bit-identical output | dickens 2MB | each pass `cmp`-identical to prior where claimed | kept |
| container / BWT hardening (2026-09-11) | unit + Fast/CSV/XML round-trips | corrupt payloads/`comp_len`/dict → `RcnError`; AVX2↔scalar parity | kept |
| orphan delta transform | — | never wired into codec | **deleted** (`src/model/delta.rs`) |
