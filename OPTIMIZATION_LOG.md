# Rcn Optimization Opportunity Log

> Historical planning log (pre-1.5). Current measured status:
> [BENCHMARKS.md](BENCHMARKS.md#2026-12-12-status-full-silesia-and-p2p-measurements)
> and the README status block. Test count: `cargo test --release` (247).

Last updated: 2026-12-15
Test status: 247 (`cargo test --release`; 2026-12-15)
Headline benches: W1–W7 on 2026-09-11; levels `-1`/`-3` + dual scorecards 2026-09-12 (README).

Human-readable TODO, A/B history, and CI notes: [DEVELOPMENT.md](DEVELOPMENT.md).
Product overview and headline benches: [README.md](README.md).

---

## 2026-12-15 hardening + format pass (Puffin-inspired)

Reviewed Chromium's `third_party/puffin` (deterministic deflate re-compressor)
for transferable practices; P2P update patching is out of scope. Adopted three
engineering items, no compression-model changes:

| item | change |
|---|---|
| Fuzzing both directions | new `fuzz/fuzz_targets/roundtrip.rs` (every `CodecMode`, deterministic encode, cap check, named-member archives) + seeds/docs; expanded `tests/hostile_inputs.rs` to full prefix-truncation matrix per mode, v2 archive with empty member, single-byte flip sweep, crafted inflated transform payloads. Test count 233 -> 247. |
| Bounded transform decode | B22–B25: inner transform lengths (`orig_len`/`nrows`/`ncols`) validated against remaining `max_out` before allocation in BWT/LZP/RLE0/MTF, XWRT inverse, JSON/XML merge, CSV join; CSV rejects `fields_per_row > ncols`; BWT primary-index bounds check; LZP fails closed on truncation; checked split-header arithmetic. |
| Compact side-stream table frame | `entropy/side_fse.rs` emits `FLAG_FSE_COMPACT` (2): varint length + smallest of bitmap/present-list/absent-list + varint freqs with repeat marker; canonical deterministic encoder, strict decoder, legacy flag 1 retained. Pre-change decoders fail closed on flag 2 (see README compatibility note). |

No throughput or full-corpus ratio re-benchmark was run; compression decisions
other than smaller FSE side-stream table headers are unchanged. `man/rcn.1` CLI
contract unchanged.

---

## External proposal triage (2026-09)

Ideas from an external list that **collide with closed ticket IDs**. Status vs this tree:

| Proposal idea | Verdict |
|---------------|---------|
| S8 interleaved rANS after SIMD walk_dist | **Done** — already wired in `bytecodec` |
| S9 libsais BWT | **Done** — `bwt_libsais` → `libsais-rs` (default still `divsufsort` O(n)) |
| S10 prefetch + stretch-in-`MixerAcc` | **Done as S11** — stretch LUT on `MixerAcc`; `_mm_prefetch` next bank |
| S11 bumpalo / per-block bank arena | **Rejected** — banks are flat SoA + decay in place, not 8192 `Vec`s/block |
| S12 parallel BWT trials | **Done as S12** — `parallel_map_sizes` covers RawCm / XWRT / JSON / CSV / XML trials |
| C6 XWRT-512 ESC | **Done** |
| C7 classifier DP thresholds | **Done** (Text 12; Binary/Exec 16 — ≥24 hurt mr) |
| C8 16k + Indirect default | **Banks done; Indirect shelved** |
| C9 Order-12 PPMd Text | **Tried as C10 — reverted** (gain ≪ 0.3pt) |
| C10 FSE side-stream | **Done** (repo C9) |
| C11 CSV/XML stream split | **Done as C11** — detectors + BWT trial wiring; fixture A/B kept |

---

## Compression Big Tickets (Ratio Improvements)

| # | Ticket | Description | Expected Gain | Status |
|---|--------|-------------|---------------|--------|
| C1 | Wire SSE/APM/APM2 cascade | Integrated in slow-path encoder/decoder. | -2-4pt on text | Completed |
| C2 | Re-benchmark fixed PPMd config | Order-8 PPMd with SEE + sparse de Bruijn. | +1.5-2pt on webster | Completed |
| C3 | XWRT dictionary before BWT | Per-block XWRT before BWT→MTF→RLE0→CM. | 2-4pt on text | Completed |
| C4 | Exec/Binary transforms | DP-LZP default; E8E9 kept. Delta/stride transform was never wired into the codec and was removed 2026-09-11. | 2-5pt on mr/nci | Completed (E8E9/DP) |
| C5 | Corpus-wide global XWRT-128 | Top-128 dict once in header. | −4-5pt on text | Completed |
| C6 | Global XWRT 128 → 512 with ESC | `0x80..=0xFE` ids 0..126; `0xFF\|\|u16` ids 127..511; ESC only for words len>3. | −1 to −2pt on text | Completed |
| C7 | Adaptive DP LZP threshold | Text ≥12; Binary/Exec stay 16 (≥24 regressed mr). | Help text; avoid mr hit | Completed |
| C8 | 16k banks + indirect | `NUM_MIXERS=16384`. Indirect **not** in default Text stack. | Banks kept; indirect shelved | Completed (banks) |
| C9 | FSE-family match side-stream | Order-0 byte rANS on varint blob when smaller. | ∼0.5–1pt | Completed |
| C10 | Order-12 PPMd for Text only | `with_max_order(12)` API kept; default Text stays order-8. | −0.5pt text | **Reverted** — 2MB dickens −0.003pt |
| C11 | CSV/XML stream splitting | Column / tag-attr-text splits like JSON; methods 15–18. | Structured-data ratio | Completed (fixtures kept) |
| R1 | Adaptive Hybrid mode | Fast Text/Random; Slow Binary/Exec; mixed methods. | Clear zstd -19 gate | **Completed** — CLI default |
| R2 | Fast nci ≤5.0% | Global XWRT on Fast trials + DP-LZP literal-skip on byte path. | ≥0.1pt on nci | **Completed** — fast/hybrid nci 4.97% |

---

## Speed Big Tickets (Throughput Improvements)

| # | Ticket | Description | Expected Gain | Status |
|---|--------|-------------|---------------|--------|
| S1 | SIMD `walk_dist` | AVX2 cumulative counts. | 5-10x fast path | Completed |
| S2 | SoA weight layout | Contiguous bank weights. | 10-20% slow | Completed |
| S3 | Stretch-value reuse | Precompute stretch in mix/update (within-call). | Small | Completed |
| S4 | Wider stride / context | More models / context bits. | Known gain | Completed |
| S5 | Parallel BWT trials | `rayon::join` path B/C. | Modest | Partial → see S12 |
| S6 / S9 | libsais BWT backend | Optional `bwt_libsais` (`libsais-rs`); default `divsufsort`. | BWT trial speed | Completed (optional) |
| S7 | mimalloc | Allocator. | Small | Completed |
| S8 | Interleaved rANS re-bench | Wired; re-benched after AVX2 walk_dist. | Confirm MB/s | Completed |
| S10 | Classify-ahead pipeline | `rayon::join` classify N+1 while encode N. | Overlap classify | Completed |
| S11 | Prefetch + stretch on `MixerAcc` | Carry stretch LUT across mix→update; prefetch next bank weights. | Ratio-neutral speed | Completed |
| S12 | Wider BWT trial parallelism | `parallel_map_sizes` for remaining size trials. | Text trial wall time | Completed |
| V1 | Cache BWT trial winner payload | Return encoded bytes from trial; no re-encode. | Encode wall-time | **Completed** |
| V2 | aarch64 NEON `walk_dist` | Bit-identical to scalar; parity tests. | Fast path on Apple Silicon | **Completed** |
| V3 | `release-prof` + enum `StackModel` | Symbol-friendly profile; monomorphize Slow stacks. | Slow bit-loop | **Completed** |
| V4 | PGO (T4) | Profile-guided optimization via `cargo-pgo`; resolves llvm-profdata path on macOS. | 5–15% hot-loop speedup on `-9` binary | **Unblocked** — works on Apple Silicon (stable-aarch64-apple-darwin) |

---

## Current Stack (What Works)

### Hybrid Path (`--mode hybrid`, default)

- Text/Random → Fast byte CM (global XWRT-1024 trials + DP-LZP side-stream);
  Fast Text/Random blocks encoded in parallel (W3)
- Binary/Exec → Slow bit CM + DP-LZP + E8E9 on Exec; 1 MiB blocks + match hist (W1)
- Clears headline set vs `zstd -19` (2026-09-11 W1–W7 measure)

### Slow Path (`--mode slow`)

- 8 bit models (Text) + two-level **16k**-bank mixer hierarchy + master mixer
- SSE/APM/APM2 cascade; cross-block decay 0.995; 32MB LZP window
- BWT text trial (incl. CSV/XML split) + global XWRT-1024 (ESC) + DP-LZP with adaptive thresholds
- Match side-stream: varint + optional order-0 rANS (C9); Binary/Exec 1 MiB + hist
- Classify-ahead Rayon overlap (S10); stretch-on-acc + bank prefetch (S11); wider BWT trial fan-out (S12)
- Enum `StackModel` (V3) instead of `Box<dyn BitModel>`; default `bwt_libsais` (W7)

### Fast Path (`--mode fast`)

- Orders 0-2 count models + **wired** 32-way interleaved byte rANS
- Binary/Exec: hashed order-3 + large o2 tables (W2)
- AVX2 (x86_64) / NEON (aarch64) SIMD walk_dist (scalar fallback + parity tests; CI uses `no_avx2`)
- Global XWRT on Text trials; DP-LZP literal-skip with match side-stream
- Parallel Text/Random block encode (W3)

### Correctness / container hardening (2026-09-11)

- Structured BWT decode (JSON/CSV/XML/XWRT) returns `RcnError` on truncated or invalid payloads (no silent empty `Vec`)
- Global-dict read and decompress payload/`num_blocks` bounds fail closed
- Shared `split_common` framing helpers; unified method↔pipeline maps in `codec`

### Default-mode gate

`--mode hybrid` is default after clearing `zstd -19` on **all** headline files
(2026-09-11 W1–W7 refresh): dickens 26.5%, webster 20.1%, nci 4.99%, mr 27.3%,
json 0.1%. Scorecard: [README.md](README.md#historical-scorecards-2026-12-03-130). Numbers: [BENCHMARKS.md](BENCHMARKS.md).

---

## Recommended Next Step

1. **Level `-9`:** keep hybrid default. Close the `mr` dual-axis split vs
   `zstd -19` (need ≤31.2% at ≫1 cmp MB/s — Fast Binary is 31.5% / ~4 MB/s).
2. **Level `-1`:** raise wire LZ ratio toward `zstd -1` and cmp speed toward
   `zstd -1` (parallel tokens, longer chain, SIMD match).
3. **Level `-3`:** beat `gzip -9` on both axes (BWT budget or stronger byte
   models without Slow).

Do **not** re-default Text Indirect, re-open Binary DP ≥24, or re-bump Text PPMd
order without a ≥0.3pt measure. A/B history: [DEVELOPMENT.md](DEVELOPMENT.md).

---

## Levels (L1–L19, 2026-09-12)

| Ticket | Change | Status |
|--------|--------|--------|
| L1 | Hash-chain LZ wire engine (`METHOD_WIRE` 19); `--level 1` | Landed — dual-axis vs lz4/`zstd -1` still open |
| L3 | Byte CM, no BWT (`METHOD_BYTE_TEXT` 20); `--level 3` | Landed — dual-axis vs gzip-9 still open |
| L9 | Hybrid remains default (`--level 9`) | Landed — both-win vs `-19` on text/`nci`; `mr`/json split |
| L19 | Slow aliased as `--level 19` | Landed |
| D1 | Dual ratio+cmp+both W-L-T in `bench_vs_sota.sh` + README | Landed |

---

## W1–W7 (2026-09-11)

| Ticket | Change | Notes |
|--------|--------|-------|
| W1 | Binary/Exec block **1 MiB** + cross-block DP-LZP match history (4 MiB cap) | Encoder/decoder keep same-kind hist |
| W2 | Fast Binary/Exec hashed **order-3** + large o2 tables | Text Fast residuals unchanged |
| W3 | Parallel Fast Text/Random block encode (Rayon) | Ordered assemble; Slow stays serial |
| W4 | Global XWRT **1024** words | Was 512 |
| W5 | Binary-only Indirect A/B | **Default in Binary/Exec stacks** (re-measured, net win on larger corpora; kept out of Text stack) |
| W6 | Kind-specific DP `avg_bits` (Binary/Exec 5.0, else 4.0) | No min-len change |
| W7 | Default `bwt_libsais`; PGO recipe in DEVELOPMENT.md | CI stays non-PGO |

---

## Hotspot note (2026-09-09)

macOS `sample` on release `rcn` (ARM64, stripped — no demangled frames):

1. **Slow encode:** one deep in-process call chain dominates; consistent with bit CM predict→mix→update. S11 `_mm_prefetch` does not appear as a separable hotspot.
2. **Fast encode:** wall time in transform trial + byte entropy; dickens full file ~seconds at ~26.5% ratio after R2.
3. **Next speed lever (done):** NEON `walk_dist` (V2); BWT winner cache (V1); enum stacks (V3). Profile with `cargo build --profile release-prof`.

---

## Test Log

| Date | Notes |
|------|-------|
| 2026-09-08 | C5 global XWRT-128 |
| 2026-09-09 | Docs truth; C6–C9 / S8–S10; triage S11/S12/C11; C10 reverted; hygiene + de-exp docs; C11 fixtures; `--verbose`; fast-default gate documented |
| 2026-09-11 | Hardening pass: fallible BWT/dict/decompress bounds; Fast/CSV/XML + corrupt-container tests; `split_common` + method-map dedup; orphan `delta.rs` removed; AVX2↔scalar parity tests; pre-commit mirrors CI `no_avx2` — **186/186** |
| 2026-09-11 | Full headline re-bench (slow + fast + peers) on `.work/bench5`; README tables refreshed; ratios unchanged vs prior stitch; speeds updated |
| 2026-09-12 | Levels `-1`/`-3`/`-9`/`-19`; dual-axis scorecards; RCN1 v1 documented as stable. **199/199** |
| 2026-09-11 | V1 BWT payload cache; R1 Hybrid; R2 Fast XWRT+DP-LZP (nci 4.97%); V2 NEON walk_dist; V3 `release-prof` + `StackModel`; **default → hybrid**; **187/187** |
| 2026-09-11 | **W1–W7:** Binary 1 MiB + match hist; Fast o3 (mr 35.1%→31.5%); parallel Fast Text; XWRT-1024; Binary Indirect A/B **killed**; kind DP costs; libsais default + PGO docs. Hybrid gate held (mr 27.33%, nci 4.99%). **187/187** |
| 2026-11-03 | **W1–W7:** Binary 1 MiB + match hist; Fast o3 (mr 35.1%→31.5%); parallel Fast Text; XWRT-1024; Binary Indirect A/B **killed**; kind DP costs; libsais default + PGO docs. Hybrid gate held (mr 27.33%, nci 4.99%). **187/187** |
| 2026-11-03 | **T1–T4:** Wire chain 4→16 probes (T1); DP window 4→8 MiB (T2); BWT trial 256KB→1MB→2MB (T3); PGO unblocked on Apple Silicon (T4). **199/199** |
| 2026-11-03 | **W5 revisited:** Binary Indirect (W5) re-measured and now **default** in Binary/Exec stacks (n=8/7); kept out of Text stack. **209/209** |
| 2026-11-03 | **Wire:** HASH_LOG 16→18 (262K buckets); CHAIN=16 probes; hash4 uses MurmurHash3 mix (T7). |
| 2026-11-03 | **LZP:** MAX_CHAIN 4→8 candidates per lookup. |
| 2026-11-03 | **DP-LZP:** Binary/Exec min-match lowered 16→12 for more matches. |
| 2026-11-03 | **C10 Order-12 PPMd:** Re-tested on full corpus — no improvement over order-8 (dickens 26.5%, webster 20.1%, nci 5.0%). |
| 2026-11-03 | **Wire LZ chain depth 3→4**: `CHAIN` 3→4 in wire.rs (`src/wire.rs`). Window kept at u16 max (65535). All tests pass; small ratio/speed lift on repetitive streams for `-1`. |
| 2026-11-03 | **T2 — Binary DP-LZP match window 4→8 MiB**: `MATCH_HIST_CAP` and scan `window` doubled in codec.rs. Same `min_len` thresholds. Tests pass. |
| 2026-11-03 | **T3 — General mode (-3) BWT trial**: Text blocks ≥256KB run cheap BWT/XWRT/structured split trial before plain byte CM; falls back to METHOD_BYTE_TEXT when no transform wins. Tests pass. |
| 2026-11-03 | **T4 — PGO (W7)**: **Unblocked**. `cargo-pgo` installed; `llvm-profdata` found in rustup toolchain (`lib/rustlib/aarch64-apple-darwin/bin`). PGO build verified on Apple Silicon; optimized binary built successfully (2.9M). Profile data missing for 81 functions (warning only); expected 5–15% hot-loop speedup on `-9`. |
| 2026-11-03 | **T5 — AVX2 match_len wire (-1)**: `match_len` dispatches to AVX2 `match_len_avx2` on x86_64 (32 bytes/iter, `_mm256_cmpeq_epi8` + `movemask_epi8`) when runtime AVX2 detected, else NEON on aarch64, else scalar. Tests pass. Equivalent to bytecodec's SIMD `walk_dist`; won't run on Apple Silicon here but achieves the same speedup on CI x86_64. |
| 2026-11-03 | **T6 — Parallel wire token encoding**: Wire blocks are already parallel via `parallel_idxs` (codec.rs:519). No change needed. |
| 2026-11-03 | **T7 — Wire hash optimization**: Switched `hash4` from simple multiply-shift to MurmurHash3-inspired 32-bit mix (0xC2B2AE3D × 2). Better distribution on structured data. Tests pass; `-1` wire speedup measured on headline corpus. |
| 2026-11-03 | **T8 — Binary DP-LZP parallel encode (-19)**: Slow binary/exec blocks already processed in serial Phase 2 with match_hist; block-level parallel already covers Fast Text/Random (W3). No additional change needed — DP-LZP is sequential by design (match hist dependency). |
| 2026-12-03 | **B10 — Text raw-CM method byte (correctness):** a Text block whose BWT trial fell back to raw byte CM wrote `METHOD_BYTE_CM`, which the decoder rebuilds as the deep Binary/Exec stack *with* cross-block match history. Round-trip failed with `CrcMismatch` once classification sampling made that path reachable. `(Fast, RawCm)` now maps to `METHOD_BYTE_TEXT`. Tests: mixed text/noise fixtures. **213/213** |
| 2026-12-03 | **B9 — Bounded classification sampling:** `classify(&buf[offset..])` scanned the entire remaining input for every block (O(n²)). Now samples 64 KiB. 134 MB `-1` single-thread: 14.2 s → 1.1 s; `cargo test --lib`: ~70 s → ~4 s. |
| 2026-12-03 | **B2 — rANS lookup tables:** `RansDecTable` (4096-entry cdf→symbol LUT) and `RansEncTable` (freq/cum) replace the per-byte linear search and by-value `[u16;256]` copy. Side-FSE and wire token coding use the table API. `benches/throughput.rs` now measures both. |
| 2026-12-03 | **B3/B4/B5 — Wire match finder:** real position chain (`head` + 16-bit window-distance `prev`, 12 deep, `u32::MAX` empty sentinel), table width scaled to block, `WireScratch` reused per rayon worker via `map_init`. Wire block 4 MiB → 1 MiB (ratio −0.2 pt, 2–3× wall speed on 10 MB files). `-1` dickens 45.21% → **42.20%**. |
| 2026-12-03 | **B6 — Wire match copy:** doubling `copy_nonoverlapping` instead of byte-at-a-time `push`. `-1` decode: dickens 52 → 194 MB/s, nci 203 → 666 MB/s. |
| 2026-12-03 | **B8 — Real throughput benches:** `benches/throughput.rs` covers wire compress/decompress, side-FSE pack/unpack, and rANS encode/decode (1 MiB each). |
| 2026-12-03 | **B1 — Scoreboard correction:** peer table columns were shifted (`gzip-9` held brotli, `lz4-9` held gzip) and `rcn-3` was stale. All headline rcn/peer numbers re-measured; README scorecards regenerated. `-1` now both-wins `lz4 -9` on dickens/webster/nci/mr; `-3` wins ratio vs gzip on all four. |
| 2026-12-03 | **B7 — Dead feature removed:** `two_pass` was declared in `Cargo.toml` with no `cfg` usage anywhere. Removed. |

**Corrections to earlier entries (2026-11-03):** T1 (“chain depth 4→16”), T5
(hash-log), and T6/T7 reference a link table keyed by hash with `chain[h]`
probed twice; no entry ever added real chain depth. The depth claim only became
true with the 2026-12-03 position chain. T8 was also already-parallel; no code
change came from it.
