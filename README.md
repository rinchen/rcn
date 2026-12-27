# Rcn

`rcn` — **R**ust **C**ompressor, **N**ew — is a leveled command-line compressor
written in Rust. It combines a hash-chain LZ wire engine, context mixing,
Burrows–Wheeler Transform (BWT), and DP-LZP matching.

Optimization tickets, A/B history, and measured numbers:
[DEVELOPMENT.md](DEVELOPMENT.md) · [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) ·
[BENCHMARKS.md](BENCHMARKS.md).

> **Current status (rcn 1.5.0, 2026-12-12):** full-Silesia and P2P-workload
> measurements supersede the 5-file scorecards below. rcn loses to `xz -9e`
> (+28.6% bytes on Silesia), whole-bundle `brotli -q11` (+29.4%), and
> `zstd -19 -D` (+65.5%). Do not adopt it for P2P storage/bundle compression;
> keep zstd/brotli. `-19` is experimental and slower *and* larger than `-3`/`-9`
> (0.13 MB/s, 51.0% on a 1 MiB text slice after the 1.5 persistent-cascade fix).
> The Goal and Scorecards sections below are **historical 1.3.0 Canterbury
> measurements**, kept for continuity. See
> [BENCHMARKS.md](BENCHMARKS.md#2026-12-12-status-full-silesia-and-p2p-measurements)
> and `spikes/results/2026-12-12-aa64042/summary.md`.

## Historical goal (1.3.0, Canterbury 5-file set)

> Superseded by the 2026-12-12 status above; kept as the v1.3 design record.

**Primary success metric:** each numbered level beats its peer class on
**both** compression ratio (lower `ratio%`) **and** compress throughput
(higher cmp MB/s) on the headline 5-file set (dickens, webster, nci, mr,
json). A file **both**-wins when ratio is a win or tie **and** cmp speed
is a win. Decode MB/s is reported but is not the v1 gate.
**2026-12-03 update:** byte-rANS lookup tables (encode + decode),
a real position-chain wire matcher (12-deep, 64 KiB window, reused per-thread
scratch), chunked wire match copies, bounded classification sampling (the old
code rescanned the whole remaining input per block — quadratic on large files),
and a Text/byte-CM method-byte fix. `-1` now both-wins `lz4 -9` on the headline
set, and wire decode went from ~50 to 200–665 MB/s. Scorecards regenerated from
`.work/bench5`; the previous peer table had shifted `gzip`/`lz4` columns.

| Level | Engine | Must beat on both axes |
|------:|--------|------------------------|
| `-1` | Wire: hash-chain LZ + optional order-0 rANS | `lz4 -9`, `zstd -1` |
| `-3` | General: byte CM + DP-LZP, no BWT trials | `gzip -9` |
| `-9` | Archive (default): hybrid Fast Text + Slow Binary | `zstd -19` (stretch: xz, brotli) |
| `-19` | Experimental: Slow bit CM on every block | none; measured worse than `-3`/`-9` |

CLI aliases: `-L -1` / `--level 1`, `-L -3` / `3`, `-L -9` / `9`, `-L -19` / `19`.
`--mode hybrid|slow|fast|wire|general` remains. Default is **`-9` / hybrid**.

One setting cannot beat `lz4`/`zstd -1` on speed **and** `xz`/`brotli` on
ratio. Peers themselves do not do that. Levels own a peer class each.

## Historical scorecards (2026-12-03, 1.3.0)

> Superseded by the 2026-12-12 status above. These are the v1.3 Canterbury
> results, not current claims.

Verdict cells are `ratio / cmp-speed / both`. `both=win` only if ratio is
win or tie **and** cmp speed is win. json near-zero ratios are ties.
Measured numbers: [BENCHMARKS.md](BENCHMARKS.md). Refreshed 2026-12-03
(rANS tables, wire chain + decode copy, bounded classification sampling).
Regenerate: `scripts/bench_vs_sota.sh <corpus_dir>`.

**rcn `-1` vs speed peers:**

| file | vs lz4-9 | vs zstd-1 |
|------|:--------:|:---------:|
| dickens | **win** / **win** / **win** | lose / lose / lose |
| webster | **win** / **win** / **win** | **win** / lose / split |
| nci | **win** / **win** / **win** | lose / lose / lose |
| mr | **win** / **win** / **win** | **win** / lose / split |
| json | tie / lose / split | tie / lose / split |

**rcn `-3` vs gzip -9:**

| file | vs gzip-9 |
|------|:---------:|
| dickens | **win** / lose / split |
| webster | **win** / lose / split |
| nci | **win** / **win** / **win** |
| mr | **win** / lose / split |
| json | tie / lose / split |

**rcn `-9` vs `zstd -19` (default gate):**

| file | vs zstd-19 |
|------|:----------:|
| dickens | **win** / **win** / **win** |
| webster | **win** / **win** / **win** |
| nci | lose / **win** / split |
| mr | **win** / lose / split |
| json | tie / lose / split |

**rcn `-9` vs other peers:**

| file | vs xz-9 | vs brotli-11 | vs gzip-9 | vs lz4-9 | vs zstd-1 |
|------|:-------:|:------------:|:---------:|:--------:|:---------:|
| dickens | **win** / **win** / **win** | **win** / **win** / **win** | **win** / lose / split | **win** / lose / split | **win** / lose / split |
| webster | **win** / **win** / **win** | **win** / **win** / **win** | **win** / lose / split | **win** / lose / split | **win** / lose / split |
| nci | **win** / **win** / **win** | lose / **win** / split | **win** / lose / split | **win** / lose / split | **win** / lose / split |
| mr | **win** / lose / split | **win** / lose / split | **win** / lose / split | **win** / lose / split | **win** / lose / split |
| json | tie / lose / split | tie / lose / split | tie / lose / split | tie / lose / split | tie / lose / split |

## Design methodology

`rcn` is a staged pipeline. Cheap levels skip expensive stages; archive
levels keep them:

- **Classify first.** Input is split into variable-size blocks by data type so
  each block gets the transform it deserves (see [The method](#the-method)).
  Classification samples a bounded 64 KiB prefix per block, so segmentation is
  linear in input size. Level `-1` uses 1 MiB independent chunks and the wire
  LZ engine.
- **Transform locally.** Archive/max Text blocks run BWT trials to turn
  long-range word repeats into local runs. Level `-3` skips those trials.
- **Match.** Wire uses a 64 KiB-window position-chain LZ77 (12-deep) with lazy
  matching and per-thread scratch. Archive/max/general use DP-LZP before
  entropy coding.
- **Mix or entropy-code.** Slow bit CM blends many context models; Fast/General
  use byte CM + interleaved rANS; Wire optionally wraps LZ tokens in order-0
  rANS with a compact canonical table frame (legacy flag-1 frames still decode);
  rANS.

Stages are modular: swap an engine, re-run `scripts/bench_vs_sota.sh`, keep or
discard based on dual-axis scorecards.

## Projected use cases

- **Wire / `-1`** — fast path for less-redundant or latency-sensitive data.
- **General / `-3`** — gzip-class work without BWT trial cost.
- **Archive / `-9`** — text-centric where hybrid ratio matters; measured a loss
  against whole-bundle brotli and xz on the P2P corpora (see status above).
- **Experimental / `-19`** — Slow bit CM everywhere. Measured slower and larger
  than `-3`/`-9`; do not use.
- **Learning reference** — readable pipeline of LZ, BWT, LZP, and mixers.

## The method

| Flag | Level | Engine |
|------|------:|--------|
| `--level 1` / `--mode wire` | `-1` | Position-chain LZ77 (64 KiB window, 12-deep chain, lazy match, reused scratch) + optional order-0 rANS. Copy if the block does not shrink. |
| `--level 3` / `--mode general` | `-3` | Byte CM + DP-LZP; no BWT/XWRT trials; Exec still uses E8E9. |
| `--level 9` / `--mode hybrid` (default) | `-9` | Fast byte CM on Text/Random; Slow bit CM + DP-LZP on Binary/Exec. |
| `--level 19` / `--mode slow` | `-19` | Bit-level CM on every block; experimental (slower and larger than `-3`/`-9` on measured corpora). |
| `--mode fast` | (not numbered) | Byte CM **with** BWT trials on every block. |

Input is split into variable-size blocks by data type. Each block is classified
from a bounded 64 KiB sample using a cheap order-0 Shannon estimate into
`Text` / `Binary` / `Exec` / `Random` (classification never rescans the rest of
the file):

- `Random` blocks are stored verbatim with no matcher cost, on every level
  (the `-1` wire path copies directly after classification).
- `Text` blocks can be up to 4 MB (enabling BWT trials that turn long-range
  word repeats into local runs).
- `Binary` / `Exec` blocks use **1 MiB** chunks (with up to 4 MiB of prior
  same-kind bytes as DP-LZP match history across block boundaries).
- Level `-1` uses 1 MiB independent chunks (no global XWRT dictionary); 1 MiB
  keeps the per-thread hash state small and gives one chunk per worker on
  medium files.

The bit-level path runs an online logistic mixer hierarchy:

1. **Bank mixers** (16384 instances): selected by a context hash of byte-class,
   bit-position, order-1/order-2 bytes, and word-hash. Each bank specializes
   weights to its context, avoiding the ~50% saturation a single mixer hits
   on repetitive corpora.
2. **Global mixer**: a context-agnostic fallback over the same models.
3. **Master mixer**: blends `[p_bank, p_global, p_lzp_conf]` in logistic space.

Only the selected bank + global + master are trained per bit — never all 16384.
At block boundaries, weights are decayed (not reset), preserving learned
structure across the stream. The fused probability drives an rANS bit coder
(via the audited [`ans`](https://crates.io/crates/ans) crate).

Because modeling is causal, the decoder reconstructs identical model state from
the coded stream, so round-trips are lossless. Decompress also checks per-block
CRC32 and rejects truncated containers, overlong block payloads, and corrupt
JSON/CSV/XML/XWRT structured transforms (hard error — not an empty output).
Every transform-internal length (BWT/LZP/RLE0, XWRT, JSON/XML/CSV) is checked
against the remaining `max_out` budget before allocation, so hostile inner
headers fail closed instead of forcing oversized allocations.

## Build

```bash
cargo build --release --bin rcn
```

## Usage

```bash
# Help and version
rcn -h
rcn --version

# Compress a file (default level -9 / hybrid)
rcn compress input.bin output.rcn

# Numbered levels (1/3/9/19 or -1/-3/-9/-19)
rcn compress -L -1 input.bin output.rcn
rcn compress -L -3 input.bin output.rcn
rcn compress --level 9 input.bin output.rcn
rcn compress -L -19 input.bin output.rcn

# Per-block method/size on stderr
rcn compress --verbose input.bin output.rcn

# Engine aliases
rcn compress --mode wire input.bin output.rcn
rcn compress --mode general input.bin output.rcn
rcn compress --mode fast input.bin output.rcn
rcn compress --mode slow input.bin output.rcn

# Compress a folder into one archive (recursive regular files)
rcn compress mydir out.rcn

# Decompress: omit OUTPUT to restore the stored name (or folder tree)
rcn decompress output.rcn
rcn decompress out.rcn
rcn decompress out.rcn /tmp/restore
rcn decompress output.rcn restored.bin --force

# Benchmark one engine (JSONL for reproducible numbers)
rcn bench path/to/corpus
rcn bench -L -1 path/to/corpus
rcn bench --wire --json path/to/corpus

# Run the full test suite and report PASS/FAIL
rcn self-test
```

A section-1 man page lives at [`man/rcn.1`](man/rcn.1). Preview it from the
source tree with `man ./man/rcn.1`. To install it system-wide (optional):

```bash
install -m 644 man/rcn.1 "$(manpath | cut -d: -f1)/man1/rcn.1"
```

`cargo install` installs the binary only, not the man page.

`compress` and `decompress` accept a **file or a folder**. A directory is
packed into one `.rcn` archive (recursive regular files; relative paths under
the folder’s basename). Empty directories, permissions, and timestamps are not
stored. `decompress` writes the stored name next to the `.rcn` for a single
file, or restores the tree under the current directory (or `OUTPUT`). v1
containers have no stored name: pass `OUTPUT`, or name the input `*.rcn` so
the suffix can be stripped. Existing files are not overwritten unless
`--force`.

### Installation

`rcn` is installed via `cargo install --locked rcn` or downloaded as a binary
release from [GitHub Releases](https://github.com/rinchen/rcn/releases) (the
crate is also published on [crates.io](https://crates.io/crates/rcn)). The package requires
Rust toolchain ≥1.86 (`rust-version` in `Cargo.toml`) and an x86_64 (AVX2) or
arm64 (NEON) processor. On x86_64 (Linux), the AVX2 code path can be disabled
at build time with `--no-default-features --features no_avx2` — see
[CI / testing](DEVELOPMENT.md#ci--testing).

### Streaming / `--stdout`

The `compress` and `decompress` subcommands accept `-` as input/output path for
stdin/stdout piping. Compress accepts `--verbose` for per-block method and size.
`rcn bench <dir> --json` emits JSONL (env + per-file + summary) for reproducible
numbers; `spikes/run_all.sh` regenerates the published tables.

## Stability (RCN1)

Magic `RCN1`. Layout is documented in [`src/container.rs`](src/container.rs).

v1 (library `compress*`):  
`[MAGIC 4][Header 7][optional global dict][BlockEntry × N][payloads…]`

v2 (CLI `compress`, `compress_archive`): same header and block-entry layout,
plus a member table after the optional global dict so decompress can restore
the original file or folder paths.

RCN1 v1 remains readable. Unknown methods fail closed. New engines add method
bytes; they do not change the header or block-entry layout. Pre-v2 decoders
reject v2 (`unsupported version`). Codec 1.5 marks bit-model blocks with
container flag bit 1; see the compatibility table below.

### Codec version and compatibility (1.5.0)

The container **layout** version stays v1/v2; the **codec behaviour** version is
the crate semver (`CODEC_VERSION`, currently `1.5.0`), which is what a signed
manifest should record as `codec_version`.

| writer | bit-model blocks | readable by 1.3 | readable by 1.5 |
|---|---|---|---|
| 1.0-1.3 | legacy per-literal-byte SSE/APM cascade | yes | yes |
| 1.5+ | persistent per-block cascade (container flag bit 1) | no (CRC mismatch) | yes |

Only Slow/bit-model output is affected (`-19`, and Hybrid Binary/Exec). `-1`,
`-3`, and Text byte-CM containers do not set the flag and remain readable by
1.3. Encoder decisions may differ between versions (e.g. the R7 Random fast
path) without changing decode compatibility.

**Side-stream table frames (post-1.5.0 writer change):** order-0 rANS table
frames used by the wire token stream and DP-LZP match side-streams now emit the
compact canonical layout under flag `2` (`FLAG_FSE_COMPACT`). Decoders still
read the legacy flag `1` layout, so old files remain readable. Decoders built
before this change reject flag `2` and fail closed (`wire: unknown flag 2` or a
corrupt side-stream error); raw (flag `0`) side-streams are unaffected. The
container layout version stays v1/v2; bump the crate/`CODEC_VERSION` on the
release that ships this writer change.

### Library integration contract

- **Untrusted input:** use `decompress_bounded(data, max_out)` /
  `decompress_archive_bounded`. The unbounded `decompress` is for trusted local
  data only. `max_out` bounds every allocation stage, including transform
  intermediates (`BwtPipeline::decode_bounded`). Errors distinguish
  `LimitExceeded`, `UnsupportedVersion`, `CorruptBlock`, `CrcMismatch` and
  `TruncatedStream`; transform inner-length violations return `CorruptBlock`.
- **Threads and allocator:** the library spawns no threads and installs no global
  allocator unless the `cli` feature (rayon + mimalloc) is enabled. A daemon
  should depend on it with `default-features = false, features = ["bwt_libsais"]`.
- **Random access:** none. RCN1 blocks are not independently decodable, so a
  range read requires decoding the whole artifact. Independent 256 KiB frames
  measured 13-18 ratio points worse for `-3`/`-9`, so rcn is not a seekable
  store. Use zstd's seekable framing for that.
- **Memory:** whole-artifact decode peaked at 65.6 MB (`-1`) and 105 MB (`-3`)
  on Silesia; the 32 MiB figure is a per-frame/range bound, not a whole-artifact
  one.
- **No CPU bound:** a hostile but valid container can request a multi-MiB block
  whose Slow-method decode runs at ~0.13 MB/s (was ~0.01 before the 2026-12
  cascade fix). `max_out` bounds memory, not time; untrusted callers must enforce
  a wall-clock deadline per decode.
- **Determinism:** encoder output is identical for 1/2/4/8/16 rayon threads and
  for the serial fallback (`spikes/determinism.sh`).

### Codec descriptor (for a signed manifest)

| field | value |
|---|---|
| `codec` | `rcn` |
| `codec_version` | `1.5.0` (crate semver; see `CODEC_VERSION`) |
| `container_version` | `1` or `2` (layout) |
| `profiles` | `-1` LZ (fast), `-3` LZ+byte-CM (ratio), `-9` hybrid (text) |
| `do_not_use` | `-19` (~0.13 MB/s, worse ratio than `-9`) |
| `frame_size` | not applicable (whole-artifact only) |
| `max_out` | required from the caller; pass it to `decompress_bounded` |
| `measured_baseline` | loses to `xz -9e`, whole-bundle `brotli -q11`, and `zstd -19 -D`; see [BENCHMARKS.md](BENCHMARKS.md) |

## Project documentation

- [Contributing](CONTRIBUTING.md) — build/test commands, coding standards, and
  pull request process
- [Security policy](SECURITY.md) — private vulnerability reporting and
  supported versions
- [Security model](docs/SECURITY_MODEL.md) — threat model, trust boundaries,
  hardening, and limitations
- [Architecture](docs/ARCHITECTURE.md) — pipeline, modules, and container
  overview
- [Testing](docs/TESTING.md) — tests, fuzzing, coverage, and CI checks
- [Release process](docs/RELEASE.md) — versioning, release assets,
  verification, and support policy
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Changelog](CHANGELOG.md)

## License

MIT — see [LICENSE](LICENSE).
