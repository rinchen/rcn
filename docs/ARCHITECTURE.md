# Architecture

`rcn` is a Rust compression library and command-line tool. It uses a staged
pipeline: classify input blocks by data type, optionally apply reversible
transforms, find matches, and entropy-code the result into the RCN1 container.

This document describes the high-level design and where each piece lives. The
wire/container format details that matter to embedders are documented in
[`README.md`](../README.md#stability-rcn1) and `src/container.rs`.

## Entry points

- **CLI** (`src/main.rs`): parses commands (`compress`, `decompress`, `bench`,
  `self-test`) and level/mode flags, reads files or directories, and writes
  containers or restored files. Folder compression uses named archive members.
- **Library** (`src/lib.rs`): exposes codec APIs, the container format,
  bounded decode, error types, model/entropy internals, and the BWT transforms.
  Library callers that decode untrusted input should use
  `codec::decompress_bounded` or `codec::decompress_archive_bounded`.
- **Diagnostic binaries** (`src/bin/`): `bench_configs`, `bit_probe`,
  `spike`, and `stack_probe` are development probes for model/stack
  measurements, not part of the public API.

## Pipeline

1. **Level/mode selection** (`src/level.rs`, `src/main.rs`)
   - `-1` / `--mode wire`: position-chain LZ77 (64 KiB window, 12-deep chain,
     lazy matching, reused per-thread scratch) plus optional order-0 rANS.
   - `-3` / `--mode general`: byte CM plus DP-LZP, no BWT trials.
   - `-9` / `--mode hybrid` (default): Fast byte CM on Text/Random and Slow
     bit CM plus DP-LZP on Binary/Exec.
   - `-19` / `--mode slow`: bit-level CM on every block; experimental and
     measured slower and larger than `-3`/`-9`.
   - `--mode fast`: byte CM with BWT trials on every block.

2. **Block classification** (`src/classify.rs`, `src/split_common.rs`)
   - Input is segmented into variable-size blocks. Classification samples a
     bounded 64 KiB prefix and uses an order-0 Shannon estimate to choose
     `Text`, `Binary`, `Exec`, or `Random`.
   - Random blocks are stored verbatim on every level. Text blocks can be up to
     4 MiB; Binary/Exec blocks use 1 MiB chunks with up to 4 MiB of prior
     same-kind history for DP-LZP matching.

3. **Transforms** (`src/bwt.rs`, `src/csv_split.rs`, `src/json_split.rs`,
   `src/xml_split.rs`, `src/model/word.rs`, `src/model/e8e9.rs`)
   - Archive/Fast Text blocks run BWT trials (SA-IS via `libsais-rs` by
     default, with `divsufsort` as the fallback backend), RLE0/MTF stages,
     and an optional XWRT word dictionary.
   - CSV/XML/JSON streams can be split into typed side streams and merged on
     decode.
   - Exec blocks use E8/E9 call/jump transform.
   - Every transform decode path validates inner lengths against the caller's
     remaining `max_out` budget before allocating.

4. **Matching** (`src/wire.rs`, `src/model/lzp.rs`,
   `src/model/lazy_lzp.rs`)
   - Wire mode uses a 64 KiB-window LZ77 matcher with position chains and lazy
     matching; match tokens are optionally rANS-coded.
   - CM modes use DP-LZP match finding; the match side-stream is delta-varint
     coded and optionally compressed with order-0 rANS (`src/entropy/side_fse.rs`).

5. **Entropy coding** (`src/bytecodec.rs`, `src/model/`, `src/entropy/`)
   - Byte CM paths use context models plus interleaved rANS
     (`src/entropy/byterans.rs`).
   - The bit-level Slow path combines order/PPM/sparse/word models, bank
     mixers, a global mixer, a master mixer, and an SSE/APM cascade
     (`src/model/`), then codes bits with rANS.
   - rANS tables support a compact canonical side-stream frame format.

6. **Container encoding** (`src/container.rs`, `src/codec.rs`)
   - RCN1 header plus block entries and payloads; v2 adds a member table for
     named file/folder archives.
   - Decode verifies magic/version, per-block CRC32, lengths, method bytes,
     member ranges, and `max_out` limits. Unknown methods and corrupt/truncated
     data fail closed with typed errors (`src/error.rs`).

## Concurrency and determinism

- Encoding can split blocks across rayon workers (CLI feature only; the
  library spawns no threads unless the `cli` feature is enabled).
- Encoder output is deterministic across 1/2/4/8/16 rayon threads and the
  serial fallback (`spikes/determinism.sh`); block decisions do not depend on
  thread scheduling.
- Decoding is single-threaded and reconstructs the same causal model state as
  encoding.

## Memory and resource model

- `decompress_bounded` bounds output and transform intermediates via `max_out`.
- Whole-artifact decoding holds the decoded output and block state; measured
  peaks are documented in `README.md` (not a fixed 32 MiB whole-file bound).
- `max_out` does not bound CPU time: Slow/bit-model blocks can be expensive.
  Untrusted callers must enforce their own wall-clock deadline.
- Random access is not supported; RCN1 blocks are not independently decodable.

## Module map

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | CLI commands, argument parsing, file/directory I/O |
| `src/lib.rs` | Crate root, public exports, `CODEC_VERSION` |
| `src/codec.rs` | Encode/decode orchestration, bounded APIs, block framing |
| `src/container.rs` | RCN1 header, block entries, archive member table |
| `src/level.rs` | Level/mode definitions and feature selection |
| `src/classify.rs`, `src/split_common.rs` | Block classification and shared split helpers |
| `src/wire.rs` | Wire LZ matcher/encoder/decoder |
| `src/bytecodec.rs` | Byte CM codec and SIMD helpers |
| `src/bwt.rs` | BWT pipeline and scalar/SIMD suffix-array glue |
| `src/model/*` | Context models, mixers, SSE/APM, word/LZP models |
| `src/entropy/*` | rANS and side-stream entropy coders |
| `src/csv_split.rs`, `src/json_split.rs`, `src/xml_split.rs` | Structured stream transforms |
| `src/error.rs` | Error variants and helpers |
| `src/stacks.rs` | Model stack builders |
| `tests/` | Integration, compatibility, hostile-input, and binary-history tests |
| `fuzz/` | `decode` and `roundtrip` fuzz targets and seed corpus |
