# Security Model

This document describes what `rcn` can and cannot be expected to protect, the
trust boundaries in its input handling, and how implementation weaknesses are
mitigated. Vulnerability reporting is covered in
[`SECURITY.md`](../SECURITY.md).

## Security requirements and goals

For the codec and CLI, the main goals are:

- **Correct, lossless decode** of valid RCN1 containers.
- **Memory safety and fail-closed behavior** on hostile or malformed input:
  no out-of-bounds access, panics, unbounded allocation, or integer overflow
  in library decode paths.
- **Bounded memory** when callers use the bounded decode APIs with an explicit
  `max_out`.
- **Deterministic output** so identical input and settings produce identical
  containers across thread counts and platforms (within documented SIMD/scalar
  parity).
- **Safe archive extraction**: refuse symlinks when compressing, avoid
  overwriting existing files without `--force`, and validate member paths and
  sizes on decode.

`rcn` is **not** a security boundary for confidentiality or authenticity. It
does not encrypt data, authenticate containers, or provide cryptographic
integrity. CRC32 detects accidental corruption, not deliberate tampering. Use
an authenticated encryption or signature layer when those properties are
required.

## Threat model

### Assets

- Availability and memory of the process embedding or running `rcn`.
- Integrity of files/directories written by CLI decompression and archive
  extraction.
- Correctness of decompressed data for users.

### Adversaries and untrusted inputs

- **Untrusted container bytes**: a `.rcn` file may be crafted to trigger
  oversized allocations, slow decode, out-of-bounds reads/writes, panics, or
  unsafe-code defects. This is the primary attack surface.
- **Untrusted input data to compress**: the encoder must accept arbitrary byte
  streams, but the resulting container is treated as user-controlled data
  produced from the user's own input. Encoder resource use can still be high
  for large inputs; callers control level/mode and input size.
- **Filesystem/CLI inputs**: paths, directory trees, symlinks, and ambiguous
  archive member names. The CLI refuses symlinks when compressing and checks
  overwrite behavior; callers should still extract untrusted archives in a
  controlled directory.
- **Build/dependency supply chain**: crates and tooling fetched from crates.io
  and GitHub; mitigated by `Cargo.lock`, Dependabot, and `cargo deny`.

### Trust boundaries

```text
untrusted container bytes
        │
        ▼
[ container parse / CRC / member table ]  ← validate magic, version, counts,
        │                                   lengths, ranges, max_out
        ▼
[ block decode / transforms / entropy ]    ← bounded allocations, checked math,
        │                                   length validation before allocation
        ▼
decoded output (bounded by max_out)        ← caller may still impose a deadline
```

The boundary is at the decoder API. `decompress_bounded` and
`decompress_archive_bounded` are the supported surface for untrusted data.
The unbounded `decompress` / `decompress_archive` APIs assume trusted local
data and are not hardened to the same level. The encoder is not a security
sandbox for malicious *callers*; it is a library/CLI for user-supplied data.

No network services, listening sockets, remote code execution, or
cryptographic key management exist in the project. The CLI only performs local
file I/O and writes to user-specified paths/stdout.

## Mitigations

- **Bounded decode**: `max_out` is threaded through container parsing, block
  decode, archive members, and transform stages (BWT/LZP/RLE0/MTF, XWRT,
  JSON/XML/CSV). Inner lengths/counts are validated against the remaining
  budget before `Vec::with_capacity` or allocation.
- **Fail-closed parsing**: unknown methods, unknown side-stream flags, bad
  magic/version, invalid member ranges, bad CRC32, truncated streams, and
  inconsistent transform lengths return errors (`LimitExceeded`,
  `UnsupportedVersion`, `CorruptBlock`, `CrcMismatch`, `TruncatedStream`).
- **Checked arithmetic**: hostile-input passes fixed overflow and
  renormalization issues in rANS decoding, side-stream parsing, member
  slicing, CSV/XML/JSON merge bounds, and split-header parsing. New length
  arithmetic should use checked/saturating operations on paths input can
  control.
- **Library hygiene**: Semgrep rules in `.semgrep.yml` forbid bare `unwrap`,
  `panic!`, `todo!`, `unimplemented!`, `dbg!`, `transmute`, shell command
  execution, printing, and `process::exit` in library code.
- **Unsafe code isolation**: unsafe is limited to SIMD intrinsics and allocator
  wrappers in diagnostic/test binaries. Safe wrappers and parity tests compare
  AVX2/NEON results with scalar code.
- **Dynamic testing**: fuzz targets `fuzz/fuzz_targets/decode.rs` (bounded
  decode of hostile containers) and `roundtrip.rs` (all codec modes,
  deterministic encode, bounded decode, archive members) run locally and on a
  schedule. Seed corpus and crafted hostile inputs cover malformed headers,
  truncated containers, oversized counts, and side-stream edge cases.
  Regression cases live in `tests/hostile_inputs.rs`.
- **Dependency controls**: `Cargo.lock` is committed; Dependabot updates
  dependencies and GitHub Actions with a cooldown; CI runs `cargo deny check`
  against `deny.toml`.

## Known limitations

- **No CPU-time bound**: `max_out` bounds memory, not decode time. A valid but
  expensive container (for example a 4 MiB Slow/bit-model block) can take tens
  of seconds to decode. Untrusted callers must enforce wall-clock deadlines
  and isolate decoding where necessary.
- **Unbounded APIs**: `decompress` / `decompress_archive` do not enforce
  `max_out`; use the bounded variants for untrusted input.
- **Whole-artifact decoding**: there is no random-access frame; decoding one
  member/range requires processing the container. Whole-file decode peaks are
  documented in `README.md`.
- **CRC32 is not authentication**: a malicious actor can modify a container
  and recompute CRC32. Do not rely on it for integrity against tampering.
- **Experimental modes**: `-19` is experimental and slower/larger than `-3` /
  `-9`; its resource behavior should not be exposed to untrusted remote
  triggers without limits.
- **CLI extraction**: archive member paths are validated, but users extracting
  untrusted archives should still use a fresh directory and avoid running
  extracted content.

## Cryptographic practices

`rcn` does not implement encryption, password authentication, key agreement,
or digital signatures. It uses CRC32 (`crc32fast`) for corruption detection
and rANS/context mixing for compression. Key generation, password storage,
TLS, and forward secrecy are not applicable. The project does not re-implement
cryptographic primitives.
