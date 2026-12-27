# Changelog

All notable changes to `rcn` are documented in this file. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.5.2] - 2026-12-27

### Fixed

- Release workflow now generates the CycloneDX SBOM with the expected
  `rcn-vX.Y.Z.cdx.json` filename.

### Changed

- Refreshed locked Rust dependencies.

## [1.5.1] - 2026-12-27

### Added

- Security policy, contribution guide, code of conduct, issue/PR templates,
  architecture, security-model, testing, and release documentation.
- CI checks for formatting, clippy, Semgrep, dependency policy, Markdown lint,
  coverage reporting, SPDX headers, and scheduled fuzzing.
- Release artifacts, checksums, SBOM, and GitHub artifact attestations.
- SPDX license and copyright headers in all tracked source files.

### Changed

- Release notes are now generated from this changelog instead of raw `git log`
  output.
- Rust sources are formatted with `rustfmt`; existing clippy warnings were
  resolved and the project lint baseline is configured in `Cargo.toml`.

## [1.5.0] - 2026-12-12

### Added

- `decompress_bounded` and `decompress_archive_bounded` APIs with an explicit
  output limit (`max_out`) enforced across all decode and transform stages.
- `bench --json` for reproducible JSONL benchmark output.
- Library integration contract and codec descriptor documentation.
- Compact order-0 rANS side-stream table frames (`FLAG_FSE_COMPACT`, 2), with
  legacy flag-1 frame decoding retained.

### Changed

- Container layout remains v1/v2; `CODEC_VERSION` is 1.5.0. Slow/bit-model
  blocks set flag bit 1 for the persistent SSE/APM cascade.
- `-19` remains experimental and is slower and larger than `-3`/`-9` on
  measured corpora.
- `-1` copies Random blocks without running the hash-chain matcher.

### Security

- Hardened decoder against hostile containers: wrapping/bounded rANS
  arithmetic and renormalization (B12, B17); side-stream and match-run length
  validation (B18); checked archive member slicing (B19); bounded allocation
  for member tables (B15) and transform inner lengths (B22); bounded CSV
  merge/join validation (B23); BWT/LZP bounds and truncation checks (B24);
  checked arithmetic in split-header parsing (B25).
- Fixed persistent SSE/APM cascade handling so slow bit-model decode avoids
  rebuilding state per literal byte (B20).

### Fixed

- Mirror byte-path DP-LZP match history resets across Binary/Exec transitions
  (B11).
- Fail benchmark runs on round-trip mismatch instead of silently skipping files
  (B13).
- Accept negative level values such as `-L -1` and `-L -3` (B14).

## [1.3.1] - 2026-12-04

### Added

- Real position-chain wire matcher, order-0 rANS lookup tables, and chunked
  wire match copy.

### Fixed

- Bounded classification sampling to avoid quadratic rescans on large inputs.
- Text/byte-CM method-byte selection and refreshed scorecards.

## [1.3.0] - 2026-11-24

### Added

- Project-specific Semgrep rules for Rust library hygiene.
- Additional hot-loop performance optimizations.

### Changed

- Dependency updates via Dependabot.

## [1.2.0] - 2026-11-04

### Added

- PGO build recipe documented for release profiling.
- Binary/Exec stacks use the Indirect model by default (W5).
- GitHub Release creation in the release workflow.

### Changed

- Wire hash table increased to 262K buckets and chain probing deepened to 16
  probes.
- BWT trial minimum length raised to 2 MB.

## [1.1.0] - 2026-11-03

### Added

- SIMD-accelerated wire match length for AVX2 and NEON (T1-T8 optimizations).
- Wire hash mixing and parallel DP-LZP improvements.

## [1.0.1] - 2026-11-02

### Changed

- Dependency updates, including `clap`, `byteorder`, `crc32fast`, `thiserror`,
  `ans`, `divsufsort`, `mimalloc`, and `rayon`.

## [1.0.0] - 2026-09-12

### Added

- RCN1 v2 containers with a named-member table so decompress restores the
  original file or folder paths.

## [0.2.2] - 2026-09-12

### Added

- Numbered levels (`-1`, `-3`, `-9`, `-19`) and dual-axis ratio/speed
  scorecards.
- Speed and ratio improvements from the W1-W7 workstreams.

## [0.2.1] - 2026-09-11

### Changed

- Hybrid mode became the default after clearing the headline `-9` baseline.
- Documented NEON `walk_dist` alongside AVX2.

### Fixed

- Hardened decompress paths and added test coverage for known gaps.

## [0.2.0] - 2026-09-09

### Added

- Man page, CLI help improvements, MSRV declaration, Markdown linting, and
  pre-commit hooks.
- Compression roadmap work (C6-C9, S8-S10, C11) and `--verbose` diagnostics.

### Removed

- Reverted Order-12 PPMd experiment (C10) after no measured gain.

## [0.1.3] - 2026-09-09

### Fixed

- Release workflow dispatch input handling and Cargo.lock version sync.

## [0.1.2] - 2026-09-09

### Added

- Release workflow improvements and crates.io publish chaining.

## [0.1.1] - 2026-09-08

### Added

- Initial public crate release.

[Unreleased]: https://github.com/rinchen/rcn/compare/v1.5.2...HEAD
[1.5.2]: https://github.com/rinchen/rcn/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/rinchen/rcn/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/rinchen/rcn/compare/v1.3.1...v1.5.0
[1.3.1]: https://github.com/rinchen/rcn/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/rinchen/rcn/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/rinchen/rcn/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/rinchen/rcn/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/rinchen/rcn/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/rinchen/rcn/compare/v0.2.2...v1.0.0
[0.2.2]: https://github.com/rinchen/rcn/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/rinchen/rcn/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/rinchen/rcn/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/rinchen/rcn/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/rinchen/rcn/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/rinchen/rcn/releases/tag/v0.1.1
