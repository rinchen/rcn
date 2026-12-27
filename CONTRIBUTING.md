# Contributing to rcn

Thanks for your interest in `rcn`. Bug reports, reproducible test cases,
performance measurements, and focused pull requests are welcome.

## Getting started

Requirements:

- Rust 1.86 or newer (`rust-version` in `Cargo.toml`)
- Node.js/npm only for Markdown linting
- Optional: `cargo-fuzz` for decoder fuzzing, `semgrep` for static analysis,
  and `cargo-deny` / `cargo-audit` for dependency checks

Build and test:

```bash
cargo build --all-targets
cargo test --features no_avx2
cargo test --release
```

CI runs on Linux with the scalar (`no_avx2`) test path; local x86_64 builds
use AVX2 by default and arm64 builds use NEON. SIMD and scalar paths must
produce identical output for the same input.

## Checks before opening a pull request

Run the checks relevant to your change:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features no_avx2 -- -D warnings
cargo test --features no_avx2
cargo build --all-targets
npm run lint:md
./scripts/check_spdx.sh
semgrep scan --config .semgrep.yml --error
cargo deny check
```

The pre-commit configuration mirrors several of these checks. Fuzz targets
live in `fuzz/`; see [`docs/TESTING.md`](docs/TESTING.md) for commands and
when to add fuzz seeds or regression cases.

## Coding standards

- Format Rust code with `rustfmt` (`cargo fmt --all`). CI checks formatting.
- Keep clippy clean under the project lint configuration in `Cargo.toml`.
  Avoid adding new crate-wide `allow` attributes; document any intentional
  exception at the item where it applies.
- Library code (`src/` except CLI binaries) must return errors rather than
  panic, print to stdout/stderr, or call `process::exit`. The Semgrep rules in
  `.semgrep.yml` enforce these rules and check for bare `unwrap`, `dbg!`,
  `todo!`, `transmute`, and shell command execution.
- Unsafe code is limited to SIMD intrinsics and must have a safe wrapper,
  documented invariants, and tests proving parity with the scalar path.
- Decoder changes must validate lengths and counts before allocating and must
  use the bounded decode APIs. Every transform stage must respect the caller's
  remaining `max_out` budget.
- Keep public APIs documented with rustdoc comments and update `README.md` or
  `docs/` when behavior, compatibility, or the container format changes.
- Add SPDX and copyright headers to new source files:

  ```rust
  // SPDX-License-Identifier: MIT
  // Copyright (c) 2026 Joey Stanford
  ```

## Tests and documentation policy

Major new functionality and all decoder/codec changes must add or update
automated tests. Hostile-input fixes should add a regression case to
`tests/hostile_inputs.rs` (or an appropriate integration test) and, where
useful, a seed in `fuzz/corpus/`. Changes that affect user-visible behavior
should update the relevant docs and add an entry under `[Unreleased]` in
[`CHANGELOG.md`](CHANGELOG.md).

Run `cargo test --release` when touching hot paths or codec behavior; a debug
build can mask overflow and timing issues that release tests do not. If you
change compression output or performance, include before/after measurements
and the command used so results can be reproduced.

## Pull request process

1. Open a focused pull request against `main` and describe the motivation,
   behavior change, and tests run.
2. Keep unrelated refactors and formatting changes in separate commits or
   pull requests where practical.
3. A maintainer reviews the change before merging. Review considers
   correctness, tests, bounds/error handling, compatibility, documentation,
   and security impact.
4. Fix review findings or explain why a suggestion does not apply. Maintainers
   may squash or ask for commits to be reorganized.

Small documentation fixes, typo fixes, and test-only changes are welcome
without prior discussion. For larger design changes, open an issue first so
the approach can be discussed. See [`DEVELOPMENT.md`](DEVELOPMENT.md) for
current optimization notes and open work.

## Reporting security issues

Do not use public issues for vulnerability reports. Follow
[`SECURITY.md`](SECURITY.md) instead.

## Code of conduct

Participation is governed by [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
