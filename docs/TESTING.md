# Testing and quality checks

`rcn` has unit tests, integration tests, compatibility fixtures, hostile-input
regressions, fuzz targets, and CI quality gates. This document describes how
to run them and what changes are expected to test.

## Local test commands

```bash
# Default features (AVX2/NEON backend where available)
cargo test --release

# CI-like scalar path on x86_64
cargo test --features no_avx2

# Build every target (library, bins, examples, tests, benches)
cargo build --all-targets

# CLI wrapper around the library tests
rcn self-test
```

`cargo test` runs unit tests in `src/` plus integration tests in `tests/`:

- `tests/cli_bench_json.rs` — JSONL benchmark output shape and round-trip
  behavior.
- `tests/exec_binary_hist.rs` — Binary/Exec DP-LZP history boundary regression
  (B11).
- `tests/hostile_inputs.rs` — truncation matrix, byte-flip sweeps, crafted
  transform payloads, and oversized inner-length rejection.
- `tests/rcn1_compat.rs` — RCN1 v1/v2 compatibility fixtures, including legacy
  bit-model and side-stream layouts.

New functionality should include unit or integration tests for the behavior.
Hostile-input fixes should add a regression case to `tests/hostile_inputs.rs`
(or a focused integration test) and keep the `fuzz/corpus` seeds in sync when
relevant.

## Formatting and linting

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features no_avx2 -- -D warnings
npm run lint:md
semgrep scan --config .semgrep.yml --error
./scripts/check_spdx.sh
```

- `.clippy.toml` and `[lints.clippy]` in `Cargo.toml` configure the lint
  baseline. Existing intentional model/runtime exceptions are documented at
  the item.
- `.semgrep.yml` enforces library rules (no bare `unwrap`, `panic!`, printing,
  process exit, `transmute`, shell commands, `dbg!`/`todo!`).
- `scripts/check_spdx.sh` verifies the SPDX and copyright headers on every
  tracked Rust/shell/Python source file.

## Dependency policy

```bash
cargo deny check
```

`deny.toml` defines the dependency policy: advisory checks, license allowlist,
banned crates, and crates.io-only sources. CI runs the check on pushes and
pull requests and on a weekly schedule.

Confirmed vulnerabilities and policy violations should be fixed by updating
the dependency or replacing it. If a finding is confirmed non-exploitable or
not reachable in `rcn`, document the reason in the PR/security review and add
a narrowly scoped, dated suppression in `deny.toml` instead of disabling the
check globally.

## Coverage

Coverage is generated with `cargo-llvm-cov`:

```bash
cargo install cargo-llvm-cov --locked
rustup component add llvm-tools-preview
cargo llvm-cov --workspace --lib --tests --features no_avx2 --summary-only
```

CI publishes an LCOV coverage artifact and a job summary. The project records
the current baseline rather than enforcing an arbitrary threshold; treat a
meaningful coverage regression as a review issue and add tests for new decoder
paths and error branches.

Baseline measured on 2026-12-27 with the command above: **74.41% lines**
(75.39% regions, 73.04% functions) including CLI/diagnostic binaries and
`main.rs`, which have intentionally low command-path coverage. Decoder,
container, entropy, and model library modules are generally 80-98%; focus new
tests on uncovered decoder and error branches.

## Fuzzing

The fuzz targets live in `fuzz/` and build with `cargo-fuzz`:

```bash
cargo install cargo-fuzz --locked

# Bounded decode of arbitrary container bytes
cargo +nightly fuzz run decode -- -max_total_time=3600 -timeout=10 -ignore_timeouts=1

# Encode/decode round-trip across modes, determinism, archive members
cargo +nightly fuzz run roundtrip -- -max_total_time=3600 -timeout=10 -ignore_timeouts=1
```

- Seeds are in `fuzz/corpus/decode/` and `fuzz/corpus/roundtrip/`.
- Artifacts are written to `fuzz/artifacts/` (ignored by git) and should be
  minimized and added as regression inputs when they reveal a defect.
- `-timeout=10 -ignore_timeouts=1` is used because Slow/bit-model decode can
  legitimately be slow; timeouts are resource-exhaustion signals, not memory
  safety crashes. A guarded run is still recommended around new decoder work.
- CI runs a short scheduled smoke of both targets (see
  `.github/workflows/fuzz.yml`). Run longer locally before claiming a
  hostile-input hardening release.

Fuzz README: [`fuzz/README.md`](../fuzz/README.md).

## CI matrix

The GitHub Actions workflows run:

- build and tests on stable Rust (`no_avx2` scalar path);
- formatting, clippy with `-D warnings`, Markdown lint, and SPDX checks;
- Semgrep static analysis;
- `cargo deny` dependency/license/advisory checks;
- coverage reporting;
- scheduled fuzz smoke for `decode` and `roundtrip`.

Workflow permissions are read-only by default; jobs that need more (release
artifacts/attestations or crates.io OIDC) request only the required scopes.
Actions are pinned by commit SHA.
