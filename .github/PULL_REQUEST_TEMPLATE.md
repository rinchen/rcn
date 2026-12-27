## Summary

<!-- What does this change and why? -->

## Type of change

- [ ] Bug fix
- [ ] New feature / codec change
- [ ] Performance change
- [ ] Documentation / tooling / CI

## Tests

<!-- Check the ones you ran and add notes for skipped checks. -->

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets --features no_avx2 -- -D warnings`
- [ ] `cargo test --features no_avx2`
- [ ] `cargo test --release` (for codec/hot-path changes)
- [ ] `npm run lint:md` (for documentation changes)
- [ ] `./scripts/check_spdx.sh`
- [ ] Fuzz smoke for decoder/encoder changes (`decode`, `roundtrip`)

## Checklist

- [ ] Added or updated automated tests for new behavior and hostile-input fixes.
- [ ] Updated `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
- [ ] Updated README/docs/rustdoc if behavior, compatibility, or format changed.
- [ ] Checked library safety rules: no new panics/printing/`process::exit`/bare
      `unwrap`; any new unsafe code has a safe wrapper and parity tests.
- [ ] Security impact considered (untrusted container decode, bounded APIs,
      archive extraction, dependency changes).
