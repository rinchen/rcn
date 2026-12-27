# Release process

`rcn` release versions follow [Semantic Versioning](https://semver.org/), and
release tags use the form `vX.Y.Z`. The container layout version (`v1`/`v2`)
is separate from the crate/codec behavior version (`CODEC_VERSION`, currently
the crate semver in `Cargo.toml`). See
[`README.md`](../README.md#stability-rcn1) for the compatibility table.

## Versioning and support

- Patch releases fix defects or security issues without changing intended
  behavior.
- Minor releases add compatible features and may add decoder flags/methods;
  older decoders fail closed on unknown features.
- Major releases may change incompatible behavior. The RCN1 container layout
  remains versioned independently.
- Security and bug fixes are provided for the latest released minor version.
  Earlier versions are unsupported; users should upgrade to the latest release.
- Every release gets a unique `vX.Y.Z` tag, a crates.io publication, a GitHub
  Release with human-readable notes, and an entry in
  [`CHANGELOG.md`](../CHANGELOG.md).

## Release checklist

1. Ensure `main` is green (build, tests, fmt, clippy, Semgrep, cargo deny,
   coverage, and any relevant fuzz smoke).
2. Add or review the `[Unreleased]` entries in `CHANGELOG.md`. Include every
   publicly known security vulnerability fixed in the release in the
   `Security` section, with the reporter credited unless anonymity was
   requested.
3. Run `cargo test --release` and, for decoder changes, a longer local fuzz
   smoke for `decode` and `roundtrip` (see [`TESTING.md`](TESTING.md)).
4. Dispatch the **Release** workflow with the bump type (`patch`, `minor`, or
   `major`). The workflow:
   - computes the next version from `Cargo.toml`;
   - promotes the `[Unreleased]` changelog section to the new version and
     date, failing if there are no release notes;
   - updates `Cargo.toml` / `Cargo.lock`, commits, and creates the `vX.Y.Z`
     tag;
   - builds release binaries, packages archives, generates `SHA256SUMS` and
     a CycloneDX SBOM, and attaches them to the GitHub Release;
   - generates GitHub artifact attestations for the release assets;
   - publishes to crates.io through trusted publishing (or the fallback
     `CARGO_REGISTRY_TOKEN` secret).
5. Verify the published GitHub Release notes match `CHANGELOG.md` and the
   attached assets/checksums/SBOM are present.
6. If a release is broken or withdrawn, yank the crate version on crates.io
   and document the issue in the changelog/security advisory; do not reuse the
   tag for different content.

## Release assets and verification

Expected assets for supported targets:

- `rcn-vX.Y.Z-<target>.tar.gz` containing the `rcn` binary, `README.md`,
  `LICENSE`, and `man/rcn.1`;
- `SHA256SUMS` covering all release archives;
- `rcn-vX.Y.Z.cdx.json` (CycloneDX SBOM).

Verify checksums:

```bash
gh release download vX.Y.Z --pattern 'rcn-*' --pattern SHA256SUMS
sha256sum -c SHA256SUMS
```

Verify the GitHub artifact attestation (requires the GitHub CLI with
attestation support and a public repository):

```bash
gh attestation verify rcn-vX.Y.Z-<target>.tar.gz --repo rinchen/rcn
```

The attestation proves the asset was built by the repository's GitHub Actions
release workflow using GitHub's OIDC identity; no private signing key is stored
in the repository.

The crates.io package is published from the same tagged commit with
`--locked`; crates.io verifies the crate checksum on download. If the
maintainer signs git tags (GPG/SSH) locally, verify with
`git tag -v vX.Y.Z` or `git verify-tag vX.Y.Z`; tag signing is optional and
must not be assumed for releases unless a signature is present.

## Reproducibility

Release builds use the committed `Cargo.lock` with `--locked`, the stable
Rust toolchain, and release profile settings in `Cargo.toml`. For local
verification or byte-reproducible rebuilds, build in a clean checkout with the
same toolchain and target, set `SOURCE_DATE_EPOCH` if your toolchain respects
it, and compare against the published assets/checksums. Differences in
toolchain patch versions, target ABI, or path remapping can affect binary
bytes; the source and SBOM identify the exact inputs.

## Security fixes

Security fixes are coordinated through GitHub Security Advisories (see
[`SECURITY.md`](../SECURITY.md)). Release notes must describe the impact and
whether users should upgrade immediately, and the advisory should be published
with credit to the reporter. Do not include exploit details in public release
notes before users have a reasonable opportunity to update.
