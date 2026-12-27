# Security Policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub Security
Advisories:

<https://github.com/rinchen/rcn/security/advisories/new>

Do not open a public issue for a vulnerability that could be exploited in
released software. Include the affected version, a description of the issue,
reproduction steps or a minimal `.rcn` input when possible, and any relevant
environment details. If GitHub Security Advisories are unavailable to you,
contact the maintainer at <joey@stanford.tel>.

## What to expect

- We aim to acknowledge vulnerability reports within 14 days.
- Reports are investigated privately and coordinated disclosure is preferred.
  We will agree on a disclosure timeline with the reporter and publish a GitHub
  Security Advisory for confirmed vulnerabilities in released versions.
- Reporters are credited in the advisory and release notes unless they request
  anonymity.
- Fixes are released in the current supported version line and summarized in
  [`CHANGELOG.md`](CHANGELOG.md) and the corresponding GitHub Release.

## Supported versions

| Version | Supported |
| --- | --- |
| 1.5.x | Yes |
| 1.4.x and earlier | No |

Security fixes are issued for the latest released minor version. Older
versions may receive no fixes; users should upgrade to the latest release.
See [`docs/RELEASE.md`](docs/RELEASE.md) for support and release details.

## Scope

`rcn` is a compression library and command-line tool. The primary attack
surface is the decoder processing untrusted `.rcn` containers, including file
and archive members. Issues that matter include:

- out-of-bounds access, panics, integer overflow, or excessive allocation when
  decoding hostile containers;
- incorrect bounds enforcement in the bounded decode APIs
  (`decompress_bounded` / `decompress_archive_bounded`);
- path traversal or unsafe overwrite behavior when extracting archives;
- unsafe-code defects in the SIMD paths.

The threat model, trust boundaries, and known limitations are documented in
[`docs/SECURITY_MODEL.md`](docs/SECURITY_MODEL.md).

## Handling untrusted input

Callers decoding data from untrusted sources should use the bounded APIs and
pass an explicit `max_out` limit:

```rust
use rcn::codec::decompress_bounded;

let data = std::fs::read("untrusted.rcn")?;
let output = decompress_bounded(&data, 16 * 1024 * 1024)?;
```

`max_out` bounds memory allocations, including transform intermediates, but it
does not bound CPU time. A hostile container can still request an expensive
decode, so untrusted callers must also enforce a wall-clock deadline. The
unbounded `decompress` / `decompress_archive` APIs are intended for trusted
local data only.

## Cryptography

`rcn` does not provide encryption, authentication, or password handling. It
uses a CRC32 checksum for corruption detection and rANS/context-mixing for
entropy coding. CRC32 is not a cryptographic integrity mechanism; use a
separate authenticated encryption or signature layer if you need integrity or
authenticity for stored artifacts.

## Dependency security

Dependencies are tracked in `Cargo.lock` and monitored with Dependabot. CI runs
`cargo deny` against the advisory and license policies in `deny.toml`.
