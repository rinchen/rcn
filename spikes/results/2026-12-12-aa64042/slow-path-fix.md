# B20 — Slow-path fix measurements (2026-12-12)

Fixes `SseApmCascade` being rebuilt per literal byte (6,144 allocations and
~384 KiB zeroing each) plus the unflattened `QuantTable`. New output uses one
cascade per block (`FLAG_PERSISTENT_CASCADE`, container flag bit 1); old
containers keep the legacy per-byte path.

| case | before | after | ratio |
|---|---:|---:|---:|
| `-19` 256 KiB text (compress) | ~25 s | **1.4 s** | 0.557 |
| `-19` 1 MiB text (compress) | 106 s (0.0098 MB/s) | **8.3 s** (~0.13 MB/s) | 0.510 |
| `-9` 1 MiB binary `ooffice` (compress) | ~0.03 MB/s class | **0.3 MB/s** (3.35 s) | 0.650 |

- Legacy compatibility: `testdata/rcn1/legacy-slow.rcn` (164 KB plaintext,
  flags bit 1 clear) decodes in 0.65 s and matches byte-for-byte.
- Ratio is unchanged by the fix. `-19` remains worse than `-9`; `-9` on binary
  remains slower and larger than `-3` (0.650 vs 0.520).
- The CPU-DoS is reduced ~13-18x but not eliminated: a 4 MiB bit block still
  takes ~30 s, so untrusted callers still need a wall-clock deadline.

Reproduce:

```bash
head -c 262144 corpus/silesia/dickens > /tmp/s256.txt
/usr/bin/time -p ./target/release/rcn compress /tmp/s256.txt /tmp/s.rcn --mode slow
./target/release/rcn decompress testdata/rcn1/legacy-slow.rcn /tmp/legacy.out -f
```
