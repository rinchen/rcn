# S2 — single-file site bundles (single frame)

Host: Apple M3 Pro, one run, `spike ratio`. Bundles: 24, plaintext 54.7 MB.

| config | bytes | vs brotli/q11 per-file | vs brotli/q11 whole | vs zstd-19 --long |
|---|---:|---:|---:|---:|
| brotli/q11 per-file (host baseline) | 11441485 | — | — | — |
| brotli/q11 whole bundle | 7812346 | -31.72% | — | — |
| zstd -19 per-file | 12524775 | +9.47% | — | — |
| zstd -19 --long whole | 8193681 | -28.39% | +4.88% | — |
| rcn -1 | 14582889 | +27.46% | +86.66% | +77.98% |
| rcn -3 | 10106273 | -11.67% | +29.36% | +23.34% |
| rcn -9 | 10292803 | -10.04% | +31.75% | +25.62% |

## Decode floor and link break-even

| config | ratio | decode MB/s | decode hidden up to | note |
|---|---:|---:|---:|---|
| rcn -1 | 26.67% | 365.8 | 780 Mbps | pass floor |
| rcn -3 | 18.48% | 6.8 | 10 Mbps | bytes-first only |
| rcn -9 | 18.82% | 6.8 | 10 Mbps | bytes-first only |

## Time-to-load (decode overlapped with transfer)

| config | 20 Mbps | 50 Mbps | 100 Mbps |
|---|---:|---:|---:|
| rcn -1 | 5.8 s | 2.3 s | 1.2 s |
| rcn -3 | 8.0 s | 8.0 s | 8.0 s |
| rcn -9 | 8.0 s | 8.0 s | 8.0 s |
