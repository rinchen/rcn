# S4 — small CRDT-like objects

Test objects: 5000 (1–64 KiB, log-uniform), plaintext 77.1 MB.
zstd dictionary: 65536 bytes, trained on the held-out train half.

## Aggregate bytes

| config | bytes | ratio | vs zstd-19 -D |
|---|---:|---:|---:|
| zstd -19 -D dict | 21613828 | 28.02% | — |
| zstd -3 -D dict | 24280143 | 31.48% | +12.34% |
| zstd -19 (no dict) | 27393849 | 35.52% | +26.74% |
| rcn -1 (cold, no dict) | 35779829 | 46.39% | +65.54% |
| rcn -3 (cold, no dict) | 39211508 | 50.84% | +81.42% |

Sample (first 800 objects, 12.5 MB): brotli -q11 32.79% ratio, xz -9e 36.27% ratio, gzip -9 37.75% ratio. Sample only; not scaled.

## rcn per-object latency (full test set)

| config | p50 | p95 | p99 |
|---|---:|---:|---:|
| rcn -1 | 0.045 ms | 0.211 ms | 0.244 ms |
| rcn -3 | 2.074 ms | 13.170 ms | 15.593 ms |

Note: rcn rows are **cold** (no dictionary, one-shot per object) — the warm-up baseline. The wire+dictionary prototype is the next experiment.

## Size buckets (rcn)

| config | bucket | objects | ratio | p50 | p99 |
|---|---|---:|---:|---:|---:|
| rcn -1 | 1-4k | 1682 | 78.14% | 0.015 ms | 0.029 ms |
| rcn -1 | 4-16k | 1642 | 56.67% | 0.046 ms | 0.081 ms |
| rcn -1 | 16-64k | 1676 | 41.87% | 0.137 ms | 0.254 ms |
| rcn -3 | 1-4k | 1682 | 74.95% | 0.513 ms | 1.018 ms |
| rcn -3 | 4-16k | 1642 | 54.79% | 2.077 ms | 4.040 ms |
| rcn -3 | 16-64k | 1676 | 48.36% | 8.007 ms | 15.974 ms |
