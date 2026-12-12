# Bit-CM framework research — partial-byte context (2026-12-12)

Question: why does the bit-CM path (`-19`, Hybrid Binary/Exec) cap around 0.55
on text when the byte-CM path (`-9`) reaches 0.44?

Corpus: `dickens` slices (64 KiB and 256 KiB). Host: Apple M3 Pro.

## Entropy bounds (64 KiB slice)

| order | bits/byte | ratio |
|---|---:|---:|
| H0 | 4.61 | 0.576 |
| H1 | 3.44 | 0.430 |
| H2 | 2.58 | 0.322 |

## Component isolation (`src/bin/bit_probe.rs`, 64 KiB)

| variant | ratio |
|---|---:|
| direct order-0, no mixer/SSE | 0.732 |
| direct order-1 | 0.650 |
| mixer order-0 | 0.730 |
| mixer order-1 | 0.636 |
| mixer + SSE order-0 | 0.706 |
| mixer + SSE order-1 | 0.631 |
| full bit stack (8 models) | 0.675 |
| byte-CM `-9` | 0.560 |

Even direct order-0 coding is 27% above H0, so the regression is in the model
context, not the mixer or SSE.

## Root cause

`OrderN` (and `PpmModel`/`Sparse`) build context from **completed bytes + bit
position** only. They never include the **partial byte** — the bits already
coded in the current byte. A bit model without the byte prefix cannot capture
intra-byte redundancy (e.g. the high bits of a lowercase ASCII letter constrain
the rest), so order-0 behaves like a sum of independent per-bit marginals rather
than a byte distribution.

## Temporary patch experiment (not merged)

Add `(partial, nbits)` to the `OrderN` context (and separately to Ppm/Sparse):

| variant (patched) | 64 KiB | 256 KiB |
|---|---:|---:|
| direct order-0 | 0.584 | — |
| direct order-1 | 0.532 | — |
| mixer + SSE order-1 | 0.486 | — |
| full bit stack, OrderN only | 0.546 | 0.423 |
| full bit stack, Order+PPm+Sparse | 0.548 | 0.423 |
| byte-CM `-9` | 0.560 | 0.442 |
| byte-CM `-3` | — | 0.416 |

OrderN alone captures nearly all the gain. Ppm/Sparse with a blind partial-byte
key improve PPM3 (0.668 -> 0.524) but are neutral-to-worse in the full stack
(context dilution), so they need tuned contexts rather than the same key change.

## Consequence

This is a **format-affecting** fix: new bit-model containers would not decode
with the 1.4 model classes. Implementing it needs a model-context version flag
(container flag bit 2 or a codec-version bump) plus the legacy model path, and
the encoder/decoder stack builders must take the flag. Estimated 2-3 days for
OrderN + flag + legacy tests, more if Ppm/Sparse are tuned. It does not affect
the outcome-C decision, but it is the prerequisite for any Lane C ratio work.

Reproduce the current (buggy) behavior with:

```bash
cargo run --release --bin bit_probe -- /tmp/s64.txt
cargo run --release --bin stack_probe -- /tmp/s64.txt
```

The patched numbers above came from a temporary edit to
`src/model/{mod,order,ppm,sparse}.rs` that was reverted.
