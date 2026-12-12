# Slow path (`-19`) profile — 2026-12-12

`sample` of `rcn compress` on a 2 MiB `dickens` slice in `--mode slow`
(5 s at 1 ms intervals, main thread).

- 2,371 / 3,979 samples were in `compress_block`; **1,593 of those (67%) were
  inside `SseApmCascade::new`**, almost all in `mi_malloc` / zeroing.
- `codec.rs:1195` (encode) and `codec.rs:1515` (decode) construct the cascade
  *inside the literal branch*, i.e. once per literal byte.
- `QuantTable` is `Vec<Vec<f32>>`: SSE 2,048 contexts x 16 bins and APM 4,096 x
  16 bins = **6,144 allocations and ~384 KiB zeroed per literal byte**.
- Consequence: ~0.010 MB/s, and SSE/APM never adapts, so `-19` is also worse
  than `-9` on ratio.

Fix is format-affecting: hoist the cascade (per block), flatten `QuantTable` to
one `Vec<f32>`, and keep the old decode path behind a new method byte. Not done
here because RCN1 readability is a compatibility promise and adoption outcome
is C.
