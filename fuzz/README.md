# Fuzz targets

`decode` mutates arbitrary container bytes through the bounded decode API
(`decompress_bounded` / `decompress_archive_bounded`, 8 MiB cap), so findings
are decoder defects rather than intentional decompression bombs.

```bash
cargo install cargo-fuzz          # once
cargo +nightly fuzz run decode -- -max_total_time=3600
```

Seeds in `fuzz/corpus/decode/` cover valid wire/general containers plus crafted
headers (bad magic, bad version, absurd block/member counts, truncation).
Artifacts land in `fuzz/artifacts/` and are gitignored.

Run this for 24 h before any "hostile-input hardened" claim, and add any
finding's reproducer to `tests/hostile_inputs.rs`.
