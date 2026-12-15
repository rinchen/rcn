# Fuzz targets

`decode` mutates arbitrary container bytes through the bounded decode API
(`decompress_bounded` / `decompress_archive_bounded`, 8 MiB cap), so findings
are decoder defects rather than intentional decompression bombs.

```bash
cargo install cargo-fuzz          # once
# -timeout=10: a crafted container must not spend minutes in one decode
cargo +nightly fuzz run decode -- -max_total_time=3600 -timeout=10 -ignore_timeouts=1
```

Seeds in `fuzz/corpus/decode/` cover valid wire/general containers plus crafted
headers (bad magic, bad version, absurd block/member counts, truncation).
Artifacts land in `fuzz/artifacts/` and are gitignored.

`roundtrip` fuzzes the encoder direction too: arbitrary input bytes are
compressed through every `CodecMode` (wire/general/fast/hybrid/slow; capped to
2–8 KiB so CM modes stay fast), decoded back, checked for byte-exact equality,
deterministic encode output, and bounded-decode rejection one byte over the
cap. Selectors with bit 7 set also exercise named-member `compress_archive` /
`decompress_archive_bounded`.

```bash
cargo +nightly fuzz run roundtrip -- -max_total_time=3600 -timeout=10 -ignore_timeouts=1
```

Seeds in `fuzz/corpus/roundtrip/` cover empty, repetitive, and random inputs.

Run both for 24 h before any "hostile-input hardened" claim, and add any
finding's reproducer to `tests/hostile_inputs.rs`.
