# Spike harness

Temporary measurement tooling for the rcn → P2P adoption decision
(see `/Users/joey/.opencode/plan/rcn-p2p.md`). It links the library directly so
timings exclude CLI/process startup, and emits JSONL so results are diffable
and aggregatable.

This is also the seed for backlog item **C9** (`rcn bench --json`).

## Build and run

```bash
cargo build --release --bin spike

# whole-file ratio / throughput / peak heap over a directory
./target/release/spike ratio --corpus corpus/silesia --mode -3 --runs 1

# independent-frame cost curve for one file
./target/release/spike frames --file corpus/silesia/dickens --mode -9

# one-shot per-object latency from a length-prefixed object stream
./target/release/spike small --ops corpus/ci/small/ops.bin --mode -3

# peak heap per mode
./target/release/spike mem --corpus corpus/silesia --mode -9 --limit 2

# block-by-block round-trip diagnostic
./target/release/spike blocks --file corpus/silesia/ooffice --mode -3
```

Modes: `-1`, `-3`, `-9`, `-19`, `fast`. Pass negative levels as
`--mode=-3` or `--mode -3` (the arg allows hyphen values).

## Regenerate every number

```bash
./spikes/run_all.sh                 # writes spikes/results/<date>-<commit>/
./spikes/determinism.sh             # 1/2/4/8/16 rayon threads -> identical bytes
```

`run_all.sh` generates the corpus if missing, verifies its hashes, then runs the
Silesia sweeps, frame curves, memory peaks, Silesia baselines, incompressible
(S7), S2 (bundles) and S4 (small objects). `spikes/verify_corpus.py` checks the
tree against `MANIFEST.json`; `gen_corpus.py --only small|web|incompressible`
regenerates one set and rescans the whole tree so the manifest never goes stale.
`rcn bench <dir> --json` emits the same record shape from the shipped CLI (env +
per-file + summary) for narrower runs.

## What each record contains

Every stream starts with an `env` record (CPU, OS, arch, rustc, git commit,
dirty flag, rayon threads, `allocator:"counting"`). Then `kind`-tagged records:

- `ratio_file` / `ratio_summary` — bytes, ratio, enc/dec MB/s, per-file µs,
  peak heap for encode and decode.
- `frame_whole` / `frame_point` — whole-file baseline and each frame size, with
  `dict_total` and `bytes_out_adjusted` so the per-container XWRT dictionary is
  not mistaken for frame cost.
- `small_bucket` / `small_summary` — per-object latency by size bucket.
- `mem_file` / `mem_summary` — peak heap.
- `block_ok` / `block_mismatch` / `blocks_summary` — round-trip isolation.

## Rigor / caveats

- Ratio is deterministic: byte counts need one run. Only timings get repeats
  (`--runs N`, report median + CV).
- A counting global allocator is installed in this binary only. Peak heap is
  **incremental above the region baseline**, and timings include one atomic
  add per allocation (small, recorded as `allocator:"counting"`).
- Reference host is Apple Silicon (M3 Pro). Record the host in every published
  table; do not average across hosts.
- `ratio` aborts on the first round-trip mismatch. Do not "skip" failures — the
  CLI bench currently does, which is backlog item C15.

## Results

- `results/2026-12-12-f3349b3/summary.md` — first Silesia + frame + memory pass,
  including the Exec→Binary round-trip bug that was found and fixed.
