# core-deps-bench

Standalone, workspace-excluded [benchfmt.rs](https://github.com/bwplotka/benchfmt.rs) harness for benchmarking PR #13612 (`enum-iterator`, `rand`, and `twox-hash` feature changes) and verifying the `BitPacked` compare cases flagged by CodSpeed across commits with `benchstat`.

Kept in `workspace.exclude` (matching `wasm-test`) so the `benchfmt` git dependency stays out of the root `Cargo.lock` and `cargo-deny` graph.

## Benchmarks (`core_deps`)

- `StatAllIter`, `AsStatBitsetBytes/n={0,3,9}`, `StatsMergeOrdered`, `StatsMergeUnordered`: `vortex-array` stats iteration, bitset encoding, and merging (`enum-iterator` vs `Stat::ALL`). Uses `Stat::all()` so the exact same code builds on base commits.
- `AlignedChunkSlices/chunks={8,16,64}`, `SampleAlignedChunks/chunks={8,16}`, `SampledCompress/len={65536,1048576}`, `StringDictProbe/kind={unique,repeated}`: `vortex-compressor` stratified sampling (`StdRng` vs `SplitMix64`).
- `HyperLogLogInsert/len={16,64,256,1024,4096,65536}`: `vortex-aggregates` `HyperLogLog::insert` backed by `twox_hash::XxHash3_64::oneshot`, spanning the 240-byte cutoff where `twox-hash` dispatches to AVX2/SSE2/NEON when its `std` feature is enabled.
- `BitpackCompare/type={i8,i16,u8,u16}/width=1`: mirrors `encodings/fastlanes/benches/bitpack_compare_sweep.rs` (`LEN = 8192`, page-aligned buffer, `CompareOperator::Lt`, `CompareMode::TOTAL_ORDER`).

## Reproducing a base vs. PR comparison

Seed `benchmarks/core-deps-bench/Cargo.lock` from each commit's root `Cargo.lock` before building so workspace crate versions stay pinned:

```bash
# 1. Build PR binary (from this branch)
mkdir -p /tmp/gh_scratch/core-deps-bench/pr
cp Cargo.lock benchmarks/core-deps-bench/Cargo.lock
cargo build --manifest-path benchmarks/core-deps-bench/Cargo.toml --release
cp "${CARGO_TARGET_DIR:-benchmarks/core-deps-bench/target}"/release/core_deps /tmp/gh_scratch/core-deps-bench/pr/

# 2. Build base binary against a detached worktree (e.g. f3b8e7abb)
mkdir -p /tmp/gh_scratch/core-deps-bench/base
git worktree add --detach /tmp/vortex-base f3b8e7abbb410c9a15c9ec1e6107e977563ae087
cp -r benchmarks/core-deps-bench /tmp/vortex-base/benchmarks/core-deps-bench
cp /tmp/vortex-base/Cargo.lock /tmp/vortex-base/benchmarks/core-deps-bench/Cargo.lock
cargo build --manifest-path /tmp/vortex-base/benchmarks/core-deps-bench/Cargo.toml --release
cp "${CARGO_TARGET_DIR:-/tmp/vortex-base/benchmarks/core-deps-bench/target}"/release/core_deps /tmp/gh_scratch/core-deps-bench/base/
git worktree remove --force /tmp/vortex-base

# 3. Run order-rotated, per-benchmark interleaved epochs (6 x 300ms) and compare
for tag in base pr; do
  /tmp/gh_scratch/core-deps-bench/"$tag"/core_deps -bench 'StatAllIter' --exact -benchtime 1x -count 1 -cpu 1 -benchmem | grep -E '^(goos|goarch|pkg|cpu):' > "$tag.txt"
done

for b in \
  StatAllIter StatsMergeOrdered StatsMergeUnordered \
  AsStatBitsetBytes/n=0 AsStatBitsetBytes/n=3 AsStatBitsetBytes/n=9 \
  AlignedChunkSlices/chunks=8 AlignedChunkSlices/chunks=16 AlignedChunkSlices/chunks=64 \
  SampleAlignedChunks/chunks=8 SampleAlignedChunks/chunks=16 \
  SampledCompress/len=65536 SampledCompress/len=1048576 \
  StringDictProbe/kind=unique StringDictProbe/kind=repeated \
  HyperLogLogInsert/len=16 HyperLogLogInsert/len=64 HyperLogLogInsert/len=256 \
  HyperLogLogInsert/len=1024 HyperLogLogInsert/len=4096 HyperLogLogInsert/len=65536 \
  BitpackCompare/type=i8/width=1 BitpackCompare/type=i16/width=1 \
  BitpackCompare/type=u8/width=1 BitpackCompare/type=u16/width=1; do
  for epoch in $(seq 0 5); do
    if (( epoch % 2 == 0 )); then order=(base pr); else order=(pr base); fi
    for tag in "${order[@]}"; do
      /tmp/gh_scratch/core-deps-bench/"$tag"/core_deps -bench "$b" --exact -benchtime 300ms -count 1 -cpu 1 -benchmem | grep '^Benchmark' >> "$tag.txt"
    done
  done
done

benchstat base.txt pr.txt
```
