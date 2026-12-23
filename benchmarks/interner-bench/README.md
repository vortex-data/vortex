# interner-bench

Standalone, workspace-excluded [benchfmt.rs](https://github.com/bwplotka/benchfmt.rs) harness for benchmarking `vortex_session::registry::{CachedId, Id}` across commits with `benchstat`.

Kept in `workspace.exclude` (matching `wasm-test`) so the `benchfmt` git dependency stays out of the root `Cargo.lock` and `cargo-deny` graph.

## Binaries

- `interner_st`: single-threaded warm lookups (`n=300`, matching the ~301 `CachedId::new` statics in the workspace) and cold/warm batch interning using `CountingAlloc` wrapped around a thread-local live-byte tracker (`B/op`, `allocs/op`, and `retained-B/op`).
- `interner_mt`: multi-threaded warm lookups (`threads=1,2,4,8`) and a 99% hit / 1% unique write mix (`threads=2,4,8`) using `ProcessAlloc`. Reports inverse aggregate throughput (`ns/op = wall_time / total_ops`, matching Go's `testing.B.RunParallel`, lower is faster). The mixed case emits `B/write` and `allocs/write` because fractional `B/op` overrides truncate to integers.

## Reproducing the base vs. PR comparison

Because `INTERNER` is a process-global `LazyLock`, run each epoch in a fresh process. That resets the interner for `ColdIntern*`, `WarmIntern*`, and `IdMixedRead99Write1*`, and samples a fresh random `DefaultHashBuilder` seed on every warm epoch.

Seed `benchmarks/interner-bench/Cargo.lock` from each commit's root `Cargo.lock` before building so `lasso`, `dashmap`, `hashbrown`, and `parking_lot` stay pinned to the exact workspace versions:

```bash
# 1. Build PR binaries (from this branch)
mkdir -p /tmp/pr-bench
cp Cargo.lock benchmarks/interner-bench/Cargo.lock
cargo build --manifest-path benchmarks/interner-bench/Cargo.toml --release
cp "${CARGO_TARGET_DIR:-benchmarks/interner-bench/target}"/release/interner_{st,mt} /tmp/pr-bench/

# 2. Build base binaries against a detached worktree at the parent commit (e.g. 36207014d)
mkdir -p /tmp/base-bench
git worktree add --detach /tmp/vortex-base 36207014de85aebe6ea7c4e78418654806a43f27
cp -r benchmarks/interner-bench /tmp/vortex-base/benchmarks/interner-bench
cp /tmp/vortex-base/Cargo.lock /tmp/vortex-base/benchmarks/interner-bench/Cargo.lock
cargo build --manifest-path /tmp/vortex-base/benchmarks/interner-bench/Cargo.toml --release
cp "${CARGO_TARGET_DIR:-/tmp/vortex-base/benchmarks/interner-bench/target}"/release/interner_{st,mt} /tmp/base-bench/
git worktree remove --force /tmp/vortex-base

# 3. Run interleaved epochs (6 x 500ms warm, 10 x 1x cold/mixed) and compare
/tmp/base-bench/interner_st -bench 'CachedIdDeref' --exact -benchtime 1x -count 1 -cpu 1 -benchmem | grep -E '^(goos|goarch|pkg|cpu):' > old.txt
/tmp/pr-bench/interner_st   -bench 'CachedIdDeref' --exact -benchtime 1x -count 1 -cpu 1 -benchmem | grep -E '^(goos|goarch|pkg|cpu):' > new.txt

for b in CachedIdDeref IdNewHit/n=300 IdNewStaticHit/n=300 IdAsStr/n=300; do
  for _ in $(seq 1 6); do
    /tmp/base-bench/interner_st -bench "$b" --exact -benchtime 500ms -count 1 -cpu 1 -benchmem | grep '^Benchmark' >> old.txt
    /tmp/pr-bench/interner_st   -bench "$b" --exact -benchtime 500ms -count 1 -cpu 1 -benchmem | grep '^Benchmark' >> new.txt
  done
done

for b in ColdInternStatic/n=1 ColdInternStatic/n=300 ColdInternDynamic/n=300 ColdInternDynamic/n=4096 WarmInternDynamic/n=4096; do
  for _ in $(seq 1 10); do
    /tmp/base-bench/interner_st -bench "$b" --exact -benchtime 1x -count 1 -cpu 1 -benchmem | grep '^Benchmark' >> old.txt
    /tmp/pr-bench/interner_st   -bench "$b" --exact -benchtime 1x -count 1 -cpu 1 -benchmem | grep '^Benchmark' >> new.txt
  done
done

for t in 1 2 4 8; do
  for b in "IdNewHitParallel/threads=$t" "IdAsStrParallel/threads=$t"; do
    for _ in $(seq 1 6); do
      /tmp/base-bench/interner_mt -bench "$b" --exact -benchtime 500ms -count 1 -cpu "$t" -benchmem | grep '^Benchmark' >> old.txt
      /tmp/pr-bench/interner_mt   -bench "$b" --exact -benchtime 500ms -count 1 -cpu "$t" -benchmem | grep '^Benchmark' >> new.txt
    done
  done
done

for t in 2 4 8; do
  for _ in $(seq 1 10); do
    /tmp/base-bench/interner_mt -bench "IdMixedRead99Write1/threads=$t" --exact -benchtime 1x -count 1 -cpu "$t" | grep '^Benchmark' >> old.txt
    /tmp/pr-bench/interner_mt   -bench "IdMixedRead99Write1/threads=$t" --exact -benchtime 1x -count 1 -cpu "$t" | grep '^Benchmark' >> new.txt
  done
done

benchstat old.txt new.txt
```
