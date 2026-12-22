# `vortex-cache-bench`

Standalone (workspace-excluded) [`benchfmt`](https://github.com/bwplotka/benchfmt.rs) microbenchmark and hit-rate harness comparing the cache backends in [#13610](https://github.com/vortex-data/vortex/pull/13610) without adding `moka` or `benchfmt` back to the root workspace:

- `moka`: `moka 0.12.16` configured identically to `36207014d` (`moka::sync::Cache` with default TinyLFU and `RandomState` for `MultiFileSession`; `moka::future::Cache` with `FxBuildHasher` and `backing_capacity()` weigher for `MokaSegmentCache`).
- `mutex`: frozen `WeightedCache` (single `parking_lot::Mutex`, intrusive LRU) from #13610 commit `5ef1313e7` (`src/legacy.rs`).
- `rwlock`: `parking_lot::RwLock<WeightedFifoCache>` using shared `read()` on `get` (FIFO eviction, no promotion on hit) and `write()` on `put`.
- `sharded`: live `vortex_utils::cache::ShardedWeightedCache` (16 cache-line-padded `parking_lot::RwLock` shards, CLOCK eviction, `Displaced<V>`, `Equivalent` `SegmentKeyRef`, `upsert_with`) from #13610 (`9b89b795b`).

`cache_st` uses `benchfmt::CountingAlloc` for single-threaded runs and includes `--hit-rate` for deterministic trace hit-rate checks. `cache_mt` runs persistent barrier-synchronized worker threads and uses `benchfmt::ProcessAlloc` (reporting inverse aggregate throughput `elapsed / total_ops` as `ns/op`, matching Go's `b.RunParallel`).

## Running

```bash
cd benchmarks/cache-bench
cargo build --release --bins

./target/release/cache_st --hit-rate

mkdir -p out
run_suite() {
  local mode="$1" bin="$2" cpu="$3" extra="$4"
  local orders=("moka mutex sharded" "mutex sharded moka" "sharded moka mutex" "moka sharded mutex" "mutex moka sharded" "sharded mutex moka")
  for e in 0 1 2 3 4 5; do
    for imp in ${orders[$e]}; do
      local target="out/${mode}_${imp}.txt"
      if [ "$e" -eq 0 ]; then
        "$bin" --impl "$imp" $extra -benchtime 250ms -count 1 -cpu "$cpu" -benchmem | grep -v '^PASS$' > "$target"
      else
        "$bin" --impl "$imp" $extra -benchtime 250ms -count 1 -cpu "$cpu" -benchmem | grep '^Benchmark' >> "$target"
      fi
    done
  done
  for imp in moka mutex sharded; do echo "PASS" >> "out/${mode}_${imp}.txt"; done
}

run_suite st ./target/release/cache_st 1 ""
run_suite mt ./target/release/cache_mt 8 "--threads 8"

benchstat -ignore impl out/st_moka.txt out/st_mutex.txt out/st_sharded.txt
benchstat -ignore impl out/mt_moka.txt out/mt_mutex.txt out/mt_sharded.txt
```
