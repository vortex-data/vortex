# AgentLogsBench

[AgentLogsBench](https://velodb.github.io/agentlogsbench/) evaluates AI agent observability search
and analytics over a single `agent_observations` table with 22 fixed promoted columns plus one
dynamic `payload` Variant column. The suite consists of 20 SQL queries (`Q01`–`Q20`) in
[`datafusion.sql`](datafusion.sql) covering recent-event Top-K, trace point lookups, self-joins,
semi-structured `try_variant_get` filters/aggregations, and case-insensitive `ILIKE` full-text
search over `input` and `output`.

The benchmark harness and NDJSON-to-Parquet Variant converter live in
[`src/agentlogsbench`](../../src/agentlogsbench).

## Running locally

Generate NDJSON shards and `query_context.json` using the upstream
[velodb/agentlogsbench](https://github.com/velodb/agentlogsbench) parallel generator (optionally
sorted chronologically by `(event_time, trace_id, seq_no)` across shards, matching ClickHouse and
Doris sort-order fairness rules), then convert and benchmark:

```bash
cargo run --profile release_debug -p vortex-bench --bin data-gen -- agentlogsbench \
  --formats parquet,vortex,vortex-compact \
  --opt scale-factor=10m_sorted \
  --opt input-dir=/path/to/agentlogsbench-10m-sorted

cargo run --profile release_debug -p datafusion-bench -- agentlogsbench \
  --formats vortex,vortex-compact,parquet \
  --scan-v1 false \
  --iterations 5 \
  --opt scale-factor=10m_sorted \
  --opt input-dir=/path/to/agentlogsbench-10m-sorted
```

## Reference results (`m6i.8xlarge`, 32 vCPUs, 123 GiB RAM)

Measured on EC2 `m6i.8xlarge` (median of 5 runs, matching the leaderboard warm-median protocol):

### 10M rows (9,997,012 rows, 64 chronologically sorted shards, 10%-presence Variant shredding)

| Engine | On-disk size | 20-query SUM | GeoMean score | #1 wins |
| --- | ---: | ---: | ---: | ---: |
| **Vortex + DataFusion** | **4.84 GiB** | **2,061.9 ms** | **1.40×** | **15 / 20** |
| **Vortex-Compact + DF** | **3.15 GiB** | 6,275.3 ms | 2.95× | — |
| Apache Doris (inverted idx + bloom) | 5.03 GB | 4,269.0 ms | 3.17× | 4 / 20 |
| OpenSearch (Lucene) | ~18 GB | 4,924.0 ms | 4.74× | 1 / 20 |
| Elasticsearch (Lucene) | ~18 GB | 291,457.0 ms | 11.59× | 0 / 20 |
| Parquet + DataFusion (same sorted shards) | 3.50 GiB | 20,208.5 ms | 13.60× | 0 / 20 |
| ClickHouse (MergeTree + text idx) | ~5.5 GB | 19,793.0 ms | 28.75× | 0 / 20 |

### 1M progression (1,027,984 rows, 32 shards)

- **Baseline Vortex (unsorted)**: `1,355.8 ms` (Parquet: `2,196.3 ms`)
- **Engine optimizations only (unsorted)**: `574.9 ms` (`2.36×` faster than baseline, `3.82×` faster than Parquet)
- **+ Chronological `(event_time, trace_id, seq_no)` sharding & 10%-presence Variant shredding**: `403.4 ms` (`3.36×` faster than baseline, `5.48×` faster than sorted Parquet `2,209.5 ms`, `9.49×` faster than Doris `3,829.0 ms`)

## Follow-up optimization notes

On 10M rows, ~60% of Vortex + DataFusion's remaining `2,061.9 ms` total latency comes from four
queries (`Q19`: `713.7 ms`, `Q15`: `256.1 ms`, `Q13`: `248.8 ms`, `Q18`: `139.0 ms`), plus `Q05`
(`186.8 ms`). Recommended follow-ups in priority order:

1. **Fused multi-pattern `OnPair` `ILIKE` (`Or(Like(col, p1), Like(col, p2), ...)`):**
   - `Q13`, `Q14`, `Q15`, and `Q19` evaluate 3–6 `ILIKE` predicates combined with `OR` over the same
     `input` and `output` `OnPair` columns.
   - Today each predicate unpacks the 12-bit FastLanes `u16` codes and scans them separately.
   - Grouping same-column `OR`-chained `ILIKE` predicates into a single multi-pattern `OnPair`
     pass (unpacking `codes` once and checking a combined 4 KiB L1 `any_base[code]` bitmask across
     all patterns, then short-circuiting `input` before `output`) should cut `Q19` (`713.7 ms` →
     `~250 ms`) and `Q13`/`Q15` (`~250 ms` → `~100 ms`) with **zero disk overhead**.
2. **Extend `VortexPartialAggregateExec` for `SUM`, `AVG`, 3-key groups, and `COUNT(DISTINCT)`:**
   - Currently `Q02`, `Q06`, `Q09`, `Q10`, `Q12`, `Q18`, `Q19`, and `Q20` fall back to DataFusion's
     generic `AggregateExec`.
   - Supporting dictionary-code accumulation for `SUM`/`AVG` and streaming/run-length-aware
     `COUNT(DISTINCT trace_id)` (exploiting local `(event_time, trace_id)` clustering) directly
     targets `Q18` (`139.0 ms` vs Doris `127 ms`), `Q19`'s 8M-row aggregation, and `Q02`/`Q06`/`Q12`/`Q20`.
3. **Chunk-level token/bloom text skip index (for 100M+ scale):**
   - At 1M and 10M rows, compressed-domain `OnPair` `ILIKE` is already faster overall than engines
     with inverted indexes, with zero extra storage.
   - At 100M rows, full-scanning `input`/`output` codes scales linearly; a lightweight per-chunk
     token bloom filter or compact inverted skip index on `input`/`output` would keep selective
     phrase queries (`Q05`, `Q11`, `Q13`, `Q15`) sub-100ms against Doris's inverted index.
4. **Dict-values sparse `Like` pushdown (`vortex-functions/src/like/dict.rs`):**
   - When a prior filter reduces a chunk so `dict.values().len() > dict.codes().len()`, `Dict::like`
     currently declines and canonicalizes `Dict(OnPair)` before running `LikePattern`.
   - Taking only the referenced `OnPair` token runs (`values.take(codes)`) before running
     `OnPair::like` avoids decoding `OnPair` on filtered dictionary chunks.
5. **Investigate `Q04` self-`LEFT JOIN` dynamic filter pushdown & `ParquetVariant` point-take overhead:**
   - In `Q04`, DataFusion plans `HashJoinExec(mode=Partitioned)` even though the filtered `child`
     side has only ~6 rows; forcing `CollectLeft` + pushing `parent.observation_id IN (...)` into
     the probe scan would prune 63/64 files.
   - In `Q05` (`186.8 ms` on 10M), Phase 2 point-takes 50 rows of `payload` across many files
     because `ORDER BY latency_ms DESC` does not align with chronological `event_time` sharding;
     reducing per-file `ScanBuilder::prepare` (`ExpressionPackRule`) and `ParquetVariant::to_arrow`
     overhead for tiny 1–2 row takes will speed up arbitrary non-clustered Top-K queries over wide
     shredded Variants.
6. **`vortex-compact` text-search tradeoff:**
   - `vortex-compact` achieves `3.15 GiB` on 10M (smaller than Parquet's `3.50 GiB`) by choosing
     Zstd/Pivco over OnPair on `input`/`output`, which makes `ILIKE` queries 3–5× slower than
     default `vortex` (`6,275 ms` vs `2,062 ms`). Keeping `OnPair` (or Zstd-over-OnPair codes) for
     large text columns could preserve compact size while keeping compressed-domain `ILIKE`.
