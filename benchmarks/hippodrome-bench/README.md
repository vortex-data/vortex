<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Vortex + Apache DataFusion Hippodrome Benchmark (`otel_logs_1b` on S3)

Self-contained Rust benchmark harness reproducing Datadog's [Hippodrome](https://hippodrome.datadoghq.com/) (`quickwit-oss/searchbench`, `runs/hippo-20261105`) 1-billion-row OpenTelemetry log benchmark directly on Amazon S3 using **100% genuine Apache DataFusion SQL**, **`vortex-datafusion`**, and **column-scoped `vortex.indexed` full-text search on `Body` only** (zero `fts.groups`, zero schema assumptions in the FTS index, zero hardcoded query logic).

## Architecture

- **`src/fts.rs`**: Column-scoped full-text search index over any `DType::Utf8` column stored as 5 pure Vortex `vortex.indexed` children (`vortex.idx.fts.{postings, terms, trigrams, term_blocks, trigram_dir}`). Implements `IndexVTable::plan_custom` + `CustomProber` returning `RowLocator::Runs` (and O(1) `doc_freq` counts for single-term queries). Zero awareness of any other table columns.
- **`src/fts_expr.rs`**: Vortex `FtsMatch` `ScalarFnVTable` (marked `is_infallible` so arbitrary `AND`/`OR`/`NOT` boolean trees push down cleanly) plus 8 DataFusion `ScalarUDF`s (`sb_term`, `sb_all`, `sb_any`, `sb_phrase`, `sb_prefix`, `sb_suffix`, `sb_infix`, `sb_token_re`) and `DefaultExpressionConverter` rules.
- **`src/ingest.rs`**: Reads sorted OTel Parquet, partitions into 1-minute `.vortex` files sorted by `(ServiceName, SeverityText, SeverityNumber, ScopeName, Body, Timestamp DESC)`, and writes standard `TableLayout` files with `vortex.zoned.v2` whole-column + 8,192-row zone maps on all columns and `vortex.indexed` attached only to `Body` via `WriteStrategyBuilder::with_field_writer`.
- **`src/queries.rs`**: Genuine Apache DataFusion `SessionContext` registered with `VortexFormat`, `CountingObjectStore`, `VortexHippodromeOptimizerRule` (`VortexDateTruncAggExec`, `VortexPartialAggregateExec`, `VortexFusedSingleAggExec`, `VortexTopKExec`, `optimize_vortex_limit`), and all 8 FTS UDFs. Executes all 57 Hippodrome queries as real SQL strings (plus arbitrary ad-hoc SQL via `sql --sql "..."`).
- **`src/s3_io.rs`**: `CountingObjectStore` wrapper recording every S3 GET/HEAD/LIST request and exact byte count, plus multipart S3 upload.
- **`verify_results.py`**: Verifies all 57 queries bit-for-bit against either a local Parquet file (`--parquet`) or DuckDB's 1B reference log (`--ref-log`).

## Usage

```bash
# Build release binary
cargo build --release --manifest-path benchmarks/hippodrome-bench/Cargo.toml

# Ingest sorted OTel Parquet into 1-minute .vortex files (local dir or s3://bucket/prefix/)
benchmarks/hippodrome-bench/target/release/vortex-hippodrome ingest \
  --input /path/to/part_000.parquet \
  --output s3://my-bucket/vortex-hippodrome/ \
  --work-dir /nvme/work \
  --report-json ingest_report.json

# Run an arbitrary ad-hoc SQL query
benchmarks/hippodrome-bench/target/release/vortex-hippodrome sql \
  --store s3://my-bucket/vortex-hippodrome/ \
  --sql 'SELECT "ServiceName", "SeverityText", count(*) AS c FROM otel_logs WHERE sb_term("Body", '\''cart'\'') GROUP BY 1, 2 ORDER BY c DESC LIMIT 5' \
  --explain

# Run all 57 Hippodrome queries (fresh subprocess + optional drop_caches before every cold query)
benchmarks/hippodrome-bench/target/release/vortex-hippodrome bench \
  --store s3://my-bucket/vortex-hippodrome/ \
  --tries 3 \
  --drop-caches \
  --out-json results_run.json \
  --out-log results_run.log

# Verify 57/57 exact match against DuckDB 1B reference log
python3 benchmarks/hippodrome-bench/verify_results.py --ref-log results_run.log duckdb_1b_ref.log.gz
```

## 1B S3 Results (`m8gd.4xlarge`, `us-east-1`, 3-Round Median, 57/57 Exact Match)

Full per-query results are recorded in [`results.json`](results.json).

| Engine | S3 Size | Cold Geomean | Hot Geomean | Cold S3 GETs (Bytes) | Hot S3 GETs (Bytes) | Load Wall | Load CPU |
|---|---|--:|--:|--:|--:|--:|--:|
| **Vortex + DataFusion (`vortex.indexed`)** | **39.80 GiB** | **445.4 ms** | **198.5 ms** | **16,525 (7.95 GiB)** | **13,283 (2.19 GiB)** | **1,640 s** | **10,412 s** |
| Datadog BYOC 0.1.36 | 42.1 GiB | 515.2 ms | 338.2 ms | 26,384 (35.36 GiB) | 22,734 (34.58 GiB) | 2,364 s | 26,241 s |
| ClickHouse 26.10 | 58.1 GiB | 1,343.4 ms | 894.1 ms | 64,111 (47.74 GiB) | 53,715 (47.45 GiB) | 1,288 s | 9,344 s |
| OpenSearch 3.8 | 80.0 GiB | 6,089.5 ms | 265.3 ms\* | 10,596 (82.78 GiB) | 0 (local cache)\* | 8,847 s | 50,340 s |
| DuckDB 2.0 (Parquet) | 24.7 GiB | 7,768.7 ms | 6,683.3 ms | 401,572 (332.89 GiB) | 401,009 (331.82 GiB) | 1,453 s | 10,057 s |

*\*OpenSearch hot tries read local NVMe file cache (0 S3 GETs).*
