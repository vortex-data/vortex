<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# Prometheus time-series queries (Westermo)

The [Westermo test system performance data set](https://github.com/westermo/test-system-performance-dataset)
by P E Strandberg and Y Marklund (2023) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Westermo collected node_exporter metrics every 30 seconds for a month from 19 servers
that run nightly tests. Each server recorded 22 or 23 metrics covering load averages,
memory, CPU, disk, fork, interrupt and context-switch rates, temperature, and a heartbeat.
Three servers have no `sys-thermal` metric.

The [Parquet snapshot](https://pub-3ba949c0f0354ac18db1f0f14f0a2c52.r2.dev/westermo/v1/samples.parquet)
uses the [upstream CSVs](https://github.com/westermo/test-system-performance-dataset/tree/47e0ccdc10c30e86327d6eb828ed48d164469fd4/data).
The [converter](https://github.com/vortex-data/vortex/tree/4a2c7bc20e13efa57f513f7952643f2501232a34/vortex-bench/src/westermo)
reshaped them into the Prometheus layout.

- One row per sample, with columns `labels`, `ts` and `value`.
- `labels` is a struct of dictionary-encoded strings: `__name__`, `instance` and `job`.
  Metric names have `-` replaced by `_`, `instance` is the file stem such as `system-7`, and
  `job` is `node`.
- `ts` is int64 milliseconds counted from the start of collection, the type Prometheus uses
  for sample timestamps. The source records offsets, not wall-clock times.
- Rows are sorted by label set and then by time, the order of a compacted Prometheus block.
  Missed scrapes stay missing, so the timestamp column has real gaps.

The file contains 37,480,534 samples across 434 series. It uses Zstd level 3 and
up to 122,880 rows per row group. Its [SHA-256](https://pub-3ba949c0f0354ac18db1f0f14f0a2c52.r2.dev/westermo/v1/README.txt) is
`9f6f63828ae277be794657dccfbefa113cb962b17d6f3140c60f4fc03f031072`.

The queries in [`westermo.sql`](./westermo.sql), numbered from Q0 in file order, model
PromQL workloads and Prometheus metadata APIs. They cover single-series range reads, label
filters, vector matching, recent samples and lookups of label values, metric names and series.
Time buckets aggregate every sample in the interval, including the start and excluding the end.
This differs from evaluating an instant vector at each PromQL step.

Every query runs unchanged on DataFusion and DuckDB. Buckets use integer arithmetic on `ts`,
and regexes are anchored because DuckDB's `~` matches the whole string. The harness lives in
[`src/westermo`](../src/westermo).

The source values were exported from Grafana, so counters such as CPU seconds arrive already
converted to rates. The suite therefore has no `rate()` queries over raw counters.

## CI coverage

The `develop` matrix records a baseline for all 15 queries on DataFusion and DuckDB over
Parquet and Vortex. Both `action/bench-sql-extended` and `action/bench-all` run the same targets.
For a targeted run, select the `pr-full` preset and `westermo` in PR SQL Benchmarks.

## Running locally

The SQL and CPU compression benchmarks share the same input. The first run downloads
the Parquet file from the public R2 bucket used by TSM-Bench. Subsequent runs reuse
`vortex-bench/data/westermo/v1/parquet/samples.parquet`. Each fresh CI runner converts
that file to Vortex with the writer under test.

```bash
cargo run --release -p vortex-bench --bin data-gen -- westermo --formats parquet,vortex
uv run --project benchmarks/bench-orchestrator vx-bench run westermo -e datafusion,duckdb -f parquet,vortex
cargo run --release -p compress-bench -- --datasets '^westermo$'
```

For SQL, `--opt remote-data-dir=...` selects an existing dataset and skips the download.
Publish future snapshots under a new version directory so cached files stay reproducible.
