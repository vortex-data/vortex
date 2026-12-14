<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# Prometheus time-series queries (Westermo)

A benchmark over real Prometheus metrics: the
[Westermo test system performance data set](https://github.com/westermo/test-system-performance-dataset)
by P E Strandberg and Y Marklund, licensed CC BY 4.0. Nineteen servers that drive nightly
testing at Westermo were scraped with node_exporter every 30 seconds for a month. The data set
has 19 CSV files with 22 or 23 metrics each: load averages, memory, CPU, disk, fork, interrupt
and context-switch rates, temperature, and a heartbeat. Three servers have no `sys-thermal`
metric.

The harness downloads the CSVs pinned to upstream commit `47e0ccdc`, then converts them to
Prometheus layout:

- One row per sample, with columns `labels`, `ts` and `value`.
- `labels` is a struct of dictionary-encoded strings: `__name__`, `instance` and `job`.
  Metric names have `-` replaced by `_`, `instance` is the file stem such as `system-7`, and
  `job` is `node`.
- `ts` is int64 milliseconds counted from the start of collection, the type Prometheus uses
  for sample timestamps. The source records offsets, not wall-clock times.
- Rows are sorted by label set and then by time, the order of a compacted Prometheus block.
  Missed scrapes stay missing, so the timestamp column has real gaps.

That gives 434 series and about 37.5 million samples.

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

The standard `data-gen` binary downloads the CSVs and turns each metric on each system
into one Arrow batch. It writes Parquet with the same writer as TPC-H, then converts
Parquet to Vortex when requested. Run `data-gen` to prepare files or `vx-bench` to run
the suite.

```bash
cargo run --release -p vortex-bench --bin data-gen -- westermo --formats parquet,vortex
uv run --project benchmarks/bench-orchestrator vx-bench run westermo -e datafusion,duckdb -f parquet,vortex
```

Only the base Parquet file is shared through the CI data cache. Each fresh runner
converts it to Vortex using the code under test.

The default cache under `vortex-bench/data/westermo` regenerates files when the Parquet
layout changes. If you supply a custom `file://` directory with `--opt remote-data-dir=...`,
use a fresh directory when changing layouts. Existing files there are reused.
