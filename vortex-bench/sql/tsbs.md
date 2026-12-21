<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# TSBS CPU time series

The [Time Series Benchmark Suite](https://github.com/timescale/tsbs) simulates 4,000 hosts
reporting every ten seconds from 2016-01-01 through 2016-01-03 UTC (103,680,000 rows).
Rows are ordered by time with hosts interleaved. Each row in `cpu` has a timestamp, ten string
tags including the hostname and region, and ten double-precision CPU metrics.

`data-gen` runs the pinned upstream `cpu-only` generator with seed 123, streams its TimescaleDB
output into Parquet, then uses the shared converters. The first generation requires Go on
`PATH` and access to the Go module proxy. CI caches the base Parquet file.

```bash
cargo run --release --bin data-gen -- tsbs --formats parquet,vortex
vx-bench run tsbs --engine datafusion,duckdb --format parquet,vortex
```

## Queries

[`tsbs.sql`](./tsbs.sql) holds one query of each of the 15 DevOps query types, in this order:

| Query type | What it does |
|---|---|
| `single-groupby-1-1-1` | Max of 1 metric for 1 host, per minute, over 1 hour |
| `single-groupby-1-1-12` | Max of 1 metric for 1 host, per minute, over 12 hours |
| `single-groupby-1-8-1` | Max of 1 metric for 8 hosts, per minute, over 1 hour |
| `single-groupby-5-1-1` | Max of 5 metrics for 1 host, per minute, over 1 hour |
| `single-groupby-5-1-12` | Max of 5 metrics for 1 host, per minute, over 12 hours |
| `single-groupby-5-8-1` | Max of 5 metrics for 8 hosts, per minute, over 1 hour |
| `cpu-max-all-1` | Max of all metrics for 1 host, per hour, over 8 hours |
| `cpu-max-all-8` | Max of all metrics for 8 hosts, per hour, over 8 hours |
| `double-groupby-1` | Mean of 1 metric per host and hour, over 12 hours |
| `double-groupby-5` | Mean of 5 metrics per host and hour, over 12 hours |
| `double-groupby-all` | Mean of all metrics per host and hour, over 12 hours |
| `high-cpu-all` | All readings above a threshold, all hosts, over 12 hours |
| `high-cpu-1` | All readings above a threshold, 1 host, over 12 hours |
| `lastpoint` | The last reading for each host |
| `groupby-orderby-limit` | The last 5 per-minute maxima before a point in time |

The queries use fixed parameters from `tsbs_generate_queries` with the same seed and
configuration. Both engines can run the TimescaleDB queries with `date_trunc` for minute and
hour buckets and UTC timestamp literals. For `lastpoint`, we join each host's maximum timestamp
back to its reading. Each host emits exactly one row per timestamp, so this avoids sorting the
full table and returns the same readings as `DISTINCT ON`.
