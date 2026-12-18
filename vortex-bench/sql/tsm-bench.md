<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# TSM-Bench sensor queries

[TSM-Bench](https://github.com/eXascaleInfolab/TSM-Bench) augments Swiss water temperature
and level readings to produce the `d1` time series. Ten stations report 100 sensors every
ten seconds for 60 days, giving 5,184,000 rows ordered by station and time.

The [seven offline queries](tsm-bench.sql) measure selection, filtering, aggregation, hourly
downsampling, interpolation, a row-wise average and correlation (Q0–Q6 in the runner).
They use the first seeded station and sensors. The original window starts before the first
reading, so the queries advance it one day to cover a full 24 hours. The interpolation query
uses the midpoint between adjacent readings to produce a five-second grid on both engines.

```sh
cargo run --release -p vortex-bench --bin data-gen -- tsm-bench --formats parquet,vortex
```

The first run downloads 15 Parquet shards from the same public R2 bucket as ClickBench.
They contain the [upstream d1 readings](https://github.com/eXascaleInfolab/TSM-Bench/tree/58f7f6a5319aa746bf4d45586d22d19156e9f00e/datasets/d1_splits)
in station and time order, with microsecond timestamps and 100 double-precision sensor columns.
The shards use Zstd level 3 and preserve the 43 row groups of the original Parquet conversion.

`data-gen` reuses files in `vortex-bench/data/tsm-bench/d1/v1/parquet/` and converts them
to Vortex with the current writer. CI runs both formats in DataFusion and DuckDB on
`develop` and in the `pr-full` and `pr-all` presets.
