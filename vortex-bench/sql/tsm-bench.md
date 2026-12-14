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

The [loader](../src/tsmbench.rs) downloads the [pinned archive parts](https://github.com/eXascaleInfolab/TSM-Bench/tree/58f7f6a5319aa746bf4d45586d22d19156e9f00e/datasets/d1_splits)
and streams the CSV into `vortex-bench/data/tsm-bench/parquet/d1.parquet`. Subsequent
runs can convert the cached Parquet to other formats without the archive. CI runs the
queries on Parquet and Vortex in DataFusion and DuckDB on `develop` and in the `pr-full`
and `pr-all` presets.
