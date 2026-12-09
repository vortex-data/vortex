# Time Series in Vortex — Reproducible Benchmarks

This directory reproduces all compression, end-to-end filtered aggregation, and pure in-memory
encoding `SUM` benchmarks from the *Compressing Time Series in Vortex* experiments.

## Prerequisites

- Rust toolchain (see repository root `rust-toolchain.toml`)
- Python 3.10+ with `pyarrow`, `duckdb`, `pandas`, `numpy` (and `tsfile` for Apache TsFile)
- Go 1.23+ (for Prometheus TSDB, InfluxDB TSM1, and VictoriaMetrics comparisons)

## 1. Download & Prepare Datasets

```bash
python3 benchmarks/time-series-blog/scripts/prepare_data.py \
  --out-dir benchmarks/time-series-blog/data
```

This prepares four sorted `(series, timestamp_ms)` datasets (both `.csv` and ZSTD-3 `.parquet`):

- `air_quality`: UCI Beijing Multi-Site Air Quality (383,585 rows × 11 sensors)
- `crypto_1s`: Binance 1-second klines (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, Nov 1–3, 2024; 777,600 rows)
- `taxi_ts`: NYC TLC Yellow Taxi Nov 2023 (500,000 rows, irregular event timestamps)
- `devops_tsbs`: Deterministic TSBS-style host counters & gauges (50 hosts × 10s; 500,000 rows, seed 42)

## 2. Compress All Datasets (Vortex `btrblocks`, `btrblocks + ChunkDelta`, `compact`)

```bash
DATA_DIR=benchmarks/time-series-blog/data \
OUT_DIR=benchmarks/time-series-blog/out \
cargo run --release --manifest-path benchmarks/time-series-blog/rust/Cargo.toml --bin compress_bench
```

*(To also include `ChunkDelta → ZigZag → Pow2Bin` pure LWC, cherry-pick `fastlanes.chunk_delta` onto PR `#13034` / `ji/pivco-all-wins`.)*

## 3. Pure In-Memory 64k-Chunk `SUM` Benchmark (`100%` & `1%`)

### Vortex + Parquet (`ZSTD-3` & `UNCOMPRESSED`)

```bash
OUT_DIR=benchmarks/time-series-blog/out \
cargo run --release --manifest-path benchmarks/time-series-blog/rust/Cargo.toml --bin chunk_sum_bench
```

### Prometheus `XORChunk`, InfluxDB `TSM1`, VictoriaMetrics

```bash
DATA_DIR=$(pwd)/benchmarks/time-series-blog/data
(cd benchmarks/time-series-blog/go/prom && CGO_ENABLED=0 DATA_DIR=$DATA_DIR go run chunk_bench.go)
(cd benchmarks/time-series-blog/go/tsm  && CGO_ENABLED=0 DATA_DIR=$DATA_DIR go run chunk_bench.go)
(cd benchmarks/time-series-blog/go/vm   && CGO_ENABLED=0 DATA_DIR=$DATA_DIR go run chunk_bench.go)
```
