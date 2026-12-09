# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Download and prepare the 4 time-series benchmark datasets (CSV + ZSTD-3 Parquet)."""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_outputs(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df = df.sort_values(["series", "timestamp_ms"], kind="mergesort").reset_index(drop=True)
    csv_path = out_dir / f"{name}.csv"
    pq_path = out_dir / f"{name}.parquet"
    df.to_csv(csv_path, index=False)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        pq_path,
        compression="zstd",
        compression_level=3,
        row_group_size=122_880,
    )
    print(f"Wrote {name}: {len(df):,} rows -> {pq_path.name} ({pq_path.stat().st_size:,} B)")


def prepare_air_quality(out_dir: Path) -> None:
    url = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
    print(f"Downloading {url} ...")
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    inner_name = [n for n in outer.namelist() if n.endswith(".zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    frames = []
    cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    for member in sorted(inner.namelist()):
        if not member.endswith(".csv"):
            continue
        df = pd.read_csv(inner.open(member))
        ts = pd.to_datetime(df[["year", "month", "day", "hour"]], utc=True)
        sub = pd.DataFrame(
            {
                "series": df["station"].astype(str),
                "timestamp_ms": (ts.astype("int64") // 10**6).astype("int64"),
            }
        )
        for c in cols:
            sub[c.lower().replace(".", "_")] = pd.to_numeric(df[c], errors="coerce")
        sub = sub.dropna().reset_index(drop=True)
        frames.append(sub)
    write_outputs(pd.concat(frames, ignore_index=True), out_dir, "air_quality")


def prepare_crypto_1s(out_dir: Path) -> None:
    frames = []
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        for day in ["2024-11-01", "2024-11-02", "2024-11-03"]:
            url = f"https://data.binance.vision/data/spot/daily/klines/{sym}/1s/{sym}-1s-{day}.zip"
            print(f"Downloading {url} ...")
            zf = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
            csv_name = zf.namelist()[0]
            raw = pd.read_csv(zf.open(csv_name), header=None)
            frames.append(
                pd.DataFrame(
                    {
                        "series": sym,
                        "timestamp_ms": raw[0].astype("int64"),
                        "open": raw[1].astype("float64"),
                        "high": raw[2].astype("float64"),
                        "low": raw[3].astype("float64"),
                        "close": raw[4].astype("float64"),
                        "volume": raw[5].astype("float64"),
                        "quote_volume": raw[7].astype("float64"),
                        "num_trades": raw[8].astype("int64"),
                    }
                )
            )
    write_outputs(pd.concat(frames, ignore_index=True), out_dir, "crypto_1s")


def prepare_taxi_ts(out_dir: Path) -> None:
    url = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-11.parquet"
    print(f"Downloading {url} ...")
    raw = pq.read_table(io.BytesIO(urllib.request.urlopen(url).read())).to_pandas().head(500_000)
    ts = pd.to_datetime(raw["tpep_pickup_datetime"], utc=True)
    df = pd.DataFrame(
        {
            "series": "zone_" + raw["PULocationID"].astype(str),
            "timestamp_ms": (ts.astype("int64") // 10**6).astype("int64"),
            "trip_distance": raw["trip_distance"].fillna(0.0).astype("float64"),
            "fare_amount": raw["fare_amount"].fillna(0.0).astype("float64"),
            "tip_amount": raw["tip_amount"].fillna(0.0).astype("float64"),
            "total_amount": raw["total_amount"].fillna(0.0).astype("float64"),
            "passenger_count": raw["passenger_count"].fillna(1.0).astype("float64"),
            "tolls_amount": raw["tolls_amount"].fillna(0.0).astype("float64"),
        }
    )
    write_outputs(df, out_dir, "taxi_ts")


def prepare_devops_tsbs(out_dir: Path) -> None:
    rng = np.random.default_rng(42)
    n_hosts, n_steps = 50, 10_000
    base_ts = 1_730_419_200_000
    frames = []
    for h in range(n_hosts):
        ts = base_ts + np.arange(n_steps, dtype=np.int64) * 10_000
        cpu_user = np.cumsum(rng.integers(50, 250, size=n_steps, dtype=np.int64)) + 770_000
        net_rx = np.cumsum(rng.integers(1_000, 50_000, size=n_steps, dtype=np.int64)) + 24_000_000
        disk_io = np.cumsum(rng.integers(0, 40, size=n_steps, dtype=np.int64)) + 66_000
        open_fds = np.clip(950 + np.cumsum(rng.integers(-3, 4, size=n_steps)), 200, 4096)
        mem_mb = np.clip(16_384 + np.cumsum(rng.integers(-4, 5, size=n_steps)), 8_192, 32_768)
        cpu_pct = np.round(np.clip(35.0 + np.cumsum(rng.normal(0.0, 0.8, size=n_steps)), 1.0, 99.9), 1)
        load1 = np.round(np.clip(1.5 + np.cumsum(rng.normal(0.0, 0.05, size=n_steps)), 0.05, 16.0), 2)
        lat_ms = np.round(np.clip(rng.lognormal(mean=2.3, sigma=0.35, size=n_steps), 0.5, 500.0), 1)
        frames.append(
            pd.DataFrame(
                {
                    "series": f"host_{h:03d}",
                    "timestamp_ms": ts,
                    "cpu_user_total": cpu_user,
                    "net_rx_bytes": net_rx,
                    "disk_io_total": disk_io,
                    "open_fds": open_fds.astype(np.int64),
                    "mem_used_mb": mem_mb.astype(np.int64),
                    "cpu_util_pct": cpu_pct,
                    "load_1m": load1,
                    "req_latency_ms": lat_ms,
                }
            )
        )
    write_outputs(pd.concat(frames, ignore_index=True), out_dir, "devops_tsbs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/time-series-blog/data"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prepare_air_quality(args.out_dir)
    prepare_crypto_1s(args.out_dir)
    prepare_taxi_ts(args.out_dir)
    prepare_devops_tsbs(args.out_dir)


if __name__ == "__main__":
    main()
