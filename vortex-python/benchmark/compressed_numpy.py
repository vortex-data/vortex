#  SPDX-License-Identifier: Apache-2.0
#  SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Compare NumPy code on decompressed arrays with the same code on ``vortex.numpy`` arrays.

Run with a directory holding two public datasets:

- ``hits_0.parquet``: https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_0.parquet
- ``yellow_2023-01.parquet``: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet

    uv run --all-packages python vortex-python/benchmark/compressed_numpy.py <data-dir>

Each line reports the best of seven runs of plain NumPy on the in-memory decompressed array, the
same code on the compressed array, and decompressing the compressed array before running NumPy.
"""

import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

import vortex.numpy as vnp

D = sys.argv[1]


def best(fn, setup=lambda: (), repeat=7):
    """Minimum time of fn(*setup()) over `repeat` runs; setup is not timed."""
    fn(*setup())
    times = []
    for _ in range(repeat):
        args = setup()
        t = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t)
    return min(times)


def same(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.allclose(a.astype(float), b.astype(float), equal_nan=True, rtol=1e-9)
    return np.array_equal(a, b)


def load(path, cols):
    t = pq.read_table(path, columns=cols)
    out = {}
    for c in cols:
        col = t[c].combine_chunks()
        if str(col.type) == "binary":
            col = col.cast("string")
        compressed = vnp.array(col)
        # Keep the pristine compressed array (with only the statistics the compressor stored, as a
        # file would) so that every timed run starts without results cached by earlier runs.
        out[c] = (col.to_numpy(zero_copy_only=False), compressed, pickle.dumps(compressed.vortex))
    return out


rows = []


def case(name, cols, data, fn):
    np_args = [data[c][0] for c in cols]
    vx_args = [data[c][1] for c in cols]
    fresh = lambda: [vnp.ndarray(pickle.loads(data[c][2])) for c in cols]  # noqa: E731
    expected = fn(*np_args)
    got = fn(*vx_args)
    if isinstance(got, vnp.ndarray):
        got = got.to_numpy()
    ok = same(got, expected)
    t_np = best(lambda: fn(*np_args))

    def run_vx(*args):
        r = fn(*args)
        return r.to_numpy() if isinstance(r, vnp.ndarray) else r

    t_vx = best(run_vx, fresh)
    t_dec = best(lambda *args: fn(*[a.to_numpy() for a in args]), fresh)
    enc = ",".join(a.encoding.removeprefix("vortex.").removeprefix("fastlanes.") for a in vx_args)
    raw = sum(a.nbytes for a in np_args if a.dtype != object)
    comp = sum(a.nbytes for a in vx_args)
    rows.append((name, enc, raw, comp, t_np, t_vx, t_dec, ok))
    print(
        f"{name:52s} {enc:22s} ratio={raw / comp if raw else float('nan'):6.1f}x  "
        f"numpy={t_np * 1e3:8.3f}ms  vortex={t_vx * 1e3:8.3f}ms  decompress+numpy={t_dec * 1e3:8.3f}ms  "
        f"speedup={t_np / t_vx:6.1f}x  vs_decompress={t_dec / t_vx:6.1f}x  {'OK' if ok else 'MISMATCH'}",
        flush=True,
    )


H = load(D + "/hits_0.parquet", ["CounterID", "AdvEngineID", "IsMobile", "OS", "UserAgent", "RegionID", "CodeVersion",
                                  "ResolutionWidth", "SearchPhrase", "MobilePhoneModel", "EventTime", "TraficSourceID", "JavaEnable", "ClientTimeZone"])
print("== ClickBench hits (1M rows)")
case("count(AdvEngineID != 0)                [CB Q2]", ["AdvEngineID"], H, lambda x: np.count_nonzero(x != 0))
case("sum(AdvEngineID)                       [CB Q3]", ["AdvEngineID"], H, lambda x: np.sum(x))
case("min/max EventTime", ["EventTime"], H, lambda x: (np.min(x), np.max(x)))
case("count(CounterID == 62)", ["CounterID"], H, lambda x: np.count_nonzero(x == 62))
case("count(CodeVersion > 0)", ["CodeVersion"], H, lambda x: np.count_nonzero(x > 0))
case("sum(CodeVersion * 2 + 1)", ["CodeVersion"], H, lambda x: np.sum(x * 2 + 1))
case("count(IsMobile == 1)", ["IsMobile"], H, lambda x: np.count_nonzero(x == 1))
case("count(OS == 2)", ["OS"], H, lambda x: np.count_nonzero(x == 2))
case("count(RegionID == 229)", ["RegionID"], H, lambda x: np.count_nonzero(x == 229))
case("count(TraficSourceID == 2)", ["TraficSourceID"], H, lambda x: np.count_nonzero(x == 2))
case("ResolutionWidth[UserAgent == 7]", ["ResolutionWidth", "UserAgent"], H, lambda r, u: r[u == 7])
case("sum(ResolutionWidth[IsMobile == 1])", ["ResolutionWidth", "IsMobile"], H, lambda r, m: np.sum(r[m == 1]))
case("count(SearchPhrase != '')              [CB Q6]", ["SearchPhrase"], H, lambda x: np.count_nonzero(x != ""))
case("count(MobilePhoneModel != '')", ["MobilePhoneModel"], H, lambda x: np.count_nonzero(x != ""))
case("SearchPhrase[SearchPhrase != '']", ["SearchPhrase"], H, lambda x: x[x != ""])
case("ClientTimeZone + 1  (materialize)", ["ClientTimeZone"], H, lambda x: x + 1)

T = load(D + "/yellow_2023-01.parquet", ["VendorID", "payment_type", "PULocationID", "mta_tax", "improvement_surcharge",
                                         "fare_amount", "trip_distance", "tolls_amount", "extra", "store_and_fwd_flag"])
print("== NYC Yellow Taxi Jan 2023 (3.07M rows)")
case("count(payment_type == 1)", ["payment_type"], T, lambda x: np.count_nonzero(x == 1))
case("count(VendorID == 2)", ["VendorID"], T, lambda x: np.count_nonzero(x == 2))
case("count(PULocationID == 132)", ["PULocationID"], T, lambda x: np.count_nonzero(x == 132))
case("sum(mta_tax)", ["mta_tax"], T, lambda x: np.sum(x))
case("count(improvement_surcharge > 0.5)", ["improvement_surcharge"], T, lambda x: np.count_nonzero(x > 0.5))
case("count(extra > 1)", ["extra"], T, lambda x: np.count_nonzero(x > 1))
case("count(tolls_amount > 0)", ["tolls_amount"], T, lambda x: np.count_nonzero(x > 0))
case("count(fare_amount > 50)", ["fare_amount"], T, lambda x: np.count_nonzero(x > 50))
case("min/max trip_distance", ["trip_distance"], T, lambda x: (np.min(x), np.max(x)))
case("fare_amount[payment_type == 2]", ["fare_amount", "payment_type"], T, lambda f, p: f[p == 2])
case("count(store_and_fwd_flag == 'Y')", ["store_and_fwd_flag"], T, lambda x: np.count_nonzero(x == "Y"))
case("fare_amount * 1.1  (materialize)", ["fare_amount"], T, lambda x: x * 1.1)
