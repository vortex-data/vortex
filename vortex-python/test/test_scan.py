# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import math
import os

import pyarrow as pa
import pytest

import vortex as vx
import vortex.expr as ve
from vortex.scan import RepeatedScan


def record(x: int, columns: list[str] | set[str] | None = None) -> dict[str, int | str | float]:
    return {
        k: v
        for k, v in {"index": x, "string": str(x), "bool": x % 2 == 0, "float": math.sqrt(x)}.items()
        if columns is None or k in columns
    }


@pytest.fixture(scope="session")
def vxscan(vxfile: vx.VortexFile) -> vx.RepeatedScan:
    return vxfile.to_repeated_scan()


@pytest.fixture(scope="session")
def vxfile(tmpdir_factory) -> vx.VortexFile:
    fname = tmpdir_factory.mktemp("data") / "foo.vortex"

    if not os.path.exists(fname):
        a = pa.array([record(x) for x in range(1_000)])
        arr = vx.compress(vx.array(a))
        vx.io.write(arr, str(fname))
    return vx.open(str(fname))


def test_execute(vxscan: RepeatedScan) -> None:
    rows = [row for batch in vxscan.execute() for row in batch.to_pylist()]
    assert rows == [record(x) for x in range(1_000)]


def test_execute_row_range(vxscan: RepeatedScan) -> None:
    rows = [row for batch in vxscan.execute(row_range=(10, 20)) for row in batch.to_pylist()]
    assert rows == [record(x) for x in range(10, 20)]


def test_execute_indices(vxfile: vx.VortexFile, vxscan: RepeatedScan) -> None:
    for idx in [[0, 10, 999], [5, 500], []]:
        arr = vx.array(pa.array(idx, type=pa.uint64()))
        rows = [row for batch in vxscan.execute(indices=arr) for row in batch.to_pylist()]
        assert rows == [record(x) for x in idx]

    ranged = vxscan.execute(row_range=(10, 30), indices=vx.array([5, 12, 25, 40])).read_all().to_pylist()
    assert ranged == [record(12), record(25)]

    preselected = vxfile.to_repeated_scan(indices=vx.array([1, 5, 10, 20]))
    intersected = preselected.execute(indices=vx.array([5, 15, 20])).read_all().to_pylist()
    assert intersected == [record(5), record(20)]


def test_scalar_at(vxscan: RepeatedScan) -> None:
    scalar = vxscan.scalar_at(10)
    assert scalar.as_py() == {
        "index": 10,
        "string": "10",
        "bool": True,
        "float": math.sqrt(10),
    }


def test_scan_with_cast(vxfile: vx.VortexFile) -> None:
    actual = vxfile.scan(expr=ve.cast(ve.column("index"), vx.int_(16)) == ve.literal(vx.int_(16), 1)).read_all()
    expected = pa.array(
        [{"index": 1, "string": pa.scalar("1", pa.string_view()), "bool": False, "float": math.sqrt(1)}]
    )
    assert actual.to_arrow_array(combine_chunks=True) == expected


def test_scanner_property_projected(vxfile: vx.VortexFile) -> None:
    assert vxfile.to_dataset().scanner(columns=["bool"]).projected_schema == pa.schema([("bool", pa.bool_())])


def test_scanner_property_dataset_schema(vxfile: vx.VortexFile) -> None:
    assert vxfile.to_dataset().scanner().dataset_schema == pa.schema(
        [("index", pa.int64()), ("string", pa.string_view()), ("bool", pa.bool_()), ("float", pa.float64())]
    )
