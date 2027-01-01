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


def test_scalar_at(vxscan: RepeatedScan) -> None:
    scalar = vxscan.scalar_at(10)
    assert scalar.as_py() == {
        "index": 10,
        "string": "10",
        "bool": True,
        "float": math.sqrt(10),
    }


def test_to_repeated_scan_is_deprecated(vxfile: vx.VortexFile) -> None:
    with pytest.warns(DeprecationWarning, match="to_repeated_scan"):
        scan = vxfile.to_repeated_scan()
    rows = [row for batch in scan.execute(row_range=(5, 8)) for row in batch.to_pylist()]
    assert rows == [record(x) for x in range(5, 8)]


def test_scan_row_range(vxfile: vx.VortexFile) -> None:
    rows = [row for batch in vxfile.scan(row_range=(10, 20)) for row in batch.to_pylist()]
    assert rows == [record(x) for x in range(10, 20)]

    filtered = vxfile.scan(
        ["index", "bool"],
        expr=ve.column("bool"),
        row_range=(10, 20),
    ).read_all()
    assert filtered.to_pylist() == [record(x, {"index", "bool"}) for x in range(10, 20, 2)]

    empty = vxfile.scan(row_range=(20, 10)).read_all()
    assert len(empty) == 0

    with pytest.raises(RuntimeError):
        vxfile.scan(row_range=(0, len(vxfile) + 1))


def test_to_arrow_row_range(vxfile: vx.VortexFile) -> None:
    table = vxfile.to_arrow(
        ["index", "string"],
        expr=ve.column("index") >= 15,
        row_range=(10, 20),
    ).read_all()
    assert table.to_pylist() == [record(x, {"index", "string"}) for x in range(15, 20)]

    with pytest.raises(RuntimeError):
        vxfile.to_arrow(row_range=(len(vxfile) + 1, len(vxfile) + 2))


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


def test_scan_and_to_arrow_indices_intersect_row_range(vxfile: vx.VortexFile) -> None:
    indices = vx.array([0, 2, 4, 6, 8])
    expected = [2, 4]
    scan_rows = vxfile.scan(["index"], indices=indices, row_range=(2, 6)).read_all().to_arrow_table()
    assert scan_rows.column("index").to_pylist() == expected
    arrow_rows = vxfile.to_arrow(["index"], indices=indices, row_range=(2, 6)).read_all()
    assert arrow_rows.column("index").to_pylist() == expected


def test_batch_size_honored_with_indices_and_row_range(vxfile: vx.VortexFile) -> None:
    indices = vx.array(list(range(10)))
    scan_batches = list(vxfile.scan(["index"], indices=indices, row_range=(0, 6), batch_size=2))
    assert [len(b) for b in scan_batches] == [2, 2, 2]
    with pytest.warns(DeprecationWarning, match="to_repeated_scan"):
        repeated = vxfile.to_repeated_scan(["index"], indices=indices, batch_size=2)
    repeated_batches = list(repeated.execute(row_range=(0, 6)))
    assert [len(b) for b in repeated_batches] == [2, 2, 2]
