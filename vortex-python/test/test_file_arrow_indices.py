# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import vortex as vx
import vortex.expr as ve


@pytest.fixture
def indexed_file(tmp_path: Path) -> tuple[vx.VortexFile, pa.Table]:
    table = pa.table(
        {
            "id": list(range(9)),
            "payload": ["first", None, "long string with 数据", "", "four", "five", None, "seven", "last"],
        }
    )
    path = tmp_path / "indexed.vortex"
    vx.io.write(vx.compress(vx.array(table)), str(path))
    return vx.open(str(path)), table


@pytest.mark.parametrize("indices", [[], [1], [0, 2, 5, 8]])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_arrow_indices_preserve_values_and_requested_schema(indexed_file, indices, batch_size):
    file, table = indexed_file
    indices = pa.array(indices, type=pa.uint64())
    schema = pa.schema([("payload", pa.string())])
    reader = file.to_arrow(["payload"], indices=vx.array(indices), batch_size=batch_size, schema=schema)
    batches = list(reader)
    scan_batches = list(file.scan(["payload"], indices=vx.array(indices), batch_size=batch_size))
    assert [batch.num_rows for batch in batches] == [len(batch) for batch in scan_batches]
    result = pa.Table.from_batches(batches, schema=reader.schema)
    assert result.equals(table.select(["payload"]).take(indices))


def test_arrow_indices_apply_filter(indexed_file):
    file, table = indexed_file
    reader = file.to_arrow(
        ["payload"],
        indices=vx.array([0, 2, 5, 8]),
        expr=ve.column("id") >= 4,
        schema=pa.schema([("payload", pa.string())]),
    )
    assert reader.read_all().equals(table.select(["payload"]).take(pa.array([5, 8])))


def test_arrow_indices_apply_limit(indexed_file):
    file, table = indexed_file
    reader = file.to_arrow(
        ["payload"],
        indices=vx.array([0, 2, 5, 8]),
        limit=1,
        schema=pa.schema([("payload", pa.string())]),
    )
    assert reader.read_all().equals(table.select(["payload"]).slice(0, 1))


def test_arrow_indices_apply_filter_then_limit(indexed_file):
    file, table = indexed_file
    reader = file.to_arrow(
        ["payload"],
        indices=vx.array([0, 2, 5, 8]),
        expr=ve.column("id") >= 4,
        limit=1,
        schema=pa.schema([("payload", pa.string())]),
    )
    assert reader.read_all().equals(table.select(["payload"]).take(pa.array([5])))


@pytest.mark.parametrize("indices", [[2, 1], [1, 1], [None, 1]])
def test_arrow_indices_use_scan_validation(indexed_file, indices):
    file, _ = indexed_file
    indices = vx.array(pa.array(indices, type=pa.uint64()))
    with pytest.raises(RuntimeError):
        file.to_arrow(indices=indices)


@pytest.mark.parametrize("indices", [None, [], [1], [0, 2, 5, 8]])
@pytest.mark.parametrize("batch_size", [None, 1, 3])
@pytest.mark.parametrize("combine_chunks", [False, True])
def test_iterator_to_arrow_array_preserves_values_and_type(
    indexed_file: tuple[vx.VortexFile, pa.Table], indices, batch_size, combine_chunks
):
    file, table = indexed_file
    selection = None if indices is None else vx.array(pa.array(indices, type=pa.uint64()))
    arrow_type = pa.struct([("id", pa.int64()), ("payload", pa.string())])

    def scan() -> vx.ArrayIterator:
        return file.scan(indices=selection, batch_size=batch_size)

    expected = table if indices is None else table.take(pa.array(indices, type=pa.uint64()))
    result = scan().to_arrow_array(arrow_type=arrow_type, combine_chunks=combine_chunks)
    assert result.type == arrow_type
    if combine_chunks:
        assert isinstance(result, pa.StructArray)
    elif indices is None and batch_size is not None and len(expected) > batch_size:
        assert isinstance(result, pa.ChunkedArray)
        assert result.num_chunks > 1
    values = result.combine_chunks() if isinstance(result, pa.ChunkedArray) else result
    assert values == pa.array(expected.to_pylist(), type=arrow_type)

    inferred = scan().to_arrow_array(combine_chunks=combine_chunks)
    inferred_type = pa.struct([("id", pa.int64()), ("payload", pa.string_view())])
    assert inferred.type == inferred_type
    values = inferred.combine_chunks() if isinstance(inferred, pa.ChunkedArray) else inferred
    assert values == pa.array(expected.to_pylist(), type=inferred_type)


def test_iterator_to_arrow_array_after_read_is_empty(indexed_file):
    file, _ = indexed_file
    iterator = file.scan()
    assert len(iterator.to_arrow_array()) == 9
    assert len(iterator.to_arrow_array()) == 0


def test_long_row_indices(tmp_path: Path):
    # Long index lists take the path that releases the GIL while they are decoded.
    rows = (1 << 16) + 5
    path = tmp_path / "long.vortex"
    vx.io.write(vx.array(pa.table({"x": list(range(rows))})), str(path))
    indices = list(range(rows))
    result = vx.open(str(path)).scan(indices=vx.array(indices)).to_arrow_array(combine_chunks=True)
    assert isinstance(result, pa.StructArray)
    assert result.field("x").to_pylist() == indices


def test_file_take_input_types_and_ordering(indexed_file: tuple[vx.VortexFile, pa.Table]):
    file, table = indexed_file
    default_schema = pa.schema([("id", pa.int64()), ("payload", pa.string_view())])
    sorted_rows = [0, 2, 5, 8]
    expected_sorted = table.take(pa.array(sorted_rows, type=pa.uint64())).cast(default_schema)

    for indices in (
        vx.array(sorted_rows),
        pa.array(sorted_rows, type=pa.int64()),
        pa.array(sorted_rows, type=pa.uint32()),
        pa.chunked_array([[0, 2], [5, 8]]),
        np.array(sorted_rows, dtype=np.int64),
        np.array(sorted_rows, dtype=np.int32),
        sorted_rows,
        tuple(sorted_rows),
    ):
        assert file.take(indices).equals(expected_sorted)

    assert file.take(range(1, 8, 2)).equals(table.take(pa.array([1, 3, 5, 7], type=pa.uint64())).cast(default_schema))
    assert file.take(range(7, 0, -2)).equals(table.take(pa.array([7, 5, 3, 1], type=pa.uint64())).cast(default_schema))

    unordered_rows = [8, 1, 5, 1, 0, 5]
    expected_unordered = table.take(pa.array(unordered_rows, type=pa.uint64())).cast(default_schema)
    for indices in (
        unordered_rows,
        np.array(unordered_rows, dtype=np.int64),
        pa.array(unordered_rows, type=pa.int64()),
        vx.array(unordered_rows),
    ):
        assert file.take(indices).equals(expected_unordered)


def test_file_take_empty_columns_schema_and_concurrency(indexed_file: tuple[vx.VortexFile, pa.Table]):
    file, table = indexed_file
    schema = pa.schema([("payload", pa.string())])
    expected_empty = table.select(["payload"]).slice(0, 0).cast(schema)

    for empty in (
        [],
        (),
        range(0),
        np.array([], dtype=np.int64),
        pa.array([], type=pa.uint64()),
        vx.array(pa.array([], type=pa.uint64())),
    ):
        taken = file.take(empty, columns=["payload"], schema=schema, concurrency=2)
        assert taken.schema == schema
        assert taken.equals(expected_empty)

    taken = file.take([5, 2, 5], columns=["payload"], schema=schema, concurrency=2)
    assert taken.schema == schema
    assert taken.equals(table.select(["payload"]).take(pa.array([5, 2, 5])).cast(schema))

    # Zero-column projections must preserve requested row counts for sorted, reordered/duplicate,
    # and empty indices (PyArrow's Table.take() returns 0 rows on 0-column tables).
    for zero_col_indices, expected_rows in (([], 0), ([0, 2], 2), ([2, 0, 2], 3), (range(4, 1, -1), 3)):
        zero_col = file.take(zero_col_indices, columns=[])
        assert zero_col.num_columns == 0
        assert zero_col.num_rows == expected_rows


def test_file_take_preserves_schema_metadata_and_list_columns_with_string_view(tmp_path: Path):
    schema = pa.schema(
        [
            pa.field("tags", pa.list_(pa.int64()), metadata={b"k": b"v"}),
            pa.field("payload", pa.string_view(), metadata={b"col": b"text"}),
        ],
        metadata={b"table": b"meta"},
    )
    table = pa.table(
        {
            "tags": [[1, 2], [], [3], [4, 5]],
            "payload": ["a", "b", "c", "d"],
        },
        schema=schema,
    )
    path = tmp_path / "list_and_view.vortex"
    vx.io.write(vx.array(table), str(path))
    vxf = vx.open(str(path))

    taken = vxf.take([3, 0, 3], schema=schema)
    assert taken.schema.equals(schema, check_metadata=True)
    assert taken.column("tags").to_pylist() == [[4, 5], [1, 2], [4, 5]]
    assert taken.column("payload").to_pylist() == ["d", "a", "d"]


def test_file_take_errors(indexed_file: tuple[vx.VortexFile, pa.Table]):
    file, _ = indexed_file

    for bad_oob in (
        [-1],
        [0, -1],
        [5, -1],
        [9],
        [0, 9],
        [9, 0],
        [1 << 100],
        [-(1 << 100)],
        range(-1, 2),
        range(0, 10),
        range(10**12, -1, -1),
        range(2, -5, -1),
    ):
        with pytest.raises(IndexError):
            file.take(bad_oob)

    # Single-element negative-step range succeeds when in bounds.
    assert file.take(range(3, 2, -1)).column("id").to_pylist() == [3]

    for bad_null in ([None], [0, None, 2], pa.array([0, None], type=pa.int64()), vx.array([0, None])):
        with pytest.raises(ValueError, match="null"):
            file.take(bad_null)  # ty: ignore[invalid-argument-type]

    for bad_type in ("012", b"\x00\x01", {0, 2}, [1.5], [True, False], np.array([0.0, 1.0]), pa.array(["a"])):
        with pytest.raises(TypeError):
            file.take(bad_type)  # ty: ignore[invalid-argument-type]


def test_ergonomic_indices_across_file_and_io(indexed_file: tuple[vx.VortexFile, pa.Table]):
    file, table = indexed_file
    default_schema = pa.schema([("id", pa.int64()), ("payload", pa.string_view())])
    rows = [0, 2, 5, 8]
    expected = table.take(pa.array(rows, type=pa.uint64())).cast(default_schema)

    for indices in (
        rows,
        tuple(rows),
        pa.array(rows, type=pa.int64()),
        pa.array(rows, type=pa.int32()),
        pa.chunked_array([[0, 2], [5, 8]]),
        np.array(rows, dtype=np.int64),
        np.array(rows, dtype=np.uint32),
        np.arange(9, dtype=np.int64)[::3],
    ):
        expected_rows = (
            list(range(0, 9, 3))
            if isinstance(indices, np.ndarray) and len(indices) == 3 and int(indices[1]) == 3
            else rows
        )
        expected_tbl = table.take(pa.array(expected_rows, type=pa.uint64())).cast(default_schema)
        assert file.to_arrow(indices=indices).read_all().equals(expected_tbl)
        assert file.scan(indices=indices).to_arrow_table().equals(expected_tbl)
        assert file.to_repeated_scan(indices=indices).execute().to_arrow_table().equals(expected_tbl)

    assert (
        file.to_arrow(indices=range(1, 8, 2)).read_all().equals(table.take(pa.array([1, 3, 5, 7])).cast(default_schema))
    )
    assert vx.io.read_url(file.path, indices=rows).to_arrow_table().equals(expected)
    assert vx.io.read_url(file.path, indices=np.array(rows, dtype=np.int64)).to_arrow_table().equals(expected)

    for empty in ([], (), range(0), range(1 << 64, 0), np.array([], dtype=np.int64), pa.array([], type=pa.int64())):
        assert file.to_arrow(indices=empty).read_all().num_rows == 0

    # Singleton ranges with arbitrary huge positive or negative steps must not overflow.
    expected_zero = table.take(pa.array([0], type=pa.uint64())).cast(default_schema)
    assert file.take(range(0, 1, 1 << 100)).equals(expected_zero)
    assert file.to_arrow(indices=range(0, 1, 1 << 100)).read_all().equals(expected_zero)
    assert file.scan(indices=range(0, 1, 1 << 100)).to_arrow_table().equals(expected_zero)
    assert file.to_arrow(indices=range(0, -1, -(1 << 100))).read_all().equals(expected_zero)

    # Out-of-bounds / negative / huge ranges raise IndexError before allocating.
    for bad_oob in (
        [-1, 0],
        [0, 9],
        [0, 2**64 - 1],
        np.array([-1, 0], dtype=np.int64),
        np.array([0, 9], dtype=np.int64),
        pa.array([-1, 0], type=pa.int64()),
        pa.array([0, 2**64 - 1], type=pa.uint64()),
        vx.array(pa.array([0, 2**64 - 1], type=pa.uint64())),
        range(-2, 1),
        range(1 << 61),
        range(0, 1 << 100),
        range(0, 2**65, 2**62),
        range((1 << 63) - 1, (1 << 64) + (1 << 63), (1 << 63) - 1),
    ):
        with pytest.raises(IndexError):
            file.to_arrow(indices=bad_oob)
        with pytest.raises(IndexError):
            file.scan(indices=bad_oob)

    # Nulls and non-strictly-increasing order raise ValueError across all new input types.
    for bad_values in (
        [2, 1],
        [1, 1],
        [0, None],
        range(5, 1, -1),
        np.array([2, 1], dtype=np.int64),
        np.array([1, 1], dtype=np.uint64),
        pa.array([2, 1], type=pa.int64()),
        pa.array([0, None], type=pa.int64()),
    ):
        with pytest.raises(ValueError):
            file.to_arrow(indices=bad_values)  # ty: ignore[invalid-argument-type]

    # Non-integer types raise TypeError across all new input types.
    for bad_types in (
        "01",
        b"\x00",
        [True],
        [1.5],
        42,
        np.array([0.0, 1.0]),
        pa.array([1.5]),
        pa.array(["a"]),
    ):
        with pytest.raises(TypeError):
            file.to_arrow(indices=bad_types)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_numpy_indices_mutated_after_scan_construction(indexed_file: tuple[vx.VortexFile, pa.Table], dtype):
    file, table = indexed_file
    default_schema = pa.schema([("id", pa.int64()), ("payload", pa.string_view())])
    expected = table.take(pa.array([0, 2, 5], type=pa.uint64())).cast(default_schema)

    # scan: mutating the source NumPy array after creating the lazy iterator must not alter results
    # or break the StrictSortedBuffer invariant.
    idx_scan = np.array([0, 2, 5], dtype=dtype)
    it = file.scan(indices=idx_scan)
    idx_scan[:] = [8, 1, 0]
    assert it.to_arrow_table().equals(expected)

    # to_arrow: same isolation for the lazy RecordBatchReader.
    idx_arrow = np.array([0, 2, 5], dtype=dtype)
    reader = file.to_arrow(indices=idx_arrow)
    idx_arrow[:] = [8, 1, 0]
    assert reader.read_all().equals(expected)

    # to_repeated_scan: same isolation across repeated executions.
    idx_rep = np.array([0, 2, 5], dtype=dtype)
    rep = file.to_repeated_scan(indices=idx_rep)
    idx_rep[:] = [8, 1, 0]
    assert rep.execute().to_arrow_table().equals(expected)


def test_iterator_to_arrow_table(indexed_file: tuple[vx.VortexFile, pa.Table]):
    file, table = indexed_file
    default_table = table.cast(pa.schema([("id", pa.int64()), ("payload", pa.string_view())]))

    # Uncombined preserves multiple chunks; combined produces a single chunk per column.
    uncombined = file.scan(batch_size=3).to_arrow_table()
    assert uncombined.equals(default_table)
    assert uncombined.column("id").num_chunks == 3

    combined = file.scan(batch_size=3).to_arrow_table(combine_chunks=True)
    assert combined.equals(default_table)
    assert combined.column("id").num_chunks == 1
    assert combined.column("payload").num_chunks == 1

    # Empty scan and already-exhausted iterator both return empty tables with full schema.
    empty = file.scan(indices=[]).to_arrow_table()
    assert empty.num_rows == 0
    assert empty.schema == default_table.schema

    empty_combined = file.scan(indices=[]).to_arrow_table(combine_chunks=True)
    assert empty_combined.num_rows == 0
    assert empty_combined.schema == default_table.schema

    it = file.scan()
    assert it.to_arrow_table().equals(default_table)
    assert it.to_arrow_table().num_rows == 0
    assert it.to_arrow_table(combine_chunks=True).num_rows == 0


def test_iterator_to_arrow_table_errors():
    ints = vx.array([1, 2, 3])
    with pytest.raises(ValueError, match="Only struct-typed arrays"):
        ints.to_arrow_table()

    it = vx.ArrayIterator.from_iter(ints.dtype, iter([ints]))
    with pytest.raises(ValueError, match="Only struct-typed arrays"):
        it.to_arrow_table()
    with pytest.raises(ValueError, match="Only struct-typed arrays"):
        it.to_arrow_table(combine_chunks=True)
    # Failed dtype check must not consume the iterator.
    assert next(it).to_arrow_array() == pa.array([1, 2, 3])

    nullable = vx.array(pa.array([{"x": 1}, None]))
    for combine_chunks in (False, True):
        with pytest.raises(ValueError, match="Cannot convert nullable StructArray to RecordBatch"):
            vx.ArrayIterator.from_iter(nullable.dtype, iter([nullable])).to_arrow_table(combine_chunks=combine_chunks)
