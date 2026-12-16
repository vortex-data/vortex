# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from pathlib import Path
from typing import Literal
from uuid import UUID

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import vortex as vx


@pytest.mark.parametrize(("width", "nullable"), [(0, False), (16, True)])
def test_dtype_arrow_round_trip(width: int, nullable: bool) -> None:
    dtype = vx.fixed_size_binary(width, nullable=nullable)
    assert dtype.byte_width == width
    assert dtype.is_nullable() is nullable
    assert repr(dtype) == f"fixed_size_binary({width}, nullable={nullable})"
    assert dtype.to_arrow_type() == pa.binary(width)

    imported = vx.DType.from_arrow(pa.binary(width), non_nullable=not nullable)
    assert isinstance(imported, vx.FixedSizeBinaryDType)
    assert imported == dtype


@pytest.mark.parametrize("width", [-1, 2**32])
def test_dtype_rejects_width_outside_u32(width: int) -> None:
    with pytest.raises(OverflowError):
        vx.fixed_size_binary(width)


def test_arrow_rejects_width_outside_i32() -> None:
    dtype = vx.fixed_size_binary(2**32 - 1)
    assert dtype.byte_width == 2**32 - 1
    with pytest.raises(RuntimeError, match="must fit in Arrow's i32 range"):
        dtype.to_arrow_type()


@pytest.mark.parametrize("value", [b"", bytes(range(16))])
def test_array_arrow_round_trip(value: bytes) -> None:
    arrow = pa.array([value, None], type=pa.binary(len(value)))
    array = vx.array(arrow)
    assert isinstance(array, vx.FixedSizeBinaryArray)
    assert array.dtype == vx.fixed_size_binary(len(value), nullable=True)
    assert array.to_arrow_array() == arrow

    for index, expected in enumerate((value, None)):
        scalar = array.scalar_at(index)
        assert isinstance(scalar, vx.BinaryScalar)
        assert scalar.dtype == array.dtype
        assert scalar.as_py() == expected
        assert vx.scalar(expected, dtype=array.dtype) == scalar


def test_scalar_rejects_wrong_width() -> None:
    with pytest.raises(ValueError, match="wrong number of bytes"):
        vx.scalar(b"ab", dtype=vx.fixed_size_binary(3))


def test_scalar_rejects_null_for_non_nullable_dtype() -> None:
    with pytest.raises(ValueError, match="non-nullable dtype"):
        vx.scalar(None, dtype=vx.fixed_size_binary(0))


def test_chunked_arrow_round_trip() -> None:
    dtype = pa.binary(3)
    arrow = pa.chunked_array([pa.array([b"abc"], type=dtype), pa.array([None, b"def"], type=dtype)])
    array = vx.array(arrow)
    assert isinstance(array, vx.ChunkedArray)
    assert array.dtype == vx.fixed_size_binary(3, nullable=True)
    assert array.to_arrow_array() == arrow
    assert array.to_arrow_array(combine_chunks=True) == arrow.combine_chunks()


def test_empty_chunked_arrow_round_trip() -> None:
    dtype = pa.binary(3)
    # PyArrow accepts a fixed-size binary type here, but its stubs omit that overload.
    arrow = pa.chunked_array([], type=dtype)  # ty: ignore[no-matching-overload]
    array = vx.array(arrow)
    assert array.dtype == vx.fixed_size_binary(3)
    assert array.to_arrow_array() == arrow


@pytest.mark.skipif(not hasattr(pa, "uuid"), reason="pa.uuid() requires pyarrow >= 18")
def test_uuid_arrow_import_preserves_extension_type() -> None:
    value = UUID(int=42)
    dtype = pa.uuid()
    arrow = pa.array([value.bytes, None], type=dtype)
    expected_dtype = vx.scalar(value).dtype
    assert vx.DType.from_arrow(dtype, non_nullable=True) == expected_dtype

    for source in (arrow, pa.chunked_array([arrow])):
        array = vx.array(source)
        assert array.scalar_at(0).as_py() == value
        assert array.scalar_at(1).as_py() is None
        assert array.to_arrow_array(combine_chunks=True) == arrow


def test_ordered_dictionary_import_rejects_fixed_size_binary() -> None:
    values = pa.array([b"def", b"abc"], type=pa.binary(3))
    arrow = pa.DictionaryArray.from_arrays(pa.array([0, 1], type=pa.int8()), values, ordered=True)

    with pytest.raises(ValueError, match="ordered dictionary"):
        vx.DType.from_arrow(arrow.type)
    with pytest.raises(RuntimeError, match="ordered dictionary"):
        vx.array(arrow)
    with pytest.raises(RuntimeError, match="ordered dictionary"):
        vx.array(pa.chunked_array([arrow]))


def test_nested_arrow_round_trip() -> None:
    dtype = pa.list_(pa.binary(3))
    values = [[b"abc", None], [], None]
    table = pa.table({"values": pa.array(values, type=dtype)})
    array = vx.array(table)
    assert vx.DType.from_arrow(dtype) == vx.list_(vx.fixed_size_binary(3, nullable=True), nullable=True)
    assert array.to_arrow_table().column("values").to_pylist() == values


@pytest.mark.parametrize("edition", [None, "unstable"])
def test_write_without_fixed_size_binary_support(tmp_path: Path, edition: str | None) -> None:
    table = pa.table({"values": pa.array([b"abc"], type=pa.binary(3))})
    with pytest.raises(RuntimeError, match="FixedSizeBinary DType not permitted by enabled editions"):
        vx.io.write(table, str(tmp_path / "fixed-size-binary.vortex"), edition=edition)


@pytest.mark.parametrize("value", [b"", b"abc"])
def test_dataset_pyarrow_filter(tmp_path: Path, value: bytes) -> None:
    dtype = pa.binary(len(value))
    table = pa.table({"values": pa.array([None, value, b"z" * len(value)], type=dtype)})
    path = str(tmp_path / "fixed-size-binary.vortex")
    vx.io.write(table, path, edition="preview")
    dataset = vx.open(path).to_dataset()

    matching = dataset.to_table(filter=pc.field("values") == pa.scalar(value, type=dtype))
    assert matching.column("values").to_pylist() == ([value] if value else [value, value])

    null_comparison = dataset.to_table(filter=pc.field("values") == pa.scalar(None, type=dtype))
    assert null_comparison.num_rows == 0


@pytest.mark.parametrize("value", [b"", b"abc"])
@pytest.mark.parametrize("input_kind", ["vortex", "table", "reader"])
def test_file_round_trip(tmp_path: Path, value: bytes, input_kind: Literal["vortex", "table", "reader"]) -> None:
    table = pa.table({"values": pa.array([value, None, value], type=pa.binary(len(value)))})
    if input_kind == "vortex":
        source = vx.array(table)
    elif input_kind == "table":
        source = table
    else:
        source = table.to_reader(max_chunksize=1)

    path = str(tmp_path / "fixed-size-binary.vortex")
    vx.io.write(source, path, edition="preview")
    file = vx.open(path)
    assert file.dtype == vx.struct({"values": vx.fixed_size_binary(len(value), nullable=True)})
    assert file.to_arrow().read_all().equals(table)
