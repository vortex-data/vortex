# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Tests the _schema_for_substrait workaround in vortex/arrow/expression.py

from datetime import date, datetime, time
from typing import TYPE_CHECKING, Literal, TypeAlias

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from vortex.arrow.expression import _schema_for_substrait, arrow_to_vortex

import vortex as vx
import vortex.expr as ve
from vortex import substrait as vx_substrait

if TYPE_CHECKING:
    from substrait.algebra_pb2 import Expression
    from substrait.type_pb2 import Type
else:
    try:
        from substrait.algebra_pb2 import Expression
        from substrait.type_pb2 import Type
    except ImportError:
        from substrait.gen.proto.algebra_pb2 import Expression
        from substrait.gen.proto.type_pb2 import Type

UIntWidth: TypeAlias = Literal[8, 16, 32, 64]
UnsignedNullCase: TypeAlias = tuple[pa.DataType, UIntWidth]
UNSIGNED_NULL_CASES: list[UnsignedNullCase] = [
    (pa.uint8(), 8),
    (pa.uint16(), 16),
    (pa.uint32(), 32),
    (pa.uint64(), 64),
]


TEMPORAL_CASES: list[tuple[pa.DataType, object, object]] = [
    (pa.timestamp("us"), datetime(2024, 1, 2, 3, 4, 5, 6), datetime(2024, 1, 2)),
    (pa.timestamp("us", tz="UTC"), -1, 1),
    (pa.date32(), date(2024, 1, 2), date(2024, 1, 3)),
    (pa.time64("us"), time(3, 4, 5, 6), time(3, 4)),
]


class TestSchemaForSubstrait:
    """Verifies mapping: string_view=>string, binary_view=>binary, else unchanged"""

    def test_string_view_mapped_to_string(self) -> None:
        schema = pa.schema([("col", pa.string_view())])
        result = _schema_for_substrait(schema)
        assert result.field("col").type == pa.string()

    def test_binary_view_mapped_to_binary(self) -> None:
        schema = pa.schema([("col", pa.binary_view())])
        result = _schema_for_substrait(schema)
        assert result.field("col").type == pa.binary()

    def test_other_types_unchanged(self) -> None:
        schema = pa.schema(
            [
                ("int_col", pa.int64()),
                ("str_col", pa.string()),
                ("bin_col", pa.binary()),
                ("float_col", pa.float64()),
            ]
        )
        result = _schema_for_substrait(schema)
        assert result == schema

    def test_mixed_schema(self) -> None:
        schema = pa.schema(
            [
                ("sv", pa.string_view()),
                ("bv", pa.binary_view()),
                ("s", pa.string()),
                ("i", pa.int64()),
            ]
        )
        result = _schema_for_substrait(schema)
        expected = pa.schema(
            [
                ("sv", pa.string()),
                ("bv", pa.binary()),
                ("s", pa.string()),
                ("i", pa.int64()),
            ]
        )
        assert result == expected


class TestArrowToVortexWithViews:
    """Tests comparisons over string_views and binary_views"""

    def test_string_view_equality_expression(self) -> None:
        schema = pa.schema([("name", pa.string_view())])
        expr = pc.field("name") == "alice"
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(pa.Table.from_pylist([{"name": "alice"}, {"name": "bob"}, {"name": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, None], type=pa.bool_()
        )

    def test_binary_view_equality_expression(self) -> None:
        schema = pa.schema([("data", pa.binary_view())])
        expr = pc.field("data") == b"hello"
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(pa.Table.from_pylist([{"data": b"hello"}, {"data": b"other"}, {"data": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, None], type=pa.bool_()
        )

    def test_string_view_comparison_expression(self) -> None:
        schema = pa.schema([("name", pa.string_view())])
        expr = pc.field("name") > "bob"
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(
            pa.Table.from_pylist([{"name": "alice"}, {"name": "bob"}, {"name": "carol"}, {"name": None}], schema=schema)
        )
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [False, False, True, None], type=pa.bool_()
        )

    def test_mixed_view_and_regular_types(self) -> None:
        schema = pa.schema(
            [
                ("id", pa.int64()),
                ("name", pa.string_view()),
                ("data", pa.binary_view()),
            ]
        )
        expr = (pc.field("id") > 10) & (pc.field("name") == "test")
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(
            pa.Table.from_pylist(
                [
                    {"id": 11, "name": "test", "data": b"a"},
                    {"id": 10, "name": "test", "data": b"b"},
                    {"id": 11, "name": "other", "data": b"c"},
                    {"id": 11, "name": None, "data": None},
                ],
                schema=schema,
            )
        )
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, False, None], type=pa.bool_()
        )

    @pytest.mark.parametrize(
        "view_type,value",
        [
            (pa.string_view(), "test"),
            (pa.binary_view(), b"test"),
        ],
    )
    def test_view_types_parametrized(self, view_type, value) -> None:
        schema = pa.schema([("col", view_type)])
        expr = pc.field("col") == value
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(pa.Table.from_pylist([{"col": value}, {"col": value + value}, {"col": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, None], type=pa.bool_()
        )

    def test_view_literals_from_arrow_columns(self) -> None:
        table = pa.table(
            {
                "name": pa.array(["alice", "alice", "bob", None], type=pa.string_view()),
                "data": pa.array([b"\xff", b"other", b"\xff", b"\xff"], type=pa.binary_view()),
            }
        )
        expr = (pc.field("name") == table["name"][0]) & (pc.field("data") == table["data"][0])
        predicate = arrow_to_vortex(expr, table.schema)
        result = vx.array(table).apply(predicate).to_arrow_array(combine_chunks=True)
        assert result == pa.array([True, False, False, None])

    def test_null_literal_expression(self) -> None:
        schema = pa.schema([("id", pa.int64())])
        expr = pc.field("id") == pa.scalar(None, type=pa.int64())
        vortex_expr = arrow_to_vortex(expr, schema)
        source = vx.array(pa.Table.from_pylist([{"id": 1}, {"id": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array([None, None], type=pa.bool_())

    @pytest.mark.parametrize(("arrow_type", "width"), UNSIGNED_NULL_CASES)
    def test_unsigned_null_literal_expression(self, arrow_type: pa.DataType, width: UIntWidth) -> None:
        schema = pa.schema([("u", arrow_type)])
        expr = pc.field("u") == pa.scalar(None, type=arrow_type)

        actual = arrow_to_vortex(expr, schema)
        expected = ve.column("u") == ve.literal(vx.uint(width, nullable=True), None)

        assert str(actual) == str(expected)


class TestArrowToVortexTemporal:
    """Temporal literals are built as typed values, since Vortex does not cast integers to them."""

    @pytest.mark.parametrize(("arrow_type", "value", "other"), TEMPORAL_CASES)
    def test_equality(self, arrow_type: pa.DataType, value: object, other: object) -> None:
        schema = pa.schema([("col", arrow_type)])
        vortex_expr = arrow_to_vortex(pc.field("col") == pa.scalar(value, type=arrow_type), schema)
        source = vx.array(pa.Table.from_pylist([{"col": value}, {"col": other}, {"col": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, None], type=pa.bool_()
        )

    @pytest.mark.parametrize(("arrow_type", "value", "other"), TEMPORAL_CASES)
    def test_is_in(self, arrow_type: pa.DataType, value: object, other: object) -> None:
        schema = pa.schema([("col", arrow_type)])
        vortex_expr = arrow_to_vortex(pc.field("col").isin(pa.array([value], type=arrow_type)), schema)
        source = vx.array(pa.Table.from_pylist([{"col": value}, {"col": other}, {"col": None}], schema=schema))
        assert source.apply(vortex_expr).to_arrow_array(combine_chunks=True) == pa.array(
            [True, False, False], type=pa.bool_()
        )


def test_substrait_precision_timestamp_tz_literal() -> None:
    literal = Expression.Literal()
    literal.precision_timestamp_tz.precision = 9
    literal.precision_timestamp_tz.value = -1
    values = pa.array([-1, 0, None], type=pa.timestamp("ns", tz="UTC"))
    predicate = ve.column("ts") == vx_substrait.literal(literal)
    result = vx.array(pa.table({"ts": values})).apply(predicate).to_arrow_array(combine_chunks=True)
    assert result == pa.array([True, False, None])


def test_substrait_typed_null_literal() -> None:
    literal: Expression.Literal = Expression.Literal()
    literal.null.i64.nullability = Type.NULLABILITY_NULLABLE

    actual = vx_substrait.literal(literal)
    expected = ve.literal(vx.int_(64, nullable=True), None)

    assert str(actual) == str(expected)
