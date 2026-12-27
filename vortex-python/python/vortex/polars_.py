# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

import io
import json
import operator
from collections.abc import Callable, Iterator
from typing import Any, Literal

import polars as pl
import pyarrow as pa
from polars.io.plugins import register_io_source

import vortex.expr as ve

from ._lib import dtype as _dtype
from ._lib import expr as _expr
from ._lib.arrays import Array
from ._lib.iter import ArrayIterator

# The field metadata from which Polars builds a `pl.Enum`. Polars reads an ordered dictionary
# without it as a `pl.Categorical`, which sorts its values by their text.
_POLARS_ENUM_KEY = "_PL_ENUM_VALUES2"


def lazy_frame(
    dtype: _dtype.DType,
    read: Callable[[list[str] | None, ve.Expr | None, int | None], pa.RecordBatchReader],
) -> pl.LazyFrame:
    """A Polars LazyFrame over Vortex data of ``dtype``, pushing column selection and predicates into
    ``read``.

    ``read(columns, predicate, limit)`` returns the batches of ``columns`` whose rows pass
    ``predicate``. It may stop after ``limit`` rows or read past them: the frame trims the batches
    to the rows Polars asked for either way.
    """
    # Type-checks translated predicates against the dtype before scanning.
    scope = ArrayIterator.from_iter(dtype, iter([])).read_all()
    # Unlike the Arrow schema, an Arrow array holds the variants of each enum.
    empty = scope.to_arrow_array(arrow_type=dtype.to_arrow_type(), combine_chunks=True)
    assert isinstance(empty, pa.StructArray)
    empty = _with_polars_enums(pa.RecordBatch.from_struct_array(empty))

    def _io_source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Push the convertible AND-conjuncts of the predicate into the Vortex scan and
        # evaluate the residual conjuncts with Polars per batch. Polars will not
        # re-apply a predicate it handed to the source, so both parts must be applied.
        vx_predicate: ve.Expr | None = None
        pl_predicate: pl.Expr | None = None
        if predicate is not None:
            vx_predicate, pl_predicate = decompose_predicate(predicate, scope)

        # A row limit only commutes with the residual filter if there is none.
        limit = n_rows if pl_predicate is None else None

        reader = read(with_columns, vx_predicate, limit)
        reader_schema = reader.schema
        # Every batch shares the same Vortex dtype, including its enum variants.
        empty_batch = empty.select(reader_schema.names)
        schema = empty_batch.schema
        annotate_enums = not reader_schema.equals(schema, check_metadata=True)

        remaining = n_rows
        try:
            for batch in reader:
                if annotate_enums:
                    batch = pa.RecordBatch.from_arrays(batch.columns, schema=schema)
                df = pl.DataFrame(batch)
                if pl_predicate is not None:
                    df = df.filter(pl_predicate)
                if remaining is not None:
                    df = df.head(remaining)
                    remaining -= df.height
                # TODO(ngates): set sortedness on DataFrame based on stats?
                yield df
                if remaining == 0:
                    break
        except pa.ArrowException as e:
            # Polars 1 wraps exceptions raised by an IO source in a ComputeError, but Polars 2
            # re-raises them unchanged. Raise a ComputeError on both.
            raise pl.exceptions.ComputeError(str(e)) from e

        # Make sure we always yield at least one empty DataFrame
        yield pl.DataFrame(empty_batch)

    # https://github.com/pola-rs/polars/pull/24125
    return register_io_source(_io_source, schema=empty.schema)  # ty: ignore[invalid-argument-type]


def _with_polars_enums(batch: pa.RecordBatch) -> pa.RecordBatch:
    """``batch`` with the metadata that makes Polars read each ordered dictionary of strings in it,
    at any depth, as a ``pl.Enum``.
    """
    schema = batch.schema
    for i, column in enumerate(batch.columns):
        schema = schema.set(i, _with_polars_enum(schema.field(i), column))
    if schema.equals(batch.schema, check_metadata=True):
        return batch
    return pa.RecordBatch.from_arrays(batch.columns, schema=schema)


def _with_polars_enum(field: pa.Field[Any], array: pa.Array[Any]) -> pa.Field[Any]:
    """``field`` with the Polars enum metadata, taking the variants from ``array``, its data."""
    arrow_type = field.type
    if isinstance(arrow_type, pa.DictionaryType):
        values_type = arrow_type.value_type
        if not arrow_type.ordered or not (
            pa.types.is_string(values_type)
            or pa.types.is_large_string(values_type)
            or pa.types.is_string_view(values_type)
        ):
            return field
        assert isinstance(array, pa.DictionaryArray)
        # Each variant is its UTF-8 byte length, a semicolon, and its bytes.
        encoded_variants = []
        for variant in array.dictionary.to_pylist():
            assert variant is not None
            encoded = variant.encode()
            encoded_variants.append(b"%d;%s" % (len(encoded), encoded))
        return field.with_metadata({**(field.metadata or {}), _POLARS_ENUM_KEY: b"".join(encoded_variants)})
    if isinstance(arrow_type, pa.StructType):
        assert isinstance(array, pa.StructArray)
        children = [_with_polars_enum(arrow_type.field(i), array.field(i)) for i in range(arrow_type.num_fields)]
        return field.with_type(pa.struct(children))
    if isinstance(arrow_type, pa.ListType | pa.LargeListType | pa.FixedSizeListType):
        assert isinstance(array, pa.ListArray | pa.LargeListArray | pa.FixedSizeListArray)
        child = _with_polars_enum(arrow_type.value_field, array.values)
        if isinstance(arrow_type, pa.ListType):
            return field.with_type(pa.list_(child))
        if isinstance(arrow_type, pa.LargeListType):
            return field.with_type(pa.large_list(child))
        return field.with_type(pa.list_(child, arrow_type.list_size))
    if isinstance(arrow_type, pa.MapType):
        assert isinstance(array, pa.MapArray)
        key = _with_polars_enum(arrow_type.key_field, array.keys)
        item = _with_polars_enum(arrow_type.item_field, array.items)
        # pyarrow accepts fields here, which keeps their metadata, but its stubs only allow types.
        return field.with_type(pa.map_(key, item, arrow_type.keys_sorted))  # ty: ignore[invalid-argument-type]
    return field


def polars_to_vortex(expr: pl.Expr) -> ve.Expr:
    """Convert a Polars expression to a Vortex expression."""
    data = json.loads(expr.meta.serialize(format="json"))
    assert isinstance(data, dict)
    if _has_lost_float(data):
        raise NotImplementedError(f"Polars writes the NaN and infinite float literals of {expr} as null")
    return _polars_to_vortex(data)


def decompose_predicate(predicate: pl.Expr, scope: Array | None = None) -> tuple[ve.Expr | None, pl.Expr | None]:
    """Split a Polars predicate into a pushable Vortex expression and a Polars residual.

    The predicate is decomposed into its top-level AND conjuncts. A conjunct that converts to
    Vortex is pushed down exactly. A conjunct that does not is kept in the residual Polars
    expression, which the caller must apply itself, e.g. per batch with ``DataFrame.filter``.
    Even then, the translatable parts of an unsupported conjunct may still yield a weaker
    Vortex predicate that every row passing the conjunct satisfies, such as ``a | b`` for
    ``(a & x) | (b & y)``; that weaker predicate is pushed down as a pre-filter.

    If ``scope`` is given, typically an empty array with the dtype of the data being scanned,
    every converted expression is also applied to it, and one that Vortex rejects or that is
    not boolean is treated as unsupported. This catches translations that only fail once the
    scan binds them to the data, such as a bitwise ``&`` of integers, which Polars serializes
    like a logical one.

    Returns ``(vortex_expr | None, residual_polars_expr | None)``. Filtering by the Vortex
    expression and then by the residual is equivalent to filtering by the original
    predicate, so both parts must be applied when present.
    """
    data = json.loads(predicate.meta.serialize(format="json"))
    assert isinstance(data, dict)

    if _has_lost_float(data):
        return None, predicate

    pushed: ve.Expr | None = None
    residual: pl.Expr | None = None
    for conjunct in _conjuncts(data):
        exact, implied = _implied_predicate(conjunct, scope)
        if implied is not None:
            pushed = implied if pushed is None else pushed & implied
        if not exact:
            expr = pl.Expr.deserialize(io.BytesIO(json.dumps(conjunct).encode()), format="json")
            residual = expr if residual is None else residual & expr
    return pushed, residual


_FLOAT_LITERAL_TYPES = ("Float", "Float32", "Float64")


def _has_lost_float(expr: object) -> bool:
    """True if the JSON form of a Polars expression has lost a float literal.

    The JSON form writes NaN and the infinities as ``null``, and writes a null literal as a
    ``Null`` scalar. So a float literal of ``null`` is one of the lost values. Neither Vortex nor
    an expression that Polars reads back from this JSON can then evaluate the predicate, so Polars
    evaluates all of it.
    """
    if isinstance(expr, dict):
        for key, value in expr.items():
            if key in _FLOAT_LITERAL_TYPES and value is None:
                return True
            if _has_lost_float(value):
                return True
    elif isinstance(expr, list):
        return any(_has_lost_float(value) for value in expr)
    return False


def _conjuncts(expr: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Iterate the top-level AND conjuncts of a serialized Polars expression."""
    if _bool_op(expr) == "and":
        yield from _conjuncts(expr["BinaryExpr"]["left"])
        yield from _conjuncts(expr["BinaryExpr"]["right"])
    else:
        yield expr


def _implied_predicate(expr: dict[str, Any], scope: Array | None) -> tuple[bool, ve.Expr | None]:
    """A Vortex predicate that holds for every row where the boolean Polars ``expr`` is true.

    Returns ``(exact, vortex_expr)``: ``exact`` when the result is equivalent to ``expr``, and
    ``None`` when nothing weaker than "true" can be derived. Filters keep only rows where the
    predicate is true, so the relaxation is sound under three-valued logic: a true AND has
    both sides true, and a true OR has at least one side true.
    """
    try:
        converted = _polars_to_vortex(expr)
        if scope is not None:
            dtype = scope.apply(converted).dtype
            if dtype != _dtype.bool_(nullable=dtype.is_nullable()):
                raise TypeError(f"Polars predicate translates to a non-boolean {dtype}")
        return True, converted
    except Exception:
        # Unsupported expressions fall back to evaluation by Polars rather than failing
        # the whole scan.
        pass

    op = _bool_op(expr)
    if op is None:
        return False, None
    _, left = _implied_predicate(expr["BinaryExpr"]["left"], scope)
    _, right = _implied_predicate(expr["BinaryExpr"]["right"], scope)
    if op == "and":
        if left is None or right is None:
            return False, left if right is None else right
        return False, left & right
    if left is None or right is None:
        return False, None
    return False, left | right


def _bool_op(expr: dict[str, Any]) -> Literal["and", "or"] | None:
    if "BinaryExpr" not in expr:
        return None
    op = expr["BinaryExpr"].get("op")
    if op in ("And", "LogicalAnd"):
        return "and"
    if op in ("Or", "LogicalOr"):
        return "or"
    return None


def _comparison(
    op: Literal["eq", "not_eq", "gt", "gt_eq", "lt", "lt_eq"],
) -> Callable[[ve.Expr, ve.Expr], ve.Expr]:
    """A comparison that orders floats as Polars does.

    Polars makes ``-0.0`` equal to ``+0.0``, and makes all NaNs equal and greater than all other
    values.
    """

    def compare(left: ve.Expr, right: ve.Expr) -> ve.Expr:
        return _expr.compare(op, left, right, float_order="canonical")

    return compare


_EQ = _comparison("eq")
_GT = _comparison("gt")
_GT_EQ = _comparison("gt_eq")
_LT = _comparison("lt")
_LT_EQ = _comparison("lt_eq")

_OPS: dict[str, Callable[[ve.Expr, ve.Expr], ve.Expr]] = {
    "Eq": _EQ,
    "NotEq": _comparison("not_eq"),
    "Lt": _LT,
    "LtEq": _LT_EQ,
    "Gt": _GT,
    "GtEq": _GT_EQ,
    "And": operator.and_,
    "Or": operator.or_,
    "LogicalAnd": operator.and_,
    "LogicalOr": operator.or_,
}


_LITERAL_TYPES: dict[str, Callable[[Any | None], _dtype.DType]] = {
    "Boolean": lambda v: _dtype.bool_(nullable=v is None),
    "Int": lambda v: _dtype.int_(64, nullable=v is None),
    "Int8": lambda v: _dtype.int_(8, nullable=v is None),
    "Int16": lambda v: _dtype.int_(16, nullable=v is None),
    "Int32": lambda v: _dtype.int_(32, nullable=v is None),
    "Int64": lambda v: _dtype.int_(64, nullable=v is None),
    "UInt8": lambda v: _dtype.uint(8, nullable=v is None),
    "UInt16": lambda v: _dtype.uint(16, nullable=v is None),
    "UInt32": lambda v: _dtype.uint(32, nullable=v is None),
    "UInt64": lambda v: _dtype.uint(64, nullable=v is None),
    "Float32": lambda v: _dtype.float_(32, nullable=v is None),
    "Float64": lambda v: _dtype.float_(64, nullable=v is None),
    "Null": lambda v: _dtype.null(),
    "String": lambda v: _dtype.utf8(nullable=v is None),
    "Binary": lambda v: _dtype.binary(nullable=v is None),
}


def _polars_to_vortex(expr: dict[str, Any]) -> ve.Expr:
    """Convert a Polars expression to a Vortex expression."""
    if "BinaryExpr" in expr:
        expr = expr["BinaryExpr"]
        lhs = _polars_to_vortex(expr["left"])
        rhs = _polars_to_vortex(expr["right"])
        op = expr["op"]

        if op not in _OPS:
            raise NotImplementedError(f"Unsupported Polars binary operator: {op}")
        return _OPS[op](lhs, rhs)

    if "Ternary" in expr:
        node = expr["Ternary"]
        return ve.zip_(*[_polars_to_vortex(node[k]) for k in ("predicate", "truthy", "falsy")])
    if "Column" in expr:
        return ve.column(expr["Column"])
    if "Cast" in expr:
        return _cast_datetime_literal(expr["Cast"])

    # See https://github.com/pola-rs/polars/pull/21849
    if "Scalar" in expr:
        scalar = expr["Scalar"]

        if "Null" in scalar:
            value = None
            dtype = "Null"
        elif "String" in scalar:
            value = scalar["String"]
            dtype = "String"
        elif "Int" in scalar:
            value = scalar["Int"]
            dtype = "Int64"
        elif "Float" in scalar:
            value = scalar["Float"]
            dtype = "Float64"
        elif "Float32" in scalar:
            value = scalar["Float32"]
            dtype = "Float32"
        elif "Float64" in scalar:
            value = scalar["Float64"]
            dtype = "Float64"
        elif "Int32" in scalar:
            value = scalar["Int32"]
            dtype = "Int32"
        elif "Int64" in scalar:
            value = scalar["Int64"]
            dtype = "Int64"
        elif "Time" in scalar:
            return _temporal_literal(scalar["Time"], pa.time64("ns"))
        elif "Decimal" in scalar:
            # Polars <1.35 omits the precision: [value, scale].
            if len(scalar["Decimal"]) == 2:
                value, scale = scalar["Decimal"]
                precision = 38
            else:
                value, precision, scale = scalar["Decimal"]
            return ve.literal(_dtype.decimal(precision=precision, scale=scale), value)
        elif "Date" in scalar:
            return _temporal_literal(scalar["Date"], pa.date32())
        elif "Binary" in scalar:
            return ve.literal(_dtype.binary(), bytes(scalar["Binary"]))
        elif "Datetime" in scalar:
            return _datetime_literal(scalar["Datetime"])
        elif len(scalar) == 1 and next(iter(scalar)) in _LITERAL_TYPES:
            dtype, value = next(iter(scalar.items()))
        else:
            raise ValueError(f"Cannot convert to Vortex: unsupported Polars scalar value type {scalar}")

        return ve.literal(_LITERAL_TYPES[dtype](value), value)

    if "Literal" in expr:
        expr = expr["Literal"]

        literal_type = next(iter(expr.keys()), None)

        if literal_type == "Scalar":
            return _polars_to_vortex(expr)

        # Special-case Series
        if literal_type == "Series":
            raise ValueError

        # Special-case date-times
        if literal_type == "DateTime":
            return _datetime_literal(expr[literal_type])

        # Unwrap 'Dyn' scalars, whose type hasn't been established yet.
        # (post https://github.com/pola-rs/polars/pull/21849)
        if literal_type == "Dyn":
            expr = expr["Dyn"]
            literal_type = next(iter(expr.keys()), None)

        if literal_type not in _LITERAL_TYPES:
            raise NotImplementedError(f"Unsupported Polars literal type: {literal_type}")
        value = expr[literal_type]
        return ve.literal(_LITERAL_TYPES[literal_type](value), value)

    if "Function" in expr:
        expr = expr["Function"]

        # The members of `is_in` are a list literal, which is not a scalar of its own.
        is_in = expr["function"].get("Boolean", {}) if isinstance(expr["function"], dict) else {}
        if isinstance(is_in, dict) and "IsIn" in is_in:
            needle, members = expr["input"]
            return _is_in(_polars_to_vortex(needle), members, nulls_equal=is_in["IsIn"]["nulls_equal"])

        _inputs = [_polars_to_vortex(e) for e in expr["input"]]

        if expr["function"] == "FillNull":
            if "Literal" in expr["input"][1]:
                return ve.fill_null(_inputs[0], _inputs[1])
            return ve.zip_(ve.is_null(_inputs[0]), _inputs[1], _inputs[0])
        fn = expr["function"]
        if isinstance(fn, dict) and "FieldByName" in fn.get("StructExpr", {}):
            return ve.get_item(fn["StructExpr"]["FieldByName"], _inputs[0])
        if isinstance(fn, dict) and "ReplaceTimeZone" in fn.get("TemporalExpr", {}):
            time_zone, non_existent = fn["TemporalExpr"]["ReplaceTimeZone"]
            if isinstance(time_zone, dict):
                time_zone = time_zone["inner"]
            if non_existent not in ("Raise", "Null"):
                raise NotImplementedError(f"Unsupported Polars nonexistent-time policy: {non_existent}")
            return ve.replace_time_zone(
                _inputs[0],
                time_zone,
                ambiguous=_inputs[1],
                non_existent="raise" if non_existent == "Raise" else "null",
            )

        if "Boolean" in fn:
            fn = fn["Boolean"]

            if "IsBetween" in fn:
                closed = fn["IsBetween"]["closed"]
                lower = _GT_EQ if closed in ("Both", "Left") else _GT
                upper = _LT_EQ if closed in ("Both", "Right") else _LT
                return lower(_inputs[0], _inputs[1]) & upper(_inputs[0], _inputs[2])

            if fn == "IsNotNull":
                return ve.is_not_null(_inputs[0])

            if fn == "IsNull":
                return ve.is_null(_inputs[0])

            if fn == "Not":
                return ve.not_(_inputs[0])

        if "StringExpr" in fn:
            fn = fn["StringExpr"]
            if "Contains" in fn:
                raise ValueError("Unsupported Polars StringExpr.Contains")

        raise NotImplementedError(f"Unsupported Polars function: {fn}")

    raise NotImplementedError(f"Unsupported Polars expression: {expr}")


def _is_in(needle: ve.Expr, members: dict[str, Any], *, nulls_equal: bool) -> ve.Expr:
    """``needle.is_in(members)`` for a literal list of members, with the null semantics of Polars.

    Polars ignores a null member unless nulls are equal, and a null needle gives null, even against
    an empty list. Vortex's SQL null semantics agree with that for a list without a null, and its
    default semantics for a list with one, which cannot be empty. With nulls equal, a null needle is
    a member exactly when the list holds a null.
    """
    values = _literal_list(members)
    has_null = values.null_count > 0

    dtype = _dtype.list_(_dtype.DType.from_arrow(values.type))
    members_expr = ve.literal(dtype, values.to_pylist())

    # Polars makes -0.0 equal to +0.0 and makes all NaNs equal, as in its comparisons.
    float_order = "canonical" if pa.types.is_floating(values.type) else "total_order"

    if nulls_equal:
        return ve.fill_null(_expr.list_contains(members_expr, needle, float_order=float_order), has_null)
    if has_null:
        return _expr.list_contains(members_expr, needle, float_order=float_order)
    return _expr.in_list(needle, members_expr, float_order=float_order)


def _literal_list(expr: dict[str, Any]) -> pa.Array[pa.Scalar[Any]]:
    """The members of ``is_in``: a Polars list scalar, or a series of one list, as an Arrow array.

    Polars writes both as an Arrow IPC stream. A list scalar holds the members as its values, and
    an imploded series holds them as the list of its one row.
    """
    while "Alias" in expr:
        expr = expr["Alias"][0]
    literal = expr.get("Literal", {})

    if "Series" in literal:
        series = _ipc_values(literal["Series"])
        if not isinstance(series, pa.ListArray | pa.LargeListArray) or len(series) != 1:
            raise NotImplementedError(f"Unsupported Polars is_in series: {series.type} of {len(series)} rows")
        return series.flatten()

    if "List" in literal.get("Scalar", {}):
        return _ipc_values(literal["Scalar"]["List"])

    raise NotImplementedError(f"Unsupported Polars is_in members: {expr}")


def _ipc_values(raw: list[int]) -> pa.Array[pa.Scalar[Any]]:
    """The one column of an Arrow IPC stream that Polars writes for a literal."""
    return pa.ipc.open_stream(bytes(raw)).read_all().column(0).combine_chunks()


def _datetime_literal(data: list[Any]) -> ve.Expr:
    value, unit, tz = data
    return _temporal_literal(value, _datetime_type(unit, tz))


def _cast_datetime_literal(node: dict[str, Any]) -> ve.Expr:
    """Fold a Polars cast of a datetime literal into the literal.

    Polars 1.x serializes a time zone aware datetime literal as its wall-clock time labelled UTC,
    cast to a naive datetime, and then given its time zone with ``replace_time_zone``. Vortex casts
    a timestamp only to a finer unit in the same time zone, so Arrow applies the cast to the
    literal here. Like Polars, Arrow removes the time zone without changing the stored value.
    Unlike Polars, it rejects a change of unit that loses precision, which leaves that predicate
    to Polars.
    """
    try:
        value, unit, tz = node["expr"]["Literal"]["Scalar"]["Datetime"]
        target_unit, target_tz = node["dtype"]["Literal"]["Datetime"]
    except (KeyError, TypeError, ValueError) as e:
        raise NotImplementedError(f"Unsupported Polars cast: {node}") from e

    array = pa.array([value], type=_datetime_type(unit, tz)).cast(_datetime_type(target_unit, target_tz))
    return _arrow_literal(array)


def _datetime_type(unit: str, tz: str | dict[str, str] | None) -> pa.DataType:
    units: dict[str, Literal["s", "ms", "us", "ns"]] = {
        "Nanoseconds": "ns",
        "Microseconds": "us",
        "Milliseconds": "ms",
        "Seconds": "s",
    }
    if unit not in units:
        raise NotImplementedError(f"Unsupported Polars date time unit: {unit}")
    if isinstance(tz, dict):
        tz = tz["inner"]
    if tz is None:
        return pa.timestamp(units[unit])
    return pa.timestamp(units[unit], tz=tz)


def _temporal_literal(value: int | None, arrow_type: pa.DataType) -> ve.Expr:
    return _arrow_literal(pa.array([value], type=arrow_type))


def _arrow_literal(array: pa.Array[pa.Scalar[Any]]) -> ve.Expr:
    """A Vortex literal of the one value in ``array``."""
    vortex_array = Array.from_arrow(array)
    return ve.literal(vortex_array.dtype, vortex_array.scalar_at(0))
