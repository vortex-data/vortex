# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

from typing import overload

import pyarrow as pa
import pyarrow.compute as pc
from substrait.proto import (
    ExtendedExpression,
)

from vortex._lib.expr import Expr

from ..substrait import Expression, extended_expression, reference_segment


@overload
def ensure_vortex_expression(expression: None, *, schema: pa.Schema) -> None: ...
@overload
def ensure_vortex_expression(expression: pc.Expression | Expr, *, schema: pa.Schema) -> Expr: ...


def ensure_vortex_expression(expression: pc.Expression | Expr | None, *, schema: pa.Schema) -> Expr | None:
    if expression is None:
        return None
    if isinstance(expression, pc.Expression):
        return arrow_to_vortex(expression, schema)
    return expression


def _schema_for_substrait(schema: pa.Schema) -> pa.Schema:
    fields = []
    for field in schema:
        if field.type == pa.string_view():
            fields.append(field.with_type(pa.string()))
        elif field.type == pa.binary_view():
            fields.append(field.with_type(pa.binary()))
        else:
            fields.append(field)
    return pa.schema(fields)


def _restore_timestamp_units(expr: Expression, schema: pa.Schema) -> None:
    """Restore UTC literals to the original Arrow field unit before building a Vortex expression.

    PyArrow encodes seconds and milliseconds as microseconds in Substrait's timestamp_tz.
    Only the adapter has the original Arrow schema to undo that conversion exactly.
    """
    if not expr.HasField("scalar_function"):
        return
    args = expr.scalar_function.arguments
    for arg in args:
        if arg.HasField("value"):
            _restore_timestamp_units(arg.value, schema)
    if len(args) != 2:
        return
    for field, scalar in ((args[0].value, args[1].value), (args[1].value, args[0].value)):
        if not scalar.literal.HasField("timestamp_tz") or not field.selection.HasField("direct_reference"):
            continue
        path = reference_segment(field.selection.direct_reference)
        if len(path) != 1:
            continue
        dtype = schema.field(path[0]).type
        if not isinstance(dtype, pa.TimestampType) or dtype.tz != "UTC" or dtype.unit not in ("s", "ms"):
            continue
        divisor, precision = (1_000_000, 0) if dtype.unit == "s" else (1_000, 3)
        value, remainder = divmod(scalar.literal.timestamp_tz, divisor)
        if remainder:
            raise ValueError(f"UTC timestamp literal cannot be represented exactly in {dtype.unit}")
        timestamp = scalar.literal.precision_timestamp_tz
        timestamp.precision = precision
        timestamp.value = value


def arrow_to_vortex(arrow_expression: pc.Expression, schema: pa.Schema) -> Expr:
    try:
        serialized = arrow_expression.to_substrait(schema)
    except pa.ArrowNotImplementedError:
        # Arrow binds comparisons before emitting Substrait. PyArrow 25 supports view
        # scalars against view fields, but Python str/bytes literals need ordinary fields
        # until https://github.com/apache/arrow/pull/55171 ships.
        compat_schema = _schema_for_substrait(schema)
        if compat_schema == schema:
            raise
        serialized = arrow_expression.to_substrait(compat_schema)

    substrait_object = ExtendedExpression()
    substrait_object.ParseFromString(bytes(serialized))

    for ref in substrait_object.referred_expr:
        _restore_timestamp_units(ref.expression, schema)
    expressions = extended_expression(substrait_object)

    if len(expressions) < 0 or len(expressions) > 1:
        raise ValueError("arrow_to_vortex: extended expression must have exactly one child")
    return expressions[0]
