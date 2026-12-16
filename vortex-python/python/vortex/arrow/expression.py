# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

from typing import Any, overload

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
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


def _field_for_substrait(field: pa.Field[Any]) -> pa.Field[Any]:
    if field.type == pa.string_view():
        return field.with_type(pa.string())
    if field.type == pa.binary_view():
        return field.with_type(pa.binary())
    return field


def _schema_for_substrait(schema: pa.Schema) -> pa.Schema:
    return pa.schema([_field_for_substrait(field) for field in schema])


def _normalize_view_literals(expression: pc.Expression) -> pc.Expression | None:
    # PyArrow exposes no visitor for an Expression. Its reduction stores scalar literals as
    # one-row IPC columns and the expression tree in ordered, repeated metadata keys. Replace
    # just the view columns so compound predicates keep all their references.
    reduction = expression.__reduce__()
    if isinstance(reduction, str) or len(reduction) != 2:
        return None
    restore, args = reduction
    if len(args) != 1 or not isinstance(args[0], pa.Buffer):
        return None
    batch = ipc.open_file(args[0]).get_batch(0)
    if batch.num_rows != 1:
        return None
    original = batch
    for i, field in enumerate(batch.schema):
        target = _field_for_substrait(field)
        if target.type != field.type:
            # PyArrow 17 has no view-to-string or view-to-binary cast kernels.
            column = pa.array([batch.column(i)[0].as_py()], type=target.type)
            batch = batch.set_column(i, target, column)
    if batch is original:
        return None

    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, batch.schema) as writer:
        writer.write_batch(batch)
    normalized = restore(sink.getvalue())
    return normalized if isinstance(normalized, pc.Expression) else None


def _restore_timestamp_units(expr: Expression, schema: pa.Schema) -> None:
    """Restore UTC literals to the original Arrow field unit before building a Vortex expression.

    PyArrow encodes seconds and milliseconds as microseconds in Substrait's timestamp_tz.
    Use the field unit when decoding them so Vortex compares values at the same precision.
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


def _serialize_for_substrait(expression: pc.Expression, schema: pa.Schema) -> bytes:
    # Arrow binds comparisons before emitting Substrait. Since PyArrow 25 it can
    # compare two views directly. Mixed comparisons need apache/arrow#55171.
    try:
        return bytes(expression.to_substrait(schema))
    except pa.ArrowNotImplementedError as error:
        # Leave unrelated missing kernels alone. Arrow includes the operand types
        # in the diagnostic when it cannot bind a comparison.
        if "string_view" not in str(error) and "binary_view" not in str(error):
            raise
        # Ordinary Python str/bytes literals only need the field types changed.
        compat_schema = _schema_for_substrait(schema)
        if compat_schema != schema:
            try:
                return bytes(expression.to_substrait(compat_schema))
            except pa.ArrowNotImplementedError:
                pass

        # Older Arrow versions and mixed predicates can also require rewriting
        # view scalars. Only pay for the in-memory IPC round trip as a last resort.
        normalized = _normalize_view_literals(expression)
        if normalized is None:
            raise
        return bytes(normalized.to_substrait(compat_schema))


def arrow_to_vortex(arrow_expression: pc.Expression, schema: pa.Schema) -> Expr:
    substrait_object = ExtendedExpression()
    substrait_object.ParseFromString(_serialize_for_substrait(arrow_expression, schema))

    for ref in substrait_object.referred_expr:
        _restore_timestamp_units(ref.expression, schema)
    expressions = extended_expression(substrait_object)

    if len(expressions) < 0 or len(expressions) > 1:
        raise ValueError("arrow_to_vortex: extended expression must have exactly one child")
    return expressions[0]
