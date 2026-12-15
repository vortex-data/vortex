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
    # PyArrow's to_substrait doesn't support view types. Vortex treats these as equivalent.
    # https://github.com/vortex-data/vortex/issues/5759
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
    """Restore the field unit that Arrow normalizes to microseconds in timestamp_tz literals."""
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
    compat_schema = _schema_for_substrait(schema)
    try:
        serialized = arrow_expression.to_substrait(compat_schema)
    except pa.ArrowNotImplementedError:
        # A view scalar from the original dataset cannot bind against the converted field.
        normalized = _normalize_view_literals(arrow_expression)
        if normalized is None:
            raise
        serialized = normalized.to_substrait(compat_schema)

    substrait_object = ExtendedExpression()
    substrait_object.ParseFromString(bytes(serialized))

    for ref in substrait_object.referred_expr:
        _restore_timestamp_units(ref.expression, schema)
    expressions = extended_expression(substrait_object)

    if len(expressions) < 0 or len(expressions) > 1:
        raise ValueError("arrow_to_vortex: extended expression must have exactly one child")
    return expressions[0]
