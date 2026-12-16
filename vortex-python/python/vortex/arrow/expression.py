# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from typing import overload

import pyarrow as pa
import pyarrow.compute as pc

from vortex._lib.expr import Expr, _from_substrait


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

    expressions = _from_substrait(bytes(serialized))
    if len(expressions) != 1:
        raise ValueError("arrow_to_vortex: extended expression must have exactly one child")
    return expressions[0]
