# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Compatibility helpers for callers with Python Substrait protobuf messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._lib import expr as _expr

if TYPE_CHECKING:
    from substrait.algebra_pb2 import Expression
    from substrait.extended_expression_pb2 import ExtendedExpression


def literal(substrait_object: Expression.Literal) -> _expr.Expr:
    """Convert a standalone Substrait literal to a Vortex expression."""
    return _expr._substrait_literal(substrait_object.SerializeToString())


def extended_expression(substrait_object: ExtendedExpression) -> list[_expr.Expr]:
    """Convert all expression references in a Substrait message, in order."""
    return _expr._from_substrait(substrait_object.SerializeToString())
