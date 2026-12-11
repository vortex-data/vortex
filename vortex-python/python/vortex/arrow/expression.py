# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING, cast, overload

import pyarrow as pa
import pyarrow.compute as pc
from google.protobuf import any_pb2, empty_pb2
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from google.protobuf.descriptor_pool import DescriptorPool
from google.protobuf.message import Message
from google.protobuf.message_factory import GetMessageClass

if TYPE_CHECKING:
    from substrait.extended_expression_pb2 import ExtendedExpression

from vortex._lib.expr import Expr

from ..substrait import extended_expression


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
    # PyArrow's to_substrait doesn't support view types; map to string/binary.
    # This is safe because Vortex handles both equivalently.
    # If/When PyArrow to_substrait supports view types, revert.
    # Workaround for: https://github.com/vortex-data/vortex/issues/5759
    fields = []
    for field in schema:
        if field.type == pa.string_view():
            fields.append(field.with_type(pa.string()))
        elif field.type == pa.binary_view():
            fields.append(field.with_type(pa.binary()))
        else:
            fields.append(field)
    return pa.schema(fields)


@cache
def _arrow_expression_class() -> type[Message]:
    # PyArrow emits URI-based extensions. A newer installed Substrait schema
    # treats their fields as unknown, even when ParseFromString succeeds.
    pool = DescriptorPool()
    for dependency in (any_pb2.DESCRIPTOR, empty_pb2.DESCRIPTOR):
        pool.AddSerializedFile(dependency.serialized_pb)
    schema = files(__package__).joinpath("expression_schema.pb").read_bytes()
    for descriptor in FileDescriptorSet.FromString(schema).file:
        pool.Add(descriptor)
    return GetMessageClass(pool.FindMessageTypeByName("substrait.ExtendedExpression"))


def arrow_to_vortex(arrow_expression: pc.Expression, schema: pa.Schema) -> Expr:
    compat_schema = _schema_for_substrait(schema)
    payload = bytes(arrow_expression.to_substrait(compat_schema))
    substrait_object = cast("ExtendedExpression", _arrow_expression_class().FromString(payload))

    expressions = extended_expression(substrait_object)

    if len(expressions) < 0 or len(expressions) > 1:
        raise ValueError("arrow_to_vortex: extended expression must have exactly one child")
    return expressions[0]
