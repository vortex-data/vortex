# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import pyarrow as pa
from google.protobuf.internal.containers import RepeatedCompositeFieldContainer

if TYPE_CHECKING:
    from substrait.algebra_pb2 import Expression, FunctionArgument
    from substrait.extended_expression_pb2 import ExpressionReference, ExtendedExpression
    from substrait.extensions.extensions_pb2 import (
        SimpleExtensionDeclaration,
        SimpleExtensionURI,  # ty: ignore[deprecated]
    )
    from substrait.type_pb2 import NamedStruct, Type
else:
    try:
        # substrait >= 0.27
        from substrait.algebra_pb2 import Expression, FunctionArgument
        from substrait.extended_expression_pb2 import ExpressionReference, ExtendedExpression
        from substrait.extensions.extensions_pb2 import SimpleExtensionDeclaration, SimpleExtensionURI
        from substrait.type_pb2 import NamedStruct, Type
    except ImportError:
        # substrait < 0.27
        from substrait.gen.proto.algebra_pb2 import Expression, FunctionArgument
        from substrait.gen.proto.extended_expression_pb2 import ExpressionReference, ExtendedExpression
        from substrait.gen.proto.extensions.extensions_pb2 import SimpleExtensionDeclaration, SimpleExtensionURI
        from substrait.gen.proto.type_pb2 import NamedStruct, Type

from ._lib import dtype as _dtype
from ._lib import expr as _expr
from ._lib.arrays import Array
from ._lib.scalar import Scalar, scalar

ExtensionTypes = dict[int, str]
TypeVariations = dict[int, str]
IntWidth = Literal[8, 16, 32, 64]


def literal(substrait_object: Expression.Literal) -> _expr.Expr:
    return _literal(substrait_object, extension_types={}, type_variations={})


def _literal(
    substrait_object: Expression.Literal,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    dtype, value = _literal_value(substrait_object, extension_types=extension_types, type_variations=type_variations)
    return _expr.literal(dtype, value)


def _literal_value(
    substrait_object: Expression.Literal,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
    force_nullable: bool = False,
) -> tuple[_dtype.DType, object]:
    """The dtype and the Python value of a Substrait literal."""
    nullable = force_nullable or substrait_object.nullable
    match substrait_object.WhichOneof("literal_type"):
        case "boolean":
            return (_dtype.bool_(nullable=nullable), substrait_object.boolean)
        case "i8":
            return (_dtype.int_(8, nullable=nullable), substrait_object.i8)
        case "i16":
            return (_dtype.int_(16, nullable=nullable), substrait_object.i16)
        case "i32":
            return (_dtype.int_(32, nullable=nullable), substrait_object.i32)
        case "i64":
            return (_dtype.int_(64, nullable=nullable), substrait_object.i64)
        case "fp32":
            return (_dtype.float_(32, nullable=nullable), substrait_object.fp32)
        case "fp64":
            return (_dtype.float_(64, nullable=nullable), substrait_object.fp64)
        case "decimal":
            substrait_decimal = substrait_object.decimal
            return (
                _dtype.decimal(
                    precision=substrait_decimal.precision,
                    scale=substrait_decimal.scale,
                    nullable=nullable,
                ),
                int.from_bytes(substrait_decimal.value, byteorder="little", signed=True),
            )
        case "string":
            return (_dtype.utf8(nullable=nullable), substrait_object.string)
        case "fixed_char":
            if not substrait_object.fixed_char:
                raise ValueError("Substrait fixed_char must contain at least one character")
            return (_dtype.utf8(nullable=nullable), substrait_object.fixed_char)
        case "var_char":
            text = substrait_object.var_char
            if text.length < 1 or len(text.value) > text.length:
                raise ValueError("Invalid Substrait var_char length")
            return (_dtype.utf8(nullable=nullable), text.value)
        case "uuid":
            # Substrait stores the 16 UUID bytes in network order.
            if len(substrait_object.uuid) != 16:
                raise ValueError("Substrait UUID literals must contain 16 bytes")
            return (_uuid_dtype(nullable), UUID(bytes=substrait_object.uuid))
        case "binary":
            return (_dtype.binary(nullable=nullable), substrait_object.binary)
        case "fixed_binary":
            value = substrait_object.fixed_binary
            return (_dtype.fixed_size_binary(len(value), nullable=nullable), value)
        case "timestamp":
            # The unit here is from the substrait definition
            return (
                _dtype.timestamp(unit="us", nullable=nullable),
                _temporal_scalar(substrait_object.timestamp, pa.timestamp("us")),
            )
        case "precision_timestamp":
            unit = _precision_to_unit("precision_timestamp", substrait_object.precision_timestamp.precision)
            return (
                _dtype.timestamp(unit=unit, nullable=nullable),
                _temporal_scalar(substrait_object.precision_timestamp.value, pa.timestamp(unit)),
            )
        case "timestamp_tz":
            # Substrait represents instants in UTC, in microseconds unless precision is given.
            return (
                _dtype.timestamp(unit="us", tz="UTC", nullable=nullable),
                _temporal_scalar(substrait_object.timestamp_tz, pa.timestamp("us", tz="UTC")),
            )
        case "precision_timestamp_tz":
            timestamp = substrait_object.precision_timestamp_tz
            unit = _precision_to_unit("precision_timestamp_tz", timestamp.precision)
            return (
                _dtype.timestamp(unit=unit, tz="UTC", nullable=nullable),
                _temporal_scalar(timestamp.value, pa.timestamp(unit, tz="UTC")),
            )
        case "date":
            # The unit here is from the substrait definition
            return (
                _dtype.date(unit="days", nullable=nullable),
                _temporal_scalar(substrait_object.date, pa.date32()),
            )
        case "time":
            # The unit here is from the substrait definition
            return (
                _dtype.time(unit="us", nullable=nullable),
                _temporal_scalar(substrait_object.time, pa.time64("us")),
            )
        case "precision_time":
            unit = _precision_to_unit("precision_time", substrait_object.precision_time.precision)
            arrow_type = pa.time32(unit) if unit in ("s", "ms") else pa.time64(unit)
            return (
                _dtype.time(unit=unit, nullable=nullable),
                _temporal_scalar(substrait_object.precision_time.value, arrow_type),
            )
        case "null":
            return (
                _type_to_dtype(
                    substrait_object.null,
                    force_nullable=True,
                    extension_types=extension_types,
                    type_variations=type_variations,
                ),
                None,
            )
        case "list":
            items = substrait_object.list.values
            if not items:
                raise ValueError("Use empty_list to specify the element type of an empty Substrait list")
            # A typed null makes the element type nullable regardless of its position.
            element_nullable = any(
                item.HasField("null") or item.nullable or item.empty_list.nullability == Type.NULLABILITY_NULLABLE
                for item in items
            )
            members = [
                _literal_value(
                    item,
                    extension_types=extension_types,
                    type_variations=type_variations,
                    force_nullable=element_nullable,
                )
                for item in items
            ]
            element = _list_element_type([dtype for dtype, _ in members])
            return (_dtype.list_(element, nullable=nullable), [value for _, value in members])
        case "empty_list":
            # The element type and the list's own nullability live on Type.List.
            dtype = _type_to_dtype(
                Type(list=substrait_object.empty_list),
                force_nullable=force_nullable,
                extension_types=extension_types,
                type_variations=type_variations,
            )
            return (dtype, [])
        case "interval_year_to_month":
            raise NotImplementedError
        case "interval_day_to_second":
            raise NotImplementedError
        case "interval_compound":
            raise NotImplementedError
        case "struct":
            raise NotImplementedError
        case "map":
            raise NotImplementedError
        case "empty_map":
            # substrait_object.empty_map is a Type which needs to be converted
            raise NotImplementedError
        case "user_defined":
            raise NotImplementedError
        case literal_type:
            raise ValueError(f"unknown literal_type {literal_type}")


def _list_element_type(types: list[_dtype.DType]) -> _dtype.DType:
    first = types[0]
    if all(dtype == first for dtype in types):
        return first

    # Empty lists declare the child type while populated lists infer it from values.
    # Merge the nullable flags at every depth, keeping the leaf types strict.
    def merge(fields: list["pa.Field[Any]"]) -> "pa.Field[Any]":
        nullable = any(field.nullable for field in fields)
        dtype = fields[0].type
        list_types = (pa.ListType, pa.LargeListType, pa.ListViewType, pa.LargeListViewType)
        children = [field.type.value_field for field in fields if isinstance(field.type, list_types)]
        if len(children) == len(fields):
            dtype = pa.list_(merge(children))
        elif any(field.type != dtype for field in fields):
            raise ValueError("Substrait list elements must share a type")
        return pa.field("item", dtype, nullable=nullable)

    field = merge([pa.field("item", dtype.to_arrow_type(), nullable=dtype.is_nullable()) for dtype in types])
    return _dtype.DType.from_arrow(field.type, non_nullable=not field.nullable)


def _uuid_dtype(nullable: bool) -> _dtype.DType:
    if hasattr(pa, "uuid"):
        return _dtype.DType.from_arrow(pa.uuid(), non_nullable=not nullable)
    if nullable:
        raise NotImplementedError("Nullable UUID literals require PyArrow 18 or newer")
    return scalar(UUID(int=0)).dtype


def _temporal_scalar(value: int, arrow_type: pa.DataType) -> Scalar:
    """The temporal scalar of ``value``, a count of the units of ``arrow_type``.

    Vortex does not cast an integer to a temporal dtype, so Arrow builds the value.
    """
    return Array.from_arrow(pa.array([value], type=arrow_type)).scalar_at(0)


def _type_to_dtype(
    substrait_type: Type,
    *,
    force_nullable: bool = False,
    extension_types: ExtensionTypes | None = None,
    type_variations: TypeVariations | None = None,
) -> _dtype.DType:
    extension_types = extension_types or {}
    type_variations = type_variations or {}

    match substrait_type.WhichOneof("kind"):
        case "bool":
            return _dtype.bool_(nullable=_nullability(substrait_type.bool.nullability, force_nullable=force_nullable))
        case "i8":
            return _integer_dtype(
                8,
                substrait_type.i8.type_variation_reference,
                substrait_type.i8.nullability,
                force_nullable=force_nullable,
                type_variations=type_variations,
            )
        case "i16":
            return _integer_dtype(
                16,
                substrait_type.i16.type_variation_reference,
                substrait_type.i16.nullability,
                force_nullable=force_nullable,
                type_variations=type_variations,
            )
        case "i32":
            return _integer_dtype(
                32,
                substrait_type.i32.type_variation_reference,
                substrait_type.i32.nullability,
                force_nullable=force_nullable,
                type_variations=type_variations,
            )
        case "i64":
            return _integer_dtype(
                64,
                substrait_type.i64.type_variation_reference,
                substrait_type.i64.nullability,
                force_nullable=force_nullable,
                type_variations=type_variations,
            )
        case "fp32":
            return _dtype.float_(
                32,
                nullable=_nullability(substrait_type.fp32.nullability, force_nullable=force_nullable),
            )
        case "fp64":
            return _dtype.float_(
                64,
                nullable=_nullability(substrait_type.fp64.nullability, force_nullable=force_nullable),
            )
        case "string":
            return _dtype.utf8(nullable=_nullability(substrait_type.string.nullability, force_nullable=force_nullable))
        case "fixed_char":
            return _dtype.utf8(
                nullable=_nullability(substrait_type.fixed_char.nullability, force_nullable=force_nullable),
            )
        case "varchar":
            return _dtype.utf8(
                nullable=_nullability(substrait_type.varchar.nullability, force_nullable=force_nullable),
            )
        case "uuid":
            return _uuid_dtype(_nullability(substrait_type.uuid.nullability, force_nullable=force_nullable))
        case "binary":
            return _dtype.binary(
                nullable=_nullability(substrait_type.binary.nullability, force_nullable=force_nullable)
            )
        case "fixed_binary":
            fixed_binary = substrait_type.fixed_binary
            return _dtype.fixed_size_binary(
                fixed_binary.length,
                nullable=_nullability(fixed_binary.nullability, force_nullable=force_nullable),
            )
        case "decimal":
            return _dtype.decimal(
                precision=substrait_type.decimal.precision,
                scale=substrait_type.decimal.scale,
                nullable=_nullability(substrait_type.decimal.nullability, force_nullable=force_nullable),
            )
        case "date":
            return _dtype.date(
                unit="days",
                nullable=_nullability(substrait_type.date.nullability, force_nullable=force_nullable),
            )
        case "time":
            return _dtype.time(
                unit="us",
                nullable=_nullability(substrait_type.time.nullability, force_nullable=force_nullable),
            )
        case "precision_time":
            return _dtype.time(
                unit=_precision_to_unit("precision_time", substrait_type.precision_time.precision),
                nullable=_nullability(
                    substrait_type.precision_time.nullability,
                    force_nullable=force_nullable,
                ),
            )
        case "timestamp":
            return _dtype.timestamp(
                unit="us",
                nullable=_nullability(substrait_type.timestamp.nullability, force_nullable=force_nullable),
            )
        case "precision_timestamp":
            return _dtype.timestamp(
                unit=_precision_to_unit("precision_timestamp", substrait_type.precision_timestamp.precision),
                nullable=_nullability(
                    substrait_type.precision_timestamp.nullability,
                    force_nullable=force_nullable,
                ),
            )
        case "timestamp_tz":
            return _dtype.timestamp(
                unit="us",
                tz="UTC",
                nullable=_nullability(
                    substrait_type.timestamp_tz.nullability,
                    force_nullable=force_nullable,
                ),
            )
        case "precision_timestamp_tz":
            return _dtype.timestamp(
                unit=_precision_to_unit(
                    "precision_timestamp_tz",
                    substrait_type.precision_timestamp_tz.precision,
                ),
                tz="UTC",
                nullable=_nullability(
                    substrait_type.precision_timestamp_tz.nullability,
                    force_nullable=force_nullable,
                ),
            )
        case "list":
            return _dtype.list_(
                _type_to_dtype(
                    substrait_type.list.type,
                    extension_types=extension_types,
                    type_variations=type_variations,
                ),
                nullable=_nullability(substrait_type.list.nullability, force_nullable=force_nullable),
            )
        case "user_defined":
            return _user_defined_dtype(
                substrait_type.user_defined.type_reference,
                substrait_type.user_defined.type_variation_reference,
                substrait_type.user_defined.nullability,
                force_nullable=force_nullable,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case "struct":
            raise NotImplementedError("Substrait null struct literals are not supported because field names are absent")
        case "map":
            raise NotImplementedError("Substrait map types are not supported")
        case kind:
            raise NotImplementedError(f"Substrait type {kind} is not supported")


def _integer_dtype(
    width: IntWidth,
    type_variation_reference: int,
    nullability: int,
    *,
    force_nullable: bool,
    type_variations: TypeVariations,
) -> _dtype.DType:
    nullable = _nullability(nullability, force_nullable=force_nullable)
    if _is_unsigned_integer_name(type_variations.get(type_variation_reference), width):
        return _dtype.uint(width, nullable=nullable)
    return _dtype.int_(width, nullable=nullable)


def _user_defined_dtype(
    type_reference: int,
    type_variation_reference: int,
    nullability: int,
    *,
    force_nullable: bool,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _dtype.DType:
    nullable = _nullability(nullability, force_nullable=force_nullable)

    # PyArrow's `to_substrait()` currently encodes unsigned integers as Arrow-defined
    # user-defined types named `u8`/`u16`/`u32`/`u64`, even though core Substrait does not
    # define unsigned simple types:
    # https://github.com/apache/arrow/blob/main/format/substrait/extension_types.yaml
    extension_name = extension_types.get(type_reference)
    match extension_name:
        case "u8":
            return _dtype.uint(8, nullable=nullable)
        case "u16":
            return _dtype.uint(16, nullable=nullable)
        case "u32":
            return _dtype.uint(32, nullable=nullable)
        case "u64":
            return _dtype.uint(64, nullable=nullable)
        case _:
            pass

    variation_name = type_variations.get(type_variation_reference)
    match variation_name:
        case "u8":
            return _dtype.uint(8, nullable=nullable)
        case "u16":
            return _dtype.uint(16, nullable=nullable)
        case "u32":
            return _dtype.uint(32, nullable=nullable)
        case "u64":
            return _dtype.uint(64, nullable=nullable)
        case _:
            pass

    raise NotImplementedError(f"Substrait user-defined type {extension_name or type_reference} is not supported")


def _is_unsigned_integer_name(name: str | None, width: IntWidth | None = None) -> bool:
    if name is None:
        return False

    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    if width is not None and normalized in {f"u{width}", f"uint{width}", f"unsigned_{width}"}:
        return True
    return normalized.startswith("unsigned")


def _nullability(nullability: int, *, force_nullable: bool = False) -> bool:
    if force_nullable:
        return True
    match nullability:
        case 1:
            return True
        case 2:
            return False
        case other:
            raise ValueError(f"Unknown Substrait nullability {other}")


def _precision_to_unit(type_: str, p: int) -> Literal["s", "ms", "us", "ns"]:
    match p:
        case 0:
            return "s"
        case 3:
            return "ms"
        case 6:
            return "us"
        case 9:
            return "ns"
        case other:
            raise ValueError(f"{type_} with a precision of {other} is not supported with Vortex")


def field_reference(substrait_object: Expression.FieldReference, schema: NamedStruct) -> _expr.Expr:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/algebra.proto#L1415
    match substrait_object.WhichOneof("reference_type"):
        case "direct_reference":
            segments = reference_segment(substrait_object.direct_reference)
            if len(segments) == 0 or len(segments) > 1:
                raise NotImplementedError
            arrow_field_name = schema.names[segments[0]]
            return _expr.column(arrow_field_name)
        case "masked_reference":
            raise NotImplementedError
        case reference_type:
            raise ValueError(f"unknown reference_type {reference_type}")


def reference_segment(substrait_object: Expression.ReferenceSegment) -> list[int]:
    # NB: The field ids are returned in reverse order i.e. [deepest, next_deepest, ..., top_level]
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/algebra.proto#L1312
    match substrait_object.WhichOneof("reference_type"):
        case "map_key":
            raise NotImplementedError
        case "struct_field":
            return struct_field(substrait_object.struct_field)
        case "list_element":
            raise NotImplementedError
        case reference_type:
            raise ValueError(f"unknown reference_type {reference_type}")


def struct_field(substrait_object: Expression.ReferenceSegment.StructField) -> list[int]:
    if substrait_object.HasField("child"):
        segment = reference_segment(substrait_object.child)
        segment.append(substrait_object.field)
        return segment
    else:
        return [substrait_object.field]


def scalar_function(
    substrait_object: Expression.ScalarFunction,
    functions: list[Callable[..., _expr.Expr]],
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/extensions/extensions.proto#L57
    function = functions[substrait_object.function_reference]
    arguments = [
        function_argument(
            argument,
            functions,
            schema,
            extension_types=extension_types,
            type_variations=type_variations,
        )
        for argument in substrait_object.arguments
    ]
    return function(*arguments)


def function_argument(
    substrait_object: FunctionArgument,
    functions: list[Callable[..., _expr.Expr]],
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/algebra.proto#L832
    match substrait_object.WhichOneof("arg_type"):
        case "enum":
            raise NotImplementedError
        case "type":
            raise NotImplementedError
        case "value":
            return expression(
                substrait_object.value,
                functions,
                schema,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case arg_type:
            raise ValueError(f"unknown arg_type {arg_type}")


def extension_function(
    substrait_object: SimpleExtensionDeclaration.ExtensionFunction,
    extension_uris: RepeatedCompositeFieldContainer[SimpleExtensionURI],  # ty: ignore[deprecated]
) -> Callable[..., _expr.Expr]:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/extensions/extensions.proto#L57
    match extension_uris[substrait_object.extension_uri_reference].uri:
        case "https://github.com/substrait-io/substrait/blob/main/extensions/functions_boolean.yaml":
            match substrait_object.name:
                case "or":
                    return operator.or_
                case "and":
                    return operator.and_
                case "xor":
                    return operator.__xor__
                case "not":
                    return _expr.not_
                case name:
                    raise NotImplementedError(f"Function name {name} not supported")
        case "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml":
            match substrait_object.name:
                case "equal":
                    return _comparison("eq")
                case "not_equal":
                    return _comparison("not_eq")
                case "lt":
                    return _comparison("lt")
                case "lte":
                    return _comparison("lt_eq")
                case "gt":
                    return _comparison("gt")
                case "gte":
                    return _comparison("gt_eq")
                case "is_null":
                    return _expr.is_null
                case "is_not_null":
                    return _expr.is_not_null
                case name:
                    raise NotImplementedError(f"Function name {name} not supported")
        case "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml":
            match substrait_object.name:
                case "add":
                    return operator.__add__
                case "subtract":
                    return operator.__sub__
                case "multiply":
                    return operator.__mul__
                case "divide":
                    return operator.__truediv__
                case name:
                    raise NotImplementedError(f"Arithmetic function {name} not supported")
        case uri:
            raise NotImplementedError(f"Extension URI {uri} not supported")


def _comparison(
    op: Literal["eq", "not_eq", "gt", "gt_eq", "lt", "lt_eq"],
) -> Callable[[_expr.Expr, _expr.Expr], _expr.Expr]:
    """A comparison that orders floats as PyArrow does, which produces these Substrait expressions.

    PyArrow compares floats with IEEE 754 semantics: ``-0.0`` equals ``+0.0``, and each comparison
    with a NaN is false, except ``!=``, which is true.
    """

    def compare(left: _expr.Expr, right: _expr.Expr) -> _expr.Expr:
        return _expr.compare(op, left, right, float_order="ieee754")

    return compare


def expression(
    substrait_object: Expression,
    functions: list[Callable[..., _expr.Expr]],
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/algebra.proto#L857
    match substrait_object.WhichOneof("rex_type"):
        case "literal":
            return _literal(
                substrait_object.literal,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case "selection":
            return field_reference(substrait_object.selection, schema)
        case "scalar_function":
            return scalar_function(
                substrait_object.scalar_function,
                functions,
                schema,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case "singular_or_list":
            return singular_or_list(
                substrait_object.singular_or_list,
                functions,
                schema,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case "window_function":
            raise NotImplementedError
        case "if_then":
            raise NotImplementedError
        case "cast":
            raise NotImplementedError
        case "subquery":
            raise NotImplementedError
        case "nested":
            raise NotImplementedError
        case rex_type:
            raise ValueError(f"unknown rex_type {rex_type}")


def singular_or_list(
    substrait_object: Expression.SingularOrList,
    functions: list[Callable[..., _expr.Expr]],
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    """``value IN (options...)``, with the semantics of the PyArrow ``is_in`` that produces it.

    PyArrow's ``is_in`` looks up the bits of a float, so ``-0.0`` is not in a set that holds
    ``+0.0``. The membership in Vortex also compares the bits of floats by default.

    PyArrow's ``is_in`` never gives null. A null value is an element only of a set that holds a
    null and does not skip nulls, and Substrait does not carry whether nulls are skipped. So a set
    of literals without a null is supported, and a null value is not an element of it.
    """
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/algebra.proto#L1095
    needle = expression(
        substrait_object.value,
        functions,
        schema,
        extension_types=extension_types,
        type_variations=type_variations,
    )

    members: list[tuple[_dtype.DType, object]] = []
    for option in substrait_object.options:
        if option.WhichOneof("rex_type") != "literal":
            raise NotImplementedError("Substrait IN lists support literal options only")
        members.append(_literal_value(option.literal, extension_types=extension_types, type_variations=type_variations))

    values = [value for _, value in members]
    if any(value is None for value in values):
        raise NotImplementedError("Substrait IN lists that hold a null are not supported")

    needle_dtype = _field_dtype(
        substrait_object.value, schema, extension_types=extension_types, type_variations=type_variations
    )
    member_dtype = members[0][0] if members else needle_dtype
    if any(dtype != member_dtype for dtype, _ in members):
        raise NotImplementedError("Substrait IN lists support options of one type only")
    if member_dtype is None:
        raise NotImplementedError("Substrait IN lists support an empty list of a field only")

    element = _member_dtype(member_dtype, needle_dtype)
    contains = _expr.list_contains(_expr.literal(_dtype.list_(element), values), needle)
    return _expr.fill_null(contains, False)


def _field_dtype(
    substrait_object: Expression,
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _dtype.DType | None:
    """The dtype of a top-level field reference, or ``None`` for any other expression."""
    if substrait_object.WhichOneof("rex_type") != "selection":
        return None
    selection = substrait_object.selection
    if selection.WhichOneof("reference_type") != "direct_reference":
        return None
    segments = reference_segment(selection.direct_reference)
    if len(segments) != 1:
        return None
    return _type_to_dtype(
        schema.struct.types[segments[0]],
        extension_types=extension_types,
        type_variations=type_variations,
    )


def _member_dtype(member: _dtype.DType, needle: _dtype.DType | None) -> _dtype.DType:
    """The element dtype of the set: the needle's, for numbers that PyArrow writes at their own width.

    PyArrow writes Python integers as 64-bit integers whatever the type of the field, and casts the
    set to that type itself. Integers take the needle's primitive type, and floats the needle's
    float type. Any other member keeps its own type.
    """
    if not isinstance(member, _dtype.PrimitiveDType) or not isinstance(needle, _dtype.PrimitiveDType):
        return member
    member_is_float = member.ptype in _FLOAT_PTYPES
    if member_is_float and needle.ptype not in _FLOAT_PTYPES:
        return member
    return needle


_FLOAT_PTYPES = (_dtype.PType.F16, _dtype.PType.F32, _dtype.PType.F64)


def expression_reference(
    substrait_object: ExpressionReference,
    functions: list[Callable[..., _expr.Expr]],
    schema: NamedStruct,
    *,
    extension_types: ExtensionTypes,
    type_variations: TypeVariations,
) -> _expr.Expr:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/extended__expression.proto#L16
    match substrait_object.WhichOneof("expr_type"):
        case "expression":
            return expression(
                substrait_object.expression,
                functions,
                schema,
                extension_types=extension_types,
                type_variations=type_variations,
            )
        case _:
            raise ValueError("unknown expr_type: {}")


def extended_expression(substrait_object: ExtendedExpression) -> list[_expr.Expr]:
    # https://github.com/substrait-io/substrait/blob/main/proto/substrait/extended__expression.proto#L27
    functions: list[Callable[..., _expr.Expr]] = []
    extension_types: ExtensionTypes = {}
    type_variations: TypeVariations = {}

    substrait_schema = substrait_object.base_schema
    extension_uris = substrait_object.extension_uris
    extensions = substrait_object.extensions
    expressions = substrait_object.referred_expr

    for extension in extensions:
        # https://github.com/substrait-io/substrait/blob/main/proto/substrait/extensions/extensions.proto#L25
        match extension.WhichOneof("mapping_type"):
            case "extension_type":
                extension_types[extension.extension_type.type_anchor] = extension.extension_type.name
                # Arrow can declare extension-backed types like `null` in the schema even when the
                # expression only references functions. Those declarations do not participate in
                # function_reference indexing.
                continue
            case "extension_type_variation":
                type_variations[extension.extension_type_variation.type_variation_anchor] = (
                    extension.extension_type_variation.name
                )
                continue
            case "extension_function":
                functions.append(extension_function(extension.extension_function, extension_uris))
            case mapping_type:
                raise ValueError(f"unsupported extension mapping_type {mapping_type}")

    return [
        expression_reference(
            expression,
            functions,
            substrait_schema,
            extension_types=extension_types,
            type_variations=type_variations,
        )
        for expression in expressions
    ]
