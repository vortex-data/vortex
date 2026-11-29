// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::RecursiveCanonical;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::min_max::MinMaxResult;
use crate::aggregate_fn::fns::min_max::min_max;
use crate::arrays::ConstantArray;
use crate::assert_arrays_eq;
use crate::builders::builder_with_capacity_in;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::scalar::Scalar;

/// Cast and force execution via `to_canonical`, returning the canonical array.
fn cast_and_execute(
    array: &ArrayRef,
    dtype: DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    Ok(array
        .cast(dtype)?
        .execute::<RecursiveCanonical>(ctx)?
        .0
        .into_array())
}

/// Test conformance of the cast compute function for an array.
///
/// This function tests various casting scenarios including:
/// - Casting between numeric types (widening and narrowing)
/// - Casting between signed and unsigned types
/// - Casting between integral and floating-point types
/// - Casting with nullability changes
/// - Casting between string types (Utf8/Binary)
/// - Edge cases like overflow behavior
///
/// An encoding that supports nullable dtypes **must** also pass a partially valid array, which
/// checks the nullability contract of [`CastReduce`].
///
/// [`CastReduce`]: crate::scalar_fn::builtin::cast::CastReduce
pub fn test_cast_conformance(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let dtype = array.dtype();

    // Always test identity cast and nullability changes
    test_cast_identity(array, ctx);

    test_cast_to_non_nullable(array, ctx);
    test_cast_to_nullable(array, ctx);

    // Test based on the specific DType
    match dtype {
        DType::Null => test_cast_from_null(array, ctx),
        DType::Primitive(ptype, ..) => match ptype {
            PType::U8
            | PType::U16
            | PType::U32
            | PType::U64
            | PType::I8
            | PType::I16
            | PType::I32
            | PType::I64 => test_cast_to_integral_types(array, ctx),
            PType::F16 | PType::F32 | PType::F64 => test_cast_from_floating_point_types(array, ctx),
        },
        DType::FixedSizeBinary(..) => test_cast_fixed_size_binary_to_binary(array, ctx),
        _ => {}
    }
}

/// Every fixed-size binary value is also a binary value, so the cast keeps each row's bytes.
fn test_cast_fixed_size_binary_to_binary(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let target = DType::Binary(array.dtype().nullability());
    let result = cast_and_execute(array, target.clone(), ctx)
        .vortex_expect("cast should succeed in conformance test");
    assert_eq!(result.len(), array.len());
    assert_eq!(result.dtype(), &target);

    for i in 0..array.len() {
        let original = array
            .execute_scalar(i, ctx)
            .vortex_expect("scalar_at should succeed in conformance test");
        let cast = result
            .execute_scalar(i, ctx)
            .vortex_expect("scalar_at should succeed in conformance test");
        assert_eq!(
            original.as_binary().value(),
            cast.as_binary().value(),
            "row {i} changed bytes when cast to binary"
        );
    }
}

fn test_cast_identity(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    // Casting to the same type should be a no-op
    let result = cast_and_execute(array, array.dtype().clone(), ctx)
        .vortex_expect("cast should succeed in conformance test");
    assert_arrays_eq!(result, array, ctx);
}

fn test_cast_from_null(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    // Null can also be cast to any nullable type
    let nullable_types = vec![
        DType::Bool(Nullability::Nullable),
        DType::Primitive(PType::I32, Nullability::Nullable),
        DType::Primitive(PType::F64, Nullability::Nullable),
        DType::Utf8(Nullability::Nullable),
        DType::Binary(Nullability::Nullable),
    ];

    for dtype in nullable_types {
        let result = cast_and_execute(array, dtype.clone(), ctx)
            .vortex_expect("cast should succeed in conformance test");
        let expected = ConstantArray::new(Scalar::null(dtype), array.len()).into_array();
        assert_arrays_eq!(result, expected, ctx);
    }

    // Casting to non-nullable types should fail
    let non_nullable_types = vec![
        DType::Bool(Nullability::NonNullable),
        DType::Primitive(PType::I32, Nullability::NonNullable),
    ];

    for dtype in non_nullable_types {
        assert!(cast_and_execute(array, dtype, ctx).is_err());
    }
}

/// Build the expected result of casting `array` to `target_dtype` via `Scalar::cast`.
fn expected_cast_array(array: &ArrayRef, target_dtype: &DType, ctx: &mut ExecutionCtx) -> ArrayRef {
    let canonical = array
        .clone()
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("canonical execution should succeed in conformance test")
        .0
        .into_array();
    let mut expected_builder =
        builder_with_capacity_in(target_dtype, canonical.len(), ctx.allocator());
    for i in 0..canonical.len() {
        let casted_scalar = canonical
            .execute_scalar(i, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
            .cast(target_dtype)
            .vortex_expect("scalar cast should succeed in conformance test");
        expected_builder
            .append_scalar(&casted_scalar)
            .vortex_expect("append_scalar should succeed in conformance test");
    }
    expected_builder.finish()
}

fn test_cast_to_non_nullable(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    // DType::Null has no non-nullable form
    if &DType::Null == array.dtype() || !array.dtype().is_nullable() {
        return;
    }

    if array
        .invalid_count(ctx)
        .vortex_expect("invalid_count should succeed in conformance test")
        == 0
    {
        let target_dtype = array.dtype().as_nonnullable();
        let expected_non_nullable = expected_cast_array(array, &target_dtype, ctx);

        let non_nullable = cast_and_execute(array, target_dtype, ctx)
            .vortex_expect("arrays without nulls can cast to non-nullable");
        assert_arrays_eq!(non_nullable, expected_non_nullable, ctx);

        let back_to_nullable = cast_and_execute(&non_nullable, array.dtype().clone(), ctx)
            .vortex_expect("non-nullable arrays can cast to nullable");
        assert_arrays_eq!(back_to_nullable, array, ctx);
    } else {
        cast_and_execute(array, array.dtype().as_nonnullable(), ctx)
            .err()
            .unwrap_or_else(|| {
                vortex_panic!(
                    "arrays with nulls should error when casting to non-nullable {}",
                    array,
                )
            });
    }
}

fn test_cast_to_nullable(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    if array.dtype().is_nullable() {
        return;
    }

    let target_dtype = array.dtype().as_nullable();
    let expected_nullable = expected_cast_array(array, &target_dtype, ctx);

    let nullable = cast_and_execute(array, target_dtype, ctx)
        .vortex_expect("arrays without nulls can cast to nullable");
    assert_arrays_eq!(nullable, expected_nullable, ctx);

    let back = cast_and_execute(&nullable, array.dtype().clone(), ctx)
        .vortex_expect("casting to nullable and back should be a no-op");
    assert_arrays_eq!(back, array, ctx);
}

fn test_cast_from_floating_point_types(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let ptype = array.dtype().as_ptype();
    test_cast_to_primitive(array, PType::I8, false, ctx);
    test_cast_to_primitive(array, PType::U8, false, ctx);
    test_cast_to_primitive(array, PType::I16, false, ctx);
    test_cast_to_primitive(array, PType::U16, false, ctx);
    test_cast_to_primitive(array, PType::I32, false, ctx);
    test_cast_to_primitive(array, PType::U32, false, ctx);
    test_cast_to_primitive(array, PType::I64, false, ctx);
    test_cast_to_primitive(array, PType::U64, false, ctx);
    test_cast_to_primitive(array, PType::F16, matches!(ptype, PType::F16), ctx);
    test_cast_to_primitive(
        array,
        PType::F32,
        matches!(ptype, PType::F16 | PType::F32),
        ctx,
    );
    test_cast_to_primitive(array, PType::F64, true, ctx);
}

fn test_cast_to_integral_types(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    test_cast_to_primitive(array, PType::I8, true, ctx);
    test_cast_to_primitive(array, PType::U8, true, ctx);
    test_cast_to_primitive(array, PType::I16, true, ctx);
    test_cast_to_primitive(array, PType::U16, true, ctx);
    test_cast_to_primitive(array, PType::I32, true, ctx);
    test_cast_to_primitive(array, PType::U32, true, ctx);
    test_cast_to_primitive(array, PType::I64, true, ctx);
    test_cast_to_primitive(array, PType::U64, true, ctx);
}

/// Does this scalar fit in this type?
fn fits(value: &Scalar, ptype: PType) -> bool {
    let dtype = DType::Primitive(ptype, value.dtype().nullability());
    value.cast(&dtype).is_ok()
}

fn test_cast_to_primitive(
    array: &ArrayRef,
    target_ptype: PType,
    test_round_trip: bool,
    ctx: &mut ExecutionCtx,
) {
    let maybe_min_max = min_max(array, ctx, NumericalAggregateOpts::default())
        .vortex_expect("cast should succeed in conformance test");

    if let Some(MinMaxResult { min, max }) = maybe_min_max
        && (!fits(&min, target_ptype) || !fits(&max, target_ptype))
    {
        cast_and_execute(
            &array.clone(),
            DType::Primitive(target_ptype, array.dtype().nullability()),
            ctx,
        )
        .err()
        .unwrap_or_else(|| {
            vortex_panic!(
                "Cast must fail because some values are out of bounds. {} {:?} {:?} {} {}",
                target_ptype,
                min,
                max,
                array,
                array.display_values(ctx),
            )
        });
        return;
    }

    // Otherwise, all values must fit.
    let target_dtype = DType::Primitive(target_ptype, array.dtype().nullability());
    let casted = cast_and_execute(array, target_dtype.clone(), ctx).unwrap_or_else(|e| {
        vortex_panic!(
            e,
            "Cast must succeed because all values are within bounds. {} {}",
            target_ptype,
            array.display_values(ctx),
        )
    });
    assert_eq!(casted.dtype(), &target_dtype);
    assert_eq!(casted.len(), array.len());
    assert_eq!(
        array
            .validity()
            .vortex_expect("validity_mask should succeed in conformance test")
            .execute_mask(array.len(), ctx)
            .vortex_expect("Failed to compute validity mask"),
        casted
            .validity()
            .vortex_expect("validity_mask should succeed in conformance test")
            .execute_mask(casted.len(), ctx)
            .vortex_expect("Failed to compute validity mask")
    );

    let expected = expected_cast_array(array, &target_dtype, ctx);
    assert_arrays_eq!(casted, expected, ctx);

    if test_round_trip {
        let round_tripped = cast_and_execute(&casted, array.dtype().clone(), ctx)
            .vortex_expect("round-trip cast should succeed in conformance test");
        assert_arrays_eq!(round_tripped, array, ctx);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::*;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ListArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::arrays::VarBinArray;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_cast_conformance_u32() {
        let array = buffer![0u32, 100, 200, 65535, 1000000].into_array();
        test_cast_conformance(&array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_i32() {
        let array = buffer![-100i32, -1, 0, 1, 100].into_array();
        test_cast_conformance(&array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_f32() {
        let array = buffer![0.0f32, 1.5, -2.5, 100.0, 1e6].into_array();
        test_cast_conformance(&array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_nullable() {
        let array = PrimitiveArray::from_option_iter([Some(1u8), None, Some(255), Some(0), None]);
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_bool() {
        let array = BoolArray::from_iter(vec![true, false, true, false]);
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_null() {
        let array = NullArray::new(5);
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_utf8() {
        let array = VarBinArray::from_iter(
            vec![Some("hello"), None, Some("world")],
            DType::Utf8(Nullability::Nullable),
        );
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_binary() {
        let array = VarBinArray::from_iter(
            vec![Some(b"data".as_slice()), None, Some(b"bytes".as_slice())],
            DType::Binary(Nullability::Nullable),
        );
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_struct() {
        let names = FieldNames::from(["a", "b"]);

        let a = buffer![1i32, 2, 3].into_array();
        let b = VarBinArray::from_iter(
            vec![Some("x"), None, Some("z")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        let array =
            StructArray::try_new(names, vec![a, b], 3, crate::validity::Validity::NonNullable)
                .unwrap();
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_cast_conformance_list() {
        let mut ctx = SESSION.create_execution_ctx();
        let data = buffer![1i32, 2, 3, 4, 5, 6].into_array();
        let offsets = buffer![0i64, 2, 2, 5, 6].into_array();

        let array = ListArray::try_new(
            data,
            offsets,
            crate::validity::Validity::NonNullable,
            &mut ctx,
        )
        .unwrap();
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
