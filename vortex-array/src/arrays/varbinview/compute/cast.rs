// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::builders::ArrayBuilder;
use crate::builders::FixedSizeBinaryBuilder;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::validity::Validity;

fn build_with_validity(
    array: ArrayView<'_, VarBinView>,
    new_dtype: DType,
    new_validity: Validity,
) -> ArrayRef {
    // SAFETY: casting just changes the DType, does not affect invariants on views/buffers.
    unsafe {
        VarBinViewArray::new_handle_unchecked(
            array.views_handle().clone(),
            Arc::clone(array.data_buffers()),
            new_dtype,
            new_validity,
        )
        .into_array()
    }
}

impl CastReduce for VarBinView {
    fn cast(array: ArrayView<'_, VarBinView>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }

        let new_nullability = dtype.nullability();
        let Some(new_validity) = array
            .validity()?
            .trivially_cast_nullability(new_nullability, array.len())?
        else {
            return Ok(None);
        };
        let new_dtype = array.dtype().with_nullability(new_nullability);
        Ok(Some(build_with_validity(array, new_dtype, new_validity)))
    }
}

impl CastKernel for VarBinView {
    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        source.eq_ignore_nullability(target)
            || matches!((source, target), (DType::Binary(_), DType::FixedSizeBinary(..)))
    }

    fn cast(
        array: ArrayView<'_, VarBinView>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if let (DType::Binary(_), DType::FixedSizeBinary(byte_width, nullability)) =
            (array.dtype(), dtype)
        {
            return cast_to_fixed_size_binary(array, *byte_width, *nullability, ctx).map(Some);
        }

        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }

        let new_nullability = dtype.nullability();
        let new_validity = array
            .validity()?
            .cast_nullability(new_nullability, array.len(), ctx)?;
        let new_dtype = array.dtype().with_nullability(new_nullability);
        Ok(Some(build_with_validity(array, new_dtype, new_validity)))
    }
}

/// Casts a binary array to a fixed-size binary array, which requires every valid value to have
/// exactly `byte_width` bytes. Null rows hold zero bytes.
fn cast_to_fixed_size_binary(
    array: ArrayView<'_, VarBinView>,
    byte_width: u32,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = array
        .validity()?
        .cast_nullability(nullability, array.len(), ctx)?;
    let mask = validity.execute_mask(array.len(), ctx)?;

    // NB: Check every length before the builder reserves `len * byte_width` bytes. A value of the
    // wrong length must fail with an error, but a large `byte_width` can make that reservation
    // fail first, which aborts the process.
    for (index, view) in array.views().iter().enumerate() {
        if mask.value(index) {
            vortex_ensure_eq!(
                view.len(),
                byte_width,
                "Cannot cast binary value at index {index} to fixed_size_binary[{byte_width}]",
            );
        }
    }

    let mut builder = FixedSizeBinaryBuilder::with_capacity_in(
        array.len(),
        byte_width,
        nullability,
        ctx.allocator(),
    );
    for index in 0..array.len() {
        if mask.value(index) {
            builder.append_value(array.bytes_at(index));
        } else {
            builder.append_null();
        }
    }
    Ok(builder.finish())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::arrays::VarBinViewArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::nullable(
        VarBinViewArray::from_iter_nullable_bin([Some(b"ab"), None, Some(b"cd")]),
        Nullability::Nullable,
        FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None, Some(b"cd")], 2),
    )]
    #[case::non_nullable(
        VarBinViewArray::from_iter_bin([b"ab", b"cd"]),
        Nullability::NonNullable,
        FixedSizeBinaryArray::from_iter([b"ab", b"cd"], 2),
    )]
    fn cast_to_fixed_size_binary(
        #[case] source: VarBinViewArray,
        #[case] nullability: Nullability,
        #[case] expected: FixedSizeBinaryArray,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let cast = source
            .into_array()
            .cast(DType::FixedSizeBinary(2, nullability))?;
        assert_arrays_eq!(cast, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::nulls_to_non_nullable(
        VarBinViewArray::from_iter_nullable_bin([Some(b"ab"), None]),
        2,
        "Cannot cast array with invalid values to non-nullable type",
    )]
    #[case::wrong_length(
        VarBinViewArray::from_iter_bin([b"ab".as_slice(), b"abc"]),
        2,
        "Cannot cast binary value at index 1 to fixed_size_binary[2]",
    )]
    // Before the lengths were checked first, this cast reserved 256 TiB for its output and
    // aborted the process instead of returning the length error.
    #[case::width_too_large_to_reserve(
        VarBinViewArray::from_iter_bin(vec![b""; 1 << 16]),
        u32::MAX,
        "Cannot cast binary value at index 0 to fixed_size_binary[4294967295]",
    )]
    fn cast_to_fixed_size_binary_fails(
        #[case] source: VarBinViewArray,
        #[case] byte_width: u32,
        #[case] expected_error: &str,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let error = source
            .into_array()
            .cast(DType::FixedSizeBinary(byte_width, Nullability::NonNullable))
            .and_then(|array| array.execute::<Canonical>(&mut ctx))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected_error), "{error}");
    }

    #[rstest]
    #[case(
        DType::Utf8(Nullability::Nullable),
        DType::Utf8(Nullability::NonNullable)
    )]
    #[case(
        DType::Binary(Nullability::Nullable),
        DType::Binary(Nullability::NonNullable)
    )]
    #[case(
        DType::Utf8(Nullability::NonNullable),
        DType::Utf8(Nullability::Nullable)
    )]
    #[case(
        DType::Binary(Nullability::NonNullable),
        DType::Binary(Nullability::Nullable)
    )]
    fn try_cast_varbin_nullable(#[case] source: DType, #[case] target: DType) {
        let varbin = VarBinViewArray::from_iter(vec![Some("a"), Some("b"), Some("c")], source);

        let res = varbin.into_array().cast(target.clone());
        assert_arrays_eq!(
            res.unwrap(),
            VarBinViewArray::from_iter([Some("a"), Some("b"), Some("c")], target),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[rstest]
    #[case(DType::Utf8(Nullability::Nullable))]
    #[case(DType::Binary(Nullability::Nullable))]
    fn try_cast_varbin_fail(#[case] source: DType) {
        // Failure surfaces during execution via the kernel.
        let non_nullable_source = source.as_nonnullable();
        let varbin = VarBinViewArray::from_iter(vec![Some("a"), Some("b"), None], source);
        let mut ctx = SESSION.create_execution_ctx();
        let result = varbin
            .into_array()
            .cast(non_nullable_source)
            .and_then(|a| a.execute::<Canonical>(&mut ctx).map(|c| c.into_array()));
        assert!(result.is_err(), "Expected error, got: {result:?}");
    }

    #[rstest]
    #[case(VarBinViewArray::from_iter(vec![Some("hello"), Some("world"), Some("test")], DType::Utf8(Nullability::NonNullable)))]
    #[case(VarBinViewArray::from_iter(vec![Some("hello"), None, Some("world")], DType::Utf8(Nullability::Nullable)))]
    #[case(VarBinViewArray::from_iter(vec![Some(b"binary".as_slice()), Some(b"data".as_slice())], DType::Binary(Nullability::NonNullable)))]
    #[case(VarBinViewArray::from_iter(vec![Some(b"test".as_slice()), None], DType::Binary(Nullability::Nullable)))]
    #[case(VarBinViewArray::from_iter(vec![Some("single")], DType::Utf8(Nullability::NonNullable)))]
    #[case(VarBinViewArray::from_iter(vec![Some("very long string that exceeds the inline size to test view functionality with multiple buffers")], DType::Utf8(Nullability::NonNullable)))]
    fn test_cast_varbinview_conformance(#[case] array: VarBinViewArray) {
        test_cast_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }
}
