// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Casts from fixed-size binary arrays.
//!
//! A fixed-size binary array can change its nullability or become a variable-width binary array.
//! Casting to another byte width is not supported.

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::validity::Validity;

fn with_validity(
    array: ArrayView<'_, FixedSizeBinary>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    Ok(FixedSizeBinaryArray::try_new_handle(
        array.buffer_handle().clone(),
        array.byte_width(),
        validity,
        array.len(),
    )?
    .into_array())
}

impl CastReduce for FixedSizeBinary {
    fn cast(
        array: ArrayView<'_, FixedSizeBinary>,
        dtype: &DType,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.dtype().eq_ignore_nullability(dtype) {
            return Ok(None);
        }

        let Some(validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        with_validity(array, validity).map(Some)
    }
}

impl CastKernel for FixedSizeBinary {
    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        source.eq_ignore_nullability(target) || matches!(target, DType::Binary(_))
    }

    fn cast(
        array: ArrayView<'_, FixedSizeBinary>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        match dtype {
            DType::FixedSizeBinary(byte_width, nullability)
                if *byte_width == array.byte_width() =>
            {
                let validity =
                    array
                        .validity()?
                        .cast_nullability(*nullability, array.len(), ctx)?;
                with_validity(array, validity).map(Some)
            }
            DType::Binary(nullability) => {
                let validity =
                    array
                        .validity()?
                        .cast_nullability(*nullability, array.len(), ctx)?;
                let mask = validity.execute_mask(array.len(), ctx)?;
                let mut builder = VarBinViewBuilder::with_capacity_in(
                    dtype.clone(),
                    array.len(),
                    ctx.allocator().clone(),
                );
                let values = array.values();
                let width = array.byte_width() as usize;
                for index in 0..array.len() {
                    if mask.value(index) {
                        builder.append_value(&values[index * width..(index + 1) * width]);
                    } else {
                        builder.append_null();
                    }
                }
                Ok(Some(builder.finish()))
            }
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn cast_nulls_to_non_nullable_fails() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None], 2).into_array();
        let error = array
            .cast(DType::FixedSizeBinary(2, Nullability::NonNullable))
            .and_then(|array| array.execute::<FixedSizeBinaryArray>(&mut ctx))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Cannot cast array with invalid values to non-nullable type"),
            "{error}"
        );
    }

    #[test]
    fn cast_to_other_width_fails() {
        let mut ctx = SESSION.create_execution_ctx();
        let error = FixedSizeBinaryArray::from_iter([b"ab"], 2)
            .into_array()
            .cast(DType::FixedSizeBinary(3, Nullability::NonNullable))
            .and_then(|array| array.execute::<FixedSizeBinaryArray>(&mut ctx))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "No CastKernel to cast canonical array vortex.fixed_size_binary from \
                 fixed_size_binary[2] to fixed_size_binary[3]"
            ),
            "{error}"
        );
    }

    #[rstest]
    #[case::non_nullable(FixedSizeBinaryArray::from_iter([b"aa", b"bb", b"cc"], 2).into_array())]
    #[case::nullable(FixedSizeBinaryArray::from_option_iter(
        [Some(b"aaa"), None, Some(b"ccc")],
        3,
    ).into_array())]
    fn conformance(#[case] array: ArrayRef) {
        test_cast_conformance(&array, &mut SESSION.create_execution_ctx());
    }
}
