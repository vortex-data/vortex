// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Casts from fixed-size binary arrays.
//!
//! A fixed-size binary array can change its nullability or reinterpret its bytes as a same-width
//! `FixedSizeList<u8; N>` (non-nullable byte elements). Casting to another byte width is not
//! supported.

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::validity::Validity;

fn is_matching_byte_fsl(dtype: &DType, byte_width: u32) -> bool {
    matches!(
        dtype,
        DType::FixedSizeList(elem, size, _)
            if *size == byte_width
                && matches!(elem.as_ref(), DType::Primitive(PType::U8, Nullability::NonNullable))
    )
}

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

fn to_byte_fsl(
    array: ArrayView<'_, FixedSizeBinary>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let elements = PrimitiveArray::from_buffer_handle(
        array.buffer_handle().clone(),
        PType::U8,
        Validity::NonNullable,
    )
    .into_array();
    Ok(
        FixedSizeListArray::try_new(elements, array.byte_width(), validity, array.len())?
            .into_array(),
    )
}

impl CastReduce for FixedSizeBinary {
    fn cast(
        array: ArrayView<'_, FixedSizeBinary>,
        dtype: &DType,
    ) -> VortexResult<Option<ArrayRef>> {
        let to_fsl = is_matching_byte_fsl(dtype, array.byte_width());
        if !array.dtype().eq_ignore_nullability(dtype) && !to_fsl {
            return Ok(None);
        }

        let Some(validity) = array
            .validity()?
            .trivially_cast_nullability(dtype.nullability(), array.len())?
        else {
            return Ok(None);
        };
        if to_fsl {
            to_byte_fsl(array, validity).map(Some)
        } else {
            with_validity(array, validity).map(Some)
        }
    }
}

impl CastKernel for FixedSizeBinary {
    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        let DType::FixedSizeBinary(byte_width, _) = source else {
            return false;
        };
        source.eq_ignore_nullability(target) || is_matching_byte_fsl(target, *byte_width)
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
            _ if is_matching_byte_fsl(dtype, array.byte_width()) => {
                let validity =
                    array
                        .validity()?
                        .cast_nullability(dtype.nullability(), array.len(), ctx)?;
                to_byte_fsl(array, validity).map(Some)
            }
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeBinaryArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::validity::Validity;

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

    #[test]
    fn cast_between_fixed_size_binary_and_u8_fixed_size_list() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let fsb = FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None, Some(b"cd")], 2)
            .into_array();
        let fsl_dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
            2,
            Nullability::Nullable,
        );
        let expected_fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter([b'a', b'b', 0, 0, b'c', b'd']).into_array(),
            2,
            Validity::from_iter([true, false, true]),
            3,
        )?
        .into_array();

        let as_fsl = fsb.cast(fsl_dtype)?;
        assert_arrays_eq!(as_fsl, expected_fsl, &mut ctx);
        let back = as_fsl.cast(DType::FixedSizeBinary(2, Nullability::Nullable))?;
        assert_arrays_eq!(back, fsb, &mut ctx);

        // Width 0 round-trips cleanly.
        let empty_fsb = FixedSizeBinaryArray::from_iter([b"", b""], 0).into_array();
        let empty_fsl_dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
            0,
            Nullability::NonNullable,
        );
        let empty_back = empty_fsb
            .cast(empty_fsl_dtype)?
            .cast(DType::FixedSizeBinary(0, Nullability::NonNullable))?;
        assert_arrays_eq!(empty_back, empty_fsb, &mut ctx);

        Ok(())
    }
}
