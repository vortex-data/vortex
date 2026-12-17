// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::MaskedArray;
use crate::arrays::Variant;
use crate::arrays::VariantArray;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::validity::Validity;

/// Widens a non-nullable Variant to a nullable one.
///
/// A Variant takes its nullability from its core storage, which can have any Variant encoding,
/// so the core storage is wrapped in an all-valid [`MaskedArray`] instead of rewriting its
/// validity. The shredded child keeps its own dtype.
impl CastReduce for Variant {
    fn cast(array: ArrayView<'_, Variant>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        if !(dtype.is_variant() && dtype.is_nullable()) {
            return Ok(None);
        }

        let core_storage = array.core_storage().clone();
        // SAFETY: the core storage is non-nullable, so it holds no nulls, and `AllValid` is a
        // nullable validity.
        let core_storage =
            unsafe { MaskedArray::new_unchecked(core_storage, Validity::AllValid) }.into_array();
        Ok(Some(
            VariantArray::try_new(core_storage, array.shredded().cloned())?.into_array(),
        ))
    }
}

/// Executes the same cast as [`CastReduce`], so that the cast has an execute-parent kernel on
/// `Variant` to declare which targets it supports.
impl CastKernel for Variant {
    fn cast(
        array: ArrayView<'_, Variant>,
        dtype: &DType,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        <Variant as CastReduce>::cast(array, dtype)
    }

    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        matches!(
            (source, target),
            (DType::Variant(_), DType::Variant(_)) if source == target || target.is_nullable()
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::VariantArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn variant(nullability: Nullability) -> VortexResult<ArrayRef> {
        let dtype = DType::Variant(nullability);
        let core = ChunkedArray::try_new(
            (1..=3)
                .map(|value| {
                    let scalar =
                        Scalar::variant(Scalar::primitive(value, Nullability::NonNullable))
                            .cast(&dtype)?;
                    Ok(ConstantArray::new(scalar, 1).into_array())
                })
                .collect::<VortexResult<Vec<_>>>()?,
            dtype,
        )?;
        Ok(
            VariantArray::try_new(core.into_array(), Some(buffer![1i32, 2, 3].into_array()))?
                .into_array(),
        )
    }

    #[test]
    fn cast_canonical_variant_to_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let cast = variant(Nullability::NonNullable)?
            .cast(DType::Variant(Nullability::Nullable))?
            .execute::<VariantArray>(&mut ctx)?;
        assert_arrays_eq!(cast, variant(Nullability::Nullable)?, &mut ctx);
        Ok(())
    }
}
