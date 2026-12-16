// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ChunkedArray;
use crate::arrays::Masked;
use crate::arrays::MaskedArray;
use crate::arrays::Variant;
use crate::arrays::VariantArray;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::validity::Validity;

/// Only the core storage determines row validity. The shredded tree can contain nulls
/// even when every Variant row is valid, so keep it unchanged in both directions.
impl CastKernel for Variant {
    fn cast(
        array: ArrayView<'_, Variant>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let DType::Variant(nullability) = dtype else {
            return Ok(None);
        };
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        let core = array.core_storage();
        let core = match nullability {
            Nullability::Nullable => {
                MaskedArray::try_new(core.clone(), Validity::AllValid, ctx)?.into_array()
            }
            Nullability::NonNullable if core.is_empty() => {
                ChunkedArray::try_new([], dtype.clone())?.into_array()
            }
            Nullability::NonNullable => {
                // Check every row now, even if the storage cast stays lazy.
                core.validity()?
                    .cast_nullability(*nullability, array.len(), ctx)?;
                // Widening introduced an all-valid mask. Reuse its child when narrowing back.
                let storage = core
                    .as_opt::<Masked>()
                    .map_or(core, |masked| masked.child());
                if storage.dtype() == dtype {
                    storage.clone()
                } else {
                    storage.cast(dtype.clone())?.execute::<ArrayRef>(ctx)?
                }
            }
        };
        Ok(Some(
            VariantArray::try_new(core, array.shredded().cloned())?.into_array(),
        ))
    }

    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        source.is_variant() && target.is_variant()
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
    use crate::arrays::variant::VariantArraySlotsExt;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn cast_variant_nullability() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // A Variant null is a valid value. Only a SQL null prevents narrowing.
        let value = Scalar::variant(Scalar::null(DType::Null)).into_nullable();
        let sql_null = Scalar::null(value.dtype().clone());
        let valid = ConstantArray::new(value, 2).into_array();
        let mixed = ChunkedArray::from_iter([
            valid.clone(),
            ConstantArray::new(sql_null.clone(), 1).into_array(),
        ])
        .into_array();
        let empty = ConstantArray::new(sql_null, 0).into_array();
        for core in [valid, mixed, empty] {
            let array = VariantArray::try_new(core, None)?.into_array();
            test_cast_conformance(&array, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn cast_preserves_shredded_storage() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let core = ConstantArray::new(Scalar::variant(Scalar::from(7i32)), 3).into_array();
        let shredded = buffer![1i32, 2, 3].into_array();
        let source = VariantArray::try_new(core.clone(), Some(shredded.clone()))?.into_array();
        test_cast_conformance(&source, &mut ctx);

        let wide = source
            .cast(source.dtype().as_nullable())?
            .execute::<VariantArray>(&mut ctx)?;
        let narrow = wide
            .clone()
            .into_array()
            .cast(source.dtype().clone())?
            .execute::<VariantArray>(&mut ctx)?;
        for array in [&wide, &narrow] {
            assert!(
                array
                    .shredded()
                    .is_some_and(|child| ArrayRef::ptr_eq(child, &shredded))
            );
        }
        assert!(ArrayRef::ptr_eq(narrow.core_storage(), &core));
        Ok(())
    }
}
