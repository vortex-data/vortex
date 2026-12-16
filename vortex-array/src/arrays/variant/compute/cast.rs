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
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::validity::Validity;

/// Casts a Variant array to a Variant dtype of wider nullability.
///
/// A Variant value has no other dtype to convert to, so the only cast that changes the dtype is
/// one of nullability. Widening wraps the core storage in an all-valid [`MaskedArray`], as masking
/// a non-nullable Variant does, and keeps the shredded tree, which has no rows to null.
///
/// Narrowing is not supported: a non-nullable core storage cannot be rebuilt without knowing its
/// encoding.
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
        if *nullability == Nullability::NonNullable {
            return Ok(None);
        }

        let core_storage =
            MaskedArray::try_new(array.core_storage().clone(), Validity::AllValid, ctx)?;
        Ok(Some(
            VariantArray::try_new(core_storage.into_array(), array.shredded().cloned())?
                .into_array(),
        ))
    }

    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        source.is_variant() && target.is_variant() && (source == target || target.is_nullable())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::VariantArray;
    use crate::arrays::variant::VariantArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn cast_widens_nullability() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let nullable = DType::Variant(Nullability::Nullable);
        let scalar = Scalar::variant(Scalar::primitive(7i32, Nullability::NonNullable));
        let source = VariantArray::try_new(
            ConstantArray::new(scalar, 3).into_array(),
            Some(buffer![1i32, 2, 3].into_array()),
        )?
        .into_array();

        let cast = source
            .cast(nullable.clone())?
            .execute::<Canonical>(&mut ctx)?;
        let Canonical::Variant(cast) = cast else {
            vortex_bail!("expected a canonical Variant, found {cast:?}");
        };

        assert_eq!(cast.dtype(), &nullable);
        for i in 0..source.len() {
            assert_eq!(
                cast.execute_scalar(i, &mut ctx)?,
                source.execute_scalar(i, &mut ctx)?.cast(&nullable)?
            );
        }
        let shredded = cast
            .shredded()
            .cloned()
            .ok_or_else(|| vortex_err!("expected a shredded child"))?;
        assert_arrays_eq!(shredded, buffer![1i32, 2, 3].into_array(), &mut ctx);
        Ok(())
    }
}
