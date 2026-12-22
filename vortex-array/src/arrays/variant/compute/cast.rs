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
use crate::validity::Validity;

/// Casts a Variant array to a nullable Variant dtype.
///
/// The core storage may be any Variant-typed encoding, so it is wrapped in an all-valid
/// [`MaskedArray`] instead of cast itself. A non-nullable target would need the core storage to
/// drop its nullability, which only its own encoding can do, so that cast is unsupported.
impl CastKernel for Variant {
    fn cast(
        array: ArrayView<'_, Variant>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !is_nullable_variant_cast(array.dtype(), dtype) {
            return Ok(None);
        }
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        let core_storage = array.core_storage();
        let core_storage = MaskedArray::try_new(core_storage.clone(), Validity::AllValid, ctx)?;
        Ok(Some(
            VariantArray::try_new(core_storage.into_array(), array.shredded().cloned())?
                .into_array(),
        ))
    }

    fn supports(_supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        is_nullable_variant_cast(source, target)
    }
}

fn is_nullable_variant_cast(source: &DType, target: &DType) -> bool {
    source.is_variant() && target.is_variant() && target.is_nullable()
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::VariantArray;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn cast_to_nullable_keeps_shredded_rows() -> VortexResult<()> {
        let nullable = DType::Variant(Nullability::Nullable);
        let core = Scalar::variant(Scalar::primitive(1i32, Nullability::NonNullable));
        let core_storage = ConstantArray::new(core, 3).into_array();
        let shredded = PrimitiveArray::from_iter([10i32, 20, 30]).into_array();
        let variant = VariantArray::try_new(core_storage, Some(shredded))?.into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let cast = variant
            .cast(nullable.clone())?
            .execute::<VariantArray>(&mut ctx)?;
        assert_eq!(cast.dtype(), &nullable);
        for (i, expected) in [10i32, 20, 30].into_iter().enumerate() {
            let expected = Scalar::variant(Scalar::primitive(expected, Nullability::NonNullable));
            assert_eq!(cast.execute_scalar(i, &mut ctx)?, expected.cast(&nullable)?);
        }

        let narrowed = cast
            .into_array()
            .cast(DType::Variant(Nullability::NonNullable))?
            .execute::<VariantArray>(&mut ctx);
        assert!(narrowed.is_err());
        Ok(())
    }
}
