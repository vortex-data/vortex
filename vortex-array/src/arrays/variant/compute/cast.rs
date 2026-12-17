// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Masked;
use crate::arrays::MaskedArray;
use crate::arrays::ScalarFn;
use crate::arrays::Variant;
use crate::arrays::VariantArray;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::dict::DictArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::validity::Validity;

const MAX_NARROW_STEPS: usize = 64;

fn peel_masked(mut array: &ArrayRef) -> &ArrayRef {
    while let Some(masked) = array.as_opt::<Masked>() {
        array = masked.child();
    }
    array
}

fn as_cast_child(array: &ArrayRef, target: &DType) -> Option<ArrayRef> {
    array
        .as_opt::<ScalarFn>()
        .filter(|scalar_fn| scalar_fn.scalar_fn().as_opt::<Cast>() == Some(target))
        .map(|scalar_fn| scalar_fn.child_at(0).clone())
}

fn same_encoding_and_slots(lhs: &ArrayRef, rhs: &ArrayRef) -> bool {
    ArrayRef::ptr_eq(lhs, rhs)
        || (lhs.encoding_id() == rhs.encoding_id()
            && lhs.dtype() == rhs.dtype()
            && lhs.len() == rhs.len()
            && lhs.slots().len() == rhs.slots().len()
            && lhs
                .slots()
                .iter()
                .zip(rhs.slots().iter())
                .all(|(lhs_slot, rhs_slot)| match (lhs_slot, rhs_slot) {
                    (Some(a), Some(b)) => ArrayRef::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                }))
}

/// Resolves narrowing of an already-validated all-valid Variant `core_storage` to `dtype`.
///
/// Advances lazy `Cast` steps until the storage is no longer wrapped in a pending `Cast`,
/// peeling `Masked` layers and recursing through `Chunked`, `Variant`, and `Dict` containers.
/// Bails if a storage encoding executes back to a `VariantArray` over itself without a
/// registered cast kernel, preventing unbounded recursion.
fn narrow_core_storage(
    storage: ArrayRef,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut current = storage;

    for _ in 0..MAX_NARROW_STEPS {
        current = peel_masked(&current).clone();
        if current.dtype() == dtype {
            return Ok(current);
        }
        if current.is_empty() {
            return Ok(ChunkedArray::try_new([], dtype.clone())?.into_array());
        }
        if let Some(chunked) = current.as_opt::<Chunked>() {
            let chunks = chunked
                .iter_chunks()
                .map(|chunk| narrow_core_storage(chunk.clone(), dtype, ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            return Ok(ChunkedArray::try_new(chunks, dtype.clone())?.into_array());
        }
        if let Some(variant) = current.as_opt::<Variant>() {
            let narrowed_core = narrow_core_storage(variant.core_storage().clone(), dtype, ctx)?;
            return Ok(
                VariantArray::try_new(narrowed_core, variant.shredded().cloned())?.into_array(),
            );
        }

        let stepped = current.cast(dtype.clone())?.execute::<ArrayRef>(ctx)?;
        if let Some(cast_child) = as_cast_child(&stepped, dtype) {
            if let Some(variant) = cast_child.as_opt::<Variant>() {
                let inner_core = peel_masked(variant.core_storage());
                if same_encoding_and_slots(inner_core, &current) {
                    vortex_bail!(
                        "Cannot narrow Variant storage encoding {} from {} to {}",
                        current.encoding_id(),
                        current.dtype(),
                        dtype,
                    );
                }
            }
            if same_encoding_and_slots(&cast_child, &current) {
                vortex_bail!(
                    "Cannot narrow Variant storage encoding {} from {} to {}",
                    current.encoding_id(),
                    current.dtype(),
                    dtype,
                );
            }
            current = cast_child;
            continue;
        }

        if let Some(dict) = stepped.as_opt::<Dict>()
            && let Some(cast_values) = as_cast_child(dict.values(), dtype)
        {
            let narrowed_values = narrow_core_storage(cast_values, dtype, ctx)?;
            // SAFETY: `codes` and `all_values_referenced` are unchanged, and `narrowed_values`
            // has the same length as `dict.values()`.
            return Ok(unsafe {
                DictArray::new_unchecked(dict.codes().clone(), narrowed_values)
                    .set_all_values_referenced(dict.has_all_values_referenced())
            }
            .into_array());
        }

        if let Some(chunked) = stepped.as_opt::<Chunked>() {
            let mut changed = false;
            let mut chunks = Vec::with_capacity(chunked.nchunks());
            for chunk in chunked.iter_chunks() {
                if let Some(cast_child) = as_cast_child(chunk, dtype) {
                    chunks.push(narrow_core_storage(cast_child, dtype, ctx)?);
                    changed = true;
                } else {
                    chunks.push(chunk.clone());
                }
            }
            if changed {
                return Ok(ChunkedArray::try_new(chunks, dtype.clone())?.into_array());
            }
        }

        return Ok(stepped);
    }

    vortex_bail!(
        "Exceeded maximum steps narrowing Variant storage encoding {} from {} to {}",
        current.encoding_id(),
        current.dtype(),
        dtype,
    )
}

/// Only the core storage determines row validity. The shredded tree can contain nulls
/// even when every Variant row is valid, so keep it unchanged in both directions.
impl CastReduce for Variant {
    fn cast(array: ArrayView<'_, Variant>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let DType::Variant(nullability) = dtype else {
            return Ok(None);
        };
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        let core = array.core_storage();
        let core = match nullability {
            Nullability::Nullable => {
                // SAFETY: `core` is non-nullable (hence contains no nulls), and
                // `Validity::AllValid` is nullable with no validity array to length-check.
                unsafe { MaskedArray::new_unchecked(core.clone(), Validity::AllValid) }.into_array()
            }
            Nullability::NonNullable if core.is_empty() => {
                ChunkedArray::try_new([], dtype.clone())?.into_array()
            }
            Nullability::NonNullable => {
                if core
                    .validity()?
                    .trivially_cast_nullability(*nullability, array.len())?
                    .is_none()
                {
                    return Ok(None);
                }
                let storage = peel_masked(core);
                if storage.dtype() == dtype {
                    storage.clone()
                } else {
                    return Ok(None);
                }
            }
        };
        Ok(Some(
            VariantArray::try_new(core, array.shredded().cloned())?.into_array(),
        ))
    }
}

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
        if let Some(reduced) = <Self as CastReduce>::cast(array, dtype)? {
            return Ok(Some(reduced));
        }
        let core = array.core_storage();
        debug_assert_eq!(*nullability, Nullability::NonNullable);
        // Check every row before delegating so nullability errors surface eagerly.
        core.validity()?
            .cast_nullability(*nullability, array.len(), ctx)?;
        let core = narrow_core_storage(core.clone(), dtype, ctx)?;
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
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::RecursiveCanonical;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::DictArray;
    use crate::arrays::MaskedArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::Variant;
    use crate::arrays::VariantArray;
    use crate::arrays::variant::VariantArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::cast::test_cast_conformance;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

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
            .optimize_ctx(&*SESSION)?;
        assert!(wide.is::<Variant>());
        let narrow = wide.cast(source.dtype().clone())?.optimize_ctx(&*SESSION)?;
        assert!(narrow.is::<Variant>());

        let wide = wide.as_::<Variant>();
        let narrow = narrow.as_::<Variant>();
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

    #[test]
    fn cast_narrow_peels_nested_masked_and_wrappers() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let non_nullable = DType::Variant(Nullability::NonNullable);
        let value = Scalar::variant(Scalar::from(42i32));
        let base = ConstantArray::new(value.clone(), 3).into_array();

        // Nested Masked(Masked(core)) narrows cleanly without leaving a lazy Cast.
        let inner_masked = MaskedArray::try_new(base.clone(), Validity::AllValid, &mut ctx)?;
        let outer_masked = MaskedArray::try_new(
            inner_masked.into_array(),
            Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
            &mut ctx,
        )?;
        let nested_variant = VariantArray::try_new(outer_masked.into_array(), None)?.into_array();
        let direct = nested_variant
            .cast(non_nullable.clone())?
            .execute::<VariantArray>(&mut ctx)?;
        assert!(ArrayRef::ptr_eq(direct.core_storage(), &base));
        let narrowed = nested_variant
            .cast(non_nullable.clone())?
            .execute::<RecursiveCanonical>(&mut ctx)?
            .0
            .into_array();
        assert!(!narrowed.as_::<Variant>().core_storage().is::<ScalarFn>());
        assert_arrays_eq!(
            narrowed,
            VariantArray::try_new(base.clone(), None)?.into_array(),
            &mut ctx
        );

        // Wrapped core_storage (Slice, Filter, Dict with nullable all-valid Validity::Array codes)
        // narrows without leaving an unexecuted Cast inside core_storage.
        let nullable_const = ConstantArray::new(value.into_nullable(), 4).into_array();
        let sliced_core = nullable_const.slice(1..4)?;
        let filtered_core = nullable_const.filter(Mask::from_iter([true, false, true, true]))?;
        let dict_codes = PrimitiveArray::new(
            buffer![0u32, 1, 2],
            Validity::Array(BoolArray::from_iter([true, true, true]).into_array()),
        )
        .into_array();
        let dict_core = DictArray::try_new(dict_codes, nullable_const)?.into_array();

        let expected = VariantArray::try_new(base, None)?.into_array();
        for core in [sliced_core, filtered_core, dict_core] {
            let variant = VariantArray::try_new(core, None)?.into_array();
            let narrowed = variant
                .cast(non_nullable.clone())?
                .execute::<RecursiveCanonical>(&mut ctx)?
                .0
                .into_array();
            let narrowed_variant = narrowed.as_::<Variant>();
            assert!(
                !narrowed_variant.core_storage().is::<ScalarFn>(),
                "core_storage kept lazy ScalarFn: {}",
                narrowed_variant.core_storage()
            );
            assert_arrays_eq!(narrowed, expected, &mut ctx);
        }
        Ok(())
    }
}
