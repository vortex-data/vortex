// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_decimal_value_type;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::AllOr;
use vortex_mask::Mask;

/// Apply a logical AND of a validity and a mask.
/// This needs to be coherent with applications of Mask.
/// The result is always nullable. The result has the same length as self.
#[inline]
pub fn mask_validity(validity: &Validity, mask: &Mask, ctx: &mut ExecutionCtx) -> Validity {
    let out = match mask.bit_buffer() {
        AllOr::All => validity.clone().into_nullable(),
        AllOr::None => Validity::AllInvalid,
        AllOr::Some(make_valid) => match validity {
            Validity::AllInvalid => Validity::AllInvalid,
            Validity::NonNullable | Validity::AllValid => {
                Validity::from_bit_buffer(make_valid.clone(), Nullability::Nullable)
            }
            Validity::Array(is_valid) => {
                let is_valid = is_valid
                    .clone()
                    .execute::<BoolArray>(ctx)
                    .vortex_expect("validity to bool");
                Validity::from_bit_buffer(
                    is_valid.to_bit_buffer() & make_valid,
                    Nullability::Nullable,
                )
            }
        },
    };

    tracing::debug!(validity = ?validity, mask = ?mask, out = ?out, "generated fuzzer mask");
    out
}

/// Apply mask on the canonical form of the array to get a consistent baseline.
/// This implementation manually applies the mask to each canonical type
/// without using the mask_fn method, to serve as an independent baseline for testing.
pub fn mask_canonical_array(
    canonical: Canonical,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    Ok(match canonical {
        Canonical::Null(array) => {
            // Null arrays are already all invalid, masking has no effect
            array.into_array()
        }
        Canonical::Bool(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            BoolArray::new(array.to_bit_buffer(), new_validity).into_array()
        }
        Canonical::Primitive(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            PrimitiveArray::from_buffer_handle(
                array.buffer_handle().clone(),
                array.ptype(),
                new_validity,
            )
            .into_array()
        }
        Canonical::Decimal(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            match_each_decimal_value_type!(array.values_type(), |D| {
                DecimalArray::new(
                    array.buffer::<D>(),
                    array.decimal_dtype(),
                    new_validity,
                    ctx,
                )
                .into_array()
            })
        }
        Canonical::VarBinView(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            VarBinViewArray::new_handle(
                array.views_handle().clone(),
                Arc::clone(array.data_buffers()),
                array.dtype().with_nullability(new_validity.nullability()),
                new_validity,
            )
            .into_array()
        }
        Canonical::List(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);

            // SAFETY: Since we are only masking the validity and everything else comes from an
            // already valid `ListViewArray`, all of the invariants are still upheld.
            unsafe {
                ListViewArray::new_unchecked(
                    array.elements().clone(),
                    array.offsets().clone(),
                    array.sizes().clone(),
                    new_validity,
                )
                .with_zero_copy_to_list(array.is_zero_copy_to_list())
            }
            .into_array()
        }
        Canonical::FixedSizeList(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            FixedSizeListArray::new(
                array.elements().clone(),
                array.list_size(),
                new_validity,
                array.len(),
            )
            .into_array()
        }
        Canonical::Struct(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            StructArray::try_new_with_dtype(
                array.iter_unmasked_fields().cloned(),
                array.struct_fields().clone(),
                array.len(),
                new_validity,
            )
            .vortex_expect("StructArray creation should succeed in fuzz test")
            .into_array()
        }
        Canonical::Map(array) => {
            let result_dtype = array.dtype().as_nullable();
            let mut builder = builder_with_capacity_in(&result_dtype, array.len(), ctx.allocator());
            for idx in 0..array.len() {
                if mask.value(idx) {
                    builder.append_scalar(&array.execute_scalar(idx, ctx)?.cast(&result_dtype)?)?;
                } else {
                    builder.append_null();
                }
            }
            builder.finish()
        }
        Canonical::Extension(array) => {
            // Recursively mask the storage array
            let storage_canonical = array.storage_array().clone().execute::<Canonical>(ctx)?;
            let masked_storage = mask_canonical_array(storage_canonical, mask, ctx)
                .vortex_expect("mask_canonical_array should succeed in fuzz test");

            let ext_dtype = array
                .ext_dtype()
                .with_nullability(masked_storage.dtype().nullability());
            ExtensionArray::new(ext_dtype, masked_storage).into_array()
        }
        Canonical::Union(_) => {
            vortex_bail!("TODO(connor)[Union]: support Union arrays in the mask fuzzer")
        }
        Canonical::Variant(_) => unreachable!("Variant arrays are not fuzzed"),
    })
}

#[cfg(test)]
mod tests {
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::mask_canonical_array;

    fn canonical(array: impl IntoArray, ctx: &mut ExecutionCtx) -> Canonical {
        array.into_array().execute::<Canonical>(ctx).unwrap()
    }

    #[test]
    fn test_mask_canonical_dtypes() {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let decimal_dtype = DecimalDType::new(10, 2);
        let list_input = unsafe {
            ListViewArray::new_unchecked(
                PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]).into_array(),
                PrimitiveArray::from_iter([0i32, 2, 4]).into_array(),
                PrimitiveArray::from_iter([2i32, 2, 2]).into_array(),
                Nullability::NonNullable.into(),
            )
            .with_zero_copy_to_list(true)
        };
        let list_expected = ListViewArray::try_new(
            PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]).into_array(),
            PrimitiveArray::from_iter([0i32, 2, 4]).into_array(),
            PrimitiveArray::from_iter([2i32, 2, 2]).into_array(),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        )
        .unwrap();

        let cases = [
            (
                NullArray::new(5).into_array(),
                Mask::from_iter([true, false, true, false, true]),
                NullArray::new(5).into_array(),
            ),
            (
                BoolArray::from_iter([true, false, true, false, true]).into_array(),
                Mask::from_iter([false, true, true, false, true]),
                BoolArray::from_iter([None, Some(false), Some(true), None, Some(true)])
                    .into_array(),
            ),
            (
                PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]).into_array(),
                Mask::from_iter([true, false, true, false, true]),
                PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None, Some(5)])
                    .into_array(),
            ),
            (
                PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), Some(4), None])
                    .into_array(),
                Mask::from_iter([false, true, true, false, true]),
                PrimitiveArray::from_option_iter([None, None, Some(3i32), None, None]).into_array(),
            ),
            (
                DecimalArray::from_option_iter(
                    [Some(1i128), Some(2), Some(3), Some(4), Some(5)],
                    decimal_dtype,
                )
                .into_array(),
                Mask::from_iter([true, true, false, true, true]),
                DecimalArray::from_option_iter(
                    [Some(1i128), Some(2), None, Some(4), Some(5)],
                    decimal_dtype,
                )
                .into_array(),
            ),
            (
                VarBinViewArray::from_iter_str(["one", "two", "three", "four", "five"])
                    .into_array(),
                Mask::from_iter([false, true, false, true, false]),
                VarBinViewArray::from_iter_nullable_str([
                    None,
                    Some("two"),
                    None,
                    Some("four"),
                    None,
                ])
                .into_array(),
            ),
            (
                list_input.into_array(),
                Mask::from_iter([true, false, true]),
                list_expected.into_array(),
            ),
            (
                FixedSizeListArray::try_new(
                    PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]).into_array(),
                    2,
                    Nullability::NonNullable.into(),
                    3,
                )
                .unwrap()
                .into_array(),
                Mask::from_iter([false, true, false]),
                FixedSizeListArray::try_new(
                    PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]).into_array(),
                    2,
                    Validity::from_iter([false, true, false]),
                    3,
                )
                .unwrap()
                .into_array(),
            ),
            (
                StructArray::try_new(
                    FieldNames::from(["a", "b"]),
                    vec![
                        PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
                        PrimitiveArray::from_iter([4i32, 5, 6]).into_array(),
                    ],
                    3,
                    Nullability::NonNullable.into(),
                )
                .unwrap()
                .into_array(),
                Mask::from_iter([true, false, true]),
                StructArray::try_new(
                    FieldNames::from(["a", "b"]),
                    vec![
                        PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
                        PrimitiveArray::from_iter([4i32, 5, 6]).into_array(),
                    ],
                    3,
                    Validity::from_iter([true, false, true]),
                )
                .unwrap()
                .into_array(),
            ),
        ];

        for (array, mask, expected) in cases {
            let result = mask_canonical_array(canonical(array, &mut ctx), &mask, &mut ctx).unwrap();
            assert_arrays_eq!(result, expected, &mut ctx);
        }
    }

    #[test]
    fn test_mask_all_true_all_false_and_empty() {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let array = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]);
        assert_arrays_eq!(
            mask_canonical_array(
                canonical(array.clone(), &mut ctx),
                &Mask::AllFalse(5),
                &mut ctx
            )
            .unwrap(),
            PrimitiveArray::from_option_iter([None, None, None, None, None::<i32>]),
            &mut ctx
        );
        assert_arrays_eq!(
            mask_canonical_array(canonical(array, &mut ctx), &Mask::AllTrue(5), &mut ctx).unwrap(),
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), Some(3), Some(4), Some(5)]),
            &mut ctx
        );

        let empty = PrimitiveArray::from_iter(Vec::<i32>::new());
        for mask in [Mask::AllFalse(0), Mask::AllTrue(0)] {
            let result =
                mask_canonical_array(canonical(empty.clone(), &mut ctx), &mask, &mut ctx).unwrap();
            let expected = PrimitiveArray::from_option_iter([] as [Option<i32>; 0]);
            assert_arrays_eq!(result, expected, &mut ctx);
        }
    }
}
