// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_mask::MaskValuesRef;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Extension;
use crate::arrays::ExtensionArray;
use crate::arrays::MaskedArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::ScalarFn;
use crate::arrays::ScalarFnArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::builtins::ArrayBuiltins;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::cast_is_infallible_with_validity;
use crate::validity::Validity;

/// Returns the rows of `array` that `codes` select.
///
/// Fallible scalar functions in the values run only on the selected rows, so that unreferenced
/// values cannot fail.
/// During reduction, defer nullable codes to the execution kernel so it can read their validity.
pub(crate) fn select_codes(
    array: ArrayView<'_, Dict>,
    codes: ArrayRef,
    ctx: Option<&mut ExecutionCtx>,
) -> VortexResult<Option<ArrayRef>> {
    let values = array.values();

    if !has_fallible_scalar_fn(values) {
        // SAFETY: Selection preserves the code type and bounds. `new_unchecked` resets
        // `all_values_referenced`.
        let selected = unsafe { DictArray::new_unchecked(codes, values.clone()) };
        return Ok(Some(selected.into_array()));
    }

    if !codes.dtype().is_nullable() {
        return take_through_scalar_fns(values, &codes).map(Some);
    }
    let Some(ctx) = ctx else {
        return Ok(None);
    };

    let valid = codes.validity()?.execute_mask(codes.len(), ctx)?;
    match valid {
        Mask::AllFalse(_) => {
            let null = Scalar::null(values.dtype().as_nullable());
            Ok(Some(ConstantArray::new(null, codes.len()).into_array()))
        }
        Mask::AllTrue(_) => {
            let codes = codes.cast(codes.dtype().as_nonnullable())?;
            let selected = take_through_scalar_fns(values, &codes)?;
            if selected.dtype().is_nullable() {
                return Ok(Some(selected));
            }
            let nullable = MaskedArray::try_new(selected, Validity::AllValid, ctx)?;
            Ok(Some(nullable.into_array()))
        }
        Mask::Values(mask) => {
            // A null code selects no value. Evaluate only the valid rows, then restore the gaps.
            let compact_codes = codes
                .filter(Mask::Values(MaskValuesRef::clone(&mask)))?
                .cast(codes.dtype().as_nonnullable())?;
            let selected = take_through_scalar_fns(values, &compact_codes)?;
            let mut positions = BufferMut::<u64>::zeroed_in(codes.len(), ctx.allocator().clone());
            for (rank, row) in mask.bit_buffer().set_indices().enumerate() {
                positions[row] = rank as u64;
            }
            let indices =
                PrimitiveArray::new(positions.freeze(), Validity::Array(mask.into_array()));
            // SAFETY: `positions` maps every set bit of `mask` to `0..selected.len()`, so every
            // index is in bounds and every entry of `selected` is referenced.
            Ok(Some(
                unsafe {
                    DictArray::new_unchecked(indices.into_array(), selected)
                        .set_all_values_referenced(true)
                }
                .into_array(),
            ))
        }
    }
}

/// Returns whether a function that dictionary selection can push through might fail.
pub fn has_fallible_scalar_fn(array: &ArrayRef) -> bool {
    // Stop where `take_through_scalar_fns` delegates selection to the encoding.
    !array.all_scalar_fns_through(ArrayRef::is::<Extension>, is_infallible)
}

/// Returns whether `array` or any nested child (including array-backed validity) contains a
/// fallible scalar function.
pub(in crate::arrays::dict) fn contains_fallible_scalar_fn(array: &ArrayRef) -> bool {
    !array.all_scalar_fns(is_infallible)
}

/// Like the signature's `is_infallible`, but also accepts lossless casts.
fn is_infallible(array: &ArrayView<'_, ScalarFn>) -> bool {
    let scalar_fn = array.scalar_fn();
    if scalar_fn.signature().is_infallible() {
        return true;
    }

    if !scalar_fn.is::<Cast>() {
        return false;
    }

    let child = array.get_child(0);
    cast_is_infallible_with_validity(child.dtype(), array.dtype(), || {
        child
            .validity()
            .is_ok_and(|validity| validity.definitely_no_nulls())
    })
}

/// Applies the scalar functions of `array` to the rows of their inputs that `codes` select.
fn take_through_scalar_fns(array: &ArrayRef, codes: &ArrayRef) -> VortexResult<ArrayRef> {
    enum Step {
        Visit,
        Rebuild,
    }

    // Every child uses the same codes. Keep shared inputs shared in the selected tree.
    // The root owns all inputs until the walk finishes, so their addresses stay unique.
    let mut selected: HashMap<_, ArrayRef> = HashMap::new();
    let mut stack = vec![(array, Step::Visit)];

    while let Some((input, step)) = stack.pop() {
        let key = input.ptr_addr();
        if selected.contains_key(&key) {
            continue;
        }

        // TODO(connor): Generalize extension pushdown together with `has_fallible_scalar_fn`
        // once #10748 provides a hook for row-independent wrappers.
        if matches!(step, Step::Visit) && (input.is::<ScalarFn>() || input.is::<Extension>()) {
            // Rebuild the wrapper after selecting its children in argument order.
            stack.push((input, Step::Rebuild));
            for child in input.slots().iter().rev().flatten() {
                stack.push((child, Step::Visit));
            }
            continue;
        }

        let output = if let Some(ext) = input.as_opt::<Extension>() {
            let storage = selected[&ext.storage_array().ptr_addr()].clone();
            let dtype = ext
                .ext_dtype()
                .with_nullability(storage.dtype().nullability());
            ExtensionArray::new(dtype, storage).into_array()
        } else if let Some(node) = input.as_opt::<ScalarFn>() {
            let children = node
                .iter_children()
                .map(|child| selected[&child.ptr_addr()].clone());
            ScalarFnArray::try_new_with_len(node.scalar_fn().clone(), children, codes.len())?
                .into_array()
        } else if let Some(constant) = input.as_opt::<Constant>() {
            ConstantArray::new(constant.scalar().clone(), codes.len()).into_array()
        } else {
            input.take(codes.clone())?
        };

        selected.insert(key, output);
    }

    Ok(selected[&array.ptr_addr()].clone())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::contains_fallible_scalar_fn;
    use super::has_fallible_scalar_fn;
    use super::select_codes;
    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFn;
    use crate::arrays::dict::DictArraySlotsExt;
    use crate::arrays::filter::FilterReduce;
    use crate::arrays::scalar_fn::ScalarFnArrayExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::NumericOperator;
    use crate::scalar_fn::builtin::boolean::Boolean;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Returns `12 / dict` with the division pushed into the values `[0, 1, 2]`.
    fn division_over_values(codes: ArrayRef) -> VortexResult<ArrayRef> {
        // SAFETY: The codes reference every value.
        let dict = unsafe {
            DictArray::try_new(codes, buffer![0i32, 1, 2].into_array())?
                .set_all_values_referenced(true)
        }
        .into_array();

        let division = ConstantArray::new(12i32, dict.len())
            .into_array()
            .numeric(dict, NumericOperator::Div)?
            .optimize_ctx(&SESSION)?;
        assert!(division.is::<Dict>());

        Ok(division)
    }

    #[rstest]
    #[case::filter(
        |array: &ArrayRef| array.filter(Mask::from_iter([false, false, true, true, false, true])),
        PrimitiveArray::from_iter([12i32, 6, 12]),
    )]
    #[case::take(
        |array: &ArrayRef| array.take(buffer![2u32, 3, 5].into_array()),
        PrimitiveArray::from_iter([12i32, 6, 12]),
    )]
    #[case::slice(
        |array: &ArrayRef| array.slice(2..4),
        PrimitiveArray::from_iter([12i32, 6]),
    )]
    #[case::take_null_index(
        |array: &ArrayRef| array.take(PrimitiveArray::from_option_iter([Some(2u32), None]).into_array()),
        PrimitiveArray::from_option_iter([Some(12i32), None]),
    )]
    #[case::mask(
        |array: &ArrayRef| array.clone().mask(BoolArray::from_iter([false, false, true, true, false, true]).into_array()),
        PrimitiveArray::from_option_iter([None, None, Some(12i32), Some(6), None, Some(12)]),
    )]
    #[case::mask_all_false(
        |array: &ArrayRef| array.clone().mask(BoolArray::from_iter([false; 6]).into_array()),
        PrimitiveArray::from_option_iter([None::<i32>; 6]),
    )]
    #[case::mask_lazy(
        |array: &ArrayRef| {
            let lazy_mask = Boolean::try_new(
                BoolArray::from_iter([false, true, true, true, false, true]).into_array(),
                BoolArray::from_iter([true, false, true, true, true, true]).into_array(),
                BooleanOperator::And,
            )?
            .into_array();
            array.clone().mask(lazy_mask)
        },
        PrimitiveArray::from_option_iter([None, None, Some(12i32), Some(6), None, Some(12)]),
    )]
    fn selection_skips_fallible_values_of_unselected_rows(
        #[case] select: fn(&ArrayRef) -> VortexResult<ArrayRef>,
        #[case] expected: PrimitiveArray,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let division = division_over_values(buffer![0u8, 0, 1, 2, 0, 1].into_array())?;

        let selected = select(&division)?.optimize_ctx(&SESSION)?;

        assert_arrays_eq!(selected, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn selection_preserves_shared_fallible_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let cast = buffer![1000i32, 7]
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?;
        let values = cast.numeric(cast.clone(), NumericOperator::Add)?;
        let codes = buffer![1u8].into_array();
        let dict = DictArray::try_new(codes.clone(), values)?;

        let selected = select_codes(dict.as_view(), codes, None)?
            .vortex_expect("non-nullable codes can select values during reduction");
        let add = selected.as_::<ScalarFn>();
        assert!(ArrayRef::ptr_eq(add.child_at(0), add.child_at(1)));

        let mut visits = 0;
        assert!(selected.all_scalar_fns(|_| {
            visits += 1;
            true
        }));
        assert_eq!(visits, 2);

        assert_arrays_eq!(selected, PrimitiveArray::from_iter([14i8]), &mut ctx);

        Ok(())
    }

    #[test]
    fn selection_stops_at_a_nested_dictionary() -> VortexResult<()> {
        let values = buffer![1000i32, 7]
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?;
        let nested = DictArray::try_new(buffer![1u8].into_array(), values)?.into_array();

        assert!(!has_fallible_scalar_fn(&nested));
        assert!(contains_fallible_scalar_fn(&nested));

        Ok(())
    }

    #[test]
    fn lossless_cast_needs_proof_of_validity_to_drop_nullability() -> VortexResult<()> {
        let target = DType::Primitive(PType::I64, Nullability::NonNullable);
        let valid = PrimitiveArray::new(buffer![7i32], Validity::AllValid).into_array();
        let null = PrimitiveArray::new(buffer![7i32], Validity::AllInvalid).into_array();

        assert!(!has_fallible_scalar_fn(&valid.cast(target.clone())?));
        assert!(has_fallible_scalar_fn(&null.cast(target)?));

        Ok(())
    }

    #[test]
    fn selection_keeps_dictionary_with_lossless_cast_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            buffer![0u8, 1, 0, 1].into_array(),
            buffer![10u8, 20].into_array(),
        )?
        .into_array();

        let cast = dict
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;
        assert!(cast.as_::<Dict>().values().is::<ScalarFn>());

        // The optimizer would rebuild the dictionary, so check the kernel output.
        let mask = Mask::from_iter([true, true, false, true]);
        let selected = <Dict as FilterReduce>::filter(cast.as_::<Dict>(), &mask)?
            .vortex_expect("Dict FilterReduce always returns Some");

        assert!(selected.is::<Dict>());
        assert_arrays_eq!(
            selected,
            PrimitiveArray::from_iter([10i64, 20, 20]),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case::mixed([Some(0), None], [Some(42), None])]
    #[case::all_null([None, None], [None, None])]
    #[case::all_valid([Some(2), Some(0)], [Some(7), Some(42)])]
    fn nullable_take_of_nonnullable_narrowing_cast(
        #[case] indices: [Option<u32>; 2],
        #[case] expected: [Option<i8>; 2],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // SAFETY: The codes reference all three values, including the out-of-range value.
        let dict = unsafe {
            DictArray::try_new(
                buffer![1u8, 0, 2].into_array(),
                buffer![1000i32, 42, 7].into_array(),
            )?
            .set_all_values_referenced(true)
        };
        let cast = dict
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))?
            .optimize_ctx(&SESSION)?;
        assert!(cast.as_::<Dict>().values().is::<ScalarFn>());

        let taken = cast.take(PrimitiveArray::from_option_iter(indices).into_array())?;
        assert_arrays_eq!(taken, PrimitiveArray::from_option_iter(expected), &mut ctx);
        Ok(())
    }

    #[test]
    fn null_codes_select_null_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_option_iter([Some(1u8), None, Some(2), Some(0)]);
        let division = division_over_values(codes.into_array())?;

        let selected = division
            .filter(Mask::from_iter([true, true, true, false]))?
            .optimize_ctx(&SESSION)?;

        assert_arrays_eq!(
            selected,
            PrimitiveArray::from_option_iter([Some(12i32), None, Some(6)]),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case::partial_mask(BoolArray::from_iter([false, true, true]).into_array(), true)]
    #[case::all_false_bool_mask(BoolArray::from_iter([false, false, false]).into_array(), true)]
    #[case::constant_false_mask(ConstantArray::new(false, 3).into_array(), false)]
    fn test_mask_with_fallible_codes_matches_mask_execute(
        #[case] mask: ArrayRef,
        #[case] should_err: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = buffer![256u32, 0, 1]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let fallible_values = ConstantArray::new(12i32, 2)
            .into_array()
            .numeric(buffer![1i32, 2].into_array(), NumericOperator::Div)?;
        let fallible_dict = DictArray::try_new(codes.clone(), fallible_values)?.into_array();

        let fallible_res = fallible_dict
            .mask(mask.clone())?
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(&mut ctx);
        let direct_mask_res = codes
            .mask(mask)?
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(&mut ctx);

        assert_eq!(fallible_res.is_err(), should_err);
        assert_eq!(direct_mask_res.is_err(), should_err);
        if !should_err {
            assert_arrays_eq!(
                fallible_res?.into_array(),
                PrimitiveArray::from_option_iter([None::<i32>; 3]),
                &mut ctx
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::all_true_bitmap([true; 6])]
    #[case::partial_bitmap([false, true, true, true, false, true])]
    fn test_mask_then_take_skips_fallible_values(#[case] mask_bits: [bool; 6]) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let division = division_over_values(buffer![0u8, 0, 1, 2, 0, 1].into_array())?;

        let selected = division
            .mask(BoolArray::from_iter(mask_bits).into_array())?
            .take(buffer![2u32, 3].into_array())?
            .optimize_ctx(&SESSION)?;

        assert_arrays_eq!(
            selected,
            PrimitiveArray::from_option_iter([Some(12i32), Some(6)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_mask_with_dict_predicate_skips_fallible_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = buffer![0u8, 0, 1, 2, 0, 1].into_array();
        let division = division_over_values(codes.clone())?;
        let predicate = DictArray::try_new(
            codes,
            BoolArray::from_iter([false, true, true]).into_array(),
        )?
        .into_array();

        let selected = division.mask(predicate)?.optimize_ctx(&SESSION)?;

        assert_arrays_eq!(
            selected,
            PrimitiveArray::from_option_iter([None, None, Some(12i32), Some(6), None, Some(12)]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_mask_then_fill_null_skips_fallible_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let division = division_over_values(buffer![0u8, 0, 1, 2, 0, 1].into_array())?;

        let filled = division
            .mask(BoolArray::from_iter([false, false, true, true, false, true]).into_array())?
            .fill_null(0i32)?
            .optimize_ctx(&SESSION)?;

        assert_arrays_eq!(
            filled,
            PrimitiveArray::from_iter([0i32, 0, 12, 6, 0, 12]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_mask_then_filter_preserves_fallible_code_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = buffer![256u32, 0, 1, 1]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let fallible_values = ConstantArray::new(12i32, 2)
            .into_array()
            .numeric(buffer![1i32, 2].into_array(), NumericOperator::Div)?;
        let dict = DictArray::try_new(codes, fallible_values)?.into_array();

        let res = dict
            .mask(BoolArray::from_iter([false, true, false, true]).into_array())?
            .filter(Mask::from_iter([true, false, true, false]))?
            .optimize_ctx(&SESSION)?
            .execute::<Canonical>(&mut ctx);

        assert!(res.is_err());
        Ok(())
    }
}
