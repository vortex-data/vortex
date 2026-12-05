// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_functions::builtins::ArrayFunctions;
use vortex_mask::Mask;

/// Removes redundant validity beneath null struct rows before writing a field on its own.
pub(in crate::layouts) fn normalize_field(
    array: ArrayRef,
    visible: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // A nested struct with no hidden rows can wait until its own writer splits it into fields.
    if visible.all_true() || array.is::<Constant>() {
        return Ok(array);
    }

    if array.dtype().is_struct() {
        let array = array.execute::<StructArray>(ctx)?;
        let validity = array.struct_validity().execute_mask(array.len(), ctx)?;
        let child_visible = visible & &validity;
        let fields = array
            .iter_unmasked_fields()
            .map(|field| normalize_field(field.clone(), &child_visible, ctx))
            .collect::<VortexResult<Vec<_>>>()?;
        // A uniform result on the visible rows needs no mixed bitmap on disk.
        let validity = if child_visible.true_count() == visible.true_count() {
            array.dtype().nullability().into()
        } else if child_visible.all_false() {
            Validity::AllInvalid
        } else {
            Validity::from_mask(validity | &!visible, array.dtype().nullability())
        };
        return Ok(
            StructArray::try_new(array.names().clone(), fields, array.len(), validity)?
                .into_array(),
        );
    }

    if !array.dtype().is_nullable() {
        return Ok(array);
    }

    // Selecting into lists can change their physical encoding and materialize their elements.
    if !matches!(
        array.dtype(),
        DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
    ) {
        return Ok(array);
    }

    if array.dtype().is_int() {
        // The integer compressor can store just the non-null values. Keep that option when
        // every hidden row is already null, including in chunks with no visible rows.
        let valid = array.validity()?.execute_mask(array.len(), ctx)?;
        if valid.bitand_not(visible).all_false() {
            return Ok(array);
        }
    }

    // Hidden Arrow values can contain arbitrary bytes. Give them a common, valid value.
    let defaults = ConstantArray::new(Scalar::zero_value(array.dtype()), array.len()).into_array();
    if visible.all_false() {
        return Ok(defaults);
    }
    // Zip leaves its validity as a lazy zip over the input validities. Execute it too, so writers
    // receive a materialized bitmap instead of re-evaluating, or failing to serialize, the zip.
    Ok(visible
        .clone()
        .into_array()
        .zip(array, defaults)?
        .execute::<RecursiveCanonical>(ctx)?
        .0
        .into_array())
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;

    use super::normalize_field;
    use crate::test::SESSION;

    #[test]
    fn preserves_child_nulls_and_original_ancestor_visibility() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let child = PrimitiveArray::new(
            buffer![1i32, i32::MAX, 3, 99, 5, 77],
            Validity::from(BitBuffer::from_iter([
                true, false, false, true, true, false,
            ])),
        );
        let inner = StructArray::try_from_iter_with_validity(
            [("value", child.into_array())],
            Validity::from(BitBuffer::from_iter([true, false, true, true, true, false])),
        )?;
        let parent_validity = Validity::from_iter([true, false, true, false, true, false]);
        let visible = parent_validity.execute_mask(inner.len(), &mut ctx)?;
        let input = StructArray::try_from_iter_with_validity(
            [("inner", inner.clone().into_array())],
            parent_validity.clone(),
        )?;
        let inner = normalize_field(inner.into_array(), &visible, &mut ctx)?
            .execute::<StructArray>(&mut ctx)?;
        let normalized = StructArray::try_from_iter_with_validity(
            [("inner", inner.clone().into_array())],
            parent_validity,
        )?;
        assert_arrays_eq!(normalized, input, &mut ctx);
        assert!(
            inner
                .as_ref()
                .validity()?
                .execute_mask(6, &mut ctx)?
                .all_true()
        );
        let expected = PrimitiveArray::from_option_iter([
            Some(1i32),
            Some(0),
            None,
            Some(0),
            Some(5),
            Some(0),
        ])
        .into_array();
        assert_arrays_eq!(inner.unmasked_field(0), &expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn keeps_integer_nulls_when_every_hidden_row_is_already_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter([Some(7i32), None, None]).into_array();
        let visible = Mask::from_iter([true, false, true]);
        let result = normalize_field(input.clone(), &visible, &mut ctx)?;
        assert_arrays_eq!(result, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn fully_hidden_leaf_is_a_constant_with_the_original_dtype() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter([Some(7i32), None]).into_array();
        let result = normalize_field(input, &Mask::new_false(2), &mut ctx)?;
        assert!(result.is::<Constant>());
        let expected = PrimitiveArray::from_option_iter([Some(0i32), Some(0)]);
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }
}
