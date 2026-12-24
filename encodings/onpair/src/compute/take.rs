// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::dict::take_referenced;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::list::known_offset_span;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::OnPair;
use crate::OnPairArrayExt;
use crate::OnPairArraySlotsExt;

/// Below this many rows, decoding all of them costs less than gathering token runs.
const MIN_GATHER_LEN: usize = 1024;

/// Gather token runs directly when there are fewer indices than one fourth of the rows.
const SPARSE_TAKE_DENOMINATOR: usize = 4;

impl TakeExecute for OnPair {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if indices
            .validity()?
            .execute_mask(indices.len(), ctx)?
            .all_false()
        {
            return Ok(Some(
                ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                    .into_array(),
            ));
        }
        if array.len() < MIN_GATHER_LEN {
            return Ok(None);
        }
        if indices.len().saturating_mul(SPARSE_TAKE_DENOMINATOR) >= array.len() {
            return take_referenced(
                array.array(),
                indices,
                known_offset_span(array.codes_offsets()),
                ctx,
                |referenced, ctx| take_token_runs(array, referenced, ctx),
            );
        }
        take_token_runs(array, indices, ctx).map(Some)
    }
}

/// Takes the token runs, sharing the pair dictionary, without decoding.
fn take_token_runs(
    array: ArrayView<'_, OnPair>,
    indices: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // SAFETY: `codes_offsets` delimit the token runs in `codes`, as for the filter kernel.
    let codes = unsafe {
        ListArray::new_unchecked(
            array.codes().clone(),
            array.codes_offsets().clone(),
            Validity::NonNullable,
        )
    };
    let taken_codes = <List as TakeExecute>::take(codes.as_view(), indices, ctx)?
        .vortex_expect("List take kernel always returns Some")
        .try_downcast::<List>()
        .ok()
        .vortex_expect("List take returns a List");

    // Null indices take a zero length, matching their empty token runs.
    let uncompressed_lengths = array.uncompressed_lengths().clone();
    let zero = Scalar::zero_value(uncompressed_lengths.dtype());
    let uncompressed_lengths = uncompressed_lengths
        .take(indices.clone())?
        .fill_null(zero)?;
    let validity = array.array_validity().take(indices)?;

    Ok(
        // SAFETY: the dictionary is unchanged and the codes, lengths and validity were all
        // taken with the same indices, so every row still decodes to its original string.
        unsafe {
            OnPair::new_unchecked(
                array
                    .dtype()
                    .clone()
                    .union_nullability(indices.dtype().nullability()),
                array.data().clone(),
                array.dict_offsets().clone(),
                taken_codes.elements().clone(),
                taken_codes.offsets().clone(),
                uncompressed_lengths,
                validity,
            )
        }
        .into_array(),
    )
}
