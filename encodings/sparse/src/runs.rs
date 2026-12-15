// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::Sparse;
use crate::SparseExt;

pub(super) fn execute_runs(
    array: ArrayView<'_, Sparse>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let patches = array.patches();
    let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let (ends, selectors) = match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
        patch_runs(indices.as_slice::<I>(), patches.offset(), array.len())?
    });
    let values = ChunkedArray::try_new(
        [
            ConstantArray::new(array.fill_scalar().clone(), 1).into_array(),
            patches.values().clone(),
        ],
        array.dtype().clone(),
    )?
    .into_array()
    .take(selectors.into_array())?;
    // SAFETY: patch_runs emits strictly increasing ends through len, with one selector per end.
    Ok(unsafe { RunEnd::new_unchecked(ends.into_array(), values, 0, array.len()) }.into_array())
}

fn patch_runs<I: UnsignedPType>(
    indices: &[I],
    offset: usize,
    len: usize,
) -> VortexResult<(BufferMut<u64>, BufferMut<u64>)> {
    let capacity = indices.len().saturating_mul(2).saturating_add(1).min(len);
    let mut ends = BufferMut::with_capacity(capacity);
    let mut selectors = BufferMut::with_capacity(capacity);
    let mut previous_end = 0;
    for (patch, &index) in indices.iter().enumerate() {
        let index = index
            .to_usize()
            .and_then(|index| index.checked_sub(offset))
            .ok_or_else(|| vortex_err!("Patch index is outside the logical array"))?;
        vortex_ensure!(
            index >= previous_end && index < len,
            "Patch indices must increase within the logical array"
        );
        if index > previous_end {
            ends.push(index as u64);
            selectors.push(0);
        }
        previous_end = index + 1;
        ends.push(previous_end as u64);
        selectors.push(patch as u64 + 1);
    }
    if previous_end < len {
        ends.push(len as u64);
        selectors.push(0);
    }
    Ok((ends, selectors))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::runend::execute_runs;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Sparse;

    #[test]
    fn chunked_constants_with_sparse_validity_preserve_runs() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let validity = Sparse::try_new(
            buffer![2u32, 3, 8].into_array(),
            BoolArray::from_iter([true, false, true]).into_array(),
            9,
            false.into(),
            &mut ctx,
        )?
        .into_array();
        let masked = MaskedArray::try_new(
            ConstantArray::new("region", 9).into_array(),
            Validity::Array(validity),
            &mut ctx,
        )?
        .into_array();
        let chunks =
            ChunkedArray::try_new([masked.clone(), masked], DType::Utf8(Nullable))?.into_array();
        let expected = VarBinViewArray::from_iter_nullable_str(
            (3..14).map(|i| matches!(i % 9, 2 | 8).then_some("region")),
        );
        let actual = execute_runs(chunks.slice(3..14)?, &mut ctx)?;
        assert!(actual.is::<RunEnd>());
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    fn sparse_runs_preserve_fill_patches_and_slices(
        #[values(None, Some("fill"))] fill: Option<&str>,
        #[values(0, 1_000_000)] offset: u64,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let patches = Patches::new(
            9,
            usize::try_from(offset)?,
            buffer![offset, offset + 2, offset + 3, offset + 8].into_array(),
            VarBinViewArray::from_iter_nullable_str([
                Some("edge"),
                None,
                Some("fill"),
                Some("tail"),
            ])
            .into_array(),
            None,
            &mut ctx,
        )?;
        let array = Sparse::try_new_from_patches(
            patches,
            fill.map_or_else(
                || Scalar::null(DType::Utf8(Nullable)),
                |value| Scalar::utf8(value, Nullable),
            ),
        )?
        .into_array();
        let expected = VarBinViewArray::from_iter_nullable_str([
            Some("edge"),
            fill,
            None,
            Some("fill"),
            fill,
            fill,
            fill,
            fill,
            Some("tail"),
        ])
        .into_array();
        for start in 0..=9 {
            for end in start..=9 {
                let actual = execute_runs(array.slice(start..end)?, &mut ctx)?;
                // Dense slices can reduce to their patch values before run conversion.
                if end - start > 4 {
                    assert!(actual.is::<RunEnd>() || actual.is::<Constant>());
                }
                assert_arrays_eq!(actual, expected.slice(start..end)?, &mut ctx);
            }
        }
        Ok(())
    }
}
