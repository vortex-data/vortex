// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ExecutionCtx;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::arrays::Chunked;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::chunked::ChunkedSlots;
use crate::scalar::Scalar;
use crate::validity::Validity;

#[derive(Debug, Default)]
pub struct ChunkedProbeState {
    uniform_validity: Option<Option<bool>>,
}

fn uniform_validity(array: ArrayView<'_, Chunked>) -> VortexResult<Option<bool>> {
    let mut uniform = None;
    for chunk in array.iter_chunks() {
        let valid = match chunk.validity()? {
            Validity::NonNullable | Validity::AllValid => true,
            Validity::AllInvalid => false,
            Validity::Array(_) => return Ok(None),
        };
        if uniform.is_some_and(|uniform| uniform != valid) {
            return Ok(None);
        }
        uniform = Some(valid);
    }
    Ok(uniform)
}

impl OperationsVTable<Chunked> for Chunked {
    type ProbeState = ChunkedProbeState;

    fn probe_is_valid(
        state: &mut ProbeState<'_, Chunked>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let array = state.array();
        if let Some(retained) = state.retained() {
            let uniform = match retained.uniform_validity {
                Some(uniform) => uniform,
                None => *retained.uniform_validity.insert(uniform_validity(array)?),
            };
            if let Some(valid) = uniform {
                return Ok(valid);
            }
        }
        let (chunk, index) = state.array().find_chunk_idx(index)?;
        let slot = ChunkedSlots::CHUNKS_OFFSET + chunk;
        state
            .slot(slot)?
            .ok_or_else(|| vortex_err!("Chunked slot {slot} is missing"))?
            .execute_is_valid(index, ctx)
    }

    fn probe_scalar(
        state: &mut ProbeState<'_, Chunked>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let (chunk_index, chunk_offset) = state.array().find_chunk_idx(index)?;
        let slot = ChunkedSlots::CHUNKS_OFFSET + chunk_index;
        state
            .slot(slot)?
            .ok_or_else(|| vortex_err!("Chunked chunk slot {slot} is missing"))?
            .execute_scalar(chunk_offset, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, Chunked>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::Scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn chunked_array() -> ChunkedArray {
        ChunkedArray::try_new(
            vec![
                buffer![1u64, 2, 3].into_array(),
                buffer![4u64, 5, 6].into_array(),
                buffer![7u64, 8, 9].into_array(),
            ],
            DType::Primitive(PType::U64, Nullability::NonNullable),
        )
        .unwrap()
    }

    #[rstest]
    #[case::middle(2..5, &[3u64, 4, 5])]
    #[case::begin(1..3, &[2u64, 3])]
    #[case::aligned(3..6, &[4u64, 5, 6])]
    #[case::many_aligned(0..6, &[1u64, 2, 3, 4, 5, 6])]
    #[case::end(7..8, &[8u64])]
    #[case::exactly_end(6..9, &[7u64, 8, 9])]
    fn slice(#[case] range: Range<usize>, #[case] expected: &[u64]) {
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            chunked_array().slice(range).unwrap(),
            PrimitiveArray::from_iter(expected.iter().copied()),
            &mut ctx
        );
    }

    #[test]
    fn slice_empty() {
        let chunked = ChunkedArray::try_new(vec![], PType::U32.into()).unwrap();
        let sliced = chunked.slice(0..0).unwrap();

        assert_arrays_eq!(
            sliced,
            PrimitiveArray::empty::<u32>(Nullability::NonNullable),
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn scalar_at_empty_children_both_sides() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ChunkedArray::try_new(
            vec![
                Buffer::<u64>::empty().into_array(),
                Buffer::<u64>::empty().into_array(),
                buffer![1u64, 2].into_array(),
                Buffer::<u64>::empty().into_array(),
                Buffer::<u64>::empty().into_array(),
            ],
            DType::Primitive(PType::U64, Nullability::NonNullable),
        )
        .unwrap();
        for (index, value) in [1u64, 2].into_iter().enumerate() {
            assert_eq!(
                array.execute_scalar(index, &mut ctx).unwrap(),
                Scalar::from(value)
            );
        }
        assert_arrays_eq!(array, PrimitiveArray::from_iter([1u64, 2]), &mut ctx);
    }

    #[test]
    fn scalar_at_empty_children_trailing() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ChunkedArray::try_new(
            vec![
                buffer![1u64, 2].into_array(),
                Buffer::<u64>::empty().into_array(),
                Buffer::<u64>::empty().into_array(),
                buffer![3u64, 4].into_array(),
            ],
            DType::Primitive(PType::U64, Nullability::NonNullable),
        )
        .unwrap();
        for (index, value) in [1u64, 2, 3, 4].into_iter().enumerate() {
            assert_eq!(
                array.execute_scalar(index, &mut ctx).unwrap(),
                Scalar::from(value)
            );
        }
        assert_arrays_eq!(array, PrimitiveArray::from_iter([1u64, 2, 3, 4]), &mut ctx);
    }

    #[test]
    fn chunks_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::U64, Nullability::Nullable);
        let const1 = ConstantArray::new(Scalar::primitive(1u64, Nullability::Nullable), 2);
        let const2 = ConstantArray::new(Scalar::null(dtype.clone()), 2);
        let prim = PrimitiveArray::from_option_iter([None, Some(2u64)]);
        let chunks = vec![const1.into_array(), const2.into_array(), prim.into_array()];
        let array = ChunkedArray::try_new(chunks, dtype)?;
        let expected = [true, true, false, false, false, true];
        let array = array.into_array();
        let mask = array.validity()?.execute_mask(array.len(), &mut ctx)?;
        assert_eq!(mask, Mask::from_iter(expected));
        for (row, valid) in expected.into_iter().enumerate() {
            assert_eq!(array.is_valid(row, &mut ctx)?, valid);
        }
        Ok(())
    }

    #[test]
    fn scalar_at_empty_children_leading() {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ChunkedArray::try_new(
            vec![
                Buffer::<u64>::empty().into_array(),
                Buffer::<u64>::empty().into_array(),
                buffer![1u64, 2].into_array(),
                buffer![3u64, 4].into_array(),
            ],
            DType::Primitive(PType::U64, Nullability::NonNullable),
        )
        .unwrap();
        for (index, value) in [1u64, 2, 3, 4].into_iter().enumerate() {
            assert_eq!(
                array.execute_scalar(index, &mut ctx).unwrap(),
                Scalar::from(value)
            );
        }
        assert_arrays_eq!(array, PrimitiveArray::from_iter([1u64, 2, 3, 4]), &mut ctx);
    }
}
