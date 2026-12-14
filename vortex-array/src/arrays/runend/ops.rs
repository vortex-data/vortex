// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::ProbeState;
use crate::arrays::runend::RunEnd;
use crate::match_each_unsigned_integer_ptype;
use crate::scalar::Scalar;
use crate::search_sorted::SearchResult;
use crate::search_sorted::SearchSorted;
use crate::search_sorted::SearchSortedPrimitiveArray;
use crate::search_sorted::SearchSortedSide;
use crate::vtable::OperationsVTable;

impl OperationsVTable<RunEnd> for RunEnd {
    type ProbeState = super::probe::RunEndProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, RunEnd>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        super::probe::scalar_at(state, index, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, RunEnd>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        super::probe::scalar_at(&mut ProbeState::once(array), index, ctx)
    }
}

/// Find the physical offset for and index that would be an end of the slice i.e., one past the last element.
///
/// If the index exists in the array we want to take that position (as we are searching from the right)
/// otherwise we want to take the next one
pub fn find_slice_end_index(
    array: &ArrayRef,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    let result = match_each_unsigned_integer_ptype!(array.dtype().as_ptype(), |T| {
        SearchSortedPrimitiveArray::<T>::new(array, ctx)
            .search_sorted(&index, SearchSortedSide::Right)?
    });
    Ok(slice_end_index(result, array.len()))
}

/// Find the physical index (the run) that contains the logical `index`, given the run `ends`.
pub fn find_physical_index(
    array: &ArrayRef,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    match_each_unsigned_integer_ptype!(array.dtype().as_ptype(), |T| {
        Ok(SearchSortedPrimitiveArray::<T>::new(array, ctx)
            .search_sorted(&index, SearchSortedSide::Right)?
            .to_ends_index(array.len()))
    })
}

/// Find the physical range of runs covering the logical `range`, given the run `ends`.
///
/// Equivalent to [`find_physical_index`] of the start and [`find_slice_end_index`] of the end,
/// but both searches share one searcher, and so one probe of `ends`.
pub fn find_physical_range(
    array: &ArrayRef,
    range: Range<usize>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Range<usize>> {
    match_each_unsigned_integer_ptype!(array.dtype().as_ptype(), |T| {
        let searcher = SearchSortedPrimitiveArray::<T>::new(array, ctx);
        let start = searcher
            .search_sorted(&range.start, SearchSortedSide::Right)?
            .to_ends_index(array.len());
        let end = slice_end_index(
            searcher.search_sorted(&range.end, SearchSortedSide::Right)?,
            array.len(),
        );
        Ok(start..end)
    })
}

fn slice_end_index(result: SearchResult, len: usize) -> usize {
    match result {
        SearchResult::Found(i) => i,
        SearchResult::NotFound(i) => {
            if i == len {
                i
            } else {
                i + 1
            }
        }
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
    use crate::arrays::Constant;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::runend::RunEnd;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::session::ArraySession;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn slice_array() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = RunEnd::try_new(
            buffer![2u32, 5, 10].into_array(),
            buffer![1i32, 2, 3].into_array(),
            &mut ctx,
        )
        .unwrap()
        .slice(3..8)
        .unwrap();
        assert_eq!(
            arr.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(arr.len(), 5);

        let expected = PrimitiveArray::from_iter(vec![2i32, 2, 3, 3, 3]).into_array();
        assert_arrays_eq!(arr, expected, &mut ctx);
    }

    #[test]
    fn double_slice() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = RunEnd::try_new(
            buffer![2u32, 5, 10].into_array(),
            buffer![1i32, 2, 3].into_array(),
            &mut ctx,
        )
        .unwrap()
        .slice(3..8)
        .unwrap();
        assert_eq!(arr.len(), 5);

        let doubly_sliced = arr.slice(0..3).unwrap();

        let expected = PrimitiveArray::from_iter(vec![2i32, 2, 3]).into_array();
        assert_arrays_eq!(doubly_sliced, expected, &mut ctx);
    }

    #[test]
    fn slice_end_inclusive() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = RunEnd::try_new(
            buffer![2u32, 5, 10].into_array(),
            buffer![1i32, 2, 3].into_array(),
            &mut ctx,
        )
        .unwrap()
        .slice(4..10)
        .unwrap();
        assert_eq!(
            arr.dtype(),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(arr.len(), 6);

        let expected = PrimitiveArray::from_iter(vec![2i32, 3, 3, 3, 3, 3]).into_array();
        assert_arrays_eq!(arr, expected, &mut ctx);
    }

    #[test]
    fn slice_at_end() {
        let mut ctx = SESSION.create_execution_ctx();
        let re_array = RunEnd::try_new(
            buffer![7_u64, 10].into_array(),
            buffer![2_u64, 3].into_array(),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(re_array.len(), 10);

        let sliced_array = re_array.slice(re_array.len()..re_array.len()).unwrap();
        assert!(sliced_array.is_empty());
    }

    #[test]
    fn slice_single_end() {
        let mut ctx = SESSION.create_execution_ctx();
        let re_array = RunEnd::try_new(
            buffer![7_u64, 10].into_array(),
            buffer![2_u64, 3].into_array(),
            &mut ctx,
        )
        .unwrap();

        assert_eq!(re_array.len(), 10);

        let sliced_array = re_array.slice(2..5).unwrap();

        assert_arrays_eq!(
            sliced_array,
            PrimitiveArray::from_iter([2u64, 2, 2]),
            &mut ctx
        );
    }

    #[test]
    fn ree_scalar_at_end() {
        let mut ctx = SESSION.create_execution_ctx();
        let scalar = RunEnd::encode(
            buffer![1, 1, 1, 4, 4, 4, 2, 2, 5, 5, 5, 5].into_array(),
            &mut ctx,
        )
        .unwrap()
        .execute_scalar(11, &mut ctx)
        .unwrap();
        assert_eq!(scalar, 5.into());
    }

    #[test]
    fn slice_along_run_boundaries() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a runend array with runs: [1, 1, 1] [4, 4, 4] [2, 2] [5, 5, 5, 5]
        // Run ends at indices: 3, 6, 8, 12
        let arr = RunEnd::try_new(
            buffer![3u32, 6, 8, 12].into_array(),
            buffer![1i32, 4, 2, 5].into_array(),
            &mut ctx,
        )
        .unwrap();

        // Slice from start of first run to end of first run (indices 0..3)
        let slice1 = arr.slice(0..3).unwrap();
        assert_eq!(slice1.len(), 3);
        let expected = PrimitiveArray::from_iter(vec![1i32, 1, 1]).into_array();
        assert_arrays_eq!(slice1, expected, &mut ctx);

        // Slice from start of second run to end of second run (indices 3..6)
        let slice2 = arr.slice(3..6).unwrap();
        assert_eq!(slice2.len(), 3);
        let expected = PrimitiveArray::from_iter(vec![4i32, 4, 4]).into_array();
        assert_arrays_eq!(slice2, expected, &mut ctx);

        // Slice from start of third run to end of third run (indices 6..8)
        let slice3 = arr.slice(6..8).unwrap();
        assert_eq!(slice3.len(), 2);
        let expected = PrimitiveArray::from_iter(vec![2i32, 2]).into_array();
        assert_arrays_eq!(slice3, expected, &mut ctx);

        // Slice from start of last run to end of last run (indices 8..12)
        let slice4 = arr.slice(8..12).unwrap();
        assert_eq!(slice4.len(), 4);
        let expected = PrimitiveArray::from_iter(vec![5i32, 5, 5, 5]).into_array();
        assert_arrays_eq!(slice4, expected, &mut ctx);

        // Slice spanning exactly two runs (indices 3..8)
        let slice5 = arr.slice(3..8).unwrap();
        assert_eq!(slice5.len(), 5);
        let expected = PrimitiveArray::from_iter(vec![4i32, 4, 4, 2, 2]).into_array();
        assert_arrays_eq!(slice5, expected, &mut ctx);

        // Slice from middle of first run to end of second run (indices 1..6)
        let slice6 = arr.slice(1..6).unwrap();
        assert_eq!(slice6.len(), 5);
        let expected = PrimitiveArray::from_iter(vec![1i32, 1, 4, 4, 4]).into_array();
        assert_arrays_eq!(slice6, expected, &mut ctx);

        // Slice from start of second run to middle of third run (indices 3..7)
        let slice7 = arr.slice(3..7).unwrap();
        assert_eq!(slice7.len(), 4);
        let expected = PrimitiveArray::from_iter(vec![4i32, 4, 4, 2]).into_array();
        assert_arrays_eq!(slice7, expected, &mut ctx);
    }

    #[test]
    fn slice_single_run_nested_avoids_constant_array() -> VortexResult<()> {
        let mut ctx = VortexSession::empty()
            .with::<ArraySession>()
            .create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            buffer![1i32, 2, 3, 4].into_array(),
            2,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        let arr = RunEnd::try_new(buffer![3u32, 6].into_array(), values, &mut ctx)?.into_array();

        let multi = arr.slice(0..2)?.execute::<ArrayRef>(&mut ctx)?;
        assert!(multi.is::<RunEnd>());
        assert_arrays_eq!(
            multi,
            FixedSizeListArray::try_new(
                buffer![1i32, 2, 1, 2].into_array(),
                2,
                Validity::NonNullable,
                2,
            )?
            .into_array(),
            &mut ctx
        );

        let single = arr.slice(3..4)?.execute::<ArrayRef>(&mut ctx)?;
        assert!(!single.is::<Constant>());
        assert!(!single.is::<RunEnd>());
        assert_arrays_eq!(
            single,
            FixedSizeListArray::try_new(
                buffer![3i32, 4].into_array(),
                2,
                Validity::NonNullable,
                1
            )?
            .into_array(),
            &mut ctx
        );

        Ok(())
    }
}
