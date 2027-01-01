// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Frame-pruning take pushdown for [`ZstdArray`].
//!
//! Sorted, distinct indices describe a selection mask. When they skip a frame, filter the
//! selected frame slices in row order. Takes that touch every frame or need a gather fall back
//! to the default execution path.
//!
//! [`ZstdArray`]: crate::ZstdArray

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::IntegerPType;
use vortex_array::match_each_integer_ptype;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::Zstd;

impl TakeExecute for Zstd {
    fn take(
        array: ArrayView<'_, Zstd>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let len = array.as_ref().len();
        // Unique indices asking for every row leave no frame to skip; say so before mapping frames.
        if indices.len() >= len {
            return Ok(None);
        }

        let Some(spans) = Zstd::frame_row_ranges(array, ctx)? else {
            return Ok(None);
        };

        // Skipping a frame means missing every one of its rows, so a take asking for more rows than
        // the array holds outside its smallest frame cannot skip any. Testing that against the index
        // count alone rules out the dense takes — the ones with nothing to gain — before their
        // indices are even read.
        let Some(smallest) = spans.iter().map(Range::len).min() else {
            return Ok(None);
        };
        if indices.len() > len.saturating_sub(smallest) {
            return Ok(None);
        }

        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;

        // A null index selects no row, and a repeated or out-of-order one cannot be named by a mask.
        // Both fall through to the default canonicalize-and-gather.
        if !indices
            .as_ref()
            .validity()?
            .execute_mask(indices.as_ref().len(), ctx)?
            .all_true()
        {
            return Ok(None);
        }

        let selected = match_each_integer_ptype!(indices.ptype(), |I| {
            pruning_mask(indices.as_slice::<I>(), len, &spans)
        });
        let Some(mask) = selected else {
            return Ok(None);
        };
        let dtype = array
            .dtype()
            .union_nullability(indices.dtype().nullability());
        Zstd::filter_selected_frames(array, &spans, &mask, ctx)?
            .map(|taken| taken.cast(dtype))
            .transpose()
    }
}

fn pruning_mask<I: IntegerPType>(rows: &[I], len: usize, spans: &[Range<usize>]) -> Option<Mask> {
    if !is_ascending_unique_in_bounds(rows, len) || !skips_a_frame(spans, rows) {
        return None;
    }
    Some(Mask::from_indices(len, rows.iter().map(|&row| row.as_())))
}

/// Whether any frame holds none of the requested `rows`.
///
/// `rows` is ascending and in bounds, so each span is located by two binary searches: equal
/// insertion points mean no requested row falls inside it.
fn skips_a_frame<I: IntegerPType>(spans: &[Range<usize>], rows: &[I]) -> bool {
    spans.iter().any(|span| {
        rows.partition_point(|&row| row.as_() < span.start)
            == rows.partition_point(|&row| row.as_() < span.end)
    })
}

/// Whether `indices` is strictly ascending and within `0..len`, and so names a mask.
fn is_ascending_unique_in_bounds<I: IntegerPType>(indices: &[I], len: usize) -> bool {
    indices.first().is_some_and(|row| row.to_usize().is_some())
        && indices
            .last()
            .and_then(|row| row.to_usize())
            .is_some_and(|row| row < len)
        && indices.windows(2).all(|pair| pair[0] < pair[1])
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::slice::SliceReduce;
    use vortex_array::assert_arrays_eq;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::ZstdArray;

    /// A session with the frame-pruning take kernel registered.
    fn session() -> VortexSession {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    }

    /// Draws an `i32` or `Utf8` array of 2 to 64 rows, with nulls anywhere when nullable, and
    /// compresses it into frames of 1 to 16 values. Returns the plain and the compressed array.
    fn draw_frames(tc: &TestCase, ctx: &mut ExecutionCtx) -> VortexResult<(ArrayRef, ArrayRef)> {
        let len: usize = tc.draw(gs::integers().min_value(2).max_value(64));
        let nullable = tc.draw(gs::booleans());
        let valid: Vec<bool> = if nullable {
            tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len))
        } else {
            vec![true; len]
        };
        let values_per_frame: usize = tc.draw(gs::integers().min_value(1).max_value(16));

        if tc.draw(gs::booleans()) {
            let primitive = if nullable {
                PrimitiveArray::from_option_iter(
                    (0i32..).zip(&valid).map(|(value, &ok)| ok.then_some(value)),
                )
            } else {
                PrimitiveArray::from_iter((0i32..).take(len))
            };
            let compressed = Zstd::from_primitive(&primitive, 3, values_per_frame, ctx)?;
            return Ok((primitive.into_array(), compressed.into_array()));
        }

        let values = strings(len);
        let vbv = VarBinViewArray::from_iter(
            values
                .iter()
                .zip(&valid)
                .map(|(value, &ok)| ok.then_some(value.as_bytes())),
            DType::Utf8(Nullability::from(nullable)),
        );
        let compressed = Zstd::from_var_bin_view_without_dict(&vbv, 3, values_per_frame, ctx)?;
        Ok((vbv.into_array(), compressed.into_array()))
    }

    /// Takes strictly ascending rows, in a drawn index width, from a slice of a drawn array. The
    /// result must equal the same take from the uncompressed array, whether the kernel prunes
    /// frames or declines.
    #[vortex_hegel::test(test_cases = 50)]
    fn hegel_take_matches_uncompressed(tc: TestCase) {
        check_take_matches_uncompressed(&tc).vortex_expect("frame-pruning take");
    }

    fn check_take_matches_uncompressed(tc: &TestCase) -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let (plain, compressed) = draw_frames(tc, &mut ctx)?;
        let len = plain.len();
        let start: usize = tc.draw(gs::integers().max_value(len - 1));
        let end: usize = tc.draw(gs::integers().min_value(start + 1).max_value(len));
        let sliced = <Zstd as SliceReduce>::slice(compressed.as_::<Zstd>(), start..end)?
            .expect("Zstd slice reduces");
        let plain = plain.slice(start..end)?;

        let selected: Vec<bool> = tc.draw(
            gs::vecs(gs::booleans())
                .min_size(end - start)
                .max_size(end - start),
        );
        let rows = selected
            .iter()
            .enumerate()
            .filter(|(_, selected)| **selected)
            .map(|(row, _)| row as u64)
            .collect::<Vec<_>>();
        let ptype = tc.draw(gs::sampled_from(vec![
            PType::U8,
            PType::U16,
            PType::U32,
            PType::U64,
            PType::I32,
            PType::I64,
        ]));
        let indices = index_array(rows).cast(DType::Primitive(ptype, Nullability::NonNullable))?;

        let expected = plain.take(indices.clone())?;
        if let Some(pruned) = <Zstd as TakeExecute>::take(sliced.as_::<Zstd>(), &indices, &mut ctx)?
        {
            assert_arrays_eq!(pruned, expected, &mut ctx);
        }
        assert_arrays_eq!(sliced.take(indices)?, expected, &mut ctx);
        Ok(())
    }

    fn strings(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("value-number-{i:04}")).collect()
    }

    /// Six values per frame, so the index lists below start and end inside frames holding more.
    fn compressed(
        values: &[Option<&str>],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(VarBinViewArray, ZstdArray)> {
        let nullability = if values.iter().any(Option::is_none) {
            Nullability::Nullable
        } else {
            Nullability::NonNullable
        };
        let vbv = VarBinViewArray::from_iter(
            values.iter().map(|value| value.map(str::as_bytes)),
            DType::Utf8(nullability),
        );
        let compressed = Zstd::from_var_bin_view_without_dict(&vbv, 3, 6, ctx)?;
        Ok((vbv, compressed))
    }

    fn index_array(indices: Vec<u64>) -> ArrayRef {
        PrimitiveArray::new(Buffer::<u64>::from(indices), Validity::NonNullable).into_array()
    }

    /// Every index shape has to agree with taking from the uncompressed array, whether the pruning
    /// fires or is declined: the frames a take skips must be exactly those holding none of its rows.
    #[rstest]
    // Prunes: the rows cluster into the leading frames.
    #[case::leading_cluster(vec![0, 1, 2, 3], true)]
    // Prunes: the rows cluster into two separate frames.
    #[case::two_clusters(vec![1, 2, 40, 41], true)]
    // Prunes: a lone row.
    #[case::single_row(vec![37], true)]
    // Declines the mask route (every frame holds a row) but must still be correct.
    #[case::every_frame(vec![0, 7, 13, 19, 25, 31, 37, 43, 49, 55], false)]
    // Declines: out of order.
    #[case::out_of_order(vec![40, 2, 17], false)]
    // Declines: repeated rows, which no mask can name.
    #[case::repeated(vec![3, 3, 3, 41], false)]
    // Declines: dense, ruled out on the index count alone.
    #[case::dense((0..58).collect(), false)]
    fn test_take_matches_uncompressed(
        #[case] indices: Vec<u64>,
        #[case] should_prune: bool,
    ) -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(60);
        let borrowed = values.iter().map(|v| Some(v.as_str())).collect::<Vec<_>>();
        let (vbv, compressed) = compressed(&borrowed, &mut ctx)?;
        let compressed = compressed.into_array();
        let indices = index_array(indices);
        let expected = vbv.into_array().take(indices.clone())?;

        let direct = <Zstd as TakeExecute>::take(compressed.as_::<Zstd>(), &indices, &mut ctx)?;
        if should_prune {
            let pruned = direct.expect("expected TakeExecute to prune frames");
            assert_arrays_eq!(pruned, expected, &mut ctx);
        } else {
            assert!(direct.is_none(), "expected TakeExecute to decline pruning");
        }
        assert_arrays_eq!(compressed.take(indices)?, expected, &mut ctx);
        Ok(())
    }

    /// A nullable index array prunes only while it holds no null. The property test covers the
    /// other index widths.
    #[rstest]
    #[case::nullable(PrimitiveArray::from_option_iter([Some(1u32), Some(40)]), true)]
    #[case::with_null_index(PrimitiveArray::from_option_iter([Some(1u32), None]), false)]
    #[case::i64(PrimitiveArray::from_iter([1i64, 2, 40, 41]), true)]
    fn test_take_index_widths(
        #[case] indices: PrimitiveArray,
        #[case] should_prune: bool,
    ) -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(60);
        let borrowed = values.iter().map(|v| Some(v.as_str())).collect::<Vec<_>>();
        let (vbv, compressed) = compressed(&borrowed, &mut ctx)?;
        let compressed = compressed.into_array();

        let indices = indices.into_array();
        let expected = vbv.into_array().take(indices.clone())?;
        let direct = <Zstd as TakeExecute>::take(compressed.as_::<Zstd>(), &indices, &mut ctx)?;
        if should_prune {
            let pruned = direct.expect("expected TakeExecute to prune frames");
            assert_arrays_eq!(pruned, expected, &mut ctx);
        } else {
            assert!(direct.is_none(), "expected TakeExecute to decline pruning");
        }
        assert_arrays_eq!(compressed.take(indices)?, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_negative_index_is_out_of_bounds() {
        assert!(!is_ascending_unique_in_bounds(&[-1i32], 60));
        assert!(!is_ascending_unique_in_bounds(&[1i64, i64::MIN], 60));
        assert!(is_ascending_unique_in_bounds(&[1i32, 59], 60));
    }

    /// Null rows hold no value and so sit outside every frame's value range, and a null *index*
    /// produces a null output. Both have to survive a take that prunes frames around them.
    #[rstest]
    #[case::leading_nulls(0)]
    #[case::trailing_nulls(52)]
    #[case::interior_nulls(20)]
    fn test_take_with_null_rows(#[case] null_start: usize) -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(60);
        let borrowed = values
            .iter()
            .enumerate()
            .map(|(i, value)| {
                (!(null_start..null_start + 6).contains(&i)).then_some(value.as_str())
            })
            .collect::<Vec<_>>();
        let (vbv, compressed) = compressed(&borrowed, &mut ctx)?;
        let compressed = compressed.into_array();

        // The null run plus one distant row, sorted so pruning skips the gap between them.
        let mut indices: Vec<u64> = (null_start..null_start + 6)
            .chain(std::iter::once((null_start + 30) % 60))
            .map(|row| row as u64)
            .collect();
        indices.sort_unstable();
        let indices = index_array(indices);
        let expected = vbv.into_array().take(indices.clone())?;

        let pruned = <Zstd as TakeExecute>::take(compressed.as_::<Zstd>(), &indices, &mut ctx)?
            .expect("nullable sparse take should prune frames");
        assert_arrays_eq!(pruned, expected, &mut ctx);
        assert_arrays_eq!(compressed.take(indices)?, expected, &mut ctx);
        Ok(())
    }

    /// Pruning has to compose with an already-sliced array, whose rows are offset from the frames'.
    #[rstest]
    #[case::within_one_frame(9..15, false)]
    #[case::across_frames(5..40, true)]
    #[case::to_the_end(33..60, true)]
    fn test_take_of_slice_matches_uncompressed(
        #[case] slice: Range<usize>,
        #[case] should_prune: bool,
    ) -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(60);
        let borrowed = values.iter().map(|v| Some(v.as_str())).collect::<Vec<_>>();
        let (vbv, compressed) = compressed(&borrowed, &mut ctx)?;
        let compressed = compressed.into_array();

        let sliced_len = slice.end - slice.start;
        let indices = index_array(vec![0, 1, (sliced_len - 1) as u64]);
        let expected = vbv
            .into_array()
            .slice(slice.clone())?
            .take(indices.clone())?;
        let sliced_zstd = <Zstd as SliceReduce>::slice(compressed.as_::<Zstd>(), slice.clone())?
            .expect("Zstd slice reduces");

        let direct = <Zstd as TakeExecute>::take(sliced_zstd.as_::<Zstd>(), &indices, &mut ctx)?;
        if should_prune {
            let pruned = direct.expect("expected sliced TakeExecute to prune frames");
            assert_arrays_eq!(pruned, expected, &mut ctx);
        } else {
            assert!(direct.is_none(), "expected sliced TakeExecute to decline");
        }
        assert_arrays_eq!(compressed.slice(slice)?.take(indices)?, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_take_conformance_multi_frame() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(20);
        let borrowed = values.iter().map(|v| Some(v.as_str())).collect::<Vec<_>>();
        let (_, compressed) = compressed(&borrowed, &mut ctx)?;
        test_take_conformance(&compressed.into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn test_take_conformance_nullable_multi_frame() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();

        let values = strings(20);
        let borrowed = values
            .iter()
            .enumerate()
            .map(|(i, value)| (!i.is_multiple_of(5)).then_some(value.as_str()))
            .collect::<Vec<_>>();
        let (_, compressed) = compressed(&borrowed, &mut ctx)?;
        test_take_conformance(&compressed.into_array(), &mut ctx);
        Ok(())
    }
}
