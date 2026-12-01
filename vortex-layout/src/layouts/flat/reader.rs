// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::scalar_fn::AnyScalarFn;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::optimizer::kernels::ArrayKernels;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::serde::SerializedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_functions::is_null::IsNull;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::layouts::SharedArrayFuture;
use crate::layouts::flat::FlatLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;

/// The threshold of mask density below which we will evaluate the expression only over the
/// selected rows, and above which we evaluate the expression over all rows and then select
/// after.
// TODO(ngates): more experimentation is needed, and this should probably be dynamic based on the
//  actual expression? Perhaps all expressions are given a selection mask to decide for themselves?
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

/// Counts the slots beneath `predicate_array` that hold `array` in a parent that `counts_parent`
/// accepts.
fn count_references(
    predicate_array: &ArrayRef,
    array: &ArrayRef,
    mut counts_parent: impl FnMut(&ArrayRef) -> bool,
) -> usize {
    let mut reference_count = 0;
    let mut unvisited_arrays = vec![predicate_array];
    while let Some(parent) = unvisited_arrays.pop() {
        for child in parent.slots().iter().flatten() {
            if !ArrayRef::ptr_eq(child, array) {
                unvisited_arrays.push(child);
            } else if counts_parent(parent) {
                reference_count += 1;
            }
        }
    }
    reference_count
}

/// Counts the slots of `predicate_array` that hold `flat_array` beneath a scalar function which
/// has to decode it.
///
/// [`ArrayExprExt::apply_bound`] places the same array under every reference the predicate makes
/// to its input, and the executor evaluates each of those scalar functions separately. A function
/// with an execute-parent kernel for the encoding works on the encoded values, and `IsNull` and
/// `IsNotNull` read only validity. Any other function decodes the whole array for itself, so `n`
/// such references decode it `n` times.
///
/// In an optimized `predicate_array`, a reference that a reduce rule pushed into the encoding no
/// longer holds `flat_array` and is not counted.
///
/// The count only decides whether the caller decodes the array before it evaluates the predicate,
/// so a miscount costs time and never changes a filter's result. Naming `IsNull` and `IsNotNull`
/// by hand is deliberately conservative: a validity-only function missing from that list is
/// counted, which at worst decodes the array once where nothing would have decoded it. A function
/// whose registered kernel declines an operator is not counted, which leaves that predicate
/// decoding once per reference as before.
fn count_decoding_references(
    predicate_array: &ArrayRef,
    flat_array: &ArrayRef,
    kernels: &ArrayKernels,
) -> usize {
    // A canonical array is already decoded, and scalar functions evaluate a constant array
    // without expanding it.
    if flat_array.is_canonical() || flat_array.is::<Constant>() {
        return 0;
    }

    count_references(predicate_array, flat_array, |parent| {
        let reads_only_validity =
            parent.is::<ExactScalarFn<IsNull>>() || parent.is::<ExactScalarFn<IsNotNull>>();
        // The executor also tries the kernels that an encoding registers for every scalar function.
        let has_kernel = kernels.has_execute_parent(parent.encoding_id(), flat_array.encoding_id())
            || (parent.is::<ScalarFn>()
                && kernels.has_execute_parent(AnyScalarFn.id(), flat_array.encoding_id()));
        !reads_only_validity && !has_kernel
    })
}

/// Returns the array to decode before evaluating `expr`, if evaluating `expr` over `array` as it
/// is would decode `array` more than once.
///
/// `lazy_predicate_array` is `expr` applied to `array`, not yet optimized.
fn find_repeatedly_decoded_array(
    array: &ArrayRef,
    lazy_predicate_array: &ArrayRef,
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<ArrayRef>> {
    // Most predicates reference their input once, and those need none of the work below.
    if count_references(lazy_predicate_array, array, |_| true) < 2 {
        return Ok(None);
    }

    // The reader slices lazily. Reducing the slice into the encoding first leaves the encoding
    // that the kernels are registered for, and one array for every reference to hold.
    let flat_array = array.optimize_ctx(session)?;

    // Counting before the optimizer runs keeps it off the predicates whose references all have
    // kernels. A reduce rule that splits one reference into several is missed here, which
    // leaves that predicate decoding once per reference as before.
    let lazy_decoding_reference_count = if ArrayRef::ptr_eq(&flat_array, array) {
        count_decoding_references(lazy_predicate_array, &flat_array, &session.kernels())
    } else {
        // `lazy_predicate_array` holds the slice, not the array that the slice was reduced into.
        let reduced_predicate_array = flat_array.clone().apply_bound(expr)?;
        count_decoding_references(&reduced_predicate_array, &flat_array, &session.kernels())
    };
    if lazy_decoding_reference_count < 2 {
        return Ok(None);
    }

    // Reduce rules run before execution, so a reference that a rule pushes into the encoding
    // does not decode the array. The optimized predicate no longer holds the array there.
    let predicate_array = flat_array
        .clone()
        .apply_bound(expr)?
        .optimize_ctx(session)?;
    let decoding_reference_count =
        count_decoding_references(&predicate_array, &flat_array, &session.kernels());
    Ok((decoding_reference_count > 1).then_some(flat_array))
}

pub struct FlatReader {
    layout: FlatLayout,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
}

impl FlatReader {
    pub(crate) fn new(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            layout,
            name,
            segment_source,
            session,
        }
    }

    /// Register the segment request and return a future that would resolve into the deserialised array.
    fn array_future(&self) -> SharedArrayFuture {
        let row_count =
            usize::try_from(self.layout.row_count()).vortex_expect("row count must fit in usize");

        // We create the segment_fut here to ensure we give the segment reader visibility into
        // how to prioritize this segment, even if the `array` future has already been initialized.
        // This is gross... see the function's TODO for a maybe better solution?
        let segment_fut = self.segment_source.request(self.layout.segment_id());

        let ctx = self.layout.array_ctx().clone();
        let session = self.session.clone();
        let dtype = self.layout.dtype().clone();
        let array_tree = self.layout.array_tree().cloned();
        async move {
            let segment = segment_fut.await?;
            let parts = if let Some(array_tree) = array_tree {
                // Use the pre-stored flatbuffer from layout metadata combined with segment buffers.
                SerializedArray::from_flatbuffer_and_segment(array_tree, segment)?
            } else {
                // Parse the flatbuffer from the segment itself.
                SerializedArray::try_from(segment)?
            };
            parts
                .decode(&dtype, row_count, &ctx, &session)
                .map_err(Arc::new)
        }
        .boxed()
        .shared()
    }
}

impl LayoutReader for FlatReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.layout.row_count())?;
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            // TODO(ngates): if the mask density is low enough, or if the mask is dense within a range
            //  (as often happens with zone map pruning), then we could slice/filter the array prior
            //  to evaluating the expression.
            let mut array = array.clone().await?;
            let mask = mask.await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            let mut ctx = session.create_execution_ctx();
            let mask_density = mask.density();
            let predicate_array = array.clone().apply_bound(&expr)?;

            let array_mask = if let Some(flat_array) =
                find_repeatedly_decoded_array(&array, &predicate_array, &expr, &session)?
            {
                // Decode the array once here instead of once per reference. A sparse mask is
                // applied before decoding, so the predicate runs on the selected rows only. An
                // encoding with a filter kernel also decodes only those rows. One without, such
                // as Zstd, still decodes the whole row range and then filters it.
                if mask_density < EXPR_EVAL_THRESHOLD {
                    let selected_array = flat_array
                        .filter(mask.clone())?
                        .execute::<Canonical>(&mut ctx)?
                        .into_array();
                    let array_mask = selected_array
                        .apply_bound(&expr)?
                        .fill_null(false)?
                        .execute::<Mask>(&mut ctx)?;

                    mask.intersect_by_rank(&array_mask)
                } else {
                    let decoded_array = flat_array.execute::<Canonical>(&mut ctx)?.into_array();
                    let array_mask = decoded_array
                        .apply_bound(&expr)?
                        .fill_null(false)?
                        .execute::<Mask>(&mut ctx)?;

                    mask.bitand(&array_mask)
                }
            } else if mask_density < EXPR_EVAL_THRESHOLD {
                // We have the choice to apply the filter or the expression first, we apply the
                // expression first so that it can try pushing down itself and then the filter
                // after this.
                let array = predicate_array.filter(mask.clone())?;
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;

                mask.intersect_by_rank(&array_mask)
            } else {
                // Run over the full array, with a simpler bitand at the end.
                let array_mask = predicate_array
                    .fill_null(false)?
                    .execute::<Mask>(&mut ctx)?;

                mask.bitand(&array_mask)
            };

            trace!(
                "Flat mask evaluation {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                array_mask.density(),
            );

            Ok(array_mask)
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();

        Ok(async move {
            trace!("Flat array evaluation {} - {}", name, expr);

            // Wait for the mask first: a chunk without selected rows needs no decode.
            let mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }

            let mut array = array.clone().await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            // First apply the filter to the array.
            // NOTE(ngates): we *must* filter first before applying the expression, as the
            // expression may depend on the filtered rows being removed e.g.
            //  `CAST(a, u8) WHERE a < 256`
            if !mask.all_true() {
                array = array.filter(mask)?;
            }

            // Evaluate the projection expression.
            array = array.apply_bound(&expr)?;

            Ok(array)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::optimizer::kernels::ArrayKernelsExt;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::and;
    use vortex_expr::eq;
    use vortex_expr::gt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::or;
    use vortex_expr::root;
    use vortex_fsst::fsst_compress;
    use vortex_fsst::fsst_train_compressor;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_functions::expr::between;
    use vortex_functions::expr::is_null;
    use vortex_functions::expr::like;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_zstd::Zstd;

    use super::count_decoding_references;
    use super::find_repeatedly_decoded_array;
    use crate::LayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    #[test]
    fn flat_identity() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            assert_eq!(
                format!("{}", layout),
                "vortex.flat(i32?, rows=5, segments=[0])"
            );

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into()?),
                )?
                .await?;

            assert_arrays_eq!(result, array, &mut ctx);

            Ok(())
        })
    }

    #[test]
    fn flat_expr() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = gt(root(), lit(3i32)).bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = BoolArray::from_iter([false, false, false, true, true].map(Some));
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_unaligned_row_mask() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(&(2..4), &expr, MaskFuture::new_true(2))
                .unwrap()
                .await
                .unwrap();

            let expected = PrimitiveArray::new(buffer![3i32, 4], Validity::AllValid).into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    const ROW_COUNT: usize = 64;

    /// The encoding of the string array that a test stores in its flat layout.
    #[derive(Clone, Copy, Debug)]
    enum StringEncoding {
        VarBinView,
        Zstd,
        Fsst,
        Constant,
    }

    fn session_with_fsst_and_zstd() -> VortexSession {
        let session = new_session();
        vortex_fsst::initialize(&session);
        vortex_zstd::initialize(&session);
        session
    }

    /// Paths under four roots: a null every seventh row, a bare root every third row, and a
    /// child of the root otherwise.
    fn paths() -> Vec<Option<String>> {
        (0..ROW_COUNT)
            .map(|row| match (row % 7, row % 3) {
                (3, _) => None,
                (_, 0) => Some(format!("root-{}", row % 4)),
                _ => Some(format!("root-{}.child-{row}", row % 4)),
            })
            .collect()
    }

    fn encode_paths(encoding: StringEncoding, session: &VortexSession) -> VortexResult<ArrayRef> {
        let mut ctx = session.create_execution_ctx();
        let paths = VarBinViewArray::from_iter(paths(), DType::Utf8(Nullability::Nullable));
        Ok(match encoding {
            StringEncoding::VarBinView => paths.into_array(),
            StringEncoding::Zstd => Zstd::from_var_bin_view(&paths, 3, 0, &mut ctx)?.into_array(),
            StringEncoding::Fsst => {
                let paths = paths.into_array();
                let compressor = fsst_train_compressor(&paths, &mut ctx)?;
                fsst_compress(&paths, &compressor, &mut ctx)?.into_array()
            }
            StringEncoding::Constant => ConstantArray::new("root-1", ROW_COUNT).into_array(),
        })
    }

    /// Selects the rows of one subtree the way a caller that also keeps null paths would.
    fn null_or_subtree_predicate() -> Expression {
        or(
            is_null(root()),
            or(eq(root(), lit("root-1")), like(root(), lit("root-1.%"))),
        )
    }

    fn is_null_or_in_subtree(path: Option<&str>) -> bool {
        path.is_none_or(|path| path == "root-1" || path.starts_with("root-1."))
    }

    const INCLUSIVE_BOUNDS: BetweenOptions = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };

    /// Selects one bare root and a range of children under each of two other roots. FSST has a
    /// kernel for the comparison and none for `between`.
    fn root_or_child_ranges_predicate() -> Expression {
        or(
            eq(root(), lit("root-1")),
            or(
                between(
                    root(),
                    lit("root-2.child-1"),
                    lit("root-2.child-3"),
                    INCLUSIVE_BOUNDS,
                ),
                between(
                    root(),
                    lit("root-3.child-1"),
                    lit("root-3.child-3"),
                    INCLUSIVE_BOUNDS,
                ),
            ),
        )
    }

    fn is_root_or_in_child_ranges(path: Option<&str>) -> bool {
        path.is_some_and(|path| {
            path == "root-1"
                || ("root-2.child-1"..="root-2.child-3").contains(&path)
                || ("root-3.child-1"..="root-3.child-3").contains(&path)
        })
    }

    /// Integers that cycle through `0..16`, with a null every seventh row.
    fn integers() -> Vec<Option<i64>> {
        (0..ROW_COUNT)
            .map(|row| (row % 7 != 3).then_some((row % 16) as i64))
            .collect()
    }

    fn zstd_encode_integers(session: &VortexSession) -> VortexResult<ArrayRef> {
        let mut ctx = session.create_execution_ctx();
        let integers = PrimitiveArray::from_option_iter(integers());
        Ok(Zstd::from_primitive(&integers, 3, 0, &mut ctx)?.into_array())
    }

    /// Selects the integers strictly between 5 and 10.
    fn integer_range_predicate() -> Expression {
        and(gt(root(), lit(5i64)), lt(root(), lit(10i64)))
    }

    fn is_in_integer_range(integer: Option<i64>) -> bool {
        integer.is_some_and(|integer| 5 < integer && integer < 10)
    }

    fn bind_and_count_decoding_references(
        predicate: Expression,
        flat_array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<usize> {
        let predicate_array = flat_array
            .clone()
            .apply_bound(&predicate.bind(flat_array.dtype())?)?
            .optimize_ctx(session)?;
        Ok(count_decoding_references(
            &predicate_array,
            flat_array,
            &session.kernels(),
        ))
    }

    #[rstest]
    #[case::zstd_comparison_and_like(StringEncoding::Zstd, null_or_subtree_predicate(), 2)]
    #[case::zstd_single_comparison(StringEncoding::Zstd, eq(root(), lit("root-1")), 1)]
    #[case::zstd_validity_only(StringEncoding::Zstd, or(is_null(root()), is_not_null(root())), 0)]
    #[case::fsst_comparison_and_like(StringEncoding::Fsst, null_or_subtree_predicate(), 0)]
    // Only the two `between` references count, and two are enough for the reader to decode the
    // array up front. The comparison then runs on decoded strings too: it gives up its FSST
    // kernel so that the array is decompressed once instead of twice.
    #[case::fsst_comparison_and_betweens(StringEncoding::Fsst, root_or_child_ranges_predicate(), 2)]
    #[case::constant_comparison_and_like(StringEncoding::Constant, null_or_subtree_predicate(), 0)]
    #[case::var_bin_view_comparison_and_like(
        StringEncoding::VarBinView,
        null_or_subtree_predicate(),
        0
    )]
    fn flat_filter_counts_decoding_references(
        #[case] encoding: StringEncoding,
        #[case] predicate: Expression,
        #[case] expected_decoding_reference_count: usize,
    ) -> VortexResult<()> {
        let session = session_with_fsst_and_zstd();
        let flat_array = encode_paths(encoding, &session)?;

        assert_eq!(
            bind_and_count_decoding_references(predicate, &flat_array, &session)?,
            expected_decoding_reference_count
        );
        Ok(())
    }

    /// Zstd has no comparison kernel, so both bounds of a range decode a Zstd-encoded integer
    /// array. A scan splits a top-level conjunction into separate filters, so a range reaches a
    /// flat reader as one predicate only inside a larger term, such as a disjunction of ranges.
    #[test]
    fn flat_filter_counts_decoding_references_to_zstd_integers() -> VortexResult<()> {
        let session = session_with_fsst_and_zstd();
        let flat_array = zstd_encode_integers(&session)?;

        assert_eq!(
            bind_and_count_decoding_references(integer_range_predicate(), &flat_array, &session)?,
            2
        );
        Ok(())
    }

    /// The reader slices lazily, so the array it filters is a slice that no kernel is registered
    /// for until the slice is reduced into the encoding.
    #[rstest]
    #[case::zstd(StringEncoding::Zstd, true)]
    #[case::fsst(StringEncoding::Fsst, false)]
    #[case::var_bin_view(StringEncoding::VarBinView, false)]
    fn flat_filter_finds_repeatedly_decoded_slice(
        #[case] encoding: StringEncoding,
        #[case] expects_repeatedly_decoded_array: bool,
    ) -> VortexResult<()> {
        let session = session_with_fsst_and_zstd();
        let sliced_array = encode_paths(encoding, &session)?.slice(5..50)?;
        let predicate = null_or_subtree_predicate().bind(sliced_array.dtype())?;
        let lazy_predicate_array = sliced_array.clone().apply_bound(&predicate)?;

        let repeatedly_decoded_array = find_repeatedly_decoded_array(
            &sliced_array,
            &lazy_predicate_array,
            &predicate,
            &session,
        )?;

        assert_eq!(
            repeatedly_decoded_array.is_some(),
            expects_repeatedly_decoded_array
        );
        Ok(())
    }

    /// Stores the array that `encode_array` returns as one flat layout, then filters `row_range`
    /// of it by `predicate`, starting from a selection of every `selected_row_stride`th row.
    fn filter_flat_layout(
        encode_array: impl FnOnce(&VortexSession) -> VortexResult<ArrayRef>,
        predicate: Expression,
        row_range: Range<usize>,
        selected_row_stride: usize,
    ) -> VortexResult<Mask> {
        block_on(|handle| async move {
            let session = session_with_fsst_and_zstd().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    encode_array(&session)?.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let predicate = predicate.bind(reader.dtype())?;
            let selected_rows =
                Mask::from_iter(row_range.clone().map(|row| row % selected_row_stride == 0));

            reader
                .filter_evaluation(
                    &(row_range.start as u64..row_range.end as u64),
                    &predicate,
                    MaskFuture::ready(selected_rows),
                )?
                .await
        })
    }

    /// The rows that `filter_flat_layout` keeps when `matches_predicate` holds for a row's value.
    fn expected_matching_rows(
        row_range: Range<usize>,
        selected_row_stride: usize,
        matches_predicate: impl Fn(usize) -> bool,
    ) -> Mask {
        Mask::from_iter(
            row_range.map(|row| row % selected_row_stride == 0 && matches_predicate(row)),
        )
    }

    #[rstest]
    #[case::null_or_subtree(null_or_subtree_predicate(), is_null_or_in_subtree)]
    #[case::root_or_child_ranges(root_or_child_ranges_predicate(), is_root_or_in_child_ranges)]
    fn flat_filter_matches_decoded_strings(
        #[case] predicate: Expression,
        #[case] matches_predicate: fn(Option<&str>) -> bool,
        #[values(StringEncoding::VarBinView, StringEncoding::Zstd, StringEncoding::Fsst)]
        encoding: StringEncoding,
        #[values(0..ROW_COUNT, 5..50)] row_range: Range<usize>,
        // Every row is above `EXPR_EVAL_THRESHOLD` and every eighth row is below it. A stride of
        // `ROW_COUNT` selects row 0 alone, which the shorter row range leaves out.
        #[values(1, 8, ROW_COUNT)] selected_row_stride: usize,
    ) -> VortexResult<()> {
        let matching_rows = filter_flat_layout(
            |session| encode_paths(encoding, session),
            predicate,
            row_range.clone(),
            selected_row_stride,
        )?;

        let paths = paths();
        assert_eq!(
            matching_rows,
            expected_matching_rows(row_range, selected_row_stride, |row| {
                matches_predicate(paths[row].as_deref())
            })
        );
        Ok(())
    }

    #[rstest]
    fn flat_filter_matches_decoded_integers(
        #[values(0..ROW_COUNT, 5..50)] row_range: Range<usize>,
        #[values(1, 8, ROW_COUNT)] selected_row_stride: usize,
    ) -> VortexResult<()> {
        let matching_rows = filter_flat_layout(
            zstd_encode_integers,
            integer_range_predicate(),
            row_range.clone(),
            selected_row_stride,
        )?;

        let integers = integers();
        assert_eq!(
            matching_rows,
            expected_matching_rows(row_range, selected_row_stride, |row| {
                is_in_integer_range(integers[row])
            })
        );
        Ok(())
    }
}
