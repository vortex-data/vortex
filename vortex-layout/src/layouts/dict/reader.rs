// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::try_join;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::ExactBoundExpr;
use vortex_expr::bound::pack as bound_pack;
use vortex_expr::direct_bound_annotations;
use vortex_expr::label_bound_tree;
use vortex_expr::root;
use vortex_expr::transform::partition_bound_annotations;
use vortex_functions::is_negative_cost;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::DictLayout;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::arrays::shared::Shared;
use crate::expr_cache::WeakExprCache;
use crate::layouts::SharedArrayFuture;
use crate::segments::SegmentSource;

pub struct DictReader {
    layout: DictLayout,
    name: Arc<str>,
    session: VortexSession,

    /// Length of the values array
    values_len: usize,
    /// Cached dict values array
    values_array: OnceLock<SharedArrayFuture>,
    /// Cache of expression evaluation results on the values array by expression
    values_evals: WeakExprCache<SharedArrayFuture>,

    values: LayoutReaderRef,
    codes: LayoutReaderRef,
}

impl DictReader {
    pub(super) fn try_new(
        layout: DictLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: crate::LayoutReaderContext,
    ) -> VortexResult<Self> {
        let values_layout = layout
            .slot(0)?
            .vortex_expect("DictLayout always has a values child");
        let codes_layout = layout
            .slot(1)?
            .vortex_expect("DictLayout always has a codes child");
        let values_len = usize::try_from(values_layout.row_count())?;
        let values = values_layout.new_reader(
            format!("{name}.values").into(),
            Arc::clone(&segment_source),
            &session,
            &ctx,
        )?;
        let codes = codes_layout.new_reader(
            format!("{name}.codes").into(),
            segment_source,
            &session,
            &ctx,
        )?;

        Ok(Self {
            layout,
            name,
            session,
            values_len,
            values_array: Default::default(),
            values_evals: WeakExprCache::with_shard_amount(8),
            values,
            codes,
        })
    }

    fn values_array(&self) -> SharedArrayFuture {
        // We capture the name, so it may be wrong if we re-use the same reader within multiple
        // different parent readers. But that's rare...
        let values_len = self.values_len;
        let root = root()
            .bind(self.values.dtype())
            .vortex_expect("root must bind against the dictionary values dtype");
        self.values_array
            .get_or_init(move || {
                self.values
                    .projection_evaluation(
                        &(0..values_len as u64),
                        &root,
                        MaskFuture::new_true(values_len),
                    )
                    .vortex_expect("must construct dict values array evaluation")
                    .map_err(Arc::new)
                    .map(move |array| Ok(Shared::new(array?).into_array()))
                    .boxed()
                    .shared()
            })
            .clone()
    }

    // This is the dict values array without canonicalization, if not already canonical
    fn values_array_uncanonical(&self) -> SharedArrayFuture {
        // We capture the name, so it may be wrong if we re-use the same reader within multiple
        // different parent readers. But that's rare...
        let values_len = self.values_len;
        let root = root()
            .bind(self.values.dtype())
            .vortex_expect("root must bind against the dictionary values dtype");
        self.values_array.get().cloned().unwrap_or_else(|| {
            self.values
                .projection_evaluation(
                    &(0..values_len as u64),
                    &root,
                    MaskFuture::new_true(values_len),
                )
                .vortex_expect("must construct dict values array evaluation")
                .map_err(Arc::new)
                .boxed()
                .shared()
        })
    }

    /// Evaluates `expr` once over every dictionary value, caching the result across row ranges.
    ///
    /// The result covers values that no selected row references, so callers must first check
    /// that [`can_filter_over_values`] accepts `expr`.
    fn values_eval(&self, expr: &BoundExpression) -> SharedArrayFuture {
        self.values_evals.get_or_insert_with(expr, || {
            let expr = expr.detach_identity();
            self.values_array_uncanonical()
                .map(move |array| {
                    let array = array?.apply_bound(&expr)?;
                    Ok(Shared::new(array).into_array())
                })
                .boxed()
                .shared()
        })
    }

    /// Evaluates a filter over the rows of the dictionary, for expressions that
    /// [`can_filter_over_values`] rejects.
    ///
    /// The array optimizer still pushes each function down to the dictionary values where that is
    /// safe for the codes it sees.
    fn filter_evaluation_by_row(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let codes_root = root().bind(self.codes.dtype())?;
        let codes_eval = self.codes.projection_evaluation(
            row_range,
            &codes_root,
            MaskFuture::new_true(mask.len()),
        )?;
        let values_eval = self.values_array();
        let all_values_referenced = self.layout.has_all_values_referenced()
            && row_range.start == 0
            && row_range.end == self.layout.row_count();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            // Join on the I/O futures first, before the mask.
            let (codes, values) = try_join!(codes_eval, values_eval.map_err(VortexError::from))?;
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }

            // SAFETY: as in `projection_evaluation`, the codes are an integer array read from the
            // file, every use of a code as an index is bounds checked, and a false
            // `all_values_referenced` in the layout affects only correctness.
            let dict = unsafe {
                DictArray::new_unchecked(codes, values)
                    .set_all_values_referenced(all_values_referenced)
            }
            .into_array();

            // Evaluate only the selected rows, so that a fallible function never sees a row that
            // an earlier conjunct removed. Filtering the dictionary clears
            // `all_values_referenced`.
            let selected = if mask.all_true() {
                dict
            } else {
                dict.filter(mask.clone())?
            };
            let mut ctx = session.create_execution_ctx();
            let selected_mask = selected
                .apply_bound(&expr)?
                .fill_null(false)?
                .execute::<Mask>(&mut ctx)?;

            Ok(mask.intersect_by_rank(&selected_mask))
        }))
    }
}

/// Whether a filter can be evaluated once over every dictionary value and then taken by the
/// codes, instead of over the rows.
///
/// Evaluating over the values visits values that no selected row references, so every function
/// in `expr` must be infallible. A null code takes a null result, which the filter treats as
/// false. With nullable codes, `expr` must therefore return null whenever its input is null: it
/// must read its input, and every function in it must be strict.
fn can_filter_over_values(expr: &BoundExpression, codes_nullable: bool) -> bool {
    let mut references_root = false;
    let mut nodes = vec![expr];
    while let Some(node) = nodes.pop() {
        match node.as_scalar() {
            Some(scalar_fn) => {
                let signature = scalar_fn.signature();
                if !signature.is_infallible() || (codes_nullable && !signature.is_strict()) {
                    return false;
                }
            }
            None => references_root = true,
        }
        nodes.extend(node.children());
    }
    !codes_nullable || references_root
}

// On expression pushdown, "inner" is packed as field with this name.
// "outer" expects this name as input.
const PUSHDOWN_ANNOTATION: &str = "";

/// Split expression into two parts:
///
/// left is the outer part that we want to apply to array after canonicalizing.
/// right is the optional inner part that we want to apply to array before
/// canonicalizing.
///
/// We want to push to the array only if the expression has a negative cost, is infallible, and is
/// strict. Strictness ensures dictionary null codes still force a null result after pushdown.
fn split_expression_for_pushdown(
    expr: &BoundExpression,
) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
    let references_root =
        label_bound_tree(expr, BoundExpression::is_root, |acc, &child| acc | child);
    let annotations = direct_bound_annotations(expr, |expr: &BoundExpression| {
        let Some(scalar_fn) = expr.as_scalar() else {
            return vec![];
        };
        let signature = scalar_fn.signature();
        if signature.is_infallible()
            && signature.is_strict()
            && is_negative_cost(scalar_fn.id())
            && references_root
                .get(&ExactBoundExpr(expr.clone()))
                .copied()
                .unwrap_or(true)
        {
            vec![PUSHDOWN_ANNOTATION]
        } else {
            vec![]
        }
    });
    let partition = partition_bound_annotations(expr.clone(), annotations)?;
    if partition.partitions.is_empty() {
        Ok((partition.root, None))
    } else {
        debug_assert_eq!(1, partition.partitions.len());
        Ok((partition.root, Some(partition.partitions[0].clone())))
    }
}

impl LayoutReader for DictReader {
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
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.codes.register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // NOTE: we can get the values here, convert expression to the codes domain, and push down
        // to the codes child. We don't do that here because:
        // - Reading values only for an approx filter is expensive
        // - In practice, all stats based pruning evaluation should be already done upstream of this dict reader
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if !can_filter_over_values(expr, self.codes.dtype().is_nullable()) {
            return self.filter_evaluation_by_row(row_range, expr, mask);
        }
        let values_eval = self.values_eval(expr);

        // We register interest on the entire codes row_range for now, there
        // is no straightforward shift into the codes domain we can do to the expression
        // without reading values.
        let root = root().bind(self.codes.dtype())?;
        let codes_eval =
            self.codes
                .projection_evaluation(row_range, &root, MaskFuture::new_true(mask.len()))?;

        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            // Join on the I/O futures first, before the mask.
            let (codes, values) = try_join!(codes_eval, values_eval.map_err(VortexError::from))?;
            let mask = mask.await?;

            let mut ctx = session.create_execution_ctx();
            let dict_mask = values
                .take(codes)?
                .fill_null(false)?
                .execute::<Mask>(&mut ctx)?;

            Ok(mask.bitand(&dict_mask))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        // TODO: fix up expr partitioning with fallibility and strictness annotations
        let codes_root = root().bind(self.codes.dtype())?;
        let codes_eval = self
            .codes
            .projection_evaluation(row_range, &codes_root, mask)
            .map_err(|err| err.with_context("While evaluating projection on codes"))?;

        let (expr_outer, expr_inner) = split_expression_for_pushdown(expr)?;

        let values_eval = if let Some(inner) = expr_inner {
            // "outer" takes a struct field with PUSHDOWN_ANNOTATION name, so
            // pack inner with this name as well
            let inner = bound_pack([(PUSHDOWN_ANNOTATION, inner)], Nullability::NonNullable);

            // We can't use values_eval as it uses values_array_uncanonical
            // which in turn gets populated from self.values. If
            // self.values_array() is called first, it will populate
            // self.values with uncompressed data. Supply uncached data
            let values_len = self.values_len;
            let values_root = root().bind(self.values.dtype())?;
            self.values
                .projection_evaluation(
                    &(0..values_len as u64),
                    &values_root,
                    MaskFuture::new_true(values_len),
                )
                .vortex_expect("must construct dict values array evaluation")
                .map_err(Arc::new)
                .map(move |array| Ok(Shared::new(array?.apply_bound(&inner)?).into_array()))
                .boxed()
                .shared()
        } else {
            self.values_array()
        };
        let total_row_count = self.layout.row_count();
        let is_full_range = row_range.start == 0 && row_range.end == total_row_count;
        let layout_all_values_referenced = self.layout.has_all_values_referenced();
        let session = self.session.clone();
        Ok(async move {
            let (values, codes) = try_join!(values_eval.map_err(VortexError::from), codes_eval)?;

            // `codes.len() == total_row_count` also rules out a selective mask on a full-range read.
            let all_values_referenced = layout_all_values_referenced
                && is_full_range
                && codes.len() as u64 == total_row_count;

            // SAFETY:
            //  * The codes dtype is guaranteed to be an integer type from the layout
            //  * The codes child reader ensures the correct dtype.
            //  * The codes come from the file and are not checked here. Each operation that
            //    uses a code as an index into the values does its own bounds check.
            //  * The layout stores `all_values_referenced` and if this is malicious then it must
            //    only affect correctness not memory safety.
            let array = unsafe {
                DictArray::new_unchecked(codes, values)
                    .set_all_values_referenced(all_values_referenced)
            }
            .into_array()
            .optimize_ctx(&session)?;

            array.apply_bound(&expr_outer)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray as _;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::min_max::min_max;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::dict::DictArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::BoundExpression;
    use vortex_expr::Expression;
    use vortex_expr::bound::pack as bound_pack;
    use vortex_expr::cast;
    use vortex_expr::eq;
    use vortex_expr::get_item;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::not;
    use vortex_expr::pack;
    use vortex_expr::root;
    use vortex_functions::expr::byte_length;
    use vortex_functions::expr::like;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::LayoutId;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layouts::dict::DictLayout;
    use crate::layouts::dict::reader::PUSHDOWN_ANNOTATION;
    use crate::layouts::dict::reader::split_expression_for_pushdown;
    use crate::layouts::dict::writer::DictLayoutOptions;
    use crate::layouts::dict::writer::DictStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::session::LayoutSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    // FIXME(ngates): Deprecate the global `runtime::single::block_on` helper and require tests
    // to call `block_on` on an explicit runtime instance.
    fn session_with_handle(handle: Handle) -> VortexSession {
        VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_handle(handle)
    }

    async fn write_dict_layout(
        array: ArrayRef,
        session: &VortexSession,
    ) -> (LayoutRef, Arc<TestSegments>) {
        let strategy = DictStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            DictLayoutOptions::default(),
            Arc::new(
                BtrBlocksCompressorBuilder::from_session(session)
                    .unrestricted()
                    .build(),
            ),
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let dtype = array.dtype().clone();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                SequentialStreamAdapter::new(dtype, array.to_array_stream().sequenced(ptr))
                    .sendable(),
                eof,
                session,
            )
            .await
            .unwrap();
        (layout, segments)
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_nested_packs_works() {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let strategy = DictStrategy::new(
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                DictLayoutOptions::default(),
                Arc::new(
                    BtrBlocksCompressorBuilder::from_session(&session)
                        .unrestricted()
                        .build(),
                ),
            );

            let array = VarBinArray::from_iter(
                [
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                ],
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let array_to_write = array.clone();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array_to_write.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let expression = pack(
                [(
                    "top",
                    pack([("one", root()), ("two", root())], Nullability::NonNullable),
                )],
                Nullability::NonNullable,
            );
            assert!(layout.encoding_id() == LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = expression.bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();
            let expected = StructArray::try_new(
                FieldNames::from([FieldName::from("top")]),
                vec![
                    StructArray::try_new(
                        FieldNames::from([FieldName::from("one"), FieldName::from("two")]),
                        vec![array.clone(), array],
                        9,
                        Validity::NonNullable,
                    )
                    .unwrap()
                    .into_array(),
                ],
                9,
                Validity::NonNullable,
            )
            .unwrap()
            .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    #[rstest]
    #[case::all_true_case(
        vec![Some(""), None, Some("")], // Dict values: [""]
        "", // Filter for empty string
        vec![true, false, true], // Expected: nulls excluded, all dict values match
    )]
    #[case::all_false_case(
        vec![Some("x"), None, Some("x")], // Dict values: ["x"]
        "", // Filter for empty string
        vec![false, false, false], // Expected: all false, no dict values match
    )]
    fn shortpathes_filtering(
        #[case] data: Vec<Option<&str>>,
        #[case] filter_value: &str,
        #[case] expected: Vec<bool>,
    ) {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let strategy = DictStrategy::new(
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                DictLayoutOptions::default(),
                Arc::new(
                    BtrBlocksCompressorBuilder::from_session(&session)
                        .unrestricted()
                        .build(),
                ),
            );

            let array =
                VarBinArray::from_iter(data, DType::Utf8(Nullability::Nullable)).into_array();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let filter = eq(
                root(),
                lit(vortex_array::scalar::Scalar::utf8(
                    filter_value,
                    Nullability::Nullable,
                )),
            );
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let filter = filter.bind(reader.dtype()).unwrap();
            let mask = reader
                .filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))
                .unwrap()
                .await
                .unwrap();

            assert_arrays_eq!(mask.into_array(), BoolArray::from_iter(expected), &mut ctx);
        })
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_is_null_works() {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let strategy = DictStrategy::new(
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                DictLayoutOptions::default(),
                Arc::new(
                    BtrBlocksCompressorBuilder::from_session(&session)
                        .unrestricted()
                        .build(),
                ),
            );

            let array = VarBinArray::from_iter(
                [
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                ],
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let array_to_write = array.clone();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array_to_write.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let expression = is_not_null(root());
            assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = expression.bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();
            let expected = array
                .validity()
                .unwrap()
                .execute_mask(array.len(), &mut ctx)
                .unwrap()
                .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_byte_length_pushdown_works() {
        let array = VarBinArray::from_iter(
            [
                Some("abc"),
                Some("defg"),
                None,
                Some("abc"),
                Some("defg"),
                None,
                Some("abc"),
                Some("defg"),
                None,
            ],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        let expected = array
            .clone()
            .apply(&byte_length(root()))
            .unwrap()
            .into_array();

        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let (layout, segments) = write_dict_layout(array, &session).await;
            assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = byte_length(root()).bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap()
                .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    fn pushed_inner(exprs: impl IntoIterator<Item = Expression>) -> Expression {
        pack(
            exprs
                .into_iter()
                .enumerate()
                .map(|(idx, e)| (format!("_{idx}"), e)),
            Nullability::NonNullable,
        )
    }

    fn pushed_ref(idx: usize) -> Expression {
        get_item(format!("_{idx}"), get_item("", root()))
    }

    fn test_apply(
        original: Expression,
        outer: BoundExpression,
        inner: BoundExpression,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinArray::from_iter(
            [Some("abc"), Some("def"), None],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        let pushed_expr = bound_pack(
            [(FieldName::from(PUSHDOWN_ANNOTATION), inner)],
            Nullability::NonNullable,
        );
        let pushed = array.clone().apply_bound(&pushed_expr)?;
        let actual = pushed.apply_bound(&outer)?;
        let expected = array.apply(&original)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    fn split_bound(
        expr: Expression,
        dtype: &DType,
    ) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
        let bound = expr.bind(dtype)?;
        split_expression_for_pushdown(&bound)
    }

    fn pushed_scope(inner: &BoundExpression) -> DType {
        DType::Struct(
            StructFields::from_iter([(PUSHDOWN_ANNOTATION, inner.dtype().clone())]),
            Nullability::NonNullable,
        )
    }

    #[test]
    fn split_expr_root() {
        let (outer, inner) = split_bound(root(), &DType::Null).unwrap();
        assert_eq!(outer, root().bind(&DType::Null).unwrap());
        assert_eq!(inner, None);
    }

    #[test]
    fn split_expr_partial_pushdown() -> VortexResult<()> {
        // cast is fallible, thus not pushed
        let target = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = cast(byte_length(root()), target.clone());
        let dtype = DType::Utf8(false.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype)?;
        let inner = inner.unwrap();
        // [0] = cast([1], dtype)
        // [1] = byte_length(root)
        assert_eq!(
            outer,
            cast(pushed_ref(0), target).bind(&pushed_scope(&inner))?
        );
        assert_eq!(inner, pushed_inner([byte_length(root())]).bind(&dtype)?);
        test_apply(expr, outer, inner)
    }

    #[test]
    fn split_expr_full_pushdown() -> VortexResult<()> {
        let expr = byte_length(root());
        let dtype = DType::Utf8(false.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype)?;
        let inner = inner.unwrap();
        assert_eq!(outer, pushed_ref(0).bind(&pushed_scope(&inner))?);
        assert_eq!(inner, pushed_inner([byte_length(root())]).bind(&dtype)?);
        test_apply(expr, outer, inner)
    }

    #[test]
    fn split_expr_no_pushdown() {
        // like is fallible, thus not pushed. lit() does not reference root()
        let expr = like(root(), lit("abc"));
        let dtype = DType::Utf8(true.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype).unwrap();
        assert_eq!(outer, expr.bind(&dtype).unwrap());
        assert_eq!(inner, None);
    }

    async fn write_flat_layout(
        array: ArrayRef,
        segments: &Arc<TestSegments>,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let (ptr, eof) = SequenceId::root().split();
        FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(segments),
                array.to_array_stream().sequenced(ptr),
                eof,
                session,
            )
            .await
    }

    #[test]
    fn subset_projection_clears_all_values_referenced() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let values =
                write_flat_layout(buffer![10i32, 20, 30].into_array(), &segments, &session).await?;
            let codes =
                write_flat_layout(buffer![0u32, 0, 1, 2].into_array(), &segments, &session).await?;
            let layout =
                DictLayout::new_with_all_values_referenced(values, codes, true).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let mut ctx = session.create_execution_ctx();

            // Full-range, all-true read preserves `all_values_referenced = true`.
            let full = reader
                .projection_evaluation(&(0..4), &expr, MaskFuture::new_true(4))?
                .await?;
            assert!(full.as_::<Dict>().has_all_values_referenced());

            // Sliced range read must not claim all values are referenced.
            let sliced = reader
                .projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?
                .await?;
            assert!(!sliced.as_::<Dict>().has_all_values_referenced());
            let sliced_mm = min_max(&sliced, &mut ctx, NumericalAggregateOpts::default())?
                .expect("non-empty min_max");
            assert_eq!(i32::try_from(&sliced_mm.min)?, 10);
            assert_eq!(i32::try_from(&sliced_mm.max)?, 10);

            // Selective mask over full range must not claim all values are referenced.
            let mask = Mask::from_iter([true, true, false, false]);
            let masked = reader
                .projection_evaluation(&(0..4), &expr, MaskFuture::ready(mask))?
                .await?;
            assert!(!masked.as_::<Dict>().has_all_values_referenced());
            let masked_mm = min_max(&masked, &mut ctx, NumericalAggregateOpts::default())?
                .expect("non-empty min_max");
            assert_eq!(i32::try_from(&masked_mm.min)?, 10);
            assert_eq!(i32::try_from(&masked_mm.max)?, 10);
            Ok(())
        })
    }

    /// A fallible filter must not fail on a dictionary value that only unread or masked-out rows
    /// reference.
    #[test]
    fn fallible_filter_skips_unselected_values() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            // 300 does not fit in u8, and only row 2 references it.
            let values =
                write_flat_layout(buffer![10i32, 20, 300].into_array(), &segments, &session)
                    .await?;
            let codes =
                write_flat_layout(buffer![0u32, 1, 2, 0].into_array(), &segments, &session).await?;
            // Every value is referenced, but not by every selection of rows.
            let layout =
                DictLayout::new_with_all_values_referenced(values, codes, true).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;
            let filter = eq(
                cast(root(), DType::Primitive(PType::U8, Nullability::NonNullable)),
                lit(10u8),
            )
            .bind(reader.dtype())?;
            let mut ctx = session.create_execution_ctx();

            // Rows 0..2 do not reference 300.
            let mask = reader
                .filter_evaluation(&(0..2), &filter, MaskFuture::new_true(2))?
                .await?;
            assert_arrays_eq!(
                mask.into_array(),
                BoolArray::from_iter([true, false]),
                &mut ctx
            );

            // An earlier conjunct removed row 2.
            let mask = reader
                .filter_evaluation(
                    &(0..4),
                    &filter,
                    MaskFuture::ready(Mask::from_iter([true, true, false, true])),
                )?
                .await?;
            assert_arrays_eq!(
                mask.into_array(),
                BoolArray::from_iter([true, false, false, true]),
                &mut ctx
            );
            Ok(())
        })
    }

    /// A filter that is not strict must see null codes as null inputs, not as null results.
    #[test]
    fn non_strict_filter_over_null_codes() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let values = write_flat_layout(
                PrimitiveArray::from_option_iter([Some(10i32), Some(20)]).into_array(),
                &segments,
                &session,
            )
            .await?;
            let codes = write_flat_layout(
                PrimitiveArray::from_option_iter([Some(0u32), None, Some(1)]).into_array(),
                &segments,
                &session,
            )
            .await?;
            let layout = DictLayout::new(values, codes).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;
            let is_null = not(is_not_null(root())).bind(reader.dtype())?;
            let mut ctx = session.create_execution_ctx();

            let mask = reader
                .filter_evaluation(&(0..3), &is_null, MaskFuture::new_true(3))?
                .await?;
            assert_arrays_eq!(
                mask.into_array(),
                BoolArray::from_iter([false, true, false]),
                &mut ctx
            );

            // A strict filter still evaluates over the values, where a null code is not a match.
            let equals = eq(root(), lit(10i32)).bind(reader.dtype())?;
            let mask = reader
                .filter_evaluation(&(0..3), &equals, MaskFuture::new_true(3))?
                .await?;
            assert_arrays_eq!(
                mask.into_array(),
                BoolArray::from_iter([true, false, false]),
                &mut ctx
            );
            Ok(())
        })
    }
}
