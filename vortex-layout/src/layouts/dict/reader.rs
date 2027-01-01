// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::future::WeakShared;
use futures::try_join;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::cast_is_infallible_for_values;
use vortex_error::SharedVortexResult;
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
use vortex_expr::traversal::TraversalOrder;
use vortex_expr::traversal::pre_order_visit_down;
use vortex_functions::is_negative_cost;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::DictLayout;
use crate::BuildingSplits;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::PassRelease;
use crate::PassSplits;
use crate::RowSplits;
use crate::SplitRange;
use crate::arrays::shared::Shared;
use crate::expr_cache::WeakExprCache;
use crate::layouts::SharedArrayFuture;
use crate::layouts::is_shared_future_usable;
use crate::segments::SegmentSource;

pub struct DictReader {
    layout: DictLayout,
    name: Arc<str>,
    session: VortexSession,

    /// Length of the values array
    values_len: usize,
    /// The dict values array, see [`ValuesSlot`].
    values_array: Mutex<ValuesSlot>,
    /// Once enabled, the reader keeps the values only for the rest of the current pass.
    release: PassRelease,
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
            values_array: Mutex::new(ValuesSlot::Empty),
            release: ctx.pass_release().unwrap_or_default(),
            values_evals: WeakExprCache::with_shard_amount(8),
            values,
            codes,
        })
    }

    fn load_values_array(&self) -> SharedArrayFuture {
        // We capture the name, so it may be wrong if we re-use the same reader within multiple
        // different parent readers. But that's rare...
        let values_len = self.values_len;
        let root = root()
            .bind(self.values.dtype())
            .vortex_expect("root must bind against the dictionary values dtype");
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
    }

    /// The values array for an evaluation of `row_range`, which holds it until it is done.
    fn values_array(&self, row_range: &Range<u64>) -> SharedArrayFuture {
        let mut slot = self.values_array.lock();
        let current = slot.current();
        let held_elsewhere = current.is_some() && matches!(*slot, ValuesSlot::Released(_));
        let values = current.unwrap_or_else(|| self.load_values_array());
        let hold = match self.release.enabled() {
            None => true,
            // The splits being built, or the pending evaluations, hold the values.
            Some(PassSplits::UpFront) if BuildingSplits::active() || held_elsewhere => false,
            // Evaluations built while their splits run come in row order. One that reads the first
            // row starts a pass over the dictionary, and once one that reads the last row is built,
            // the pending ones are the only ones left that need the values.
            Some(_) => {
                row_range.end < self.layout.row_count()
                    && (row_range.start == 0 || !matches!(*slot, ValuesSlot::Released(_)))
            }
        };
        *slot = match values.downgrade() {
            Some(weak) if !hold => ValuesSlot::Released(weak),
            _ => ValuesSlot::Held(values.clone()),
        };
        values
    }

    // This is the dict values array without canonicalization, if not already canonical
    fn values_array_uncanonical(&self) -> SharedArrayFuture {
        // We capture the name, so it may be wrong if we re-use the same reader within multiple
        // different parent readers. But that's rare...
        let values_len = self.values_len;
        let root = root()
            .bind(self.values.dtype())
            .vortex_expect("root must bind against the dictionary values dtype");
        self.values_array.lock().current().unwrap_or_else(|| {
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

    fn values_eval(&self, expr: &BoundExpression) -> SharedArrayFuture {
        self.values_evals
            .get_or_insert_valid_with(expr, is_shared_future_usable, || {
                let expr = expr.detach_identity();
                let session = self.session.clone();
                self.values_array_uncanonical()
                    .map(move |array| {
                        // The entry lives as long as the filter. A lazy result would keep the
                        // values alive with it, so only the evaluated result is kept.
                        let mut ctx = session.create_execution_ctx();
                        let array = array?.apply_bound(&expr)?;
                        Ok(array.execute::<Canonical>(&mut ctx)?.into_array())
                    })
                    .boxed()
                    .shared()
            })
    }
}

/// Who keeps the values array of a [`DictReader`] alive.
///
/// A reader holds the values until its [`PassRelease`] is enabled. Then the evaluations that are
/// built with their splits, before any split runs, hold them, and the reader keeps a weak handle,
/// so that the values are freed with the last pending evaluation rather than with the reader.
/// Evaluations built while their splits run, such as filters, come in row order: when no pending
/// one holds the values, the reader holds them from one that reads the first row of the dictionary
/// until one that reads its last row is built.
enum ValuesSlot {
    Empty,
    Held(SharedArrayFuture),
    Released(WeakShared<BoxFuture<'static, SharedVortexResult<ArrayRef>>>),
}

impl ValuesSlot {
    /// The values array if it is alive and has not failed.
    fn current(&self) -> Option<SharedArrayFuture> {
        match self {
            Self::Empty => None,
            Self::Held(values) => Some(values.clone()),
            Self::Released(values) => values.upgrade(),
        }
        .filter(is_shared_future_usable)
    }
}

/// Returns whether evaluating the function at `node` on every dictionary value gives the same rows
/// as evaluating it on each row.
///
/// The values include entries that no selected row uses, so the function must not fail on any of
/// them. A null code makes a null row without reading a value, so with nullable codes the function
/// must also keep a null input null. A lossless, null-safe `cast` cannot fail, although its
/// signature does not promise that.
fn is_safe_on_values(node: &BoundExpression, nullable_codes: bool) -> bool {
    let Some(scalar_fn) = node.as_scalar() else {
        return true;
    };

    let signature = scalar_fn.signature();
    if nullable_codes && !signature.is_strict() {
        return false;
    }
    if signature.is_infallible() {
        return true;
    }
    if !scalar_fn.is::<Cast>() {
        return false;
    }

    let from = node.children()[0].dtype();
    let to = node.dtype();
    let null_safe = to.is_nullable() || !from.is_nullable();
    null_safe && cast_is_infallible_for_values(from, to)
}

fn can_eval_filter_on_values(expr: &BoundExpression, nullable_codes: bool) -> bool {
    let mut can_push = true;
    pre_order_visit_down(expr, |node: &BoundExpression| {
        can_push &= is_safe_on_values(node, nullable_codes);
        Ok(if can_push {
            TraversalOrder::Continue
        } else {
            TraversalOrder::Stop
        })
    })
    .vortex_expect("bound expression traversal cannot fail");
    can_push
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
/// A subexpression moves into the inner part only when it reads the root, its top function has a
/// negative cost, and every function in it passes [`is_safe_on_values`]. A check of the top
/// function alone would let a function below it fail on a value that no selected row uses.
fn split_expression_for_pushdown(
    expr: &BoundExpression,
    nullable_codes: bool,
) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
    // Label each subexpression with whether it reads the root and whether every function in it is
    // safe to evaluate on every value.
    let labels = label_bound_tree(
        expr,
        |node| (node.is_root(), is_safe_on_values(node, nullable_codes)),
        |(references_root, safe), &(child_references_root, child_safe)| {
            (references_root | child_references_root, safe & child_safe)
        },
    );
    let annotations = direct_bound_annotations(expr, |expr: &BoundExpression| {
        let Some(scalar_fn) = expr.as_scalar() else {
            // The partitioning never visits a root below a pushed subexpression, so this only
            // collects the roots that the outer part reads.
            return vec![PUSHDOWN_ANNOTATION];
        };
        let pushable = labels
            .get(&ExactBoundExpr(expr.clone()))
            .is_some_and(|&(references_root, safe)| references_root && safe);
        if pushable && is_negative_cost(scalar_fn.id()) {
            vec![PUSHDOWN_ANNOTATION]
        } else {
            vec![]
        }
    });
    let partition = partition_bound_annotations(expr.clone(), annotations)?;
    debug_assert!(partition.partitions.len() <= 1);
    match partition.partitions.first() {
        // An inner part of only roots pushes no function, so it would wrap the values in a struct
        // for nothing.
        Some(inner) if !inner.children().iter().all(BoundExpression::is_root) => {
            Ok((partition.root, Some(inner.clone())))
        }
        _ => Ok((expr.clone(), None)),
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
        // We register interest on the entire codes row_range for now, there
        // is no straightforward shift into the codes domain we can do to the expression
        // without reading values.
        let root = root().bind(self.codes.dtype())?;
        let codes_eval =
            self.codes
                .projection_evaluation(row_range, &root, MaskFuture::new_true(mask.len()))?;

        let session = self.session.clone();

        if !can_eval_filter_on_values(expr, self.codes.dtype().is_nullable()) {
            // TODO(connor): Split an unsafe predicate as `split_expression_for_pushdown` splits a
            // projection, so that its safe subexpressions still run once per value instead of once
            // per row. This path evaluates the whole predicate on the rows today, so the next step
            // is to evaluate the inner part on the values and the outer part on the selected rows.
            let total_row_count = self.layout.row_count();
            let is_full_range = row_range.start == 0 && row_range.end == total_row_count;
            let layout_all_values_referenced = self.layout.has_all_values_referenced();
            let values_eval = self.values_array(row_range);
            let expr = expr.detach_identity();
            return Ok(MaskFuture::new(mask.len(), async move {
                let (codes, values) =
                    try_join!(codes_eval, values_eval.map_err(VortexError::from))?;
                let mask = mask.await?;
                if mask.all_false() {
                    return Ok(mask);
                }

                let mut ctx = session.create_execution_ctx();
                let selected = if mask.all_true() {
                    if layout_all_values_referenced && is_full_range {
                        // SAFETY: `codes` covers every row of an all-values-referenced layout
                        // with no masked-out rows, so every dictionary value is referenced.
                        unsafe {
                            DictArray::new_unchecked(codes, values).set_all_values_referenced(true)
                        }
                        .into_array()
                    } else {
                        values.take(codes)?
                    }
                } else {
                    values.take(codes.filter(mask.clone())?)?
                };
                let dict_mask = selected
                    .apply_bound(&expr)?
                    .fill_null(false)?
                    .execute::<Mask>(&mut ctx)?;

                Ok(mask.intersect_by_rank(&dict_mask))
            }));
        }

        let values_eval = self.values_eval(expr);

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
        let codes_root = root().bind(self.codes.dtype())?;
        let codes_eval = self
            .codes
            .projection_evaluation(row_range, &codes_root, mask)
            .map_err(|err| err.with_context("While evaluating projection on codes"))?;

        let (expr_outer, expr_inner) =
            split_expression_for_pushdown(expr, self.codes.dtype().is_nullable())?;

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
            self.values_array(row_range)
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

            let mut dict = DictArray::try_new(codes, values)?;
            if all_values_referenced {
                // SAFETY: The layout metadata asserts all values are referenced. Per `DictData`,
                // an inaccurate flag only affects semantics, never memory safety.
                dict = unsafe { dict.set_all_values_referenced(true) };
            }
            let array = dict.into_array().optimize_ctx(&session)?;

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
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::future;
    use futures::join;
    use rstest::rstest;
    use vortex_aggregates::min_max::min_max;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray as _;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::dict::DictArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar::NumericOperator;
    use vortex_array::session::ArraySession;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::BoundExpression;
    use vortex_expr::Expression;
    use vortex_expr::bound::pack as bound_pack;
    use vortex_expr::cast;
    use vortex_expr::eq;
    use vortex_expr::fill_null;
    use vortex_expr::get_item;
    use vortex_expr::gt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::numeric;
    use vortex_expr::pack;
    use vortex_expr::root;
    use vortex_functions::expr::byte_length;
    use vortex_functions::expr::is_null;
    use vortex_functions::expr::like;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::segments::SegmentFuture;
    use vortex_io::segments::SegmentId;
    use vortex_io::segments::SegmentSource;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::BuildingSplits;
    use crate::LayoutId;
    use crate::LayoutReaderContext;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::PassRelease;
    use crate::PassSplits;
    use crate::arrays::shared::Shared;
    use crate::layouts::dict::DictLayout;
    use crate::layouts::dict::reader::PUSHDOWN_ANNOTATION;
    use crate::layouts::dict::reader::can_eval_filter_on_values;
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

        let expressions = [
            byte_length(root()),
            // These read the root beside a pushed subexpression.
            pack(
                [("len", byte_length(root())), ("value", root())],
                Nullability::NonNullable,
            ),
            pack(
                [("len", byte_length(root())), ("null", is_null(root()))],
                Nullability::NonNullable,
            ),
        ];

        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let (layout, segments) = write_dict_layout(array.clone(), &session).await;
            assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            for expression in expressions {
                let expected = array.clone().apply(&expression).unwrap();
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
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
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

    /// Splits `expr` bound to `dtype` for a dictionary with nullable codes, the strictest case.
    fn split_bound(
        expr: Expression,
        dtype: &DType,
    ) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
        let bound = expr.bind(dtype)?;
        split_expression_for_pushdown(&bound, true)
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
    fn split_expr_pushes_root_read_beside_pushdown() -> VortexResult<()> {
        // The root that `value` reads is not below a pushed function, but the outer part can only
        // read the pushed struct.
        let expr = pack(
            [("len", byte_length(root())), ("value", root())],
            Nullability::NonNullable,
        );
        let dtype = DType::Utf8(Nullability::Nullable);
        let (outer, inner) = split_bound(expr.clone(), &dtype)?;
        let inner = inner.unwrap();
        let expected_outer = pack(
            [("len", pushed_ref(0)), ("value", pushed_ref(1))],
            Nullability::NonNullable,
        );
        assert_eq!(outer, expected_outer.bind(&pushed_scope(&inner))?);
        assert_eq!(
            inner,
            pushed_inner([byte_length(root()), root()]).bind(&dtype)?
        );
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

    #[test]
    fn split_expr_pushes_lossless_cast_with_non_nullable_codes() -> VortexResult<()> {
        // A cast that only widens nullability cannot fail, and no code is null.
        let expr = byte_length(cast(root(), DType::Utf8(Nullability::Nullable)));
        let dtype = DType::Utf8(Nullability::NonNullable);
        let (outer, inner) = split_expression_for_pushdown(&expr.bind(&dtype)?, false)?;
        let expected_inner = pushed_inner([expr]).bind(&dtype)?;
        assert_eq!(outer, pushed_ref(0).bind(&pushed_scope(&expected_inner))?);
        assert_eq!(inner, Some(expected_inner));
        Ok(())
    }

    struct FailOnceSegmentSource {
        inner: Arc<TestSegments>,
        target: SegmentId,
        calls: AtomicUsize,
    }

    impl SegmentSource for FailOnceSegmentSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            if id == self.target && self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                return future::ready(Err(vortex_err!("transient dict values read error"))).boxed();
            }
            self.inner.request(id)
        }
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    async fn setup_fail_once_dict_reader(
        input: ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<(crate::LayoutReaderRef, Arc<FailOnceSegmentSource>)> {
        let (layout, segments) = write_dict_layout(input, session).await;
        assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));

        let values_segment = layout
            .slot(0)?
            .ok_or_else(|| vortex_err!("dict layout missing values child"))?
            .segment_ids()[0];
        let source = Arc::new(FailOnceSegmentSource {
            inner: segments,
            target: values_segment,
            calls: AtomicUsize::new(0),
        });

        let reader = layout.new_reader(
            "dict".into(),
            Arc::clone(&source) as Arc<dyn SegmentSource>,
            session,
            &Default::default(),
        )?;
        Ok((reader, source))
    }

    struct CountingSegmentSource {
        inner: Arc<TestSegments>,
        target: SegmentId,
        calls: AtomicUsize,
    }

    impl SegmentSource for CountingSegmentSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            if id == self.target {
                self.calls.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.request(id)
        }
    }

    /// A reader of a 120-row dictionary that counts the reads of its values segment.
    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    async fn setup_counting_dict_reader(
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<(crate::LayoutReaderRef, Arc<CountingSegmentSource>)> {
        let input = VarBinArray::from_iter(
            [Some("abc"), Some("def"), Some("ghi")]
                .into_iter()
                .cycle()
                .take(120),
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let (layout, segments) = write_dict_layout(input, session).await;
        assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));

        let values_segment = layout
            .slot(0)?
            .ok_or_else(|| vortex_err!("dict layout missing values child"))?
            .segment_ids()[0];
        let source = Arc::new(CountingSegmentSource {
            inner: segments,
            target: values_segment,
            calls: AtomicUsize::new(0),
        });
        let reader = layout.new_reader(
            "dict".into(),
            Arc::clone(&source) as Arc<dyn SegmentSource>,
            session,
            ctx,
        )?;
        Ok((reader, source))
    }

    const SPLITS: [Range<u64>; 3] = [0..40, 40..80, 80..120];

    #[test]
    fn values_are_read_once_per_pass_and_released_after_it() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let release = PassRelease::default();
            let (reader, source) = setup_counting_dict_reader(
                &session,
                &LayoutReaderContext::new().with_pass_release(release.clone()),
            )
            .await?;
            let expr = root().bind(reader.dtype())?;
            let split = |range: Range<u64>| {
                reader.projection_evaluation(&range, &expr, MaskFuture::new_true(40))
            };
            let reads = || source.calls.load(Ordering::SeqCst);

            // Splits that are all built before any runs, here stopping before the last row: the
            // values are freed with them.
            release.enable(PassSplits::UpFront);
            let splits = {
                let _building = BuildingSplits::enter();
                SPLITS[..2]
                    .iter()
                    .cloned()
                    .map(split)
                    .collect::<VortexResult<Vec<_>>>()?
            };
            future::try_join_all(splits).await?;
            assert_eq!(reads(), 1);

            // Evaluations built one at a time, each after the previous one is done, as when their
            // splits run.
            for mode in [PassSplits::UpFront, PassSplits::InRowOrder] {
                release.enable(mode);
                let before = reads();
                for range in SPLITS {
                    split(range)?.await?;
                }
                assert_eq!(reads(), before + 1);

                // The last split of the pass released the values.
                split(SPLITS[2].clone())?.await?;
                assert_eq!(reads(), before + 2);
            }
            Ok(())
        })
    }

    #[test]
    fn filters_built_while_splits_run_read_the_values_once_per_pass() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let release = PassRelease::default();
            release.enable(PassSplits::UpFront);
            let (reader, source) = setup_counting_dict_reader(
                &session,
                &LayoutReaderContext::new().with_pass_release(release),
            )
            .await?;
            // A cast that drops the nullability can fail, so the filter does not run on the values.
            let predicate = eq(
                cast(root(), DType::Utf8(Nullability::NonNullable)),
                lit("abc"),
            )
            .bind(reader.dtype())?;
            let filter = |range: &Range<u64>| {
                reader.filter_evaluation(range, &predicate, MaskFuture::new_true(40))
            };
            let reads = || source.calls.load(Ordering::SeqCst);

            // A filter leaves the values to a projection built with its split.
            let expr = root().bind(reader.dtype())?;
            let projection = {
                let _building = BuildingSplits::enter();
                reader.projection_evaluation(&SPLITS[0], &expr, MaskFuture::new_true(40))?
            };
            filter(&SPLITS[0])?.await?;
            projection.await?;
            assert_eq!(reads(), 1);

            // Filters built one at a time, as their splits run, read the values once per pass.
            for range in &SPLITS {
                filter(range)?.await?;
            }
            assert_eq!(reads(), 2);
            filter(&SPLITS[0])?.await?;
            assert_eq!(reads(), 3);
            Ok(())
        })
    }

    #[test]
    fn values_are_kept_until_the_release_is_enabled() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let release = PassRelease::default();
            let (reader, source) = setup_counting_dict_reader(
                &session,
                &LayoutReaderContext::new().with_pass_release(release.clone()),
            )
            .await?;
            let expr = root().bind(reader.dtype())?;
            let pass = || async {
                for range in SPLITS {
                    reader
                        .projection_evaluation(&range, &expr, MaskFuture::new_true(40))?
                        .await?;
                }
                VortexResult::Ok(())
            };
            let reads = || source.calls.load(Ordering::SeqCst);

            // Random reads after a pass reuse the values.
            pass().await?;
            reader
                .projection_evaluation(&SPLITS[1], &expr, MaskFuture::new_true(40))?
                .await?;
            pass().await?;
            assert_eq!(reads(), 1);

            // Once the release is enabled, a pass still reuses the values and frees them at its end.
            release.enable(PassSplits::InRowOrder);
            pass().await?;
            assert_eq!(reads(), 1);
            pass().await?;
            assert_eq!(reads(), 2);
            Ok(())
        })
    }

    #[test]
    fn transient_values_projection_recovers_and_caches_success() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let input = VarBinArray::from_iter(
                [Some("abc"), Some("def"), None]
                    .into_iter()
                    .cycle()
                    .take(120),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let (reader, source) = setup_fail_once_dict_reader(input.clone(), &session).await?;
            let expr = root().bind(reader.dtype())?;
            let range = 0..reader.row_count();

            assert!(
                reader
                    .projection_evaluation(&range, &expr, MaskFuture::new_true(input.len()))?
                    .await
                    .is_err()
            );
            assert_eq!(source.calls.load(Ordering::SeqCst), 1);

            // Concurrent retries share one successful load and cache it.
            let fut1 =
                reader.projection_evaluation(&range, &expr, MaskFuture::new_true(input.len()))?;
            let fut2 =
                reader.projection_evaluation(&range, &expr, MaskFuture::new_true(input.len()))?;
            let (res1, res2) = join!(fut1, fut2);
            let mut ctx = session.create_execution_ctx();
            assert_arrays_eq!(res1?, input.clone(), &mut ctx);
            assert_arrays_eq!(res2?, input.clone(), &mut ctx);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);

            // Subsequent reads hit the cached successful values without another segment request.
            let res3 = reader
                .projection_evaluation(&range, &expr, MaskFuture::new_true(input.len()))?
                .await?;
            assert_arrays_eq!(res3, input, &mut ctx);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);
            Ok(())
        })
    }

    #[test]
    fn transient_values_filter_recovers_on_same_expression() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let input = VarBinArray::from_iter(
                [Some("abc"), Some("def"), None].into_iter().cycle().take(9),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let (reader, source) = setup_fail_once_dict_reader(input, &session).await?;
            let filter = eq(
                root(),
                lit(vortex_array::scalar::Scalar::utf8(
                    "abc",
                    Nullability::Nullable,
                )),
            )
            .bind(reader.dtype())?;
            let expected = Mask::from_iter([true, false, false].into_iter().cycle().take(9));

            assert!(
                reader
                    .filter_evaluation(&(0..9), &filter, MaskFuture::new_true(9))?
                    .await
                    .is_err()
            );
            assert_eq!(source.calls.load(Ordering::SeqCst), 1);

            let retried = reader
                .filter_evaluation(&(0..9), &filter, MaskFuture::new_true(9))?
                .await?;
            assert_eq!(retried, expected);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);

            let cached = reader
                .filter_evaluation(&(0..9), &filter, MaskFuture::new_true(9))?
                .await?;
            assert_eq!(cached, expected);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);
            Ok(())
        })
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
    fn projection_rejects_non_integer_codes_layout() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let values =
                write_flat_layout(buffer![10i32, 20].into_array(), &segments, &session).await?;
            let float_codes =
                write_flat_layout(buffer![0.0f32, 1.0].into_array(), &segments, &session).await?;
            let layout = DictLayout::new(values, float_codes).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let err = reader
                .projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("expected type: int"),
                "unexpected error: {err}"
            );
            Ok(())
        })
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

    #[test]
    fn test_shared_all_valid_dict_cast_terminates() -> VortexResult<()> {
        let session = VortexSession::empty().with::<ArraySession>();
        let mut ctx = session.create_execution_ctx();
        let values = Shared::new(
            BoolArray::new(
                BitBuffer::from_iter([true, false, true]),
                Validity::AllValid,
            )
            .into_array(),
        )
        .into_array();
        let codes = buffer![0u8, 2, 0, 2].into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();
        let mask = dict
            .cast(DType::Bool(Nullability::NonNullable))?
            .execute::<Mask>(&mut ctx)?;
        assert_eq!(mask, Mask::new_true(4));
        Ok(())
    }

    #[test]
    fn test_dict_reader_filter_evaluation_skips_unreferenced_fallible_values() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let values =
                write_flat_layout(buffer![0i32, 1, 2].into_array(), &segments, &session).await?;
            let codes =
                write_flat_layout(buffer![0u8, 1, 2, 1].into_array(), &segments, &session).await?;
            let layout =
                DictLayout::new_with_all_values_referenced(values, codes, true).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;

            let predicate = gt(numeric(NumericOperator::Div, lit(12i32), root()), lit(0i32))
                .bind(reader.dtype())?;

            // Range 1..4 only references values 1 and 2, so the unused 0 must not trigger div-by-0.
            let range_mask = reader
                .filter_evaluation(&(1..4), &predicate, MaskFuture::new_true(3))?
                .await?;
            assert_eq!(range_mask, Mask::new_true(3));

            // Full range with row 0 masked out must also skip the masked-out 0.
            let input_mask = Mask::from_iter([false, true, true, true]);
            let masked_result = reader
                .filter_evaluation(&(0..4), &predicate, MaskFuture::ready(input_mask.clone()))?
                .await?;
            assert_eq!(masked_result, input_mask);
            Ok(())
        })
    }

    /// A negative-cost function over a child that is unsafe to evaluate on every value stays above
    /// the dictionary, so the projection returns what evaluating each row returns.
    #[rstest]
    #[case::fallible_child(
        // Rows 1..4 use only the values 1 and 2, so the unused 0 must not reach the division.
        buffer![0i32, 1, 2].into_array(),
        buffer![0u8, 1, 2, 1].into_array(),
        1..4,
        get_item(
            "q",
            pack(
                [("q", numeric(NumericOperator::Div, lit(12i32), root()))],
                Nullability::NonNullable,
            ),
        ),
        buffer![12i32, 6, 12].into_array(),
    )]
    #[case::non_strict_child(
        // `fill_null` gives the row of the null code a value, which a result on the values loses.
        VarBinViewArray::from_iter_str(["a", "bc"]).into_array(),
        PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array(),
        0..3,
        byte_length(fill_null(root(), lit("x"))),
        buffer![1u64, 1, 2].into_array(),
    )]
    fn test_dict_reader_projection_keeps_unsafe_subtree_above_dictionary(
        #[case] values: ArrayRef,
        #[case] codes: ArrayRef,
        #[case] row_range: Range<u64>,
        #[case] expr: Expression,
        #[case] expected: ArrayRef,
    ) -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let segments = Arc::new(TestSegments::default());
            let values = write_flat_layout(values, &segments, &session).await?;
            let codes = write_flat_layout(codes, &segments, &session).await?;
            let layout =
                DictLayout::new_with_all_values_referenced(values, codes, true).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;

            let expr = expr.bind(reader.dtype())?;
            let projected = reader
                .projection_evaluation(&row_range, &expr, MaskFuture::new_true(expected.len()))?
                .await?;
            assert_arrays_eq!(projected, expected, &mut ctx);
            Ok(())
        })
    }

    #[test]
    fn test_can_eval_filter_on_values_accepts_lossless_null_safe_casts() -> VortexResult<()> {
        let non_null_i32 = DType::Primitive(PType::I32, Nullability::NonNullable);
        let nullable_i32 = DType::Primitive(PType::I32, Nullability::Nullable);

        // Widening cast keeps the cached per-value path.
        let widening = gt(
            cast(
                root(),
                DType::Primitive(PType::I64, Nullability::NonNullable),
            ),
            lit(10i64),
        )
        .bind(&non_null_i32)?;
        assert!(can_eval_filter_on_values(&widening, false));

        // Narrowing cast is fallible and must take the active-row path.
        let narrowing = gt(
            cast(
                root(),
                DType::Primitive(PType::U8, Nullability::NonNullable),
            ),
            lit(10u8),
        )
        .bind(&non_null_i32)?;
        assert!(!can_eval_filter_on_values(&narrowing, false));

        // Nullable-to-non-nullable cast is fallible.
        let drop_nulls = gt(
            cast(
                root(),
                DType::Primitive(PType::I64, Nullability::NonNullable),
            ),
            lit(10i64),
        )
        .bind(&nullable_i32)?;
        assert!(!can_eval_filter_on_values(&drop_nulls, false));

        // A widening cast to a nullable dtype keeps a null code null, so nullable codes allow it.
        let nullable_widening = gt(
            cast(root(), DType::Primitive(PType::I64, Nullability::Nullable)),
            lit(10i64),
        )
        .bind(&nullable_i32)?;
        assert!(can_eval_filter_on_values(&nullable_widening, true));

        Ok(())
    }

    #[test]
    fn test_dict_reader_filter_evaluation_is_null_with_nullable_codes() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let values = write_flat_layout(buffer![7i32].into_array(), &segments, &session).await?;
            let codes = write_flat_layout(
                PrimitiveArray::from_option_iter([None, Some(0u8)]).into_array(),
                &segments,
                &session,
            )
            .await?;
            let layout = DictLayout::new(values, codes).into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;

            let predicate = is_null(root()).bind(reader.dtype())?;
            let result = reader
                .filter_evaluation(&(0..2), &predicate, MaskFuture::new_true(2))?
                .await?;
            assert_eq!(result, Mask::from_iter([true, false]));
            Ok(())
        })
    }
}
