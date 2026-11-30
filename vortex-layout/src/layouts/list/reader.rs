// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::try_join;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::list::validate_offset_slice_values;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::NumericOperator;
use vortex_array::validity::Validity;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::root;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayFuture;
use crate::BoundaryMode;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::layouts::list::ListLayout;
use crate::layouts::list::expr::ListChildrenNeeded;
use crate::layouts::list::expr::get_necessary_bound_list_children;
use crate::layouts::list::expr::rewrite_offsets_expr;
use crate::layouts::list::expr::rewrite_validity_expr;
use crate::segments::SegmentSource;

type OptionalArrayFuture = BoxFuture<'static, VortexResult<Option<ArrayRef>>>;

/// The threshold of mask density below which we push the input mask into projection evaluation,
/// and above which we evaluate the expression over all rows and intersect afterward.
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

/// Minimum size of the outer-row split grid, so lists in small files still fan out.
const MIN_LIST_SPLIT_COUNT: u64 = 64;

/// Outer rows per grid cell that the grid grows to stay under for large files.
const TARGET_LIST_SPLIT_ROWS: u64 = 8192;

/// Number of cells in the outer-row split grid: at least [`MIN_LIST_SPLIT_COUNT`], and enough
/// that a cell covers at most about [`TARGET_LIST_SPLIT_ROWS`] outer rows.
fn list_split_grid_size(outer_row_count: u64) -> u64 {
    outer_row_count
        .div_ceil(TARGET_LIST_SPLIT_ROWS)
        .next_power_of_two()
        .max(MIN_LIST_SPLIT_COUNT)
}

/// Reader for [`ListLayout`].
///
/// Validates structural child invariants (`offsets` dtype and length, validity length, and
/// endpoint bounds on bounded reads) in `O(1)` without eagerly decoding or scanning `offsets`.
/// Offset values remain untrusted until consumed and are validated lazily by each [`ListArray`]
/// consumer.
#[derive(Clone)]
pub struct ListReader {
    layout: ListLayout,
    name: Arc<str>,
    session: VortexSession,
    elements: LayoutReaderRef,
    offsets: LayoutReaderRef,
    validity: Option<LayoutReaderRef>,
}

impl ListReader {
    pub(super) fn try_new(
        layout: ListLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<Self> {
        let elements = layout.elements()?.new_reader(
            format!("{name}.elements").into(),
            Arc::clone(&segment_source),
            &session,
            ctx,
        )?;
        let offsets = layout.offsets()?.new_reader(
            format!("{name}.offsets").into(),
            Arc::clone(&segment_source),
            &session,
            ctx,
        )?;
        let validity = layout
            .validity()?
            .map(|v| {
                v.new_reader(
                    format!("{name}.validity").into(),
                    Arc::clone(&segment_source),
                    &session,
                    ctx,
                )
            })
            .transpose()?;

        Ok(Self {
            layout,
            name,
            session,
            elements,
            offsets,
            validity,
        })
    }

    /// Projection for [`ListChildrenNeeded::Validity`] expressions. Reads only the validity child,
    /// synthesizing all-valid for a non-nullable list, and never touches the offsets or elements.
    fn project_validity(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let validity_reader = self.validity.clone();
        let nullability = self.layout.dtype().nullability();
        let row_range = row_range.clone();
        // Evaluate the rewritten expression against the validity bool array (true == valid row).
        let rewritten = rewrite_validity_expr(expr)?;

        Ok(async move {
            let mask = mask.await?;
            let row_count = usize::try_from(row_range.end - row_range.start)?;
            let out_len = if mask.all_true() {
                row_count
            } else {
                mask.true_count()
            };

            let validity_array = match validity_reader.as_ref() {
                Some(v) => {
                    let root = root().bind(v.dtype())?;
                    Some(
                        v.projection_evaluation(&row_range, &root, MaskFuture::ready(mask))?
                            .await?,
                    )
                }
                None => None,
            };

            let validity = create_validity(validity_array, nullability).to_array(out_len);

            validity.apply_bound(&rewritten)
        }
        .boxed())
    }

    /// Projection for [`ListChildrenNeeded::All`] expressions.
    ///
    /// An all-true mask over the full local range reads every child concurrently. Otherwise, the
    /// read is bounded to the first and last selected list.
    fn project_all(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let is_full_range = row_range.start == 0 && row_range.end == self.layout.row_count();
        let reader = self.clone();
        let row_range = row_range.clone();
        let expr = expr.clone();
        Ok(async move {
            let mask = mask.await?;
            if is_full_range && mask.all_true() {
                reader.project_all_full(&expr)?.await
            } else {
                reader.project_all_bounded(&row_range, &expr, mask)?.await
            }
        }
        .boxed())
    }

    /// Fetch the complete `elements`, `offsets`, and `validity` children concurrently.
    fn project_all_full(&self, expr: &BoundExpression) -> VortexResult<ArrayFuture> {
        let row_count = self.layout.row_count();
        let expected_len = usize::try_from(row_count)?;
        let elements_row_count = self.elements.row_count();
        let nullability = self.layout.dtype().nullability();
        let expr = expr.clone();

        let offsets_fut = self.fetch_raw_offsets(&(0..row_count))?;
        let elements_fut = self.fetch_raw_elements(&(0..elements_row_count))?;
        let validity_fut = fetch_validity(
            self.validity.as_ref(),
            &(0..row_count),
            MaskFuture::new_true(expected_len),
        )?;

        Ok(async move {
            let (offsets, elements, validity) = try_join!(offsets_fut, elements_fut, validity_fut)?;
            validate_offsets_shape(expected_len, &offsets)?;
            validate_validity_len(expected_len, validity.as_ref())?;
            // SAFETY: structural invariants (non-nullable integer offsets of length
            // `expected_len + 1` and matching validity length) are checked in O(1) above.
            // Untrusted file offset values are validated lazily by `ListArray` consumers.
            let list = unsafe {
                ListArray::new_unchecked(elements, offsets, create_validity(validity, nullability))
            }
            .into_array();
            list.apply_bound(&expr)
        }
        .boxed())
    }

    /// Bounded read for a sub-range or selective mask.
    ///
    /// Crops leading and trailing unselected lists, reads their offsets, and translates the first
    /// and last offset into the element-row range to fetch. Any holes in the selection are filtered
    /// after reconstructing the list array.
    fn project_all_bounded(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<ArrayFuture> {
        // Crop to the smallest contiguous row range containing every selected list.
        let Some(selected_rows) = selected_row_range(&mask) else {
            let empty = Canonical::try_empty(expr.dtype())?.into_array();
            return Ok(async move { Ok(empty) }.boxed());
        };

        let selected_mask = mask.slice(selected_rows.clone());
        let selected_row_range = (row_range.start + u64::try_from(selected_rows.start)?)
            ..(row_range.start + u64::try_from(selected_rows.end)?);

        let nullability = self.layout.dtype().nullability();
        let expr = expr.clone();
        let reader = self.clone();
        let offsets_fut = self.fetch_raw_offsets(&selected_row_range)?;

        Ok(async move {
            let offsets = offsets_fut.await?;
            let expected_len = selected_mask.len();
            validate_offsets_shape(expected_len, &offsets)?;

            let elements_range = elements_range_from_offsets(
                &offsets,
                reader.elements.row_count(),
                &reader.session,
            )?;
            let elements_fut = reader.fetch_raw_elements(&elements_range)?;
            let validity_fut = fetch_validity(
                reader.validity.as_ref(),
                &selected_row_range,
                MaskFuture::new_true(expected_len),
            )?;
            let (elements, validity) = try_join!(elements_fut, validity_fut)?;
            validate_validity_len(expected_len, validity.as_ref())?;

            let offsets = rebase_offsets(offsets, elements_range.start)?;
            // SAFETY: structural invariants (non-nullable integer offsets of length
            // `expected_len + 1` and matching validity length) and endpoint bounds are checked in
            // O(1) above. Interior offset values remain untrusted until consumed and are validated
            // lazily by `ListArray` consumers.
            let list = unsafe {
                ListArray::new_unchecked(elements, offsets, create_validity(validity, nullability))
            }
            .into_array();
            let list = if selected_mask.all_true() {
                list
            } else {
                list.filter(selected_mask)?
            };
            list.apply_bound(&expr)
        }
        .boxed())
    }

    /// Projection for [`ListChildrenNeeded::OffsetsAndValidity`] expressions. Only reads offsets and validity children.
    fn project_offsets_validity(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let offsets = self.fetch_raw_offsets(row_range)?;
        let reader = self.clone();
        let row_range = row_range.clone();
        let lengths_dtype = DType::Primitive(PType::U64, self.layout.dtype().nullability());
        let rewritten = rewrite_offsets_expr(expr, &lengths_dtype)?;

        Ok(async move {
            let mask = mask.await?;
            let row_count = usize::try_from(row_range.end - row_range.start)?;
            let nullability = reader.layout.dtype().nullability();

            let validity_mask = if mask.all_true() {
                MaskFuture::new_true(row_count)
            } else {
                MaskFuture::ready(mask.clone())
            };
            let validity_fut = fetch_validity(reader.validity.as_ref(), &row_range, validity_mask)?;

            let offsets = offsets.await?;
            validate_offsets_shape(row_count, &offsets)?;
            let mut exec_ctx = reader.session.create_execution_ctx();
            let lengths =
                list_lengths_from_offsets(offsets, reader.elements.row_count(), &mut exec_ctx)?;
            let lengths = if mask.all_true() {
                lengths
            } else {
                lengths.filter(mask)?
            };
            let validity = validity_fut.await?;
            let lengths = apply_lengths_validity(lengths, validity, nullability)?;

            lengths.apply_bound(&rewritten)
        }
        .boxed())
    }

    /// Fire the offsets read for `row_range` in list row space. The offsets child has an extra entry, so reading
    /// `row_range` maps to offsets in `[row_range.start..row_range.end + 1)`.
    ///
    /// No mask or expression is applied.
    fn fetch_raw_offsets(&self, row_range: &Range<u64>) -> VortexResult<ArrayFuture> {
        let offsets_range = row_range.start..(row_range.end + 1);
        let offsets_count = usize::try_from(offsets_range.end - offsets_range.start)?;
        let root = root().bind(self.offsets.dtype())?;
        self.offsets.projection_evaluation(
            &offsets_range,
            &root,
            MaskFuture::new_true(offsets_count),
        )
    }

    /// Fire the elements read for `row_range` in element space.
    ///
    /// No mask or expression is applied.
    fn fetch_raw_elements(&self, row_range: &Range<u64>) -> VortexResult<ArrayFuture> {
        let row_count = usize::try_from(row_range.end - row_range.start)?;
        let root = root().bind(self.elements.dtype())?;
        self.elements
            .projection_evaluation(row_range, &root, MaskFuture::new_true(row_count))
    }
}

fn selected_row_range(mask: &Mask) -> Option<Range<usize>> {
    Some(mask.first()?..mask.last()? + 1)
}

fn create_validity(validity_array: Option<ArrayRef>, nullability: Nullability) -> Validity {
    match validity_array {
        Some(arr) => Validity::Array(arr),
        None => match nullability {
            Nullability::Nullable => Validity::AllValid,
            Nullability::NonNullable => Validity::NonNullable,
        },
    }
}

impl LayoutReader for ListReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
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

        // Splits are difficult to calculate because all children live in different row coordinate spaces.
        // List elements typically comprise the majority of the data in a list, and validity/offsets can be treated
        // as metadata. We therefore want to parallelize the scan based on element work.
        //
        // Scan splits must be expressed in the list layout's outer-row space, but the elements child
        // reports its natural boundaries in element-row space. So we translate the element splits using a
        // heuristic to outer-row space.

        let element_row_count = self.elements.row_count();
        if element_row_count != 0 {
            let mut element_splits = RowSplits::new_capacity(128);
            self.elements.register_splits(
                &[FieldMask::All],
                &SplitRange::root(0..element_row_count)?,
                &mut element_splits,
            )?;

            let row_range = split_range.row_range();
            let grid_size = list_split_grid_size(self.layout.row_count());
            let mut last_split = None;
            for element_split in element_splits.into_sorted_deduped() {
                let Some(split) = map_element_split_to_outer_grid(
                    element_split,
                    element_row_count,
                    self.layout.row_count(),
                    grid_size,
                ) else {
                    continue;
                };
                if split <= row_range.start {
                    continue;
                }
                if split >= row_range.end {
                    break;
                }
                if last_split == Some(split) {
                    continue;
                }

                let root_split = split_range
                    .row_offset()
                    .checked_add(split)
                    .vortex_expect("List layout split offset overflow");
                splits.push(root_split);
                if splits.mode() == BoundaryMode::WithSoftMarks {
                    // The grid spreads the element work across splits. Other fields of a struct
                    // do not have these boundaries, but the scan must not merge them away.
                    splits.mark_pinned([root_split]);
                }
                last_split = Some(split);
            }
        }

        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    // TODO(mk): handle zones for list elements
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
        let len = mask.len();
        let reader = self.clone();
        let row_range = row_range.clone();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(len, async move {
            let mask = mask.await?;

            if mask.all_false() {
                return Ok(mask);
            }

            let mut ctx = session.create_execution_ctx();
            if mask.density() < EXPR_EVAL_THRESHOLD {
                let predicate = reader
                    .projection_evaluation(&row_range, &expr, MaskFuture::ready(mask.clone()))?
                    .await?;
                let predicate_mask = predicate.fill_null(false)?.execute::<Mask>(&mut ctx)?;
                Ok(mask.intersect_by_rank(&predicate_mask))
            } else {
                let predicate = reader
                    .projection_evaluation(&row_range, &expr, MaskFuture::new_true(len))?
                    .await?;
                let predicate_mask = predicate.fill_null(false)?.execute::<Mask>(&mut ctx)?;
                Ok(mask & &predicate_mask)
            }
        }))
    }

    /// Reads only the list children needed to evaluate `expr`.
    ///
    /// Validity-only expressions avoid offsets and elements, length expressions read offsets and
    /// validity, and general expressions reconstruct a list from all applicable children.
    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        // Read as little as possible based on which list children the expression needs.
        match get_necessary_bound_list_children(expr) {
            ListChildrenNeeded::Validity => self.project_validity(row_range, expr, mask),
            ListChildrenNeeded::OffsetsAndValidity => {
                self.project_offsets_validity(row_range, expr, mask)
            }
            ListChildrenNeeded::All => self.project_all(row_range, expr, mask),
        }
    }
}

/// Converts a natural boundary from element-row space into an approximate outer-row scan split.
///
/// Scan splits must be expressed in the list layout's outer-row space, but the elements child
/// reports its natural boundaries in element-row space. Translating a boundary exactly would
/// require consulting the list offsets, so this function instead preserves its relative position:
///
/// ```text
/// element_split / element_row_count ≈ outer_split / outer_row_count
/// ```
///
/// The relative position is first rounded onto a grid containing at most `max_split_count` scan
/// ranges, then mapped into outer-row space. Multiple element boundaries may therefore map to the
/// same outer split and are deduplicated by the caller. With a grid size of 64, at most 63 interior
/// splits—and therefore 64 scan ranges—can be produced.
///
/// The result is only a task-sizing hint. It is always between outer rows, but it is not guaranteed
/// to correspond exactly to the original physical element boundary. Endpoint boundaries are
/// omitted because they do not subdivide the scan
fn map_element_split_to_outer_grid(
    element_split: u64,
    element_row_count: u64,
    outer_row_count: u64,
    max_split_count: u64,
) -> Option<u64> {
    if element_split == 0
        || element_split >= element_row_count
        || outer_row_count == 0
        || max_split_count < 2
    {
        return None;
    }
    debug_assert!(max_split_count.is_power_of_two());

    let grid_index = (u128::from(element_split) * u128::from(max_split_count)
        + u128::from(element_row_count / 2))
        / u128::from(element_row_count);
    if grid_index == 0 || grid_index >= u128::from(max_split_count) {
        return None;
    }

    let outer_split = grid_index * u128::from(outer_row_count) / u128::from(max_split_count);
    let outer_split = u64::try_from(outer_split)
        .vortex_expect("Outer split is bounded by the list layout row count");
    (outer_split != 0 && outer_split < outer_row_count).then_some(outer_split)
}

/// Fetch the validity child for `row_range` under `mask`, yielding `None` for a non-nullable list
/// (which has no validity child).
fn fetch_validity(
    validity: Option<&LayoutReaderRef>,
    row_range: &Range<u64>,
    mask: MaskFuture,
) -> VortexResult<OptionalArrayFuture> {
    let fut = validity
        .map(|v| {
            let root = root().bind(v.dtype())?;
            v.projection_evaluation(row_range, &root, mask)
        })
        .transpose()?;
    Ok(async move {
        match fut {
            Some(f) => f.await.map(Some),
            None => Ok(None),
        }
    }
    .boxed())
}

/// Validate the O(1) structural invariants of `offsets` required by [`ListArray::new_unchecked`].
fn validate_offsets_shape(expected_len: usize, offsets: &ArrayRef) -> VortexResult<()> {
    vortex_ensure!(
        offsets.dtype().is_int() && !offsets.dtype().is_nullable(),
        "List offsets must be non-nullable integers, got {}",
        offsets.dtype()
    );
    let expected_offsets_len = expected_len
        .checked_add(1)
        .ok_or_else(|| vortex_err!("List offsets length overflow for {expected_len} rows"))?;
    vortex_ensure_eq!(
        offsets.len(),
        expected_offsets_len,
        "List offsets must have one more row than the list"
    );
    Ok(())
}

/// Validate that a materialized validity array matches `expected_len`.
fn validate_validity_len(expected_len: usize, validity: Option<&ArrayRef>) -> VortexResult<()> {
    if let Some(validity) = validity {
        vortex_ensure_eq!(
            validity.len(),
            expected_len,
            "List validity length does not match list length"
        );
    }
    Ok(())
}

/// Read `offsets[0]` and `offsets[-1]` and return the elements range they bound.
fn elements_range_from_offsets(
    offsets: &ArrayRef,
    elements_row_count: u64,
    session: &VortexSession,
) -> VortexResult<Range<u64>> {
    if offsets.is_empty() {
        return Ok(0..0);
    }
    let mut exec_ctx = session.create_execution_ctx();
    let start = offsets
        .execute_scalar(0, &mut exec_ctx)?
        .as_primitive()
        .as_opt::<u64>()
        .flatten()
        .ok_or_else(|| vortex_err!("List start offset must be a non-negative integer"))?;
    let end = offsets
        .execute_scalar(offsets.len() - 1, &mut exec_ctx)?
        .as_primitive()
        .as_opt::<u64>()
        .flatten()
        .ok_or_else(|| vortex_err!("List end offset must be a non-negative integer"))?;
    vortex_ensure!(
        start <= end,
        "List offsets must be sorted, but start offset {start} exceeds end offset {end}"
    );
    vortex_ensure!(
        end <= elements_row_count,
        "List end offset {end} exceeds elements row count {elements_row_count}"
    );
    Ok(start..end)
}

/// Subtract `first` from every offset so they index into a sliced `elements[first..]` buffer that
/// starts at zero.
fn rebase_offsets(offsets: ArrayRef, first: u64) -> VortexResult<ArrayRef> {
    if first == 0 {
        return Ok(offsets);
    }
    let constant = ConstantArray::new(first, offsets.len())
        .into_array()
        .cast(offsets.dtype().clone())?;
    offsets.numeric(constant, NumericOperator::Sub)
}

/// Validate `offsets` and compute `offsets[i + 1] - offsets[i]` as the unmasked list length values.
fn list_lengths_from_offsets(
    offsets: ArrayRef,
    elements_row_count: u64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = offsets.execute::<PrimitiveArray>(ctx)?;
    let max_offset = usize::try_from(elements_row_count).unwrap_or(usize::MAX);
    match_each_integer_ptype!(offsets.ptype(), |P| {
        validate_offset_slice_values(offsets.as_slice::<P>(), max_offset)?;
    });
    let offsets = offsets.into_array();
    let len = offsets.len().saturating_sub(1);
    offsets
        .slice(1..offsets.len())?
        .numeric(offsets.slice(0..len)?, NumericOperator::Sub)
}

fn apply_lengths_validity(
    lengths: ArrayRef,
    validity: Option<ArrayRef>,
    nullability: Nullability,
) -> VortexResult<ArrayRef> {
    let len = lengths.len();
    let lengths = lengths.cast(DType::Primitive(PType::U64, nullability))?;

    if matches!(nullability, Nullability::Nullable) {
        lengths.mask(create_validity(validity, nullability).to_array(len))
    } else {
        Ok(lengths)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::List;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::list::ListArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_buffer::buffer;
    use vortex_expr::Expression;
    use vortex_expr::cast;
    use vortex_expr::gt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_functions::expr::is_null;
    use vortex_functions::expr::list_length;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;

    use super::*;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::list::writer::ListLayoutStrategy;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::scan::split_by::SplitBy;
    use crate::segments::CountingSegmentSource;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;
    use crate::test::SESSION;

    /// Validity-class projections (`is_null` / `is_not_null` of the list) round-trip through the
    /// validity-only read path, for both nullable and non-nullable lists.
    #[rstest]
    // `create_basic_list_array(true)` has validity `[true, false, true]`.
    #[case::nullable(true, vec![true, false, true])]
    #[case::non_nullable(false, vec![true, true, true])]
    #[tokio::test]
    async fn projection_validity_class(
        #[case] nullable: bool,
        #[case] valid: Vec<bool>,
    ) -> VortexResult<()> {
        let list = create_basic_list_array(nullable);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let not_null_expr = is_not_null(root()).bind(reader.dtype())?;
        let not_null = reader
            .projection_evaluation(&(0..3), &not_null_expr, MaskFuture::new_true(3))?
            .await?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(not_null, BoolArray::from_iter(valid.clone()), &mut exec_ctx);

        let is_null_expr = is_null(root()).bind(reader.dtype())?;
        let is_null_res = reader
            .projection_evaluation(&(0..3), &is_null_expr, MaskFuture::new_true(3))?
            .await?;
        assert_arrays_eq!(
            is_null_res,
            BoolArray::from_iter(valid.iter().map(|v| !v).collect::<Vec<_>>()),
            &mut exec_ctx
        );

        Ok(())
    }

    #[tokio::test]
    async fn projection_list_length_reads_offsets() -> VortexResult<()> {
        let list = create_basic_list_array(false);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = list_length(root()).bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;

        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, buffer![2u64, 2, 1].into_array(), &mut exec_ctx);
        Ok(())
    }

    #[tokio::test]
    async fn projection_list_length_preserves_validity() -> VortexResult<()> {
        let list = create_basic_list_array(true);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = list_length(root()).bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;

        let expected =
            PrimitiveArray::from_option_iter::<u64, _>([Some(2), None, Some(1)]).into_array();
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[tokio::test]
    async fn projection_list_length_applies_sparse_mask() -> VortexResult<()> {
        let list = create_basic_list_array(true);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let mask = Mask::from_iter([false, true, true]);
        let expr = list_length(root()).bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::ready(mask))?
            .await?;

        let expected = PrimitiveArray::from_option_iter::<u64, _>([None, Some(1)]).into_array();
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[tokio::test]
    async fn projection_cast_list_length() -> VortexResult<()> {
        let list = create_basic_list_array(true);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = cast(
            list_length(root()),
            DType::Primitive(PType::I64, Nullability::Nullable),
        )
        .bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;

        let expected =
            PrimitiveArray::from_option_iter::<i64, _>([Some(2), None, Some(1)]).into_array();
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[tokio::test]
    async fn filter_evaluation_list_length() -> VortexResult<()> {
        let list = create_basic_list_array(true);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = gt(list_length(root()), lit(1u64)).bind(reader.dtype())?;
        let result = reader
            .filter_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;

        assert_eq!(result, Mask::from_iter([true, false, false]));
        Ok(())
    }

    #[rstest]
    #[case::is_not_null_nullable(true, is_not_null(root()), Mask::from_iter([true, false, true]))]
    #[case::is_not_null_non_nullable(false, is_not_null(root()), Mask::new_true(3))]
    #[case::is_null_nullable(true, is_null(root()), Mask::from_iter([false, true, false]))]
    #[case::is_null_non_nullable(false, is_null(root()), Mask::new_false(3))]
    #[tokio::test]
    async fn filter_evaluation_validity_class(
        #[case] nullable: bool,
        #[case] expr: Expression,
        #[case] expected: Mask,
    ) -> VortexResult<()> {
        let list = create_basic_list_array(nullable);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = expr.bind(reader.dtype())?;
        let result = reader
            .filter_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[tokio::test]
    async fn filter_evaluation_intersects_with_input_mask() -> VortexResult<()> {
        let list = create_basic_list_array(true);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let input_mask = Mask::from_iter([true, true, false]);
        let expr = is_not_null(root()).bind(reader.dtype())?;
        let result = reader
            .filter_evaluation(&(0..3), &expr, MaskFuture::ready(input_mask))?
            .await?;

        assert_eq!(result, Mask::from_iter([true, false, false]));
        Ok(())
    }

    #[tokio::test]
    async fn filter_evaluation_sparse_mask_maps_by_rank() -> VortexResult<()> {
        let list = create_six_list_array();
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let input_mask = Mask::from_iter([false, false, false, false, true, false]);
        let expr = is_not_null(root()).bind(reader.dtype())?;
        let result = reader
            .filter_evaluation(&(0..6), &expr, MaskFuture::ready(input_mask))?
            .await?;

        assert_eq!(
            result,
            Mask::from_iter([false, false, false, false, true, false])
        );
        Ok(())
    }

    fn flat_list_strategy() -> ListLayoutStrategy {
        ListLayoutStrategy::default()
    }

    fn layout_test_session() -> VortexSession {
        VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
    }

    async fn write_layout<S: LayoutStrategy>(
        strategy: &S,
        array: ArrayRef,
    ) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef, VortexSession)> {
        let session = layout_test_session().with_tokio();
        let segments = Arc::new(TestSegments::default());
        let segments_ref: Arc<dyn SegmentSource> = Arc::<TestSegments>::clone(&segments);
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments,
                stream,
                eof,
                &session,
            )
            .await?;
        Ok((segments_ref, layout, session))
    }

    fn materialize_u64_array(array: ArrayRef) -> Vec<u64> {
        let mut ctx = SESSION.create_execution_ctx();
        array
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap()
            .as_slice::<u64>()
            .to_vec()
    }

    fn create_basic_list_array(nullable: bool) -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = if nullable {
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array())
        } else {
            Validity::NonNullable
        };

        ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5].into_array(),
            buffer![0u32, 2, 4, 5].into_array(),
            validity,
            &mut ctx,
        )
        .expect("array is valid")
        .into_array()
    }

    fn create_six_list_array() -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = Validity::Array(
            BoolArray::from_iter([true, false, true, false, true, true]).into_array(),
        );

        ListArray::try_new(
            buffer![1i32, 2, 3, 4, 5, 6].into_array(),
            buffer![0u32, 1, 2, 3, 4, 5, 6].into_array(),
            validity,
            &mut ctx,
        )
        .expect("array is valid")
        .into_array()
    }

    #[tokio::test]
    async fn fetch_offsets_includes_extra_endpoint() -> VortexResult<()> {
        let list = create_basic_list_array(false);

        let (segments, layout, session) = write_layout(&flat_list_strategy(), list).await?;
        let ctx = LayoutReaderContext::new();
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;
        let reader = reader
            .as_any()
            .downcast_ref::<ListReader>()
            .expect("ListReader");

        let offsets = reader.fetch_raw_offsets(&(1..3))?.await?;
        assert_eq!(materialize_u64_array(offsets), vec![2u64, 4, 5]);

        Ok(())
    }

    #[rstest]
    #[case::full_range(0..3, false)]
    #[case::partial_start(0..2, false)]
    #[case::partial_end(1..3, false)]
    #[case::middle_single(1..2, false)]
    #[case::empty_range(1..1, false)]
    #[case::full_range_null(0..3, true)]
    #[tokio::test]
    async fn projection_evaluation_round_trips(
        #[case] row_range: Range<u64>,
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        let list = create_basic_list_array(nullable);
        let ctx = LayoutReaderContext::new();

        let len = usize::try_from(row_range.end - row_range.start)?;
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list.clone()).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&row_range, &expr, MaskFuture::new_true(len))?
            .await?;

        let expected =
            list.slice(usize::try_from(row_range.start)?..usize::try_from(row_range.end)?)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[tokio::test]
    async fn projection_evaluation_applies_mask() -> VortexResult<()> {
        let list = create_basic_list_array(false);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list.clone()).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let mask = Mask::from_iter([true, false, true]);
        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::ready(mask.clone()))?
            .await?;

        let expected = list.filter(mask)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    /// Build a list with 5 rows and lengths [2, 3, 0, 3, 2].
    fn create_wider_list_array(nullable: bool) -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = if nullable {
            Validity::Array(BoolArray::from_iter([true, true, false, true, true]).into_array())
        } else {
            Validity::NonNullable
        };
        ListArray::try_new(
            buffer![10i32, 11, 20, 21, 22, 30, 31, 32, 40, 41].into_array(),
            buffer![0u32, 2, 5, 5, 8, 10].into_array(),
            validity,
            &mut ctx,
        )
        .expect("array is valid")
        .into_array()
    }

    /// Sparse row masks over a whole chunk round-trip: the whole-chunk read is filtered by the
    /// mask in memory.
    #[rstest]
    #[case::single_middle(Mask::from_iter([false, false, false, true, false]), false)]
    #[case::two_far_apart(Mask::from_iter([true, false, false, true, false]), false)]
    #[case::boundaries(Mask::from_iter([true, false, false, false, true]), false)]
    #[case::kept_empty_row(Mask::from_iter([false, false, true, false, false]), false)]
    #[case::sparse_nullable(Mask::from_iter([true, false, true, false, true]), true)]
    #[case::all_false(Mask::new_false(5), false)]
    #[tokio::test]
    async fn projection_evaluation_sparse_mask_round_trips(
        #[case] mask: Mask,
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        let list = create_wider_list_array(nullable);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list.clone()).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..5), &expr, MaskFuture::ready(mask.clone()))?
            .await?;

        let expected = list.filter(mask)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    /// A partial range against a single flat elements segment takes the bounded path. The flat
    /// reader may still fetch its whole segment, but the list reader reconstructs only the requested
    /// element range.
    #[tokio::test]
    async fn projection_evaluation_partial_range_bounded() -> VortexResult<()> {
        let list = create_wider_list_array(false);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) = write_layout(&flat_list_strategy(), list.clone()).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(1..4), &expr, MaskFuture::new_true(3))?
            .await?;

        let expected = list.slice(1..4)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[test]
    fn maps_element_splits_to_outer_grid() {
        assert_eq!(map_element_split_to_outer_grid(0, 100, 100, 8), None);
        assert_eq!(map_element_split_to_outer_grid(20, 100, 100, 8), Some(25));
        assert_eq!(map_element_split_to_outer_grid(25, 100, 100, 8), Some(25));
        assert_eq!(map_element_split_to_outer_grid(50, 100, 100, 8), Some(50));
        assert_eq!(map_element_split_to_outer_grid(75, 100, 100, 8), Some(75));
        assert_eq!(map_element_split_to_outer_grid(100, 100, 100, 8), None);

        let mut splits = (1..1_000)
            .filter_map(|split| {
                map_element_split_to_outer_grid(split, 1_000, 100_000, MIN_LIST_SPLIT_COUNT)
            })
            .collect::<Vec<_>>();
        splits.dedup();

        let expected = (1..MIN_LIST_SPLIT_COUNT)
            .map(|grid_index| grid_index * 100_000 / MIN_LIST_SPLIT_COUNT)
            .collect::<Vec<_>>();
        assert_eq!(splits, expected);
    }

    #[rstest]
    #[case::empty(0, 64)]
    #[case::small(100_000, 64)]
    #[case::floor_boundary(64 * 8192, 64)]
    #[case::past_floor(64 * 8192 + 1, 128)]
    #[case::million(1_000_000, 128)]
    #[case::ten_million(10_000_000, 2048)]
    fn split_grid_grows_with_row_count(#[case] outer_row_count: u64, #[case] expected: u64) {
        assert_eq!(list_split_grid_size(outer_row_count), expected);
    }

    #[tokio::test]
    async fn nested_list_propagates_element_splits() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner = ListArray::try_new(
            PrimitiveArray::from_iter(0..128_i32).into_array(),
            PrimitiveArray::from_iter((0..=8_u32).map(|idx| idx * 16)).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let outer = ListArray::try_new(
            inner,
            buffer![0u32, 2, 4, 6, 8].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let inner_strategy =
            ListLayoutStrategy::default().with_elements(chunked_elements_strategy());
        let strategy = ListLayoutStrategy::default().with_elements(Arc::new(inner_strategy));
        let (segments, layout, session) = write_layout(&strategy, outer).await?;
        let reader =
            layout.new_reader("".into(), segments, &session, &LayoutReaderContext::new())?;

        let splits = SplitBy::Layout.splits(reader.as_ref(), &(0..4), &[FieldMask::All])?;
        assert_eq!(splits, vec![0, 1, 2, 3, 4]);
        Ok(())
    }

    /// A list strategy whose `elements` child is repartitioned into two-element chunks, so the
    /// reader takes the bounded (chunk-skipping) path for strict sub-ranges. Offsets stay flat.
    fn chunked_elements_list_strategy() -> ListLayoutStrategy {
        ListLayoutStrategy::default().with_elements(chunked_elements_strategy())
    }

    fn chunked_elements_strategy() -> Arc<dyn LayoutStrategy> {
        Arc::new(RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 2,
                block_size_target: None,
                canonicalize: true,
            },
        ))
    }

    /// The chunked-elements strategy must actually produce a chunked `elements` layout, otherwise
    /// the reader would silently take the whole-chunk path and the bounded read would be untested.
    #[tokio::test]
    async fn chunked_elements_produces_chunked_layout() -> VortexResult<()> {
        let list = create_wider_list_array(false);
        let (_segments, layout, _session) =
            write_layout(&chunked_elements_list_strategy(), list).await?;
        let tree = layout.display_tree().to_string();
        assert!(
            tree.contains("elements: vortex.chunked"),
            "elements should be chunked:\n{tree}"
        );
        Ok(())
    }

    /// A sparse mask must remain selective even when the requested row range covers the complete
    /// local list layout. The selected first list touches one element chunk plus the offsets
    /// segment; reading all five element chunks would make the count six.
    #[tokio::test]
    async fn full_range_sparse_mask_crops_element_read() -> VortexResult<()> {
        let list = create_wider_list_array(false);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) =
            write_layout(&chunked_elements_list_strategy(), list.clone()).await?;
        let source = Arc::new(CountingSegmentSource::new(segments));
        let reader = layout.new_reader("".into(), Arc::clone(&source) as _, &session, &ctx)?;

        let mask = Mask::from_iter([true, false, false, false, false]);
        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..5), &expr, MaskFuture::ready(mask.clone()))?
            .await?;

        let expected = list.filter(mask)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        assert_eq!(source.requests(), 2);
        Ok(())
    }

    /// With chunked elements, sub-range projections take the bounded read path. Every
    /// range/mask/nullability combination must match the same projection over the ground-truth
    /// array (`list.slice(range).filter(mask)`).
    #[rstest]
    #[case::full_all_true(0..5, Mask::new_true(5), false)]
    #[case::subrange_all_true(1..4, Mask::new_true(3), false)]
    #[case::subrange_sparse(1..4, Mask::from_iter([true, false, true]), false)]
    #[case::partial_start(0..2, Mask::new_true(2), false)]
    #[case::partial_end(2..5, Mask::new_true(3), false)]
    #[case::single_non_empty(0..1, Mask::new_true(1), false)]
    #[case::single_empty_row(2..3, Mask::from_iter([true]), false)]
    #[case::empty_range(2..2, Mask::new_true(0), false)]
    #[case::subrange_all_false(1..4, Mask::new_false(3), false)]
    #[case::subrange_single_interior(0..4, Mask::from_iter([false, true, false, false]), false)]
    #[case::subrange_sparse_nullable(1..4, Mask::from_iter([true, false, true]), true)]
    #[case::partial_end_nullable(2..5, Mask::new_true(3), true)]
    #[tokio::test]
    async fn chunked_elements_round_trips(
        #[case] row_range: Range<u64>,
        #[case] mask: Mask,
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        let list = create_wider_list_array(nullable);
        let ctx = LayoutReaderContext::new();
        let (segments, layout, session) =
            write_layout(&chunked_elements_list_strategy(), list.clone()).await?;
        let reader = layout.new_reader("".into(), segments, &session, &ctx)?;

        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&row_range, &expr, MaskFuture::ready(mask.clone()))?
            .await?;

        let sliced =
            list.slice(usize::try_from(row_range.start)?..usize::try_from(row_range.end)?)?;
        let expected = sliced.filter(mask)?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    /// Lists `[0, 1, 2]`, `[]`, `[3, 4, 5]`, `[6, 7]`, `[8, 9]`. When nullable, the third is null
    /// and keeps its elements.
    fn create_ten_element_list_array(nullable: bool) -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = if nullable {
            Validity::Array(BoolArray::from_iter([true, true, false, true, true]).into_array())
        } else {
            Validity::NonNullable
        };
        ListArray::try_new(
            PrimitiveArray::from_iter(0..10i32).into_array(),
            buffer![0u32, 3, 3, 6, 8, 10].into_array(),
            validity,
            &mut ctx,
        )
        .expect("array is valid")
        .into_array()
    }

    /// Slices of one list share its whole `elements`, so every chunk but the first starts at a
    /// nonzero offset and every chunk but the last leaves trailing elements unreferenced.
    fn sliced_chunks(array: &ArrayRef, cuts: &[usize]) -> VortexResult<Vec<ArrayRef>> {
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(array.len());
        bounds
            .windows(2)
            .map(|range| array.slice(range[0]..range[1]))
            .collect()
    }

    fn chunked_flat() -> Arc<dyn LayoutStrategy> {
        Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()))
    }

    /// A list strategy that keeps every chunk, so a multi-chunk stream reaches the list writer.
    fn chunked_list_strategy() -> ListLayoutStrategy {
        ListLayoutStrategy::default()
            .with_elements(chunked_flat())
            .with_offsets(chunked_flat())
            .with_validity(chunked_flat())
    }

    async fn assert_round_trips<S: LayoutStrategy>(
        strategy: &S,
        chunks: Vec<ArrayRef>,
        expected: ArrayRef,
    ) -> VortexResult<()> {
        let chunked = ChunkedArray::try_new(chunks, expected.dtype().clone())?.into_array();
        let (segments, layout, session) = write_layout(strategy, chunked).await?;
        let reader =
            layout.new_reader("".into(), segments, &session, &LayoutReaderContext::new())?;

        let len = expected.len();
        let expr = root().bind(reader.dtype())?;
        let result = reader
            .projection_evaluation(&(0..len as u64), &expr, MaskFuture::new_true(len))?
            .await?;
        let mut exec_ctx = session.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut exec_ctx);
        Ok(())
    }

    #[rstest]
    #[case::one_cut(&[2], false, false)]
    #[case::two_cuts(&[1, 3], false, false)]
    #[case::null_and_empty_at_cuts(&[1, 3], true, false)]
    #[case::list_view_chunks(&[1, 3], true, true)]
    #[case::non_nullable_list_view_chunks(&[1, 3], false, true)]
    #[tokio::test]
    async fn sliced_list_chunks_round_trip(
        #[case] cuts: &[usize],
        #[case] nullable: bool,
        #[case] as_list_view: bool,
    ) -> VortexResult<()> {
        let list = create_ten_element_list_array(nullable);
        let source = if as_list_view {
            let mut ctx = SESSION.create_execution_ctx();
            list.clone()
                .execute::<ListViewArray>(&mut ctx)?
                .into_array()
        } else {
            list.clone()
        };
        let chunks = sliced_chunks(&source, cuts)?;
        assert_round_trips(&chunked_list_strategy(), chunks, list).await
    }

    #[tokio::test]
    async fn sliced_nested_list_chunks_round_trip() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner = ListArray::try_new(
            PrimitiveArray::from_iter(0..12i32).into_array(),
            buffer![0u32, 2, 2, 5, 7, 9, 12].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();
        let outer = ListArray::try_new(
            inner,
            buffer![0u32, 2, 3, 5, 6].into_array(),
            Validity::Array(BoolArray::from_iter([true, false, true, true]).into_array()),
            &mut ctx,
        )?
        .into_array();

        let strategy = chunked_list_strategy().with_elements(Arc::new(chunked_list_strategy()));
        assert_round_trips(&strategy, sliced_chunks(&outer, &[1, 2])?, outer).await
    }

    async fn write_flat_child(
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

    #[rstest]
    #[case::descending_endpoints(
        buffer![3u32, 1, 2, 4].into_array(),
        0..2,
        "start offset 3 exceeds end offset 2"
    )]
    #[case::oob_end(
        buffer![0u32, 2, 99, 100].into_array(),
        0..2,
        "end offset 99 exceeds elements row count 4"
    )]
    #[case::negative_start(
        buffer![-1i32, 1, 2, 3].into_array(),
        0..2,
        "List start offset must be a non-negative integer"
    )]
    #[case::negative_end(
        buffer![0i32, 1, -2, 3].into_array(),
        0..2,
        "List end offset must be a non-negative integer"
    )]
    #[tokio::test]
    async fn bounded_projection_rejects_corrupt_endpoints(
        #[case] bad_offsets: ArrayRef,
        #[case] row_range: Range<u64>,
        #[case] expected_err: &str,
    ) -> VortexResult<()> {
        let session = layout_test_session().with_tokio();
        let segments = Arc::new(TestSegments::default());
        let elements =
            write_flat_child(buffer![10i32, 20, 30, 40].into_array(), &segments, &session).await?;
        let offsets = write_flat_child(bad_offsets, &segments, &session).await?;
        let list_dtype = DType::List(Arc::new(elements.dtype().clone()), Nullability::NonNullable);
        let layout = ListLayout::new(list_dtype, elements, offsets, None).into_layout();
        let reader = layout.new_reader(
            "list".into(),
            segments,
            &session,
            &LayoutReaderContext::new(),
        )?;
        let expr = root().bind(reader.dtype())?;
        let len = usize::try_from(row_range.end - row_range.start)?;

        let err = reader
            .projection_evaluation(&row_range, &expr, MaskFuture::new_true(len))?
            .await
            .expect_err("corrupt endpoint offsets must fail bounded read");
        assert!(
            err.to_string().contains(expected_err),
            "expected error containing {expected_err:?}, got: {err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn full_read_defers_interior_offset_validation_to_consumers() -> VortexResult<()> {
        let session = layout_test_session().with_tokio();
        let segments = Arc::new(TestSegments::default());
        let elements =
            write_flat_child(buffer![10i32, 20, 30, 40].into_array(), &segments, &session).await?;
        let offsets =
            write_flat_child(buffer![0u32, 3, 1, 4].into_array(), &segments, &session).await?;
        let list_dtype = DType::List(Arc::new(elements.dtype().clone()), Nullability::NonNullable);
        let layout = ListLayout::new(list_dtype, elements, offsets, None).into_layout();
        let reader = layout.new_reader(
            "list".into(),
            segments,
            &session,
            &LayoutReaderContext::new(),
        )?;
        let expr = root().bind(reader.dtype())?;

        // Full projection returns a `ListArray` in O(1) without scanning interior offsets.
        let array = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;
        let mut ctx = session.create_execution_ctx();
        assert!(array.execute::<ListViewArray>(&mut ctx).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn full_read_does_not_materialize_encoded_offsets() -> VortexResult<()> {
        let session = layout_test_session().with_tokio();
        let segments = Arc::new(TestSegments::default());
        let elements =
            write_flat_child(buffer![10i32, 20].into_array(), &segments, &session).await?;
        let encoded_offsets = ConstantArray::new(0u32, 4).into_array();
        let offsets = write_flat_child(encoded_offsets, &segments, &session).await?;
        let list_dtype = DType::List(Arc::new(elements.dtype().clone()), Nullability::NonNullable);
        let layout = ListLayout::new(list_dtype, elements, offsets, None).into_layout();
        let reader = layout.new_reader(
            "list".into(),
            segments,
            &session,
            &LayoutReaderContext::new(),
        )?;
        let expr = root().bind(reader.dtype())?;

        let array = reader
            .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
            .await?;
        let list = array.as_::<List>();
        assert!(
            !list.offsets().is::<Primitive>(),
            "ListReader must not eagerly materialize non-primitive offsets"
        );
        Ok(())
    }

    #[rstest]
    #[case::negative(buffer![-1i32, 1, 2, 4].into_array())]
    #[case::unsorted(buffer![0u32, 3, 1, 4].into_array())]
    #[case::out_of_bounds(buffer![0u32, 2, 99, 100].into_array())]
    #[tokio::test]
    async fn list_length_projection_rejects_malformed_offsets(
        #[case] bad_offsets: ArrayRef,
    ) -> VortexResult<()> {
        let session = layout_test_session().with_tokio();
        let segments = Arc::new(TestSegments::default());
        let elements =
            write_flat_child(buffer![10i32, 20, 30, 40].into_array(), &segments, &session).await?;
        let offsets = write_flat_child(bad_offsets, &segments, &session).await?;
        let list_dtype = DType::List(Arc::new(elements.dtype().clone()), Nullability::NonNullable);
        let layout = ListLayout::new(list_dtype, elements, offsets, None).into_layout();
        let reader = layout.new_reader(
            "list".into(),
            segments,
            &session,
            &LayoutReaderContext::new(),
        )?;
        let expr = list_length(root()).bind(reader.dtype())?;
        assert!(
            reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
                .await
                .is_err()
        );
        Ok(())
    }
}
