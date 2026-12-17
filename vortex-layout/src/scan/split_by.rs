// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter::once;
use std::ops::Range;

use vortex_array::dtype::FieldMask;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_set::HashSet;

use crate::BoundaryMode;
use crate::LayoutChildType;
use crate::LayoutReader;
use crate::LayoutRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::layouts::struct_::Struct;
use crate::scan::IDEAL_SPLIT_SIZE;

/// The default `max_rows` for [`SplitBy::LayoutSubSplitting`]: chunk-boundary spans wider than
/// this are sub-divided into multiple row-range splits so that a file with few, large chunks can
/// be decoded across multiple cores rather than one.
pub const DEFAULT_MAX_SPLIT_ROWS: u64 = IDEAL_SPLIT_SIZE;

/// The narrowest span [`SplitBy::LayoutSubSplitting`] leaves ending at a soft boundary, one that
/// only some fields of a struct have; narrower spans merge into a neighbour. It is the writer's
/// default row block, and is lowered to `max_rows` when that is smaller.
///
/// A split decodes the whole chunk of every column it overlaps, so splits much narrower than a
/// column's chunks decode those chunks once each.
pub const DEFAULT_MIN_SPLIT_ROWS: u64 = 8192;

/// Defines how the Vortex file is split into batches for reading.
///
/// Note that each split must fit into the platform's maximum usize.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SplitBy {
    /// Splits any time there is a chunk boundary in the file, and nowhere else. This yields
    /// splits that follow the file's chunking exactly, trading intra-file decode parallelism
    /// for fewer, larger batches.
    Layout,
    /// Splits like [`SplitBy::Layout`], except that soft boundaries (ones only some fields of a
    /// struct have) are dropped where they leave a span narrower than [`DEFAULT_MIN_SPLIT_ROWS`]
    /// (or `max_rows`, if smaller), unless that would merge a span wider than `max_rows`, and spans
    /// wider than `max_rows` are further sub-divided into evenly sized
    /// splits of at most `max_rows` rows, so that a file with few, large chunks can still be
    /// decoded across multiple cores. `max_rows` must be non-zero.
    ///
    /// This is the default, with [`DEFAULT_MAX_SPLIT_ROWS`].
    LayoutSubSplitting { max_rows: u64 },
    /// Splits every n rows.
    RowCount(usize),
    // UncompressedSize(u64),
}

impl Default for SplitBy {
    fn default() -> Self {
        SplitBy::LayoutSubSplitting {
            max_rows: DEFAULT_MAX_SPLIT_ROWS,
        }
    }
}

/// A bounded native planning refusal, invalid input, or layout-reader failure.
#[derive(Debug)]
pub enum BoundedSplitError {
    /// Simultaneously reserved boundary slots exceeded the requested cap.
    BudgetExceeded,
    /// Invalid range, policy, or boundary data.
    InvalidInput(VortexError),
    /// The layout walker failed.
    Layout(VortexError),
}

impl std::fmt::Display for BoundedSplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BudgetExceeded => f.write_str("native split boundary budget exceeded"),
            Self::InvalidInput(err) | Self::Layout(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for BoundedSplitError {}

impl SplitBy {
    /// Validate that the split configuration uses a positive split size.
    pub(crate) fn validate(&self) -> VortexResult<()> {
        match *self {
            SplitBy::Layout => Ok(()),
            SplitBy::LayoutSubSplitting { max_rows } => {
                vortex_ensure!(
                    max_rows > 0,
                    "SplitBy::LayoutSubSplitting max_rows must be greater than zero"
                );
                Ok(())
            }
            SplitBy::RowCount(n) => {
                vortex_ensure!(n > 0, "SplitBy::RowCount must be greater than zero");
                Ok(())
            }
        }
    }

    /// Plan exact range coverage under a logical boundary-vector reservation cap.
    ///
    /// The cap counts raw u64 slots across simultaneously live collectors, including duplicate
    /// runs, list-element intermediates and subdivision input/output. Thus a walk may refuse even
    /// when its final deduplicated output would fit. Allocator overhead, reader metadata, IO,
    /// execution scratch and wall time are not bounded. Third-party readers must use
    /// [`RowSplits::child`] for intermediate collectors to participate in this bound.
    /// No unbounded retry is performed. Empty ranges return their single endpoint.
    pub fn splits_bounded(
        &self,
        layout_reader: &dyn LayoutReader,
        row_range: &Range<u64>,
        field_mask: &[FieldMask],
        max_boundaries: usize,
    ) -> Result<Vec<u64>, BoundedSplitError> {
        if row_range.start > row_range.end || row_range.end > layout_reader.row_count() {
            return Err(BoundedSplitError::InvalidInput(vortex_err!(
                "Invalid split range"
            )));
        }
        if matches!(
            self,
            Self::RowCount(0) | Self::LayoutSubSplitting { max_rows: 0 }
        ) {
            return Err(BoundedSplitError::InvalidInput(vortex_err!(
                "Split size must be nonzero"
            )));
        }
        let mut boundaries = RowSplits::bounded(max_boundaries);
        boundaries.push(row_range.start);
        if row_range.is_empty() {
            return if boundaries.budget_exceeded() {
                Err(BoundedSplitError::BudgetExceeded)
            } else {
                Ok(boundaries.into_sorted_deduped())
            };
        }
        match *self {
            Self::RowCount(n) => {
                let step = u64::try_from(n).map_err(|_| {
                    BoundedSplitError::InvalidInput(vortex_err!("Split size does not fit u64"))
                })?;
                let mut point = row_range.start;
                while let Some(next) = point.checked_add(step) {
                    if next >= row_range.end || boundaries.budget_exceeded() {
                        break;
                    }
                    boundaries.push(next);
                    point = next;
                }
                boundaries.push(row_range.end);
            }
            Self::Layout | Self::LayoutSubSplitting { .. } => {
                let result = layout_reader.register_splits(
                    field_mask,
                    &SplitRange::root(row_range.clone())
                        .map_err(BoundedSplitError::InvalidInput)?,
                    &mut boundaries,
                );
                if boundaries.budget_exceeded() {
                    return Err(BoundedSplitError::BudgetExceeded);
                }
                result.map_err(BoundedSplitError::Layout)?;
                if boundaries.sorted_deduped().last() != Some(&row_range.end) {
                    boundaries.push(row_range.end);
                }
            }
        }
        if boundaries.budget_exceeded() {
            return Err(BoundedSplitError::BudgetExceeded);
        }
        let sorted = boundaries.sorted_deduped();
        if sorted
            .iter()
            .any(|&row| row < row_range.start || row > row_range.end)
        {
            return Err(BoundedSplitError::InvalidInput(vortex_err!(
                "Layout split outside range"
            )));
        }
        if let Self::LayoutSubSplitting { max_rows } = *self
            && sorted.windows(2).any(|w| w[1] - w[0] > max_rows)
        {
            let mut out = boundaries.child();
            for window in boundaries.sorted_deduped().windows(2) {
                let [lo, hi] = [window[0], window[1]];
                let span = hi - lo;
                let step = span.div_ceil(span.div_ceil(max_rows));
                let mut point = lo;
                loop {
                    out.push(point);
                    if out.budget_exceeded() {
                        return Err(BoundedSplitError::BudgetExceeded);
                    }
                    match point.checked_add(step) {
                        Some(next) if next < hi => point = next,
                        _ => break,
                    }
                }
            }
            out.push(row_range.end);
            if out.budget_exceeded() {
                return Err(BoundedSplitError::BudgetExceeded);
            }
            return Ok(out.into_sorted_deduped());
        }
        Ok(boundaries.into_sorted_deduped())
    }

    /// Compute the splits for the given layout.
    // TODO(ngates): remove this once layout readers are stream based.
    pub fn splits(
        &self,
        layout_reader: &dyn LayoutReader,
        row_range: &Range<u64>,
        field_mask: &[FieldMask],
    ) -> VortexResult<Vec<u64>> {
        self.validate()?;
        Ok(match *self {
            SplitBy::Layout => layout_boundaries(layout_reader, row_range, field_mask)?,
            SplitBy::LayoutSubSplitting { max_rows } => {
                let (boundaries, soft) = register_boundaries(
                    layout_reader,
                    row_range,
                    field_mask,
                    BoundaryMode::WithSoftMarks,
                )?
                .into_sorted_deduped_with_soft();
                subdivide_large_spans(
                    merge_small_spans(
                        boundaries,
                        &soft,
                        DEFAULT_MIN_SPLIT_ROWS.min(max_rows),
                        max_rows,
                    ),
                    max_rows,
                )
            }
            SplitBy::RowCount(n) => row_range
                .clone()
                .step_by(n)
                .chain(once(row_range.end))
                .collect(),
        })
    }
}

/// Root-row split boundaries (sorted, unique, from 0 to the layout's row count) that cut no block
/// a scan of `layout` reads for the top-level `fields` (`None` reads every field). Nested children
/// and struct validity count individually; zone maps, dictionary values and list
/// elements/offsets are not row-aligned, so each list block counts as one block. Metadata only;
/// only the selected fields' layouts are deserialized. Names on a non-struct root and unknown
/// names are invalid arguments.
pub fn block_boundaries(layout: &LayoutRef, fields: Option<&[&str]>) -> VortexResult<Vec<u64>> {
    if let Some(names) = fields {
        let dtype_fields = layout.dtype().as_struct_fields_opt().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "field splits require a struct root",
            )
        })?;
        let known: HashSet<&str> = dtype_fields
            .names()
            .iter()
            .map(|name| name.as_ref())
            .collect();
        for name in names {
            vortex_ensure!(
                known.contains(name),
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown split field: {name:?}"))
            );
        }
    }
    let fields: Option<HashSet<&str>> = fields.map(|names| names.iter().copied().collect());
    let mut blocks = Vec::new();
    read_blocks(layout, 0, fields.as_ref(), &mut blocks)?;
    Ok(common_boundaries(blocks, layout.row_count()))
}

/// Collect the root-row intervals of the blocks a scan of `layout` (at root row `offset`) reads.
///
/// `fields` selects top-level fields of the first struct reached; `None` reads every field.
/// Field, chunk and transparent children are row-aligned and walked, and so is struct validity,
/// which is read with its fields. Other auxiliary children (zone maps, dictionary values, list
/// elements and offsets) are not row-aligned, so a layout without row-aligned children (flat,
/// list) is one block. Children are deserialized only when walked.
fn read_blocks(
    layout: &LayoutRef,
    offset: u64,
    fields: Option<&HashSet<&str>>,
    blocks: &mut Vec<(u64, u64)>,
) -> VortexResult<()> {
    let is_struct = layout.is::<Struct>();
    let mut aligned_children = false;
    for slot in 0..layout.nslots() {
        let Some(kind) = layout.slot_type(slot) else {
            continue;
        };
        let child_fields = match &kind {
            LayoutChildType::Field(name) => {
                if is_struct
                    && let Some(fields) = fields
                    && !fields.contains(name.as_ref())
                {
                    continue;
                }
                None
            }
            // A struct's only auxiliary child is its row-aligned validity.
            LayoutChildType::Auxiliary(_) if is_struct => None,
            LayoutChildType::Auxiliary(_) => continue,
            LayoutChildType::Chunk(_) | LayoutChildType::Transparent(_) => fields,
        };
        let Some(child) = layout.slot(slot)? else {
            continue;
        };
        aligned_children = true;
        let child_offset = offset + kind.row_offset().unwrap_or(0);
        read_blocks(&child, child_offset, child_fields, blocks)?;
    }
    if !aligned_children && !is_struct {
        blocks.push((offset, offset + layout.row_count()));
    }
    Ok(())
}

/// Sorted block endpoints (plus 0 and `rows`) that fall strictly inside no block.
fn common_boundaries(mut blocks: Vec<(u64, u64)>, rows: u64) -> Vec<u64> {
    let mut candidates: Vec<u64> = blocks
        .iter()
        .flat_map(|&(start, end)| [start, end])
        .chain([0, rows])
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    blocks.sort_unstable();
    let (mut next, mut covered_to) = (0, 0);
    candidates.retain(|&row| {
        // Track the furthest end among blocks starting before `row`.
        while next < blocks.len() && blocks[next].0 < row {
            covered_to = covered_to.max(blocks[next].1);
            next += 1;
        }
        covered_to <= row
    });
    candidates
}

/// The sorted, deduplicated chunk boundaries the layout registers within `row_range`, bracketed
/// by the range's start (the layout registers its end).
fn layout_boundaries(
    layout_reader: &dyn LayoutReader,
    row_range: &Range<u64>,
    field_mask: &[FieldMask],
) -> VortexResult<Vec<u64>> {
    Ok(register_boundaries(
        layout_reader,
        row_range,
        field_mask,
        BoundaryMode::PositionsOnly,
    )?
    .into_sorted_deduped())
}

/// The boundaries the layout registers within `row_range`, after the range's start (the layout
/// registers its end).
pub(crate) fn register_boundaries(
    layout_reader: &dyn LayoutReader,
    row_range: &Range<u64>,
    field_mask: &[FieldMask],
    mode: BoundaryMode,
) -> VortexResult<RowSplits> {
    // We usually have under 100 splits so reserving upfront saves us some allocations
    let mut row_splits = RowSplits::new_capacity_with_mode(128, mode);
    row_splits.push(row_range.start);
    layout_reader.register_splits(
        field_mask,
        &SplitRange::root(row_range.clone())?,
        &mut row_splits,
    )?;
    Ok(row_splits)
}

/// Remove interior split boundaries in the sorted `soft` until no span ending at one is narrower
/// than `min_span`, without merging any span past `max_span`.
///
/// Like [`subdivide_large_spans`], this works on the sorted, deduplicated boundary list. It never
/// adds or moves a boundary, and always keeps the first, the last and every boundary not in `soft`,
/// so the ranges still cover the same rows contiguously, each exactly once. Boundaries are dropped
/// from the front: a soft boundary is kept once the span since the last kept one reaches
/// `min_span`. A short span left before the end, or before a hard boundary, keeps its end and drops
/// its start where that is soft. A soft boundary is also kept where dropping it would leave a span
/// wider than `max_span`, which [`subdivide_large_spans`] would re-split at a row no column chunks
/// at.
fn merge_small_spans(boundaries: Vec<u64>, soft: &[u64], min_span: u64, max_span: u64) -> Vec<u64> {
    debug_assert!(boundaries.is_sorted(), "boundaries must be sorted");
    debug_assert!(soft.is_sorted(), "soft boundaries must be sorted");
    let is_hard = |b: u64| soft.binary_search(&b).is_err();

    // Fast path: nothing to merge (also covers the empty / single-boundary cases).
    if soft.is_empty()
        || boundaries.len() < 3
        || boundaries.windows(2).all(|w| w[1] - w[0] >= min_span)
    {
        return boundaries;
    }

    let last = boundaries.len() - 1;
    let mut out = Vec::with_capacity(boundaries.len());
    out.push(boundaries[0]);
    for (i, &boundary) in boundaries.iter().enumerate().skip(1) {
        let prev = out[out.len() - 1];
        if i == last || is_hard(boundary) {
            // A short span before a kept boundary merges into the one before it, unless its
            // start must be kept too or the merged span would be too wide.
            if boundary - prev < min_span
                && out.len() > 1
                && !is_hard(prev)
                && boundary - out[out.len() - 2] <= max_span
            {
                out.pop();
            }
            out.push(boundary);
        } else if boundary - prev >= min_span || boundaries[i + 1] - prev > max_span {
            out.push(boundary);
        }
    }

    debug_assert!(
        out.windows(2).all(|w| w[0] < w[1]),
        "merged boundaries must stay strictly increasing"
    );
    out
}

/// Sub-divide any gap between adjacent split boundaries that is wider than `max_span` into evenly
/// sized row-range sub-splits.
///
/// `boundaries` is the sorted, deduplicated list of split points produced by the layout (chunk
/// boundaries). Downstream consumers turn this list into half-open ranges by pairing adjacent
/// entries (`tuple_windows().map(|(s, e)| s..e)`), so the row coverage is fully determined by the
/// boundary set. This function only *inserts* points that lie strictly between two existing
/// adjacent boundaries; it never moves or removes a boundary. Splitting `[lo, hi)` at an interior
/// point `m` (with `lo < m < hi`) yields exactly `[lo, m) + [m, hi)`, so the union of ranges is
/// unchanged: the rows are still partitioned contiguously, with no gaps and no overlaps, covering
/// every row exactly once. The output remains sorted and deduplicated.
fn subdivide_large_spans(boundaries: Vec<u64>, max_span: u64) -> Vec<u64> {
    debug_assert!(boundaries.is_sorted(), "boundaries must be sorted");
    debug_assert!(max_span > 0, "max_span must be non-zero");

    // Fast path: nothing to split (also covers the empty / single-boundary cases).
    if boundaries.len() < 2 || boundaries.windows(2).all(|w| w[1] - w[0] <= max_span) {
        return boundaries;
    }

    let mut out = Vec::with_capacity(boundaries.len() * 2);
    for window in boundaries.windows(2) {
        let lo = window[0];
        let hi = window[1];
        // Always emit the lower boundary; the final `hi` is appended once after the loop.
        out.push(lo);

        let span = hi - lo;
        if span > max_span {
            // Number of sub-ranges so that each is <= max_span. `span > max_span` and
            // `max_span >= 1` guarantee `sub_count >= 2`.
            let sub_count = span.div_ceil(max_span);
            // Even sub-range size (rounded up); the last sub-range absorbs any remainder and is
            // bounded by `hi`. Inserted points `lo + k*sub_size` are strictly in `(lo, hi)`.
            let sub_size = span.div_ceil(sub_count);
            let mut point = lo + sub_size;
            while point < hi {
                out.push(point);
                // Saturating: a sum past u64::MAX can never be < `hi`, so the loop exits.
                point = point.saturating_add(sub_size);
            }
        }
    }
    // Append the final boundary (the `hi` of the last window).
    out.push(*boundaries.last().vortex_expect("len >= 2 checked above"));

    debug_assert!(out.is_sorted(), "subdivided boundaries must stay sorted");
    debug_assert!(
        out.windows(2).all(|w| w[0] < w[1]),
        "subdivided boundaries must stay strictly increasing (deduped)"
    );
    out
}

#[cfg(test)]
mod test {
    use std::any::Any;
    use std::sync::Arc;

    use futures::future::BoxFuture;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::prelude::StdRng;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_buffer::buffer;
    use vortex_error::vortex_bail;
    use vortex_expr::BoundExpression;
    use vortex_io::runtime::single::block_on;
    use vortex_mask::Mask;

    use super::*;
    use crate::LayoutReaderRef;
    use crate::LayoutStrategy;
    use crate::RowSplits;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::scan::test::SCAN_SESSION;
    use crate::scan::test::session_with_handle;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;

    fn reader() -> LayoutReaderRef {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = block_on(|handle| async {
            let session = session_with_handle(handle);
            FlatLayoutStrategy::default()
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    buffer![1_i32; 10]
                        .into_array()
                        .to_array_stream()
                        .sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        layout
            .new_reader("".into(), segments, &SCAN_SESSION, &Default::default())
            .unwrap()
    }

    #[test]
    fn test_layout_splits_flat() {
        let reader = reader();

        let splits = SplitBy::Layout
            .splits(
                reader.as_ref(),
                &(0..10),
                &[FieldMask::Exact(FieldPath::root())],
            )
            .unwrap();
        assert_eq!(splits, vec![0u64, 10]);
    }

    #[test]
    fn test_row_count_splits() -> VortexResult<()> {
        let reader = reader();
        let field_mask = [FieldMask::Exact(FieldPath::root())];

        let splits = SplitBy::RowCount(3).splits(reader.as_ref(), &(0..10), &field_mask)?;
        assert_eq!(splits, vec![0u64, 3, 6, 9, 10]);

        assert!(
            SplitBy::RowCount(0)
                .splits(reader.as_ref(), &(0..10), &field_mask)
                .is_err()
        );

        Ok(())
    }

    /// A reader that registers a fixed set of interior split points (which may repeat) plus the
    /// end of its row range.
    struct StubReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        interior_splits: Vec<u64>,
    }

    impl StubReader {
        fn new(row_count: u64, interior_splits: Vec<u64>) -> Self {
            Self {
                name: Arc::from("stub"),
                dtype: DType::Primitive(PType::U8, Nullability::NonNullable),
                row_count,
                interior_splits,
            }
        }
    }

    impl LayoutReader for StubReader {
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn dtype(&self) -> &DType {
            &self.dtype
        }

        fn row_count(&self) -> u64 {
            self.row_count
        }

        fn register_splits(
            &self,
            _field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            for split in &self.interior_splits {
                splits.push(split_range.row_offset() + split);
            }
            splits.push(split_range.root_row_range().end);
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: Mask,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test")
        }

        fn filter_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test")
        }

        fn projection_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: MaskFuture,
        ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
            vortex_bail!("not needed for this test")
        }
    }

    #[test]
    fn test_layout_splits_dedup() -> VortexResult<()> {
        let reader = StubReader::new(10, vec![5, 5]);
        let splits = SplitBy::Layout.splits(&reader, &(0..10), &[FieldMask::All])?;
        assert_eq!(splits, vec![0u64, 5, 10]);
        Ok(())
    }

    #[test]
    fn test_layout_sub_splitting_max_rows() -> VortexResult<()> {
        // A single 10-row chunk: left whole by SplitBy::Layout, sub-divided into pieces of at
        // most `max_rows` by SplitBy::LayoutSubSplitting.
        let reader = StubReader::new(10, vec![]);

        let splits = SplitBy::Layout.splits(&reader, &(0..10), &[FieldMask::All])?;
        assert_eq!(splits, vec![0, 10]);

        let splits = SplitBy::LayoutSubSplitting { max_rows: 4 }.splits(
            &reader,
            &(0..10),
            &[FieldMask::All],
        )?;
        assert_eq!(splits, vec![0, 4, 8, 10]);

        Ok(())
    }

    #[test]
    fn test_layout_sub_splitting_rejects_zero_max_rows() {
        let reader = StubReader::new(10, vec![]);
        let err = SplitBy::LayoutSubSplitting { max_rows: 0 }
            .splits(&reader, &(0..10), &[FieldMask::All])
            .unwrap_err();
        assert!(err.to_string().contains("must be greater than zero"));
    }

    #[test]
    fn subdivide_below_threshold_is_noop() {
        // Gaps all <= max_span: boundaries returned unchanged.
        assert_eq!(subdivide_large_spans(vec![0, 5, 10], 100), vec![0, 5, 10]);
        assert_eq!(subdivide_large_spans(vec![0, 100], 100), vec![0, 100]);
        assert_eq!(
            subdivide_large_spans(Vec::<u64>::new(), 100),
            Vec::<u64>::new()
        );
        assert_eq!(subdivide_large_spans(vec![7], 100), vec![7]);
    }

    #[rstest]
    #[case::empty(vec![], vec![], 5, vec![])]
    #[case::single(vec![7], vec![7], 5, vec![7])]
    #[case::hard(vec![0, 1, 2, 10], vec![], 5, vec![0, 1, 2, 10])]
    #[case::soft(vec![0, 1, 2, 10], vec![1, 2], 5, vec![0, 10])]
    #[case::short_tail(vec![0, 5, 6], vec![5], 5, vec![0, 6])]
    #[case::hard_collision(vec![0, 3, 5, 6], vec![3, 5], 5, vec![0, 6])]
    #[case::hard_start(vec![0, 3, 5, 6], vec![5], 5, vec![0, 3, 6])]
    #[case::threshold(vec![0, 5, 10], vec![5], 5, vec![0, 5, 10])]
    #[case::nonzero_range(vec![100, 101, 102, 110], vec![101, 102], 5, vec![100, 110])]
    fn merge_small_spans_cases(
        #[case] boundaries: Vec<u64>,
        #[case] soft: Vec<u64>,
        #[case] minimum: u64,
        #[case] expected: Vec<u64>,
    ) {
        assert_eq!(
            merge_small_spans(boundaries, &soft, minimum, u64::MAX),
            expected
        );
    }

    #[test]
    fn merging_never_widens_a_span_past_max_span() {
        // Dropping 2,000 would leave one 101,000-row span to re-split at 50,500, a row no column
        // chunks at.
        assert_eq!(
            merge_small_spans(vec![0, 2000, 101_000], &[2000], 8192, 100_000),
            vec![0, 2000, 101_000]
        );
        // Nor drop 95,000 to absorb the short tail.
        assert_eq!(
            merge_small_spans(vec![0, 95_000, 101_000], &[95_000], 8192, 100_000),
            vec![0, 95_000, 101_000]
        );
    }

    #[test]
    fn merging_preserves_hard_boundaries_and_exact_coverage() {
        let mut rng = StdRng::seed_from_u64(67);
        for _ in 0..1000 {
            let start = rng.random_range(0..1000u64);
            let mut boundaries = vec![start];
            for _ in 0..rng.random_range(1..50) {
                boundaries.push(boundaries.last().unwrap() + rng.random_range(1..1000));
            }
            let soft = boundaries
                .iter()
                .copied()
                .filter(|_| rng.random_bool(0.5))
                .collect::<Vec<_>>();
            let max_rows = rng.random_range(1..3000);
            let minimum = DEFAULT_MIN_SPLIT_ROWS.min(max_rows);
            let merged = merge_small_spans(boundaries.clone(), &soft, minimum, max_rows);
            assert_eq!(merged.first(), boundaries.first());
            assert_eq!(merged.last(), boundaries.last());
            assert!(merged.windows(2).all(|w| w[0] < w[1]));
            assert!(
                merged
                    .iter()
                    .all(|row| boundaries.binary_search(row).is_ok())
            );
            assert!(boundaries.iter().all(|row| {
                soft.binary_search(row).is_ok() || merged.binary_search(row).is_ok()
            }));
            // A short span may end at a soft boundary only where dropping it would merge past
            // `max_rows`.
            assert!(merged.windows(2).all(|w| {
                Some(&w[1]) == merged.last()
                    || soft.binary_search(&w[1]).is_err()
                    || w[1] - w[0] >= minimum
                    || boundaries[boundaries.binary_search(&w[1]).unwrap() + 1] - w[0] > max_rows
            }));
            // A merged span wider than `max_rows` would be re-split off any chunk boundary.
            assert!(merged.windows(2).all(|w| {
                w[1] - w[0] <= max_rows
                    || boundaries
                        .binary_search(&w[0])
                        .ok()
                        .map(|i| boundaries[i + 1])
                        == Some(w[1])
            }));
            let subdivided = subdivide_large_spans(merged, max_rows);
            assert!(subdivided.windows(2).all(|w| w[1] - w[0] <= max_rows));
            assert_eq!(
                subdivided.windows(2).map(|w| w[1] - w[0]).sum::<u64>(),
                boundaries.last().unwrap() - start,
            );
        }
    }

    #[test]
    fn subdivide_near_u64_max_does_not_overflow() {
        // The increment past the last interior point would overflow without saturating math.
        let hi = u64::MAX;
        let out = subdivide_large_spans(vec![hi - 3, hi], 2);
        assert_eq!(out, vec![hi - 3, hi - 1, hi]);
    }

    #[test]
    fn subdivide_splits_large_single_chunk() {
        // One large chunk [0, 1000) with max_span 100 -> 10 contiguous sub-splits.
        let out = subdivide_large_spans(vec![0, 1000], 100);
        assert_eq!(
            out,
            vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        );
    }

    #[test]
    fn subdivide_only_large_gaps() {
        // Mixed: [0,50) stays whole, [50, 350) splits into 100-row pieces, [350, 360) stays whole.
        let out = subdivide_large_spans(vec![0, 50, 350, 360], 100);
        assert_eq!(out, vec![0, 50, 150, 250, 350, 360]);
    }

    /// Property: for any sorted, deduped boundary set, subdivision (a) keeps the first and last
    /// boundary, (b) stays strictly increasing, and (c) preserves exact row coverage — the union
    /// of the half-open ranges the consumer derives is identical before and after.
    #[test]
    fn subdivide_preserves_exact_coverage() {
        let cases: Vec<Vec<u64>> = vec![
            vec![0, 1000],
            vec![0, 7, 250_001],
            vec![0, 5, 10, 15, 20, 25, 30],
            vec![3, 1_000_003],
            vec![0, 99_999, 100_000, 300_000],
        ];
        for boundaries in cases {
            let out = subdivide_large_spans(boundaries.clone(), DEFAULT_MAX_SPLIT_ROWS);
            // (a) endpoints preserved
            assert_eq!(out.first(), boundaries.first());
            assert_eq!(out.last(), boundaries.last());
            // (b) strictly increasing (sorted + deduped)
            assert!(
                out.windows(2).all(|w| w[0] < w[1]),
                "not strictly increasing: {out:?}"
            );
            // (c) exact coverage: ranges from `out` tile the same span with no gap/overlap, and
            // every original boundary is still present (so original ranges are sub-divided, never
            // merged or shifted).
            let total: u64 = out.windows(2).map(|w| w[1] - w[0]).sum();
            let expected_total = boundaries.last().unwrap() - boundaries.first().unwrap();
            assert_eq!(
                total, expected_total,
                "coverage span changed for {boundaries:?}"
            );
            for b in &boundaries {
                assert!(
                    out.contains(b),
                    "original boundary {b} dropped from {out:?}"
                );
            }
        }
    }
    #[test]
    fn bounded_ranges_policies_endpoints_and_refusal() {
        let reader = StubReader::new(u64::MAX, vec![]);
        for policy in [SplitBy::Layout, SplitBy::default(), SplitBy::RowCount(3)] {
            for range in [3..10, 7..7, u64::MAX - 6..u64::MAX] {
                let result = policy
                    .splits_bounded(&reader, &range, &[FieldMask::All], 32)
                    .unwrap();
                assert_eq!(result.first(), Some(&range.start));
                assert_eq!(result.last(), Some(&range.end));
                assert!(result.windows(2).all(|w| w[0] < w[1]));
                assert_eq!(
                    result,
                    policy.splits(&reader, &range, &[FieldMask::All]).unwrap()
                );
            }
        }
        assert!(matches!(
            SplitBy::RowCount(1).splits_bounded(&reader, &(0..u64::MAX), &[], 3),
            Err(BoundedSplitError::BudgetExceeded)
        ));
        assert!(matches!(
            SplitBy::LayoutSubSplitting { max_rows: 1 }.splits_bounded(
                &reader,
                &(0..u64::MAX),
                &[],
                3
            ),
            Err(BoundedSplitError::BudgetExceeded)
        ));
        assert!(matches!(
            SplitBy::Layout.splits_bounded(&reader, &(1..1), &[], 0),
            Err(BoundedSplitError::BudgetExceeded)
        ));
        for policy in [
            SplitBy::RowCount(0),
            SplitBy::LayoutSubSplitting { max_rows: 0 },
        ] {
            assert!(matches!(
                policy.splits_bounded(&reader, &(1..1), &[], 4),
                Err(BoundedSplitError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            SplitBy::Layout.splits_bounded(&reader, &Range { start: 9, end: 3 }, &[], 4),
            Err(BoundedSplitError::InvalidInput(_))
        ));
    }

    #[test]
    fn bounded_duplicate_runs_and_subdivision_live_storage() {
        let reader = StubReader::new(10, vec![0, 5, 10, 0, 3, 10, 0, 3, 10]);
        assert_eq!(
            SplitBy::Layout
                .splits_bounded(&reader, &(0..10), &[], 32)
                .unwrap(),
            [0, 3, 5, 10]
        );
        assert!(matches!(
            SplitBy::Layout.splits_bounded(&reader, &(0..10), &[], 4),
            Err(BoundedSplitError::BudgetExceeded)
        ));
        let flat = StubReader::new(10, vec![]);
        let policy = SplitBy::LayoutSubSplitting { max_rows: 4 };
        // Four final boundaries fit, but two live input boundaries also count.
        assert!(matches!(
            policy.splits_bounded(&flat, &(0..10), &[], 4),
            Err(BoundedSplitError::BudgetExceeded)
        ));
        assert_eq!(
            policy.splits_bounded(&flat, &(0..10), &[], 6).unwrap(),
            [0, 4, 8, 10]
        );
        assert_eq!(
            SplitBy::Layout
                .splits_bounded(&flat, &(0..10), &[], 2)
                .unwrap(),
            [0, 10]
        );
        let invalid = StubReader::new(10, vec![11]);
        assert!(matches!(
            SplitBy::Layout.splits_bounded(&invalid, &(0..10), &[], 20),
            Err(BoundedSplitError::InvalidInput(_))
        ));
    }

    #[test]
    fn block_boundaries_include_validity_and_nested_children() -> VortexResult<()> {
        use vortex_array::dtype::StructFields;
        use vortex_session::registry::ReadContext;

        use crate::layout_children;
        use crate::layouts::chunked::ChunkedLayout;
        use crate::layouts::flat::FlatLayout;
        use crate::layouts::struct_::StructLayout;
        use crate::segments::SegmentId;

        let ctx = ReadContext::new([]);
        let i64 = DType::Primitive(PType::I64, Nullability::NonNullable);
        let bools = DType::Bool(Nullability::NonNullable);
        let chunked = |sizes: &[u64], dtype: &DType| -> LayoutRef {
            let chunks = sizes
                .iter()
                .map(|&rows| {
                    FlatLayout::new(rows, dtype.clone(), SegmentId::from(0), ctx.clone())
                        .into_layout()
                })
                .collect();
            ChunkedLayout::new(sizes.iter().sum(), dtype.clone(), layout_children(chunks))
                .into_layout()
        };
        let fields = |names: [&str; 2], dtypes: Vec<DType>| StructFields::new(names.into(), dtypes);
        let splits = |layout: &LayoutRef, names: Option<&[&str]>| block_boundaries(layout, names);

        // Fields in two 4-row blocks; a nullable root's validity in 3- and 5-row blocks.
        let children = || vec![chunked(&[4, 4], &i64), chunked(&[4, 4], &i64)];
        let dtype = |nullability| {
            DType::Struct(
                fields(["a", "b"], vec![i64.clone(), i64.clone()]),
                nullability,
            )
        };
        let plain = StructLayout::new(8, dtype(Nullability::NonNullable), children()).into_layout();
        let mut nullable_children = vec![chunked(&[3, 5], &bools)];
        nullable_children.extend(children());
        let nullable =
            StructLayout::new(8, dtype(Nullability::Nullable), nullable_children).into_layout();
        assert_eq!(splits(&plain, Some(&["a"]))?, [0, 4, 8]);
        assert_eq!(splits(&plain, None)?, [0, 4, 8]);
        // Validity is read with every field, so neither 3 nor 4 is safe.
        assert_eq!(splits(&nullable, Some(&["a"]))?, [0, 8]);
        assert_eq!(splits(&nullable, None)?, [0, 8]);

        // A nested struct's children count individually: x in 4s and y in 2s share 0/4/8.
        let nested_dtype = DType::Struct(
            fields(["x", "y"], vec![i64.clone(), i64.clone()]),
            Nullability::NonNullable,
        );
        let nested = StructLayout::new(
            8,
            nested_dtype.clone(),
            vec![chunked(&[4, 4], &i64), chunked(&[2, 2, 2, 2], &i64)],
        )
        .into_layout();
        let root = StructLayout::new(
            8,
            DType::Struct(
                fields(["s", "z"], vec![nested_dtype, i64.clone()]),
                Nullability::NonNullable,
            ),
            vec![nested, chunked(&[6, 2], &i64)],
        )
        .into_layout();
        assert_eq!(splits(&root, Some(&["s"]))?, [0, 4, 8]);
        assert_eq!(splits(&root, Some(&["z"]))?, [0, 6, 8]);
        assert_eq!(splits(&root, None)?, [0, 8]);
        // Names are validated against the root.
        assert!(splits(&root, Some(&["missing"])).is_err());
        assert!(splits(&chunked(&[8], &i64), Some(&["s"])).is_err());
        Ok(())
    }

    #[test]
    fn block_boundaries_deserialize_only_selected_fields() -> VortexResult<()> {
        use vortex_array::dtype::StructFields;
        use vortex_session::registry::ReadContext;

        use crate::LayoutChildren;
        use crate::LayoutParts;
        use crate::layout_children;
        use crate::layouts::chunked::ChunkedLayout;
        use crate::layouts::flat::FlatLayout;
        use crate::segments::SegmentId;

        /// Struct children whose `failing` field cannot be deserialized.
        struct FailingField {
            children: Vec<LayoutRef>,
            failing: usize,
        }

        impl LayoutChildren for FailingField {
            fn to_arc(&self) -> Arc<dyn LayoutChildren> {
                Arc::new(Self {
                    children: self.children.clone(),
                    failing: self.failing,
                })
            }

            fn child(&self, idx: usize, _dtype: &DType) -> VortexResult<LayoutRef> {
                if idx == self.failing {
                    vortex_bail!("field {idx} cannot be deserialized");
                }
                Ok(Arc::clone(&self.children[idx]))
            }

            fn child_row_count(&self, idx: usize) -> u64 {
                self.children[idx].row_count()
            }

            fn nchildren(&self) -> usize {
                self.children.len()
            }
        }

        let ctx = ReadContext::new([]);
        let i64 = DType::Primitive(PType::I64, Nullability::NonNullable);
        let flat = |rows| {
            FlatLayout::new(rows, i64.clone(), SegmentId::from(0), ctx.clone()).into_layout()
        };
        let a = ChunkedLayout::new(8, i64.clone(), layout_children(vec![flat(4), flat(4)]))
            .into_layout();
        let dtype = DType::Struct(
            StructFields::new(["a", "b"].into(), vec![i64.clone(), i64.clone()]),
            Nullability::NonNullable,
        );
        let root = LayoutParts::new(
            Struct,
            dtype,
            8,
            Vec::new(),
            Arc::new(FailingField {
                children: vec![a, flat(8)],
                failing: 1,
            }),
            crate::EmptyLayoutData,
        )
        .into_layout();

        assert_eq!(block_boundaries(&root, Some(&["a"]))?, [0, 4, 8]);
        assert!(block_boundaries(&root, Some(&["b"])).is_err());
        assert!(block_boundaries(&root, None).is_err());
        Ok(())
    }
}
