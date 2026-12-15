// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Preparation of source-independent scan plans.

use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use rustc_hash::FxHashSet;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::analysis::referenced_field_paths;
pub use crate::execution::ChunkPlanner;
use crate::execution::FILTERED_ROWS_PER_CHUNK;
pub use crate::execution::FilterPlans;
use crate::execution::MAX_ROWS_PER_CHUNK;
pub use crate::execution::PreparedScan;
pub use crate::execution::PruneNext;
pub use crate::execution::PrunePlanner;
use crate::execution::ROW_BLOCK_SIZE;
pub use crate::execution::SegmentLocation;
pub use crate::execution::cache::ScanCache;
pub use crate::execution::cache::WeakScanCache;
use crate::execution::list_rows_per_chunk;
use crate::execution::partition_block_rows;
pub use crate::execution::partition_row_range;
use crate::execution::rows_per_chunk;
use crate::plan::Concat;
use crate::plan::Eval;
use crate::plan::ListPack;
use crate::plan::PlanByPtr;
use crate::plan::PlanRef;
use crate::plan::optimize;
use crate::plan::plan_row_idx_expression;
use crate::selection::Selection;
use crate::source::ScanInput;
use crate::strict_sorted_buffer::StrictSortedBuffer;

/// Distinct [`ListPack`] offsets plans and their element row counts under a plan or set of plans.
pub(crate) type ListElements = Arc<[(PlanByPtr, u64)]>;

/// Prepares a scan on the planner-driven executor.
///
/// This builder plans a source without reading its payloads.
/// Driving the plan is the engine's: see [`PreparedScan`]. Row limits are not supported.
pub struct ScanBuilder {
    session: VortexSession,
    file: ScanInput,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    row_range: Option<Range<u64>>,
    selection: Selection,
    row_offset: u64,
    skip_unselective_dynamic: bool,
    prepare_io: Option<BoxFuture<'static, VortexResult<()>>>,
}

impl ScanBuilder {
    /// Creates a scan over a lazily lowered plan and its byte source.
    pub fn new(session: VortexSession, file: impl Into<ScanInput>) -> Self {
        let file = file.into();
        Self {
            projection: BoundExpression::new_root(file.dtype.clone()),
            filter: None,
            session,
            file,
            row_range: None,
            selection: Selection::default(),
            row_offset: 0,
            skip_unselective_dynamic: false,
            prepare_io: None,
        }
    }

    /// The output dtype after projection.
    pub fn dtype(&self) -> &DType {
        self.projection.dtype()
    }

    /// The session the scan decodes and evaluates expressions with.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Sets a projection bound against the file's dtype.
    pub fn with_projection(mut self, projection: BoundExpression) -> Self {
        self.projection = projection;
        self
    }

    /// Evaluates a bound predicate before projecting the surviving rows.
    pub fn with_some_filter(mut self, filter: Option<BoundExpression>) -> Self {
        self.filter = filter;
        self
    }

    /// Allows the scan to switch off a filter conjunct containing dynamic expressions once it has
    /// kept almost every row on several consecutive chunks, skipping its zone pruning and its
    /// evaluation until its dynamic values change.
    ///
    /// The scan may then return rows the conjunct would reject, so only enable this when the
    /// dynamic expressions are hints whose producer applies them again, such as DataFusion's
    /// TopK and hash-join dynamic filters. Off by default.
    pub fn with_skip_unselective_dynamic(mut self, skip: bool) -> Self {
        self.skip_unselective_dynamic = skip;
        self
    }

    /// Restricts scanning to a contiguous source-local row range. A range that starts after it
    /// ends selects no rows.
    pub fn with_row_range(mut self, row_range: Range<u64>) -> Self {
        self.row_range = Some(row_range.start..row_range.end.max(row_range.start));
        self
    }

    /// Applies a row selection within the scan's row range.
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Selects rows by strictly sorted source-local indices.
    pub fn with_row_indices(self, row_indices: StrictSortedBuffer<u64>) -> Self {
        self.with_selection(Selection::IncludeByIndex(row_indices))
    }

    /// Sets the root row offset used by row-index expressions.
    pub fn with_row_offset(mut self, row_offset: u64) -> Self {
        self.row_offset = row_offset;
        self
    }

    /// Registers async I/O to run before [`prepare`](Self::prepare) lowers the plan, such as
    /// fetching out-of-band layout schemas stored in segments.
    pub fn with_prepare_io(mut self, io: BoxFuture<'static, VortexResult<()>>) -> Self {
        self.prepare_io = Some(io);
        self
    }

    /// Resolves any deferred metadata I/O registered via [`with_prepare_io`](Self::with_prepare_io).
    pub async fn resolve_io(&mut self) -> VortexResult<()> {
        if let Some(io) = self.prepare_io.take() {
            io.await?;
        }
        Ok(())
    }

    /// Resolves any deferred metadata I/O and prepares the scan.
    pub async fn prepare_async(mut self) -> VortexResult<PreparedScan> {
        self.resolve_io().await?;
        self.prepare()
    }

    /// Initializes the source plan and plans the filter and the projection, from the file's cache
    /// where an earlier scan planned them already. Touches no segment. Lowering and optimizing a
    /// wide file is real CPU, so a driver runs this where it runs compute.
    pub fn prepare(self) -> VortexResult<PreparedScan> {
        let file = self.file;
        let cache = file.cache.unwrap_or_default();
        let root = cache.root(|| Ok(file.root.get()?.clone()))?;
        let row_count = root.row_count();
        let filtered_chunk_rows = self
            .filter
            .as_ref()
            .map(|filter| filtered_rows_per_chunk(root.dtype(), &self.projection, filter))
            .transpose()?;
        let filter = self
            .filter
            .map(|filter| {
                cache.filter_plans(&filter, || {
                    Ok(Arc::new(FilterPlans::new(
                        filter.clone(),
                        &root,
                        &self.session,
                    )?))
                })
            })
            .transpose()?;
        // Optimizing drops the zone tables a projection never reads and keeps the chunks of a
        // chunked column lazy, so an identity projection is optimized like any other.
        let identity = self.projection.is_root() && self.projection.dtype() == root.dtype();
        let (projection, projection_lists) = cache.projection(&self.projection, || {
            let plan = optimize(
                plan_row_idx_expression(self.projection.clone(), root, &self.session)?,
                &self.session,
            )?;
            let lists = collect_list_elements(std::slice::from_ref(&plan))?;
            Ok((plan, lists))
        })?;
        let filter_lists = filter
            .as_deref()
            .map_or(&[][..], FilterPlans::list_elements);
        let (projected_list_rows, list_chunk_rows) =
            list_chunk_rows(&projection_lists, filter_lists, row_count);
        let reads_lists = list_chunk_rows.is_some();
        // Partitions opened at different times may hold different filters, so their grid is that
        // of the lists the projection reads.
        let partition_block_rows = partition_block_rows(projected_list_rows);
        let chunk_rows = if let Some(rows) = list_chunk_rows {
            rows
        } else if let Some(rows) = filtered_chunk_rows {
            rows
        } else if identity {
            rows_per_chunk(row_count, &file.locations)
        } else {
            MAX_ROWS_PER_CHUNK
        };
        let values = cache.values();
        Ok(PreparedScan {
            session: self.session,
            rows: self.row_range.unwrap_or(0..row_count),
            selection: self.selection,
            segments: cache.retaining(file.segments),
            cache,
            locations: file.locations,
            projection,
            filter,
            row_offset: self.row_offset,
            values,
            chunk_rows,
            skip_unselective_dynamic: self.skip_unselective_dynamic,
            partition_block_rows,
            reads_lists,
        })
    }
}

/// The rows of a chunk of a scan that reads lists, sized by the elements those lists hold over
/// the file: first for the lists the projection reads alone, then for those the projection or
/// the filter reads. `None` where no list is read.
fn list_chunk_rows(
    projection_lists: &[(PlanByPtr, u64)],
    filter_lists: &[(PlanByPtr, u64)],
    row_count: u64,
) -> (Option<usize>, Option<usize>) {
    if row_count == 0 || (projection_lists.is_empty() && filter_lists.is_empty()) {
        return (None, None);
    }
    let projected_elements: u64 = projection_lists.iter().map(|(_, elements)| *elements).sum();
    let projected =
        (!projection_lists.is_empty()).then(|| list_rows_per_chunk(row_count, projected_elements));
    if filter_lists.is_empty() {
        return (projected, projected);
    }
    let extra_elements: u64 = filter_lists
        .iter()
        .filter(|(offsets, _)| !projection_lists.iter().any(|(seen, _)| seen == offsets))
        .map(|(_, elements)| *elements)
        .sum();
    let total = list_rows_per_chunk(row_count, projected_elements + extra_elements);
    (projected, Some(total))
}

/// Collects the distinct [`ListPack`] offsets plans and element row counts under `plans`.
#[expect(
    clippy::mutable_key_type,
    reason = "plans hash by address, which building their lazy children never changes"
)]
pub(crate) fn collect_list_elements(plans: &[PlanRef]) -> VortexResult<ListElements> {
    let mut found = Vec::new();
    let mut seen = FxHashSet::default();
    for plan in plans {
        list_elements(plan, &mut seen, &mut found)?;
    }
    if found.is_empty() {
        Ok(Arc::from([]))
    } else {
        Ok(found.into())
    }
}

/// Collects the elements the lists of every [`ListPack`] under `plan` hold in all, each list
/// once, outer lists first.
#[expect(
    clippy::mutable_key_type,
    reason = "plans hash by address, which building their lazy children never changes"
)]
fn list_elements(
    plan: &PlanRef,
    seen: &mut FxHashSet<PlanByPtr>,
    found: &mut Vec<(PlanByPtr, u64)>,
) -> VortexResult<()> {
    if plan.is_data_source() || !seen.insert(PlanByPtr(plan.clone())) {
        return Ok(());
    }
    if let Some(list) = plan.as_opt::<ListPack>() {
        // Several assemblies may share one list's offsets: they read its elements once.
        let elements = list.elements()?;
        let offsets = PlanByPtr(list.offsets()?);
        if seen.insert(offsets.clone()) {
            found.push((offsets, elements.row_count()));
        }
        // Lists nest through the elements; offsets and validity hold none.
        return list_elements(&elements, seen, found);
    }
    if plan.is::<Concat>() {
        if !holds_list(plan.dtype()) {
            return Ok(());
        }
        // Flat-backed list columns store chunks of `Flat` under `Concat` with no `ListPack`.
        // Inspect the first chunk before building every remaining lazy chunk in the column.
        let mut children = plan.children();
        let Some(first) = children.next() else {
            return Ok(());
        };
        let before = found.len();
        list_elements(first?, seen, found)?;
        if found.len() > before {
            for child in children {
                list_elements(child?, seen, found)?;
            }
        }
        return Ok(());
    }
    for (_, slot) in plan.slots().present() {
        if !slot.is_initialized() && !holds_list(plan.dtype()) && !plan.is::<Eval>() {
            continue;
        }
        list_elements(slot.get()?, seen, found)?;
    }
    Ok(())
}

/// Whether a value of `dtype` holds a variable-length list at any depth.
fn holds_list(dtype: &DType) -> bool {
    match dtype {
        DType::List(..) => true,
        DType::FixedSizeList(element, ..) => holds_list(element),
        DType::Struct(fields, _) => fields.fields().any(|field| holds_list(&field)),
        DType::Extension(extension) => holds_list(extension.storage_dtype()),
        _ => false,
    }
}

pub(crate) fn filtered_rows_per_chunk(
    dtype: &DType,
    projection: &BoundExpression,
    filter: &BoundExpression,
) -> VortexResult<usize> {
    let mut fields = referenced_field_paths(projection)?;
    fields.extend(referenced_field_paths(filter)?);
    // At a million rows per chunk, a budget of 32 bytes per row targets 32 MiB of values.
    // Keep smaller chunks for constant-only scans and scans with wide or variable-width fields.
    let mut fields = fields.into_iter().peekable();
    let narrow = fields.peek().is_some()
        && fields
            .try_fold(32usize, |remaining, field| {
                remaining.checked_sub(field.resolve(dtype.clone())?.element_size()?)
            })
            .is_some();
    Ok(if narrow {
        128 * ROW_BLOCK_SIZE
    } else {
        FILTERED_ROWS_PER_CHUNK
    })
}

#[cfg(test)]
mod tests;
