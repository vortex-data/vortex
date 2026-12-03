// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter;
use std::marker::PhantomData;
use std::sync::Arc;

use futures::StreamExt;
use itertools::Itertools;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AccumulatorRef;
use vortex_array::aggregate_fn::AggregateFnFootprint;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnSatisfaction;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMinOptions;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::DTypeFootprint;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsSet;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutWriterContext;
use crate::layouts::zoned::default_bounded_stat_max_bytes;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Tracks retained allocations shared across file statistics roots.
#[derive(Default)]
pub struct StatisticsFootprint<'a> {
    dtypes: DTypeFootprint<'a>,
    aggregate_fns: AggregateFnFootprint<'a>,
    scalar_payloads: ScalarPayloadFootprint<'a>,
}

impl<'a> StatisticsFootprint<'a> {
    /// Adds a dtype and returns the heap bytes not already counted by this footprint.
    pub fn add_dtype(&mut self, dtype: &'a DType) -> usize {
        self.dtypes.add(dtype)
    }

    /// Adds an aggregate function and returns its inline bytes if not already counted.
    pub fn add_aggregate_fn(&mut self, aggregate_fn: &'a AggregateFnRef) -> usize {
        self.aggregate_fns.add(aggregate_fn)
    }

    fn add_payload(&mut self, bytes: &'a [u8]) -> usize {
        self.scalar_payloads.add_buffer(bytes)
    }
}

/// Selects which aggregates file statistics record for each field.
///
/// Every field records the default aggregates unless a field override applies to it. An override
/// for a path applies to the entry at that path and to every entry beneath it, except where a
/// deeper override takes over. Without any explicit default, each field records its own
/// dtype-dependent pruning aggregates (see `default_pruning_aggregate_fns`).
///
/// Entries beneath a nullable struct record nothing regardless of the selection (see
/// [`postorder_stats_layout`]).
#[derive(Clone, Debug, Default)]
pub struct FileStatsSelection {
    default: Option<Arc<[AggregateFnRef]>>,
    fields: Vec<(FieldPath, Arc<[AggregateFnRef]>)>,
}

impl FileStatsSelection {
    /// A selection that records each field's dtype-dependent default aggregates.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `stats` for every field that no field override applies to.
    ///
    /// Pass an empty list to record nothing outside the overridden fields.
    pub fn with_default(mut self, stats: Vec<AggregateFnRef>) -> Self {
        self.default = Some(stats.into());
        self
    }

    /// Records `stats` for the field at `path` and every field beneath it, in place of the
    /// default. A later override for the same path replaces an earlier one.
    ///
    /// The path must name a field reachable through struct fields only, or the write fails.
    pub fn with_field(mut self, path: impl Into<FieldPath>, stats: Vec<AggregateFnRef>) -> Self {
        self.fields.push((path.into(), stats.into()));
        self
    }

    /// Returns `true` if the selection records no aggregates for any field.
    pub fn is_empty(&self) -> bool {
        matches!(&self.default, Some(stats) if stats.is_empty())
            && self.fields.iter().all(|(_, stats)| stats.is_empty())
    }

    fn aggregate_fns(&self) -> impl Iterator<Item = &AggregateFnRef> {
        self.default
            .iter()
            .chain(self.fields.iter().map(|(_, stats)| stats))
            .flat_map(|stats| stats.iter())
    }

    /// Resolves the selection against `dtype` into a tree that [`StatsNode::build`] walks.
    fn resolve(&self, dtype: &DType) -> VortexResult<SelectionNode> {
        let mut root = SelectionNode {
            stats: self.default.clone(),
            children: HashMap::default(),
        };
        for (path, stats) in &self.fields {
            let mut node = &mut root;
            let mut node_dtype = dtype.clone();
            for field in path.parts() {
                let Field::Name(name) = field else {
                    vortex_bail!("File statistics can only select struct fields, got {path}");
                };
                let Some(field_dtype) = node_dtype
                    .as_struct_fields_opt()
                    .and_then(|fields| fields.field(name))
                else {
                    vortex_bail!("File statistics requested for {path}, which is not in {dtype}");
                };
                node_dtype = field_dtype;
                node = node.children.entry(name.clone()).or_default();
            }
            node.stats = Some(Arc::clone(stats));
        }
        Ok(root)
    }
}

/// A [`FileStatsSelection`] resolved into a tree mirroring the struct fields it overrides.
#[derive(Default)]
struct SelectionNode {
    /// The aggregates for this field and the fields beneath it, or `None` to inherit them from
    /// the parent (each field's dtype default, at the root).
    stats: Option<Arc<[AggregateFnRef]>>,
    children: HashMap<FieldName, SelectionNode>,
}

impl SelectionNode {
    fn child(&self, name: &FieldName) -> Option<&SelectionNode> {
        self.children.get(name)
    }
}

/// Accumulates file statistics over `stream` as it passes through.
///
/// `stats` selects the aggregates to record for each field. Only aggregates `ctx` allows are
/// recorded in the nested statistics: an explicitly requested aggregate it forbids fails.
///
/// `write_nested_stats` and `write_legacy_stats` select which footer layouts are recorded; see
/// [`FileStatsAccumulator`].
///
/// # Errors
///
/// Returns an error if nested stats are written and `stats` contains an aggregate `ctx` forbids,
/// or if `stats` overrides a field that is not in the stream's dtype.
pub fn accumulate_stats(
    stream: SendableSequentialStream,
    stats: FileStatsSelection,
    session: &VortexSession,
    write_nested_stats: bool,
    write_legacy_stats: bool,
    ctx: &LayoutWriterContext,
) -> VortexResult<(FileStatsAccumulator, SendableSequentialStream)> {
    let accumulator = FileStatsAccumulator::try_new(
        stream.dtype(),
        stats,
        write_nested_stats,
        write_legacy_stats,
        ctx,
    )?;
    let dtype = stream.dtype().clone();

    // Each chunk's stats are computed into their own accumulators on a CPU task, so chunks are
    // processed in parallel instead of serially in front of the rest of the write pipeline.
    let chunk_accumulator = accumulator.clone();
    let handle = session.handle();

    // Every task clones one context, which shares its kernel snapshot instead of taking a new
    // snapshot of the session for each chunk.
    let exec_ctx = session.create_execution_ctx();
    let concurrency = get_available_parallelism().unwrap_or(1);
    let stream = stream
        .map(move |item| {
            let accumulator = chunk_accumulator.clone();
            let mut exec_ctx = exec_ctx.clone();
            handle.spawn_cpu(move || {
                let (sequence_id, chunk) = item?;
                let stats = accumulator.chunk_stats(&chunk, &mut exec_ctx)?;
                Ok::<_, VortexError>((sequence_id, chunk, stats))
            })
        })
        .buffered(concurrency);

    // Merge the per-chunk stats in stream order, which keeps order-dependent aggregates correct.
    let merge_accumulator = accumulator.clone();
    let stream = SequentialStreamAdapter::new(
        dtype,
        stream.map(move |item| {
            let (sequence_id, chunk, stats) = item?;
            merge_accumulator.merge(stats)?;
            Ok((sequence_id, chunk))
        }),
    )
    .sendable();

    Ok((accumulator, stream))
}

/// One aggregate function's value over a file statistics entry.
#[derive(Clone, Debug)]
pub struct AggregateStat {
    aggregate_fn: AggregateFnRef,
    /// The aggregate's partial state, which is what the footer stores. `None` for values recovered
    /// from the legacy `ArrayStats` footer format, which only stores results.
    partial: Option<Scalar>,
    value: Precision<Scalar>,
}

impl AggregateStat {
    fn from_accumulator(
        aggregate_fn: AggregateFnRef,
        accumulator: &AccumulatorRef,
    ) -> VortexResult<Self> {
        Ok(Self {
            aggregate_fn,
            partial: Some(accumulator.partial_scalar()?),
            value: Precision::exact(accumulator.final_scalar()?),
        })
    }

    /// Rebuilds an aggregate's value from its `partial` state over a field of `dtype`.
    pub fn try_from_partial(
        aggregate_fn: AggregateFnRef,
        partial: Scalar,
        dtype: &DType,
    ) -> VortexResult<Self> {
        let mut accumulator = aggregate_fn.accumulator(dtype)?;
        accumulator.combine_partials(&partial)?;
        let value = Precision::exact(accumulator.final_scalar()?);
        Ok(Self {
            aggregate_fn,
            partial: Some(partial),
            value,
        })
    }

    /// An aggregate value without a partial state, such as one read from the legacy `ArrayStats`
    /// footer format.
    pub fn from_value(aggregate_fn: AggregateFnRef, value: Precision<Scalar>) -> Self {
        Self {
            aggregate_fn,
            partial: None,
            value,
        }
    }

    /// The aggregate function this value was computed by.
    pub fn aggregate_fn(&self) -> &AggregateFnRef {
        &self.aggregate_fn
    }

    /// The aggregate's partial state, if known.
    pub fn partial(&self) -> Option<&Scalar> {
        self.partial.as_ref()
    }

    /// The aggregate's value. A null value means the aggregate saw no valid input.
    pub fn value(&self) -> &Precision<Scalar> {
        &self.value
    }

    fn projected_retained_bytes<'a>(&'a self, footprint: &mut StatisticsFootprint<'a>) -> usize {
        footprint
            .add_aggregate_fn(&self.aggregate_fn)
            .saturating_add(self.partial.as_ref().map_or(0, |partial| {
                scalar_projected_retained_bytes(partial, footprint)
            }))
            .saturating_add(match &self.value {
                Precision::Absent => 0,
                Precision::Exact(value) | Precision::Inexact(value) => {
                    scalar_projected_retained_bytes(value, footprint)
                }
            })
    }
}

/// The aggregates recorded for one file statistics entry.
#[derive(Clone, Debug, Default)]
pub struct AggregateStats {
    aggregates: Vec<AggregateStat>,
}

impl AggregateStats {
    pub fn new(aggregates: Vec<AggregateStat>) -> Self {
        Self { aggregates }
    }

    pub fn is_empty(&self) -> bool {
        self.aggregates.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &AggregateStat> {
        self.aggregates.iter()
    }

    /// Projects this collection's retained bytes, including entry-buffer capacity, aggregate
    /// functions, scalar dtypes, and scalar payloads.
    ///
    /// Dtypes, aggregate functions, and scalar payloads are deduplicated by `footprint` across
    /// roots. For UTF-8 and binary payload views with the same start address, only the longest
    /// visible length is charged, so slices may retain a larger backing allocation.
    pub fn projected_retained_bytes<'a>(
        &'a self,
        footprint: &mut StatisticsFootprint<'a>,
    ) -> usize {
        self.aggregates.iter().fold(
            self.aggregates
                .capacity()
                .saturating_mul(size_of::<AggregateStat>()),
            |total, stat| total.saturating_add(stat.projected_retained_bytes(footprint)),
        )
    }

    /// Returns the value of `requested`, from the recorded aggregate that best satisfies it, the
    /// way zone maps resolve aggregates: one that satisfies it exactly over one that only
    /// approximates it. The value is exact only if the recorded value is exact and satisfies
    /// `requested` exactly. Absent if no recorded aggregate satisfies `requested`, or if the value
    /// is null.
    pub fn get(&self, requested: &AggregateFnRef) -> Precision<Scalar> {
        let mut approximate = Precision::Absent;
        for stat in &self.aggregates {
            match stat.aggregate_fn.can_satisfy(requested) {
                AggregateFnSatisfaction::Exact => return non_null(stat.value.clone()),
                AggregateFnSatisfaction::Approximate => {
                    approximate = stat.value.clone().into_inexact();
                }
                AggregateFnSatisfaction::No => {}
            }
        }
        non_null(approximate)
    }

    /// Returns the recorded aggregates as a [`StatsSet`], for consumers keyed by [`Stat`].
    pub fn to_stats_set(&self) -> StatsSet {
        let mut stats_set = StatsSet::default();
        for stat in Stat::all() {
            let Some(requested) = stat.aggregate_fn() else {
                continue;
            };
            let value = self.get(&requested).and_then(Scalar::into_value);
            if !value.is_absent() {
                stats_set.set(stat, value);
            }
        }
        stats_set
    }
}

/// Tracks largest visible payload lengths by start address. Payloads are borrowed for `'a`.
#[derive(Default)]
struct ScalarPayloadFootprint<'a> {
    borrowed: PhantomData<&'a ScalarValue>,
    buffers: HashMap<*const u8, usize>,
}

impl<'a> ScalarPayloadFootprint<'a> {
    fn add_buffer(&mut self, bytes: &'a [u8]) -> usize {
        let len = bytes.len();
        let counted_len = self.buffers.entry(bytes.as_ptr()).or_default();
        let additional_bytes = len.saturating_sub(*counted_len);
        *counted_len = (*counted_len).max(len);
        additional_bytes
    }
}

fn scalar_projected_retained_bytes<'a>(
    scalar: &'a Scalar,
    footprint: &mut StatisticsFootprint<'a>,
) -> usize {
    footprint
        .add_dtype(scalar.dtype())
        .saturating_add(scalar.value().map_or(0, |value| {
            scalar_value_projected_retained_bytes(value, footprint)
        }))
}

fn scalar_value_projected_retained_bytes<'a>(
    value: &'a ScalarValue,
    footprint: &mut StatisticsFootprint<'a>,
) -> usize {
    match value {
        ScalarValue::Utf8(value) => footprint.add_payload(value.inner().as_ref()),
        ScalarValue::Binary(value) => footprint.add_payload(value.as_ref()),
        ScalarValue::Tuple(values) => values
            .capacity()
            .saturating_mul(size_of::<Option<ScalarValue>>())
            .saturating_add(
                values
                    .iter()
                    .flatten()
                    .map(|value| scalar_value_projected_retained_bytes(value, footprint))
                    .fold(0usize, usize::saturating_add),
            ),
        ScalarValue::Union(value) => value.child_value().map_or(0, |child| {
            size_of::<ScalarValue>()
                .saturating_add(scalar_value_projected_retained_bytes(child, footprint))
        }),
        ScalarValue::Variant(value) => {
            size_of::<Scalar>().saturating_add(scalar_projected_retained_bytes(value, footprint))
        }
        _ => 0,
    }
}

fn non_null(value: Precision<Scalar>) -> Precision<Scalar> {
    value.and_then(|value| (!value.is_null()).then_some(value))
}

/// Returns whether `aggregate_fn` gives a value to a slot of the legacy stats, exactly or
/// approximately, as [`AggregateStats::to_stats_set`] fills them. For example, the bounded min of
/// a string column fills the min slot.
fn fills_legacy_stat_slot(aggregate_fn: &AggregateFnRef) -> bool {
    Stat::all()
        .filter_map(|stat| stat.aggregate_fn())
        .any(|requested| {
            !matches!(
                aggregate_fn.can_satisfy(&requested),
                AggregateFnSatisfaction::No
            )
        })
}

/// Accumulates write-time statistics for a single file column.
struct StatsAccumulator {
    aggregates: Vec<(AggregateFnRef, AccumulatorRef)>,
}

impl StatsAccumulator {
    /// An accumulator that records nothing.
    fn empty() -> Self {
        Self {
            aggregates: Vec::new(),
        }
    }

    /// Builds the accumulators for `stats`, or for the dtype's defaults when `None`, skipping any
    /// aggregate `allowed` rejects so that it is not computed only to be dropped.
    fn new(
        dtype: &DType,
        stats: Option<&[AggregateFnRef]>,
        allowed: &dyn Fn(&AggregateFnRef) -> bool,
    ) -> Self {
        if !supports_file_stats(dtype) {
            return Self::empty();
        }

        // When no explicit list is requested, each leaf picks its own default the way
        // `default_zoned_aggregate_fns` does for zoned layouts: a byte-bounded min/max for
        // variable-length columns, exact min/max otherwise.
        let default_stats;
        let stats = match stats {
            Some(stats) => stats,
            None => {
                default_stats = default_aggregate_fns(dtype);
                default_stats.as_slice()
            }
        };

        let mut aggregates = Vec::new();
        for aggregate_fn in stats.iter().filter(|aggregate_fn| allowed(aggregate_fn)) {
            // A dtype that doesn't support a given aggregate is silently skipped, matching this
            // stat's absence from the result. Check the dtypes first: a failed `accumulator` call
            // builds an error, and an error captures a backtrace, which is expensive for wide
            // schemas.
            if aggregate_fn.return_dtype(dtype).is_none()
                || aggregate_fn.state_dtype(dtype).is_none()
            {
                continue;
            }

            if let Ok(accumulator) = aggregate_fn.accumulator(dtype) {
                aggregates.push((aggregate_fn.clone(), accumulator));
            }
        }

        Self { aggregates }
    }

    fn push_chunk(&mut self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        for (_, accumulator) in &mut self.aggregates {
            accumulator.accumulate(array, ctx)?;
        }
        Ok(())
    }

    /// Drains the state of `other`, built for the same dtype and aggregates, into `self`.
    fn merge_from(&mut self, other: &mut Self) -> VortexResult<()> {
        for ((_, accumulator), (_, other)) in self
            .aggregates
            .iter_mut()
            .zip_eq(other.aggregates.iter_mut())
        {
            accumulator.merge_from(other.as_mut())?;
        }
        Ok(())
    }

    /// Returns the accumulated aggregates that `allowed` permits.
    fn aggregate_stats(
        &self,
        allowed: impl Fn(&AggregateFnRef) -> bool,
    ) -> VortexResult<AggregateStats> {
        self.aggregates
            .iter()
            .filter(|(aggregate_fn, _)| allowed(aggregate_fn))
            .map(|(aggregate_fn, accumulator)| {
                AggregateStat::from_accumulator(aggregate_fn.clone(), accumulator)
            })
            .collect::<VortexResult<_>>()
            .map(AggregateStats::new)
    }
}

/// Whether `dtype` is, or holds anywhere within it, a variant, which no builder can hold.
pub(crate) fn contains_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::Struct(fields, _) => fields.fields().any(|field| contains_variant(&field)),
        DType::List(element, _) | DType::FixedSizeList(element, ..) => contains_variant(element),
        DType::Map(map, _) => {
            contains_variant(&map.key_dtype()) || contains_variant(&map.value_dtype())
        }
        DType::Extension(ext) => contains_variant(ext.storage_dtype()),
        _ => false,
    }
}

fn supports_file_stats(dtype: &DType) -> bool {
    // A variant, also one nested in a struct or list, has no builder to hold its statistics.
    !contains_variant(dtype)
}

fn is_varlen_dtype(dtype: &DType) -> bool {
    matches!(dtype, DType::Utf8(_) | DType::Binary(_))
}

/// Default file-level aggregates for `dtype`. The pruning aggregates are chosen the way
/// `default_zoned_aggregate_fns` picks zoned aggregates: a byte-bounded min/max (capped at
/// [`default_bounded_stat_max_bytes`]) for variable-length columns, and exact min/max otherwise.
/// Callers wanting a different bound pass their own `BoundedMax`/`BoundedMin` instead.
fn default_aggregate_fns(dtype: &DType) -> Vec<AggregateFnRef> {
    let (max, min) = if is_varlen_dtype(dtype) {
        // These read back as inexact even when nothing was truncated, until a V2 of the bounded
        // aggregates records that in its partial state.
        let max_bytes = default_bounded_stat_max_bytes();
        (
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            BoundedMin.bind(BoundedMinOptions { max_bytes }),
        )
    } else {
        (
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Min.bind(NumericalAggregateOpts::skip_nans()),
        )
    };

    // `Sum` is left out until the footer records the overflow-aware `SumV2`.
    vec![
        max,
        min,
        NullCount.bind(EmptyOptions),
        NanCount.bind(EmptyOptions),
        UncompressedSizeInBytes.bind(EmptyOptions),
    ]
}

/// Computes the post-order sequence of `(FieldPath, DType)` entries that file-level statistics
/// are stored against.
///
/// Each leaf field (including opaque `List`/`FixedSizeList` columns, which are not recursed into)
/// gets one entry. Each **nullable** struct additionally gets a trailing entry, keyed by its own
/// path and dtype, inserted immediately after its children's entries — this carries the struct's
/// own null count. Dtypes that don't support file stats (see `supports_file_stats`), such as
/// [`DType::Variant`], are skipped entirely: no entry is emitted for them or anything beneath
/// them.
///
/// Entries beneath a nullable struct are still emitted, but the writer records no aggregates for
/// them until struct nulls are propagated into children
/// (<https://github.com/vortex-data/vortex/issues/9205>).
///
/// This function is the single source of truth for the number and order of stats entries, used
/// both when accumulating stats at write time and when reconstructing them from the footer at
/// read time, so no paths or dtypes need to be persisted in the flatbuffer itself.
pub fn postorder_stats_layout(dtype: &DType) -> Vec<(FieldPath, DType)> {
    try_postorder_stats_layout(dtype).vortex_expect("field DType must be valid")
}

/// Like [`postorder_stats_layout`], but returns an error if a field [`DType`] can't be decoded.
pub fn try_postorder_stats_layout(dtype: &DType) -> VortexResult<Vec<(FieldPath, DType)>> {
    let mut out = Vec::new();
    postorder_stats_layout_into(dtype, FieldPath::root(), &mut out)?;
    Ok(out)
}

fn postorder_stats_layout_into(
    dtype: &DType,
    path: FieldPath,
    out: &mut Vec<(FieldPath, DType)>,
) -> VortexResult<()> {
    match dtype.as_struct_fields_opt() {
        Some(struct_fields) => {
            for (name, field_dtype) in struct_fields
                .names()
                .iter()
                .zip(struct_fields.try_fields()?)
            {
                postorder_stats_layout_into(&field_dtype, path.clone().push(name.clone()), out)?;
            }
            if dtype.nullability() == Nullability::Nullable {
                out.push((path, dtype.clone()));
            }
        }
        None if !supports_file_stats(dtype) => {}
        None => out.push((path, dtype.clone())),
    }
    Ok(())
}

/// A node in the tree of accumulators mirroring [`postorder_stats_layout`]'s walk of a `DType`.
enum StatsNode {
    /// An opaque leaf: a dtype with no addressable children. Currently includes List/FixedSizeList and Map.
    Leaf(StatsAccumulator),
    /// A dtype that does not support file stats (e.g. [`DType::Variant`]); contributes no entries.
    Skipped,
    /// Stats accumulated only for the legacy top-level-only layout; contributes no nested entries.
    ///
    /// Used for the own stats of a non-nullable top-level struct field, which the nested layout
    /// doesn't record but the legacy layout does.
    LegacyOnly(StatsAccumulator),
    /// A subtree beneath a nullable struct, which contributes `entries` entries that record no
    /// aggregates.
    ///
    /// Struct fields are stored unmasked, so a row where the struct is null holds an unspecified
    /// value in each child that the child's own validity may report as valid. Stats over those
    /// children would count that value, e.g. undercount nulls, which can prune a file that
    /// `is_null(s.a)` matches. Until nulls are propagated from structs into their children, these
    /// entries are left empty. See <https://github.com/vortex-data/vortex/issues/9205>.
    ///
    /// The entries are kept rather than dropped so the footer layout from
    /// [`postorder_stats_layout`] doesn't depend on whether they're recorded.
    Unrecorded { entries: usize },
    /// A dtype with addressable children. Currently only built for `DType::Struct`.
    Container {
        /// One child per addressable sub-dtype, in declaration order (one per struct field,
        /// today).
        children: Vec<(Field, StatsNode)>,
        /// Stats computed over the container's own, undecomposed dtype (e.g. a `Struct`'s null
        /// count), reusing `Leaf`/`Skipped` rather than a separate accumulator-plus-flag pair:
        /// `Leaf` when the container is nullable (matching the trailing entry
        /// [`postorder_stats_layout_into`] emits for it), `Skipped` otherwise — which also means a non-nullable struct's null count is never even
        /// accumulated, not just never emitted.
        own: Box<StatsNode>,
    },
}

impl StatsNode {
    /// Builds the root node for a file of `dtype`, with `selection` resolved against `dtype`.
    fn build_root(
        dtype: &DType,
        selection: &SelectionNode,
        allowed: &dyn Fn(&AggregateFnRef) -> bool,
        write_nested_stats: bool,
        write_legacy_stats: bool,
    ) -> Self {
        if !write_nested_stats {
            return Self::build_legacy_root(dtype, selection, allowed);
        }

        let mut root = Self::build(dtype, None, Some(selection), allowed);

        // The legacy layout records each top-level field's stats over its own dtype. The nested
        // layout already accumulates those for every top-level field except a non-nullable struct,
        // whose own stats are only accumulated for the legacy layout.
        if write_legacy_stats
            && let (Self::Container { children, .. }, Some(struct_fields)) =
                (&mut root, dtype.as_struct_fields_opt())
        {
            for ((name, field_dtype), (_, child)) in struct_fields
                .names()
                .iter()
                .zip(struct_fields.fields())
                .zip_eq(children.iter_mut())
            {
                if let Self::Container { own, .. } = child
                    && matches!(**own, Self::Skipped)
                {
                    let stats = selection
                        .child(name)
                        .and_then(|field| field.stats.as_deref())
                        .or(selection.stats.as_deref());
                    **own = Self::LegacyOnly(StatsAccumulator::new(&field_dtype, stats, allowed));
                }
            }
        }

        root
    }

    /// Builds a root node that only accumulates the legacy layout's stats: each top-level field's
    /// stats over its own dtype, or the whole file's for a non-struct root. It contributes no
    /// nested entries.
    fn build_legacy_root(
        dtype: &DType,
        selection: &SelectionNode,
        allowed: &dyn Fn(&AggregateFnRef) -> bool,
    ) -> Self {
        let Some(struct_fields) = dtype.as_struct_fields_opt() else {
            return Self::LegacyOnly(StatsAccumulator::new(
                dtype,
                selection.stats.as_deref(),
                allowed,
            ));
        };
        // Like `build`, the fields of a nullable root aren't recorded, since they're stored
        // unmasked.
        let nullable = dtype.nullability() == Nullability::Nullable;
        let children = struct_fields
            .names()
            .iter()
            .zip(struct_fields.fields())
            .map(|(name, field_dtype)| {
                let stats = selection
                    .child(name)
                    .and_then(|field| field.stats.as_deref())
                    .or(selection.stats.as_deref());
                let child = if nullable {
                    Self::Skipped
                } else {
                    Self::LegacyOnly(StatsAccumulator::new(&field_dtype, stats, allowed))
                };
                (Field::Name(name.clone()), child)
            })
            .collect();
        Self::Container {
            children,
            own: Box::new(Self::Skipped),
        }
    }

    /// Builds the node for `dtype`, recording `inherited` unless `selection` overrides it.
    fn build(
        dtype: &DType,
        inherited: Option<&[AggregateFnRef]>,
        selection: Option<&SelectionNode>,
        allowed: &dyn Fn(&AggregateFnRef) -> bool,
    ) -> Self {
        let stats = selection
            .and_then(|selection| selection.stats.as_deref())
            .or(inherited);
        match dtype.as_struct_fields_opt() {
            Some(struct_fields) => {
                let nullable = dtype.nullability() == Nullability::Nullable;
                let children = struct_fields
                    .names()
                    .iter()
                    .zip(struct_fields.fields())
                    .map(|(name, field_dtype)| {
                        let child = if nullable {
                            Self::Unrecorded {
                                entries: postorder_stats_layout(&field_dtype).len(),
                            }
                        } else {
                            Self::build(
                                &field_dtype,
                                stats,
                                selection.and_then(|selection| selection.child(name)),
                                allowed,
                            )
                        };
                        (Field::Name(name.clone()), child)
                    })
                    .collect();
                // Only reached through non-nullable ancestors, so the struct's own validity is
                // its full logical validity.
                let own = if nullable {
                    Self::Leaf(StatsAccumulator::new(dtype, stats, allowed))
                } else {
                    Self::Skipped
                };
                Self::Container {
                    children,
                    own: Box::new(own),
                }
            }
            None if !supports_file_stats(dtype) => Self::Skipped,
            None => Self::Leaf(StatsAccumulator::new(dtype, stats, allowed)),
        }
    }

    /// Pushes a chunk of this node's dtype into its accumulators.
    ///
    /// `Container` is only ever built for `DType::Struct` today, so every child is addressed by
    /// [`Field::Name`] and extracted via [`StructArrayExt::iter_unmasked_fields`]. A future `List`/
    /// `Map` container would need a different extraction here (e.g. flattened elements, or
    /// derived per-row shape arrays), dispatched per child's [`Field`] kind.
    fn push_chunk(&mut self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        match self {
            Self::Skipped | Self::Unrecorded { .. } => Ok(()),
            Self::Leaf(acc) | Self::LegacyOnly(acc) => acc.push_chunk(array, ctx),
            Self::Container { children, own } => {
                // The container's own `ArrayRef` already carries the validity needed to compute
                // its own stats (e.g. null count), so we push it directly rather than building a
                // synthetic array.
                own.push_chunk(array, ctx)?;
                let struct_array = array.clone().execute::<StructArray>(ctx)?;
                for ((_, child), field) in children
                    .iter_mut()
                    .zip_eq(struct_array.iter_unmasked_fields())
                {
                    child.push_chunk(field, ctx)?;
                }
                Ok(())
            }
        }
    }

    /// Drains the state of `other`, a node built for the same dtype and aggregates, into `self`.
    fn merge_from(&mut self, other: &mut Self) -> VortexResult<()> {
        match (self, other) {
            (Self::Skipped, Self::Skipped) | (Self::Unrecorded { .. }, Self::Unrecorded { .. }) => {
                Ok(())
            }
            (Self::Leaf(acc), Self::Leaf(other))
            | (Self::LegacyOnly(acc), Self::LegacyOnly(other)) => acc.merge_from(other),
            (
                Self::Container { children, own },
                Self::Container {
                    children: other_children,
                    own: other_own,
                },
            ) => {
                own.merge_from(other_own)?;
                for ((_, child), (_, other)) in
                    children.iter_mut().zip_eq(other_children.iter_mut())
                {
                    child.merge_from(other)?;
                }
                Ok(())
            }
            _ => vortex_bail!("Cannot merge file stats nodes of different shapes"),
        }
    }

    /// Appends this node's aggregates that `allowed` permits, in the same post-order as
    /// [`postorder_stats_layout`].
    fn collect_aggregate_stats(
        &self,
        allowed: &impl Fn(&AggregateFnRef) -> bool,
        out: &mut Vec<AggregateStats>,
    ) -> VortexResult<()> {
        match self {
            Self::Skipped | Self::LegacyOnly(_) => Ok(()),
            Self::Unrecorded { entries } => {
                out.extend(iter::repeat_n(AggregateStats::default(), *entries));
                Ok(())
            }
            Self::Leaf(acc) => {
                out.push(acc.aggregate_stats(allowed)?);
                Ok(())
            }
            Self::Container { children, own } => {
                for (_, child) in children {
                    child.collect_aggregate_stats(allowed, out)?;
                }
                own.collect_aggregate_stats(allowed, out)
            }
        }
    }

    /// Returns this node's stats over its own, undecomposed dtype, as the legacy layout records
    /// them for a top-level field, leaving out the aggregates `allowed` rejects.
    fn legacy_aggregate_stats(
        &self,
        allowed: impl Fn(&AggregateFnRef) -> bool,
    ) -> VortexResult<AggregateStats> {
        match self {
            Self::Skipped | Self::Unrecorded { .. } => Ok(AggregateStats::default()),
            Self::Leaf(acc) | Self::LegacyOnly(acc) => acc.aggregate_stats(allowed),
            Self::Container { own, .. } => own.legacy_aggregate_stats(allowed),
        }
    }
}

/// An array stream processor that computes aggregate statistics for every field, recursing into
/// nested (possibly nullable) structs. See [`postorder_stats_layout`] for the entry ordering.
///
/// The same accumulators also produce the legacy layout covering only the top-level struct fields
/// (or the whole array, for a non-struct root), matching the layout file stats had before nested
/// struct support: one entry per top-level field, with no recursion into nested structs. When
/// `write_legacy_stats` is `false`, the legacy layout keeps that shape but records nothing. When
/// `write_nested_stats` is `false`, only the legacy layout's stats are accumulated and the nested
/// layout is not produced.
#[derive(Clone)]
pub struct FileStatsAccumulator {
    root: Arc<Mutex<StatsNode>>,
    dtype: DType,
    selection: Arc<SelectionNode>,
    write_nested_stats: bool,
    write_legacy_stats: bool,
    writer_ctx: LayoutWriterContext,
}

impl FileStatsAccumulator {
    fn try_new(
        dtype: &DType,
        stats: FileStatsSelection,
        write_nested_stats: bool,
        write_legacy_stats: bool,
        writer_ctx: &LayoutWriterContext,
    ) -> VortexResult<Self> {
        let accumulates = |aggregate_fn: &AggregateFnRef| {
            Self::accumulates(
                writer_ctx,
                write_nested_stats,
                write_legacy_stats,
                aggregate_fn,
            )
        };

        for aggregate_fn in stats.aggregate_fns() {
            if !accumulates(aggregate_fn) {
                vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
            }
        }

        let selection = stats.resolve(dtype)?;
        let root = StatsNode::build_root(
            dtype,
            &selection,
            &accumulates,
            write_nested_stats,
            write_legacy_stats,
        );

        Ok(Self {
            root: Arc::new(Mutex::new(root)),
            dtype: dtype.clone(),
            selection: Arc::new(selection),
            write_nested_stats,
            write_legacy_stats,
            writer_ctx: writer_ctx.clone(),
        })
    }

    /// Computes the stats of one chunk into a new tree of accumulators, to [merge](Self::merge)
    /// later.
    fn chunk_stats(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<StatsNode> {
        let mut node = StatsNode::build_root(
            &self.dtype,
            &self.selection,
            &|aggregate_fn| {
                Self::accumulates(
                    &self.writer_ctx,
                    self.write_nested_stats,
                    self.write_legacy_stats,
                    aggregate_fn,
                )
            },
            self.write_nested_stats,
            self.write_legacy_stats,
        );
        node.push_chunk(chunk, ctx)?;
        Ok(node)
    }

    /// Returns whether the accumulators compute `aggregate_fn`.
    ///
    /// The nested layout records only the aggregates that `writer_ctx` permits. The legacy layout
    /// stores its values in fixed stat slots and not as aggregates, so its readers do not need
    /// the aggregate. Thus, when only the legacy layout is written, it also records an aggregate
    /// that `writer_ctx` does not permit, if the aggregate fills a stat slot. Editions before the
    /// aggregates (for example `core2025.10.0`) permit no `vortex.min`, but their readers read
    /// min and max from the slots.
    fn accumulates(
        writer_ctx: &LayoutWriterContext,
        write_nested_stats: bool,
        write_legacy_stats: bool,
        aggregate_fn: &AggregateFnRef,
    ) -> bool {
        let legacy_only = write_legacy_stats && !write_nested_stats;

        writer_ctx.allows_aggregate(&aggregate_fn.id())
            || (legacy_only && fills_legacy_stat_slot(aggregate_fn))
    }

    /// Merges the stats of the chunk that follows all chunks merged so far.
    fn merge(&self, mut chunk_stats: StatsNode) -> VortexResult<()> {
        self.root.lock().merge_from(&mut chunk_stats)
    }

    /// Returns the accumulated aggregates of every entry in the post-order nested layout (see
    /// [`postorder_stats_layout`]), leaving out the aggregates the writer context forbids.
    ///
    /// # Errors
    ///
    /// Returns an error if the accumulator was built without nested stats.
    pub fn aggregate_stats(&self) -> VortexResult<Vec<AggregateStats>> {
        if !self.write_nested_stats {
            vortex_bail!("File stats were accumulated without nested stats");
        }
        let allowed =
            |aggregate_fn: &AggregateFnRef| self.writer_ctx.allows_aggregate(&aggregate_fn.id());
        let mut out = Vec::new();
        self.root
            .lock()
            .collect_aggregate_stats(&allowed, &mut out)?;
        Ok(out)
    }

    /// Returns the legacy top-level-fields-only aggregates (one per top-level struct field, or a
    /// single entry for a non-struct root dtype), leaving out the aggregates the writer context
    /// forbids. Without nested stats, an aggregate that fills a legacy stat slot is kept although the
    /// writer context forbids it. Each entry is empty if `write_legacy_stats` was `false`.
    pub fn legacy_aggregate_stats(&self) -> VortexResult<Vec<AggregateStats>> {
        let allowed = |aggregate_fn: &AggregateFnRef| {
            Self::accumulates(
                &self.writer_ctx,
                self.write_nested_stats,
                self.write_legacy_stats,
                aggregate_fn,
            )
        };
        let root = self.root.lock();
        // Readers that predate nested stats reject a file whose legacy layout doesn't have one
        // entry per top-level field, so entries that aren't recorded are still written, empty. The
        // fields of a nullable root are `StatsNode::Unrecorded`, so they come out empty too.
        let fields = match &*root {
            StatsNode::Container { children, .. } => {
                children.iter().map(|(_, child)| child).collect()
            }
            node => vec![node],
        };
        fields
            .into_iter()
            .map(|node| {
                if self.write_legacy_stats {
                    node.legacy_aggregate_stats(allowed)
                } else {
                    Ok(AggregateStats::default())
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::builders::ArrayBuilder;
    use vortex_array::builders::VarBinViewBuilder;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::scalar::PValue;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::vortex_panic;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Pushes `chunk` through `acc` the way the write stream does.
    fn push(
        acc: &FileStatsAccumulator,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        acc.merge(acc.chunk_stats(chunk, ctx)?)
    }

    fn stats_set(acc: &StatsAccumulator) -> VortexResult<StatsSet> {
        Ok(acc.aggregate_stats(|_| true)?.to_stats_set())
    }

    fn node_stats_sets(node: &StatsNode) -> VortexResult<Vec<StatsSet>> {
        let mut aggregates = Vec::new();
        node.collect_aggregate_stats(&|_| true, &mut aggregates)?;
        Ok(aggregates
            .iter()
            .map(AggregateStats::to_stats_set)
            .collect())
    }

    fn agg(stat: Stat) -> AggregateFnRef {
        stat.aggregate_fn()
            .vortex_expect("test only uses stats with an aggregate fn")
    }

    #[test]
    fn test_aggregate_stats_share_aggregate_function_footprint() {
        let aggregate_fn = BoundedMin.bind(BoundedMinOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        });
        let first = AggregateStats::new(vec![AggregateStat::from_value(
            aggregate_fn.clone(),
            Precision::exact(Scalar::utf8("first", Nullability::NonNullable)),
        )]);
        let second = AggregateStats::new(vec![AggregateStat::from_value(
            aggregate_fn,
            Precision::exact(Scalar::utf8("other", Nullability::NonNullable)),
        )]);

        let mut first_footprint = StatisticsFootprint::default();
        let mut second_footprint = StatisticsFootprint::default();
        let separately_counted = first.projected_retained_bytes(&mut first_footprint)
            + second.projected_retained_bytes(&mut second_footprint);

        let mut shared_footprint = StatisticsFootprint::default();
        let shared_counted = first.projected_retained_bytes(&mut shared_footprint)
            + second.projected_retained_bytes(&mut shared_footprint);

        assert!(shared_counted < separately_counted);
    }

    #[test]
    fn test_aggregate_stats_projected_retained_bytes_counts_scalar_payload() {
        let aggregate_fn = NullCount.bind(EmptyOptions);
        let retained_bytes = |value: &str| {
            AggregateStats::new(vec![AggregateStat::from_value(
                aggregate_fn.clone(),
                Precision::exact(Scalar::utf8(value, Nullability::NonNullable)),
            )])
            .projected_retained_bytes(&mut StatisticsFootprint::default())
        };

        assert_eq!(retained_bytes("long payload") - retained_bytes("x"), 11);
    }

    fn binary_chunk(values: &[&[u8]]) -> ArrayRef {
        let dtype = DType::Binary(Nullability::NonNullable);
        let mut builder = VarBinViewBuilder::with_capacity_in(
            dtype,
            values.len(),
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        for value in values {
            builder.append_value(*value);
        }
        builder.finish()
    }

    fn scalar_payload_bytes(scalar: &Scalar) -> &[u8] {
        match scalar.value().vortex_expect("scalar payload is present") {
            ScalarValue::Utf8(value) => value.inner().as_ref(),
            ScalarValue::Binary(value) => value.as_ref(),
            _ => vortex_panic!("test scalar must have a UTF-8 or binary payload"),
        }
    }

    #[track_caller]
    fn assert_shared_bounded_payload_is_counted_once(
        aggregate_fn: AggregateFnRef,
        dtype: DType,
        chunk: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut accumulator =
            StatsAccumulator::new(&dtype, Some(std::slice::from_ref(&aggregate_fn)), &|_| true);
        accumulator.push_chunk(&chunk, &mut ctx)?;
        let recorded_stats = accumulator.aggregate_stats(|_| true)?;
        let recorded = recorded_stats
            .iter()
            .next()
            .vortex_expect("bounded aggregate was recorded");
        let stat = if aggregate_fn.is::<BoundedMin>() {
            Stat::Min
        } else {
            Stat::Max
        };
        let partial = recorded
            .partial()
            .vortex_expect("accumulated aggregate has a partial")
            .clone();
        let rebuilt =
            AggregateStat::try_from_partial(recorded.aggregate_fn().clone(), partial, &dtype)?;
        let partial = rebuilt
            .partial()
            .vortex_expect("rebuilt aggregate has a partial");
        let value = match rebuilt.value() {
            Precision::Exact(value) | Precision::Inexact(value) => value,
            Precision::Absent => vortex_panic!("rebuilt bounded aggregate has no value"),
        };
        let partial_value = if partial.dtype().is_struct() {
            partial
                .as_struct()
                .field_by_idx(0)
                .vortex_expect("bounded max partial has a bound")
        } else {
            partial.clone()
        };
        let partial_bytes = scalar_payload_bytes(&partial_value);
        let value_bytes = scalar_payload_bytes(value);
        assert_eq!(partial_bytes.as_ptr(), value_bytes.as_ptr());
        let shared_stats = AggregateStats::new(vec![rebuilt.clone()]);
        let inexact_payload = match shared_stats.to_stats_set().get(stat) {
            Precision::Inexact(payload) => payload.clone(),
            Precision::Exact(_) => vortex_panic!("truncated bounded stat should be inexact"),
            Precision::Absent => vortex_panic!("bounded stat should have a value"),
        };
        let inexact_value = Scalar::try_new(value.dtype().clone(), Some(inexact_payload))?;
        assert_eq!(
            partial_bytes.as_ptr(),
            scalar_payload_bytes(&inexact_value).as_ptr()
        );

        let nullability = value.dtype().nullability();
        let separate_value = match value.value().vortex_expect("scalar payload is present") {
            ScalarValue::Utf8(payload) => Scalar::utf8(payload.as_str().to_owned(), nullability),
            ScalarValue::Binary(payload) => Scalar::binary(payload.as_ref().to_vec(), nullability),
            _ => vortex_panic!("test scalar must have a UTF-8 or binary payload"),
        };
        let shared = AggregateStats::new(vec![AggregateStat {
            aggregate_fn: rebuilt.aggregate_fn.clone(),
            partial: rebuilt.partial.clone(),
            value: Precision::inexact(inexact_value),
        }])
        .projected_retained_bytes(&mut StatisticsFootprint::default());
        let separate = AggregateStats::new(vec![AggregateStat {
            aggregate_fn: rebuilt.aggregate_fn.clone(),
            partial: rebuilt.partial.clone(),
            value: Precision::inexact(separate_value),
        }])
        .projected_retained_bytes(&mut StatisticsFootprint::default());

        assert_eq!(shared.saturating_add(value_bytes.len()), separate);
        Ok(())
    }

    #[test]
    fn test_scalar_payload_footprint_counts_max_view_length_independent_of_order() {
        let payload = b"shared payload";
        let shorter = &payload[..3];
        let longer = &payload[..];

        let mut shorter_first = ScalarPayloadFootprint::default();
        let shorter_first_bytes =
            shorter_first.add_buffer(shorter) + shorter_first.add_buffer(longer);
        let mut longer_first = ScalarPayloadFootprint::default();
        let longer_first_bytes = longer_first.add_buffer(longer) + longer_first.add_buffer(shorter);

        assert_eq!(shorter_first_bytes, longer.len());
        assert_eq!(longer_first_bytes, longer.len());
    }

    #[rstest]
    #[case::bounded_min_utf8(
        BoundedMin.bind(BoundedMinOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        }),
        DType::Utf8(Nullability::NonNullable),
        utf8_chunk(&["a payload longer than the bound"]),
    )]
    #[case::bounded_min_binary(
        BoundedMin.bind(BoundedMinOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        }),
        DType::Binary(Nullability::NonNullable),
        binary_chunk(&[b"a payload longer than the bound"]),
    )]
    #[case::bounded_max_utf8(
        BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        }),
        DType::Utf8(Nullability::NonNullable),
        utf8_chunk(&["a payload longer than the bound"]),
    )]
    #[case::bounded_max_binary(
        BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        }),
        DType::Binary(Nullability::NonNullable),
        binary_chunk(&[b"a payload longer than the bound"]),
    )]
    fn test_bounded_min_max_shared_scalar_payloads_are_counted_once(
        #[case] aggregate_fn: AggregateFnRef,
        #[case] dtype: DType,
        #[case] chunk: ArrayRef,
    ) -> VortexResult<()> {
        assert_shared_bounded_payload_is_counted_once(aggregate_fn, dtype, chunk)
    }

    #[test]
    fn test_scalar_value_projected_retained_bytes_counts_tuple_slots_and_payload() {
        let values = vec![Some(ScalarValue::Utf8("variable payload".into())), None];
        let expected = values
            .capacity()
            .saturating_mul(size_of::<Option<ScalarValue>>())
            .saturating_add("variable payload".len());
        let value = ScalarValue::Tuple(values);

        assert!(
            scalar_value_projected_retained_bytes(&value, &mut StatisticsFootprint::default(),)
                >= expected
        );
    }

    #[test]
    fn test_union_scalar_projected_retained_bytes_counts_boxed_child() -> VortexResult<()> {
        let name = "payload";
        let child = Scalar::utf8(name, Nullability::NonNullable);
        let variants = UnionVariants::new(["text"].into(), vec![child.dtype().clone()])?;
        let union = Scalar::union(variants, 0, child, Nullability::NonNullable)?;

        assert_eq!(
            scalar_projected_retained_bytes(&union, &mut StatisticsFootprint::default(),)
                - union.dtype().projected_retained_bytes(),
            size_of::<ScalarValue>() + name.len()
        );
        Ok(())
    }

    /// The footer can't tell an untruncated bound from a truncated one, so bounded min/max are
    /// inexact even when every value fits the bound.
    #[rstest]
    #[case::all_within_bound(&["short", "shorter"])]
    #[case::only_min_truncated(&["short", "a value longer than the bound"])]
    #[case::both_truncated(&["zz value past the bound", "aa value past the bound"])]
    fn bounded_varlen_min_max_are_inexact(
        #[values(
            DType::Utf8(Nullability::NonNullable),
            DType::Binary(Nullability::NonNullable)
        )]
        dtype: DType,
        #[case] values: &[&str],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let max_bytes = NonZeroUsize::new(8).vortex_expect("non-zero");
        let bounded = [
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            BoundedMin.bind(BoundedMinOptions { max_bytes }),
        ];
        let mut acc = StatsAccumulator::new(&dtype, Some(&bounded), &|_| true);
        for value in values {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                dtype.clone(),
                1,
                vortex_buffer::BufferAllocatorRef::statically_allocated(),
            );
            builder.append_value(value);
            acc.push_chunk(&builder.finish(), &mut ctx)?;
        }

        let stats = stats_set(&acc)?;
        assert!(matches!(stats.get(Stat::Max), Precision::Inexact(_)));
        assert!(matches!(stats.get(Stat::Min), Precision::Inexact(_)));
        Ok(())
    }

    #[test]
    fn default_aggregate_fns_uses_bounded_min_max_for_varlen() {
        let dtype = DType::Utf8(Nullability::NonNullable);
        let fns = default_aggregate_fns(&dtype);
        assert!(fns.iter().any(|f| f.is::<BoundedMax>()));
        assert!(fns.iter().any(|f| f.is::<BoundedMin>()));
        assert!(!fns.iter().any(|f| f.is::<Max>()));
        assert!(!fns.iter().any(|f| f.is::<Min>()));
    }

    #[test]
    fn default_aggregate_fns_uses_plain_min_max_for_fixed_width() {
        let fns = default_aggregate_fns(&i32_dtype());
        assert!(fns.iter().any(|f| f.is::<Max>()));
        assert!(fns.iter().any(|f| f.is::<Min>()));
        assert!(!fns.iter().any(|f| f.is::<BoundedMax>()));
        assert!(!fns.iter().any(|f| f.is::<BoundedMin>()));
    }

    #[test]
    fn disallowed_default_aggregates_are_not_accumulated() {
        let acc =
            StatsAccumulator::new(&i32_dtype(), None, &|f| !f.is::<UncompressedSizeInBytes>());
        assert!(
            !acc.aggregates
                .iter()
                .any(|(f, _)| f.is::<UncompressedSizeInBytes>())
        );
        assert!(acc.aggregates.iter().any(|(f, _)| f.is::<Max>()));
    }

    #[test]
    fn explicit_min_max_on_varlen_is_exact_and_untruncated() -> VortexResult<()> {
        // An explicit override applies literally: unlike the default, plain `Max`/`Min` on a
        // varlen dtype now computes the exact value with no byte-bound truncation.
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Utf8(Nullability::NonNullable);
        let mut builder = VarBinViewBuilder::with_capacity_in(
            dtype.clone(),
            2,
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        builder.append_value("a long value that would have been truncated before");
        builder.append_value("short");

        let mut acc =
            StatsAccumulator::new(&dtype, Some(&[agg(Stat::Max), agg(Stat::Min)]), &|_| true);
        acc.push_chunk(&builder.finish(), &mut ctx)?;

        let stats = stats_set(&acc)?;
        assert!(matches!(stats.get(Stat::Max), Precision::Exact(_)));
        assert!(matches!(stats.get(Stat::Min), Precision::Exact(_)));
        Ok(())
    }

    #[test]
    fn aggregates_persist_across_multiple_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = i32_dtype();
        let mut acc = StatsAccumulator::new(
            &dtype,
            Some(&[
                agg(Stat::Max),
                agg(Stat::Min),
                agg(Stat::Sum),
                agg(Stat::NullCount),
            ]),
            &|_| true,
        );

        acc.push_chunk(&buffer![0, 5, 2].into_array(), &mut ctx)?;
        acc.push_chunk(&buffer![7, 1, 3].into_array(), &mut ctx)?;
        acc.push_chunk(&buffer![-4, 9].into_array(), &mut ctx)?;

        let stats = stats_set(&acc)?;
        assert_eq!(
            stats.get(Stat::Max).as_exact(),
            Some(ScalarValue::from(9i32))
        );
        assert_eq!(
            stats.get(Stat::Min).as_exact(),
            Some(ScalarValue::from(-4i32))
        );
        assert_eq!(
            stats.get(Stat::Sum).as_exact(),
            Some(ScalarValue::from(23i64))
        );
        assert_eq!(
            stats.get(Stat::NullCount).as_exact(),
            Some(ScalarValue::from(0u64))
        );
        Ok(())
    }

    #[rstest]
    #[case::variant(DType::Variant(Nullability::Nullable))]
    #[case::variant_in_struct(DType::Struct(
        StructFields::new(["v"].into(), vec![DType::Variant(Nullability::Nullable)]),
        Nullability::NonNullable,
    ))]
    #[case::variant_in_list(DType::List(
        Arc::new(DType::Variant(Nullability::Nullable)),
        Nullability::Nullable,
    ))]
    fn variant_columns_record_no_file_statistics(#[case] dtype: DType) {
        let acc = StatsAccumulator::new(&dtype, None, &|_| true);
        assert!(acc.aggregates.is_empty());
    }

    fn i32_dtype() -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    #[test]
    fn postorder_layout_flat_struct() {
        let dtype = DType::struct_(
            [
                ("a", i32_dtype()),
                ("b", DType::Bool(Nullability::Nullable)),
            ],
            Nullability::NonNullable,
        );
        let layout = postorder_stats_layout(&dtype);
        assert_eq!(
            layout,
            vec![
                (FieldPath::from_name("a"), i32_dtype()),
                (
                    FieldPath::from_name("b"),
                    DType::Bool(Nullability::Nullable)
                ),
            ]
        );
    }

    #[test]
    fn postorder_layout_nested_nullable_struct_trails_children() {
        let inner = DType::struct_([("b", i32_dtype())], Nullability::Nullable);
        let dtype = DType::struct_([("a", inner.clone())], Nullability::NonNullable);

        let layout = postorder_stats_layout(&dtype);
        assert_eq!(
            layout,
            vec![
                (FieldPath::from_name("a").push("b"), i32_dtype()),
                (FieldPath::from_name("a"), inner),
            ]
        );
    }

    #[test]
    fn postorder_layout_non_nullable_nested_struct_has_no_own_entry() {
        let inner = DType::struct_([("b", i32_dtype())], Nullability::NonNullable);
        let dtype = DType::struct_([("a", inner)], Nullability::NonNullable);

        let layout = postorder_stats_layout(&dtype);
        assert_eq!(
            layout,
            vec![(FieldPath::from_name("a").push("b"), i32_dtype())]
        );
    }

    #[test]
    fn postorder_layout_nullable_root_struct_gets_trailing_root_entry() {
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::Nullable);

        let layout = postorder_stats_layout(&dtype);
        assert_eq!(
            layout,
            vec![
                (FieldPath::from_name("a"), i32_dtype()),
                (FieldPath::root(), dtype),
            ]
        );
    }

    #[test]
    fn postorder_layout_list_field_is_opaque_leaf() {
        let list_dtype = DType::list(i32_dtype(), Nullability::NonNullable);
        let dtype = DType::struct_([("a", list_dtype.clone())], Nullability::NonNullable);

        let layout = postorder_stats_layout(&dtype);
        assert_eq!(layout, vec![(FieldPath::from_name("a"), list_dtype)]);
    }

    #[test]
    fn postorder_layout_variant_field_is_skipped() {
        let dtype = DType::struct_(
            [
                ("a", i32_dtype()),
                ("v", DType::Variant(Nullability::NonNullable)),
            ],
            Nullability::NonNullable,
        );

        let layout = postorder_stats_layout(&dtype);
        assert_eq!(layout, vec![(FieldPath::from_name("a"), i32_dtype())]);
    }

    #[test]
    fn postorder_layout_three_level_nesting_with_mixed_nullability() {
        // root (nullable) -> a (non-nullable) -> b (nullable) -> c (leaf). Exercises composition
        // across more than one level, including a non-nullable struct sandwiched between two
        // nullable ones, which should get no entry of its own.
        let b_dtype = DType::struct_([("c", i32_dtype())], Nullability::Nullable);
        let a_dtype = DType::struct_([("b", b_dtype.clone())], Nullability::NonNullable);
        let root_dtype = DType::struct_([("a", a_dtype)], Nullability::Nullable);

        let layout = postorder_stats_layout(&root_dtype);
        assert_eq!(
            layout,
            vec![
                (FieldPath::from_name("a").push("b").push("c"), i32_dtype()),
                (FieldPath::from_name("a").push("b"), b_dtype),
                (FieldPath::root(), root_dtype),
            ]
        );
    }

    #[test]
    fn three_level_nested_struct_records_only_entries_without_nullable_ancestors()
    -> VortexResult<()> {
        // Same shape as `postorder_layout_three_level_nesting_with_mixed_nullability`, but
        // exercises actual accumulation. The root is nullable, so every entry beneath it is left
        // empty; only the root's own null-count entry is recorded.
        let mut ctx = SESSION.create_execution_ctx();

        let leaf_c = buffer![10i32, 20, 30].into_array();
        let b_validity = Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        let struct_b =
            StructArray::new(FieldNames::from(["c"]), [leaf_c], 3, b_validity).into_array();
        let struct_a = StructArray::new(
            FieldNames::from(["b"]),
            [struct_b],
            3,
            Validity::NonNullable,
        )
        .into_array();
        let root_validity = Validity::Array(BoolArray::from_iter([true, true, false]).into_array());
        let root =
            StructArray::new(FieldNames::from(["a"]), [struct_a], 3, root_validity).into_array();

        let requested = [agg(Stat::NullCount), agg(Stat::Min), agg(Stat::Max)];
        let mut node = StatsNode::build(root.dtype(), Some(&requested), None, &|_| true);
        node.push_chunk(&root, &mut ctx)?;

        let stats_sets = node_stats_sets(&node)?;

        // Post-order: `a.b.c`, then `a.b`'s null-count entry, then the root's.
        assert_eq!(stats_sets.len(), 3);
        assert!(stats_sets[0].is_empty());
        assert!(stats_sets[1].is_empty());
        assert_eq!(
            stats_sets[2].get(Stat::NullCount).as_exact(),
            Some(ScalarValue::from(1u64))
        );
        Ok(())
    }

    #[test]
    fn children_of_nullable_struct_are_unrecorded() -> VortexResult<()> {
        // https://github.com/vortex-data/vortex/issues/9205
        let mut ctx = SESSION.create_execution_ctx();

        let a = buffer![1i32, 999, 3].into_array();
        let s_validity = Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        let s = StructArray::new(FieldNames::from(["a"]), [a], 3, s_validity).into_array();
        let root =
            StructArray::new(FieldNames::from(["s"]), [s], 3, Validity::NonNullable).into_array();

        let requested = [agg(Stat::NullCount), agg(Stat::Min), agg(Stat::Max)];
        let mut node = StatsNode::build(root.dtype(), Some(&requested), None, &|_| true);
        node.push_chunk(&root, &mut ctx)?;

        let mut aggregates = Vec::new();
        node.collect_aggregate_stats(&|_| true, &mut aggregates)?;

        // `s.a`, then `s`'s own null-count entry.
        assert_eq!(aggregates.len(), 2);
        assert!(aggregates[0].is_empty());
        assert_eq!(
            aggregates[1].get(&agg(Stat::NullCount)),
            Precision::exact(Scalar::from(1u64))
        );
        Ok(())
    }

    #[test]
    fn nullable_children_of_non_nullable_struct_are_recorded() -> VortexResult<()> {
        // `s` is non-nullable, so `s.a`'s own validity is its full logical validity.
        let mut ctx = SESSION.create_execution_ctx();

        let a = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array();
        let s =
            StructArray::new(FieldNames::from(["a"]), [a], 3, Validity::NonNullable).into_array();
        let root =
            StructArray::new(FieldNames::from(["s"]), [s], 3, Validity::NonNullable).into_array();

        let requested = [agg(Stat::NullCount), agg(Stat::Max)];
        let mut node = StatsNode::build(root.dtype(), Some(&requested), None, &|_| true);
        node.push_chunk(&root, &mut ctx)?;

        let stats_sets = node_stats_sets(&node)?;
        assert_eq!(stats_sets.len(), 1);
        assert_eq!(
            stats_sets[0].get(Stat::NullCount).as_exact(),
            Some(ScalarValue::from(1u64))
        );
        assert_eq!(
            stats_sets[0].get(Stat::Max).as_exact(),
            Some(ScalarValue::from(3i32))
        );
        Ok(())
    }

    #[test]
    fn nested_nullable_struct_accumulates_its_own_null_count() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let b = buffer![1i32, 2, 3].into_array();
        let inner_validity =
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        let inner = StructArray::new(FieldNames::from(["b"]), [b], 3, inner_validity).into_array();
        let outer = StructArray::new(FieldNames::from(["a"]), [inner], 3, Validity::NonNullable)
            .into_array();

        let requested = [agg(Stat::NullCount), agg(Stat::Min), agg(Stat::Max)];
        let mut node = StatsNode::build(outer.dtype(), Some(&requested), None, &|_| true);
        node.push_chunk(&outer, &mut ctx)?;

        let stats_sets = node_stats_sets(&node)?;

        // `a.b`'s stats come first (post-order), then `a`'s own null-count entry.
        assert_eq!(stats_sets.len(), 2);
        assert_eq!(
            stats_sets[1].get(Stat::NullCount).as_exact(),
            Some(ScalarValue::Primitive(PValue::U64(1)))
        );
        Ok(())
    }

    #[test]
    fn legacy_aggregate_stats_cover_only_top_level_fields() -> VortexResult<()> {
        // The legacy accumulation must have exactly one entry per top-level field, built against
        // that field's own dtype without recursing into it, even though it's a nested struct.
        let mut exec_ctx = SESSION.create_execution_ctx();
        let inner_dtype = DType::struct_([("b", i32_dtype())], Nullability::Nullable);
        let dtype = DType::struct_([("a", inner_dtype)], Nullability::NonNullable);

        let acc = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new().with_default(vec![
                agg(Stat::NullCount),
                agg(Stat::Min),
                agg(Stat::Max),
            ]),
            true,
            true,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;

        let b = buffer![1i32, 2, 3].into_array();
        let inner_validity =
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        let inner = StructArray::new(FieldNames::from(["b"]), [b], 3, inner_validity).into_array();
        let outer = StructArray::new(FieldNames::from(["a"]), [inner], 3, Validity::NonNullable)
            .into_array();

        push(&acc, &outer, &mut exec_ctx)?;

        let legacy = acc.legacy_aggregate_stats()?;
        assert_eq!(legacy.len(), 1);
        assert_eq!(
            legacy[0].get(&agg(Stat::NullCount)),
            Precision::exact(Scalar::from(1u64))
        );
        assert!(legacy[0].get(&agg(Stat::Min)).is_absent());
        assert!(legacy[0].get(&agg(Stat::Max)).is_absent());
        Ok(())
    }

    #[test]
    fn legacy_aggregate_stats_record_non_nullable_struct_field() -> VortexResult<()> {
        // The nested layout has no entry for a non-nullable struct's own stats, but the legacy
        // layout still records them for a top-level field.
        let mut exec_ctx = SESSION.create_execution_ctx();
        let inner_dtype = DType::struct_([("b", i32_dtype())], Nullability::NonNullable);
        let dtype = DType::struct_([("a", inner_dtype)], Nullability::NonNullable);

        let acc = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new().with_default(vec![agg(Stat::NullCount)]),
            true,
            true,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;

        let b = buffer![1i32, 2, 3].into_array();
        let inner =
            StructArray::new(FieldNames::from(["b"]), [b], 3, Validity::NonNullable).into_array();
        let outer = StructArray::new(FieldNames::from(["a"]), [inner], 3, Validity::NonNullable)
            .into_array();

        push(&acc, &outer, &mut exec_ctx)?;

        let legacy = acc.legacy_aggregate_stats()?;
        assert_eq!(legacy.len(), 1);
        assert_eq!(
            legacy[0].get(&agg(Stat::NullCount)),
            Precision::exact(Scalar::from(0u64))
        );
        // Only `a.b` has a nested entry.
        assert_eq!(acc.aggregate_stats()?.len(), 1);
        Ok(())
    }

    #[test]
    fn legacy_aggregate_stats_of_nullable_root_are_unrecorded() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::Nullable);

        let acc = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new().with_default(vec![agg(Stat::NullCount), agg(Stat::Max)]),
            true,
            true,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;

        let a = buffer![1i32, 999, 3].into_array();
        let validity = Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
        let root = StructArray::new(FieldNames::from(["a"]), [a], 3, validity).into_array();

        push(&acc, &root, &mut exec_ctx)?;

        let legacy = acc.legacy_aggregate_stats()?;
        assert_eq!(legacy.len(), 1);
        assert!(legacy[0].is_empty());
        Ok(())
    }

    #[rstest]
    #[case(DType::struct_([("a", i32_dtype()), ("b", i32_dtype())], Nullability::NonNullable), StructArray::new(FieldNames::from(["a", "b"]), [buffer![1i32, 2, 3].into_array(), buffer![4i32, 5, 6].into_array()], 3, Validity::NonNullable).into_array(), 2)]
    #[case(i32_dtype(), buffer![1i32, 2, 3].into_array(), 1)]
    fn write_legacy_stats_false_keeps_one_empty_entry_per_top_level_field(
        #[case] dtype: DType,
        #[case] chunk: ArrayRef,
        #[case] top_level_fields: usize,
    ) -> VortexResult<()> {
        // Readers that predate nested stats reject a legacy layout without one entry per
        // top-level field, so excluding legacy stats keeps the entries and records nothing.
        let mut exec_ctx = SESSION.create_execution_ctx();
        let acc = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new().with_default(vec![agg(Stat::Min), agg(Stat::Max)]),
            true,
            false,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;

        push(&acc, &chunk, &mut exec_ctx)?;

        let legacy = acc.legacy_aggregate_stats()?;
        assert_eq!(legacy.len(), top_level_fields);
        assert!(legacy.iter().all(AggregateStats::is_empty));
        Ok(())
    }

    #[rstest]
    #[case::flat(
        DType::struct_([("a", i32_dtype())], Nullability::NonNullable),
        StructArray::new(FieldNames::from(["a"]), [buffer![1i32, 2, 3].into_array()], 3, Validity::NonNullable).into_array(),
    )]
    #[case::nested_struct(
        DType::struct_([("a", DType::struct_([("b", i32_dtype())], Nullability::NonNullable))], Nullability::NonNullable),
        StructArray::new(FieldNames::from(["a"]), [StructArray::new(FieldNames::from(["b"]), [buffer![1i32, 2, 3].into_array()], 3, Validity::NonNullable).into_array()], 3, Validity::NonNullable).into_array(),
    )]
    #[case::nullable_nested_struct(
        DType::struct_([("a", DType::struct_([("b", i32_dtype())], Nullability::Nullable))], Nullability::NonNullable),
        StructArray::new(FieldNames::from(["a"]), [StructArray::new(FieldNames::from(["b"]), [buffer![1i32, 2, 3].into_array()], 3, Validity::Array(BoolArray::from_iter([true, false, true]).into_array())).into_array()], 3, Validity::NonNullable).into_array(),
    )]
    #[case::nullable_root(
        DType::struct_([("a", i32_dtype())], Nullability::Nullable),
        StructArray::new(FieldNames::from(["a"]), [buffer![1i32, 2, 3].into_array()], 3, Validity::Array(BoolArray::from_iter([true, false, true]).into_array())).into_array(),
    )]
    #[case::non_struct(i32_dtype(), buffer![1i32, 2, 3].into_array())]
    fn write_nested_stats_false_keeps_legacy_stats(
        #[case] dtype: DType,
        #[case] chunk: ArrayRef,
    ) -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let stats = FileStatsSelection::new().with_default(vec![
            agg(Stat::NullCount),
            agg(Stat::Min),
            agg(Stat::Max),
        ]);
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let both = FileStatsAccumulator::try_new(&dtype, stats.clone(), true, true, &ctx)?;
        let legacy_only = FileStatsAccumulator::try_new(&dtype, stats, false, true, &ctx)?;

        push(&both, &chunk, &mut exec_ctx)?;
        push(&legacy_only, &chunk, &mut exec_ctx)?;

        assert_eq!(
            format!("{:?}", legacy_only.legacy_aggregate_stats()?),
            format!("{:?}", both.legacy_aggregate_stats()?)
        );
        assert!(legacy_only.aggregate_stats().is_err());
        Ok(())
    }

    fn utf8_chunk(values: &[&str]) -> ArrayRef {
        let dtype = DType::Utf8(Nullability::NonNullable);
        let mut builder = VarBinViewBuilder::with_capacity_in(
            dtype,
            values.len(),
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        for value in values {
            builder.append_value(value);
        }
        builder.finish()
    }

    #[test]
    fn bounded_max_partial_round_trips() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Utf8(Nullability::NonNullable);
        let max = BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(8).vortex_expect("non-zero"),
        });
        let mut acc = StatsAccumulator::new(&dtype, Some(std::slice::from_ref(&max)), &|_| true);
        acc.push_chunk(
            &utf8_chunk(&["short", "a value longer than the bound"]),
            &mut ctx,
        )?;

        let aggregates = acc.aggregate_stats(|_| true)?;
        let [recorded] = aggregates.iter().collect::<Vec<_>>()[..] else {
            vortex_panic!("expected one recorded aggregate");
        };
        assert!(recorded.aggregate_fn().is::<BoundedMax>());
        let partial = recorded
            .partial()
            .vortex_expect("accumulated aggregates have a partial");
        let rebuilt = AggregateStat::try_from_partial(
            recorded.aggregate_fn().clone(),
            partial.clone(),
            &dtype,
        )?;
        assert_eq!(rebuilt.value(), recorded.value());
        Ok(())
    }

    #[test]
    fn get_prefers_an_exact_aggregate_and_skips_nulls() -> VortexResult<()> {
        let max_bytes = NonZeroUsize::new(8).vortex_expect("non-zero");
        let requested = Max.bind(NumericalAggregateOpts::skip_nans());
        let bound = Scalar::utf8("b", Nullability::Nullable);
        let max = Scalar::utf8("a", Nullability::Nullable);
        let bounded = AggregateStat::from_value(
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            Precision::exact(bound.clone()),
        );

        let only_bounded = AggregateStats::new(vec![bounded.clone()]);
        assert_eq!(only_bounded.get(&requested), Precision::inexact(bound));

        let both = AggregateStats::new(vec![
            bounded,
            AggregateStat::from_value(requested.clone(), Precision::exact(max.clone())),
        ]);
        assert_eq!(both.get(&requested), Precision::exact(max));

        let null = AggregateStats::new(vec![AggregateStat::from_value(
            requested.clone(),
            Precision::exact(Scalar::null(DType::Utf8(Nullability::Nullable))),
        )]);
        assert!(null.get(&requested).is_absent());
        Ok(())
    }

    #[rstest]
    #[case::allowed(true)]
    #[case::forbidden(false)]
    fn default_uncompressed_size_follows_ctx(#[case] allowed: bool) -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::NonNullable);
        let mut aggregates = HashSet::from_iter([Min.id(), Max.id(), NullCount.id()]);
        if allowed {
            aggregates.insert(UncompressedSizeInBytes.id());
        }
        let ctx =
            LayoutWriterContext::new(ArrayContext::empty()).with_allowed_aggregates(aggregates);
        let acc =
            FileStatsAccumulator::try_new(&dtype, FileStatsSelection::new(), true, true, &ctx)?;
        for values in [buffer![1i32, 2, 3], buffer![4i32, 5]] {
            let len = values.len();
            let chunk = StructArray::new(
                FieldNames::from(["a"]),
                [values.into_array()],
                len,
                Validity::NonNullable,
            )
            .into_array();
            push(&acc, &chunk, &mut exec_ctx)?;
        }

        // Five i32 values, which both layouts record only if the editions allow it.
        let size = agg(Stat::UncompressedSizeInBytes);
        let expected = if allowed {
            Precision::exact(ScalarValue::from(20u64))
        } else {
            Precision::Absent
        };
        assert_eq!(
            acc.legacy_aggregate_stats()?[0]
                .get(&size)
                .and_then(Scalar::into_value),
            expected
        );
        assert_eq!(
            acc.aggregate_stats()?[0]
                .get(&size)
                .and_then(Scalar::into_value),
            expected
        );
        Ok(())
    }

    #[test]
    fn forbidden_aggregates_are_gated() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::NonNullable);
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_aggregates(HashSet::from_iter([Min.id(), Max.id(), NanCount.id()]));

        // An explicitly requested aggregate the context forbids fails the write.
        let error = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new().with_default(vec![agg(Stat::Sum)]),
            true,
            true,
            &ctx,
        )
        .err()
        .vortex_expect("Sum is not permitted");
        assert!(error.to_string().contains("not permitted by ctx"));

        // The defaults leave a forbidden aggregate out of both the nested and the legacy stats.
        let acc =
            FileStatsAccumulator::try_new(&dtype, FileStatsSelection::new(), true, true, &ctx)?;
        let chunk = StructArray::new(
            FieldNames::from(["a"]),
            [buffer![1i32, 2, 3].into_array()],
            3,
            Validity::NonNullable,
        )
        .into_array();
        push(&acc, &chunk, &mut exec_ctx)?;

        let aggregates = acc.aggregate_stats()?;
        assert!(
            aggregates[0]
                .iter()
                .any(|stat| stat.aggregate_fn().is::<Max>())
        );
        assert!(
            !aggregates[0]
                .iter()
                .any(|stat| stat.aggregate_fn().is::<NullCount>())
        );
        assert_eq!(
            acc.legacy_aggregate_stats()?[0]
                .get(&agg(Stat::NullCount))
                .and_then(Scalar::into_value),
            Precision::Absent
        );
        Ok(())
    }

    #[test]
    fn defaults_do_not_record_sum() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::NonNullable);
        let acc = FileStatsAccumulator::try_new(
            &dtype,
            FileStatsSelection::new(),
            true,
            true,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;
        let chunk = StructArray::new(
            FieldNames::from(["a"]),
            [buffer![1i32, 2, 3].into_array()],
            3,
            Validity::NonNullable,
        )
        .into_array();
        push(&acc, &chunk, &mut exec_ctx)?;

        let sum = agg(Stat::Sum);
        assert!(acc.aggregate_stats()?[0].get(&sum).is_absent());
        assert!(acc.legacy_aggregate_stats()?[0].get(&sum).is_absent());
        Ok(())
    }

    #[rstest]
    #[case::one_chunk_overflows(vec![vec![Some(i64::MAX), Some(1)], vec![Some(2)]], None)]
    #[case::all_chunks_overflow(vec![vec![Some(i64::MAX), Some(1)]; 2], None)]
    #[case::total_overflows(vec![vec![Some(i64::MAX)], vec![Some(1)]], None)]
    #[case::nullable_values(vec![vec![None, Some(3)], vec![Some(4), None]], Some(7))]
    #[case::all_null_chunk(vec![vec![None], vec![Some(5)]], Some(5))]
    fn combines_chunk_sums(
        #[case] chunks: Vec<Vec<Option<i64>>>,
        #[case] expected: Option<i64>,
    ) -> VortexResult<()> {
        // An overflowing chunk saturates the sum's partial state, which stays saturated when
        // merged with later chunks, so the file sum is absent rather than the sum of the chunks
        // that didn't overflow.
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let sum = agg(Stat::Sum);
        let mut acc = StatsAccumulator::new(&dtype, Some(std::slice::from_ref(&sum)), &|_| true);
        for chunk in chunks {
            acc.push_chunk(
                &PrimitiveArray::from_option_iter(chunk).into_array(),
                &mut ctx,
            )?;
        }

        assert_eq!(
            acc.aggregate_stats(|_| true)?.get(&sum),
            expected.map_or(Precision::Absent, |sum| Precision::exact(Scalar::from(sum)))
        );
        Ok(())
    }

    fn recorded(stats: &AggregateStats) -> Vec<AggregateFnRef> {
        stats
            .iter()
            .map(|stat| stat.aggregate_fn().clone())
            .collect()
    }

    #[test]
    fn field_overrides_replace_the_default_beneath_their_path() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        let s_dtype = DType::struct_(
            [("c", i32_dtype()), ("d", i32_dtype())],
            Nullability::NonNullable,
        );
        let dtype = DType::struct_(
            [("a", i32_dtype()), ("b", i32_dtype()), ("s", s_dtype)],
            Nullability::NonNullable,
        );
        let selection = FileStatsSelection::new()
            .with_default(vec![agg(Stat::NullCount)])
            .with_field(
                FieldPath::from_name("a"),
                vec![agg(Stat::Min), agg(Stat::Max)],
            )
            .with_field(FieldPath::from_name("s"), vec![agg(Stat::Max)])
            .with_field(
                FieldPath::from_iter([Field::from("s"), Field::from("d")]),
                vec![],
            );
        let acc = FileStatsAccumulator::try_new(
            &dtype,
            selection,
            true,
            true,
            &LayoutWriterContext::new(ArrayContext::empty()),
        )?;

        let column = || buffer![1i32, 2, 3].into_array();
        let s = StructArray::new(
            FieldNames::from(["c", "d"]),
            [column(), column()],
            3,
            Validity::NonNullable,
        )
        .into_array();
        let chunk = StructArray::new(
            FieldNames::from(["a", "b", "s"]),
            [column(), column(), s],
            3,
            Validity::NonNullable,
        )
        .into_array();
        push(&acc, &chunk, &mut exec_ctx)?;

        // Entries are `a`, `b`, `s.c`, `s.d` in post-order.
        let aggregates = acc.aggregate_stats()?;
        assert_eq!(aggregates.len(), 4);
        assert_eq!(recorded(&aggregates[0]), [agg(Stat::Min), agg(Stat::Max)]);
        assert_eq!(recorded(&aggregates[1]), [agg(Stat::NullCount)]);
        assert_eq!(recorded(&aggregates[2]), [agg(Stat::Max)]);
        assert!(aggregates[3].is_empty());

        let legacy = acc.legacy_aggregate_stats()?;
        assert_eq!(recorded(&legacy[0]), [agg(Stat::Min), agg(Stat::Max)]);
        assert_eq!(recorded(&legacy[1]), [agg(Stat::NullCount)]);
        Ok(())
    }

    #[rstest]
    #[case::missing_field(FieldPath::from_name("missing"))]
    #[case::through_a_leaf(FieldPath::from_iter([Field::from("a"), Field::from("b")]))]
    #[case::element_type(FieldPath::from(Field::ElementType))]
    fn field_overrides_must_name_a_struct_field(#[case] path: FieldPath) {
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::NonNullable);
        let selection = FileStatsSelection::new().with_field(path, vec![agg(Stat::Min)]);
        assert!(
            FileStatsAccumulator::try_new(
                &dtype,
                selection,
                true,
                true,
                &LayoutWriterContext::new(ArrayContext::empty()),
            )
            .is_err()
        );
    }

    #[test]
    fn forbidden_field_override_aggregates_fail() {
        let dtype = DType::struct_([("a", i32_dtype())], Nullability::NonNullable);
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_aggregates(HashSet::from_iter([Min.id(), Max.id()]));
        let selection =
            FileStatsSelection::new().with_field(FieldPath::from_name("a"), vec![agg(Stat::Sum)]);
        let error = FileStatsAccumulator::try_new(&dtype, selection, true, true, &ctx)
            .err()
            .vortex_expect("Sum is not permitted");
        assert!(error.to_string().contains("not permitted by ctx"));
    }

    #[rstest]
    #[case::default_only(FileStatsSelection::new().with_default(vec![]), true)]
    #[case::unset_default(FileStatsSelection::new(), false)]
    #[case::empty_override(
        FileStatsSelection::new()
            .with_default(vec![])
            .with_field(FieldPath::from_name("a"), vec![]),
        true
    )]
    #[case::non_empty_override(
        FileStatsSelection::new()
            .with_default(vec![])
            .with_field(FieldPath::from_name("a"), vec![agg(Stat::Min)]),
        false
    )]
    fn selection_is_empty(#[case] selection: FileStatsSelection, #[case] expected: bool) {
        assert_eq!(selection.is_empty(), expected);
    }
}
