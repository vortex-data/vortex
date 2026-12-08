//! Write-time assembly for zoned layouts.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use itertools::Itertools;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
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
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldPath;
use vortex_array::validity::Validity;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::layouts::zoned::AggregateStatsAccumulator;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::builder::rollup_aggregate_from_zone_table;
use crate::layouts::zoned::legacy_stats::LegacyStatsStrategy;
use crate::layouts::zoned::plugin::zoned_v2_id;
use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
use crate::layouts::zoned::schema::zone_map_state_dtype;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// The number of rows in each zone of a default zone map.
const DEFAULT_ZONE_LEN: NonZeroU32 = NonZeroU32::new(8192).unwrap();

/// Chooses the zone maps of a column from its dtype.
type ZoneMapChooser = dyn Fn(&DType) -> Vec<ZoneMapOptions> + Send + Sync;

/// Configuration for building zoned layouts: the zone maps written for each column.
///
/// A column gets the zone maps set for its field path with
/// [`Self::override_zone_maps_for_field`], or else those chosen from its dtype. By default the
/// dtype chooses [`default_zone_maps`]. An empty list writes no zone map.
///
/// Every aggregate of a chosen zone map is stored. A write fails for a column whose dtype an
/// aggregate has no state for: no aggregate is left out silently.
///
/// A column with several zone maps is written as `vortex.zoned.v2`, and the write fails if it
/// does not permit that layout. The zone lengths are independent of each other. A reader reads
/// the tables a filter can use together, evaluates the zone maps in the order they are listed,
/// and stops once every row is pruned, so put the cheapest to evaluate first.
///
/// The input chunks need not line up with the zones: the writer cuts each chunk at the zone
/// boundaries and merges the partials of zones that span chunks.
///
/// When the write permits only the legacy `vortex.stats` layout, a column has at most one zone
/// map, and the writer takes only its zone length, since that layout stores a fixed set of
/// statistics. It writes one zone per input chunk, so its input must be partitioned into
/// non-empty chunks of the zone length, with at most one final partial chunk, and writing fails
/// if a chunk violates these bounds.
///
/// ```
/// use std::num::NonZeroU32;
///
/// use vortex_array::aggregate_fn::AggregateFnVTableExt;
/// use vortex_array::aggregate_fn::NumericalAggregateOpts;
/// use vortex_array::aggregate_fn::fns::max::Max;
/// use vortex_array::dtype::DType;
/// use vortex_array::dtype::FieldPath;
/// use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
/// use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
///
/// let zone_len = NonZeroU32::new(65_536).unwrap();
/// let max_only = ZoneMapOptions::new(zone_len, [Max.bind(NumericalAggregateOpts::skip_nans())]);
/// let options = ZonedLayoutOptions::default()
///     // No zone maps for binary columns.
///     .override_zone_maps_for_type(DType::is_binary, [])
///     // One coarse zone map holding only the max for the column `id`.
///     .override_zone_maps_for_field(FieldPath::from_name("id"), [max_only]);
/// ```
#[derive(Clone)]
pub struct ZonedLayoutOptions {
    /// The zone maps of a column that `field_overrides` does not cover.
    type_zone_maps: Arc<ZoneMapChooser>,
    /// The zone maps of the column at exactly a path, whatever its dtype.
    field_overrides: HashMap<FieldPath, Vec<ZoneMapOptions>>,
    /// Number of chunks to compute aggregate partials in parallel.
    concurrency: NonZeroUsize,
}

impl Default for ZonedLayoutOptions {
    /// [`default_zone_maps`] with 8,192-row zones for every column.
    fn default() -> Self {
        Self::with_zone_len(DEFAULT_ZONE_LEN)
    }
}

impl Debug for ZonedLayoutOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZonedLayoutOptions")
            .field("field_overrides", &self.field_overrides)
            .field("concurrency", &self.concurrency)
            .finish_non_exhaustive()
    }
}

impl ZonedLayoutOptions {
    /// [`default_zone_maps`] with `zone_len`-row zones for every column.
    pub fn with_zone_len(zone_len: NonZeroU32) -> Self {
        Self {
            type_zone_maps: Arc::new(move |dtype| default_zone_maps(dtype, zone_len)),
            field_overrides: HashMap::new(),
            concurrency: NonZeroUsize::new(get_available_parallelism().unwrap_or(1))
                .unwrap_or(NonZeroUsize::MIN),
        }
    }

    /// Write `zone_maps` for the columns whose dtype satisfies `matches`, and leave the zone
    /// maps of every other dtype as they are. An empty list writes no zone map.
    ///
    /// Every matching dtype gets the same zone maps, so each aggregate must have a state for
    /// each of them. Use [`Self::override_type_zone_maps_with`] to choose zone maps that depend
    /// on the dtype.
    ///
    /// A later override takes precedence over an earlier one that matches the same dtype.
    pub fn override_zone_maps_for_type(
        mut self,
        matches: impl Fn(&DType) -> bool + Send + Sync + 'static,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        let zone_maps = zone_maps.into_iter().collect::<Vec<_>>();
        let otherwise = self.type_zone_maps;
        self.type_zone_maps = Arc::new(move |dtype| {
            if matches(dtype) {
                zone_maps.clone()
            } else {
                otherwise(dtype)
            }
        });
        self
    }

    /// Choose the zone maps of each column from its dtype with `choose`, replacing
    /// [`default_zone_maps`] and every earlier override by dtype.
    ///
    /// `choose` can call [`default_zone_maps`] to keep the default for the dtypes it does not
    /// change.
    pub fn override_type_zone_maps_with(
        mut self,
        choose: impl Fn(&DType) -> Vec<ZoneMapOptions> + Send + Sync + 'static,
    ) -> Self {
        self.type_zone_maps = Arc::new(choose);
        self
    }

    /// Write `zone_maps` for the column at exactly `field_path`, whatever its dtype. An empty
    /// list writes no zone map.
    ///
    /// A path does not apply to the columns nested under it: a zone length counts the rows of
    /// the column it is set for. A struct has no zone maps of its own, so a path to a struct
    /// matches nothing.
    ///
    /// **Note**: only struct fields extend the path for now, so the elements and offsets of a
    /// list column are written under the list's own path and take its override.
    pub fn override_zone_maps_for_field(
        mut self,
        field_path: impl Into<FieldPath>,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        let zone_maps = zone_maps.into_iter().collect();
        self.field_overrides.insert(field_path.into(), zone_maps);
        self
    }

    /// Prepend a whole-column (single-zone) file-statistics zone map before each column's existing
    /// zone maps, enabling O(1) whole-file pruning and expression statistics through
    /// `vortex.zoned.v2`.
    ///
    /// Shared aggregates (such as `min`, `max`, `null_count`, and `nan_count`) are rolled up from
    /// any finer zone map on the same column rather than computed twice over the input chunks.
    pub fn with_file_stats(mut self) -> Self {
        let inner = self.type_zone_maps;
        self.type_zone_maps = Arc::new(move |dtype| {
            let mut maps = inner(dtype);
            if let Some(whole) = default_file_stats_zone_map(dtype) {
                maps.insert(0, whole);
            }
            maps
        });
        self
    }

    /// Set the number of chunks whose aggregate partials are computed in parallel.
    pub fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// The zone maps of the `dtype` column at `field_path`: its field override, or else those
    /// chosen from its dtype.
    fn zone_maps(&self, field_path: &FieldPath, dtype: &DType) -> Vec<ZoneMapOptions> {
        match self.field_overrides.get(field_path) {
            Some(zone_maps) => zone_maps.clone(),
            None => (self.type_zone_maps)(dtype),
        }
    }
}

/// One zone map: a table holding one row of aggregate partials per zone.
#[derive(Clone, Debug)]
pub struct ZoneMapOptions {
    /// The number of rows in each zone (`None` for a single whole-column zone). Only the final
    /// zone may be shorter.
    zone_len: Option<NonZeroU32>,
    /// The aggregate partials to store for each zone.
    aggregates: Arc<[AggregateFnRef]>,
}

impl ZoneMapOptions {
    /// A zone map of `zone_len`-row zones holding exactly `aggregates`.
    pub fn new(zone_len: NonZeroU32, aggregates: impl Into<Arc<[AggregateFnRef]>>) -> Self {
        Self {
            zone_len: Some(zone_len),
            aggregates: aggregates.into(),
        }
    }

    /// A single-zone map summarizing the entire column with `aggregates`.
    pub fn whole_column(aggregates: impl Into<Arc<[AggregateFnRef]>>) -> Self {
        Self {
            zone_len: None,
            aggregates: aggregates.into(),
        }
    }

    /// Store `aggregate` after the aggregates this zone map already holds.
    pub fn with_aggregate(mut self, aggregate: AggregateFnRef) -> Self {
        self.aggregates = self.aggregates.iter().cloned().chain([aggregate]).collect();
        self
    }

    /// The number of rows in each zone, or `None` for a whole-column zone map.
    pub fn zone_len(&self) -> Option<NonZeroU32> {
        self.zone_len
    }

    /// Whether this zone map summarizes the entire column in a single zone.
    pub fn is_whole_column(&self) -> bool {
        self.zone_len.is_none()
    }

    /// The aggregate partials stored for each zone.
    pub fn aggregates(&self) -> &[AggregateFnRef] {
        &self.aggregates
    }
}

/// The default whole-column (single-zone) file-statistics zone map for `dtype`, or `None` if no
/// default aggregate has a zone-map state for `dtype`.
pub fn default_file_stats_zone_map(dtype: &DType) -> Option<ZoneMapOptions> {
    let aggregates = default_zoned_aggregate_fns(dtype)
        .iter()
        .filter(|aggregate_fn| zone_map_state_dtype(dtype, aggregate_fn).is_some())
        .cloned()
        .collect::<Vec<_>>();
    if aggregates.is_empty() {
        return None;
    }
    Some(ZoneMapOptions::whole_column(aggregates))
}

/// The zone maps that a column of `dtype` gets when nothing overrides them: one zone map of
/// `zone_len`-row zones holding the pruning aggregates that have a state for `dtype`.
///
/// These are a null count, a NaN count for floating point columns, and a min and max, which are
/// truncated for `Utf8` and `Binary` columns. A dtype that none of them has a state for gets no
/// zone map.
pub fn default_zone_maps(dtype: &DType, zone_len: NonZeroU32) -> Vec<ZoneMapOptions> {
    let aggregates = default_zoned_aggregate_fns(dtype)
        .iter()
        .filter(|aggregate_fn| zone_map_state_dtype(dtype, aggregate_fn).is_some())
        .cloned()
        .collect::<Vec<_>>();
    if aggregates.is_empty() {
        return Vec::new();
    }
    vec![ZoneMapOptions::new(zone_len, aggregates)]
}

/// Writes a data child plus an auxiliary per-zone stats child for each zone map, choosing the
/// zone maps of each column by its field path and dtype.
pub struct ZonedStrategy {
    child: Arc<dyn LayoutStrategy>,
    stats: Arc<dyn LayoutStrategy>,
    options: ZonedLayoutOptions,
}

impl ZonedStrategy {
    /// Create a writer that emits a data child plus an auxiliary per-zone stats child.
    pub fn new<Child: LayoutStrategy, Stats: LayoutStrategy>(
        child: Child,
        stats: Stats,
        options: ZonedLayoutOptions,
    ) -> Self {
        Self {
            child: Arc::new(child),
            stats: Arc::new(stats),
            options,
        }
    }
}

#[async_trait]
impl LayoutStrategy for ZonedStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let chosen = self.options.zone_maps(ctx.field_path(), stream.dtype());
        if chosen.is_empty() {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }
        // Fields of a nullable struct are written unmasked, so every aggregate over them sees
        // values the logical column does not contain: counts come out wrong and min/max come out
        // wider than the truth. Zone maps hold exact values only, so until the aggregates are
        // computed over the masked values no zone map is written for such a field.
        //
        // TODO(joe): write zone maps for fields under a nullable struct. The struct validity has
        //  to travel with each chunk, since repartitioning below the struct writer re-chunks the
        //  stream, and the aggregates then run over `chunk.mask(validity)` while the data child
        //  still receives the unmasked chunk.
        if ctx.has_nullable_ancestor() {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        // Readers before `vortex.zoned` only know the legacy `vortex.stats` layout. If the write
        // does not permit either layout, the column gets no zone map.
        if !ctx.allows_layout(&Zoned.id()) {
            if ctx.allows_layout(&LegacyStats.id()) {
                // The legacy layout holds one zone table.
                let [chosen] = chosen.as_slice() else {
                    vortex_bail!(
                        "{} zone maps for one column cannot be written as legacy vortex.stats",
                        chosen.len()
                    );
                };
                let Some(zone_len) = chosen.zone_len else {
                    vortex_bail!(
                        "whole-column zone maps cannot be written as legacy vortex.stats"
                    );
                };
                let legacy = LegacyStatsStrategy::new(
                    Arc::clone(&self.child),
                    Arc::clone(&self.stats),
                    NonZeroUsize::try_from(zone_len)?,
                    self.options.concurrency,
                );
                return legacy
                    .write_stream(ctx, segment_sink, stream, eof, session)
                    .await;
            }

            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        // Several zone maps are written as `vortex.zoned.v2`. A write that does not permit it
        // fails, like a forbidden aggregate, rather than dropping zone maps the caller asked for.
        if chosen.len() > 1 && !ctx.allows_layout(&zoned_v2_id()) {
            vortex_bail!(
                "{} zone maps for one column need layout {}, which is not permitted by ctx",
                chosen.len(),
                zoned_v2_id()
            );
        }

        let dtype = stream.dtype().clone();

        // Validate every requested aggregate up front (state dtype & edition allowance).
        for options in &chosen {
            for aggregate_fn in options.aggregates.iter() {
                vortex_ensure!(
                    zone_map_state_dtype(&dtype, aggregate_fn).is_some(),
                    "Aggregate {} has no zone map state for a column of dtype {}",
                    aggregate_fn.id(),
                    dtype
                );
                if !ctx.allows_aggregate(&aggregate_fn.id()) {
                    vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
                }
            }
        }

        // For whole-column zone maps, roll up any aggregate that also appears in a fixed-size
        // zone map on the same column instead of scanning the input chunks twice.
        let mut rollups: Vec<Vec<(AggregateFnRef, usize)>> = vec![Vec::new(); chosen.len()];
        let zone_maps = chosen
            .iter()
            .enumerate()
            .map(|(idx, options)| match options.zone_len {
                Some(zone_len) => {
                    let zone_len = NonZeroUsize::try_from(zone_len)?;
                    AggregateStatsAccumulator::try_new(&dtype, zone_len, &options.aggregates)
                }
                None => {
                    let mut direct = Vec::new();
                    for aggregate_fn in options.aggregates.iter() {
                        let source_idx = chosen.iter().enumerate().find_map(|(other_idx, other)| {
                            (other_idx != idx
                                && other.zone_len.is_some()
                                && other.aggregates.iter().any(|a| a == aggregate_fn))
                            .then_some(other_idx)
                        });
                        match source_idx {
                            Some(src) => rollups[idx].push((aggregate_fn.clone(), src)),
                            None => direct.push(aggregate_fn.clone()),
                        }
                    }
                    AggregateStatsAccumulator::try_new_whole_column(&dtype, &direct)
                }
            })
            .collect::<VortexResult<Arc<[_]>>>()?;

        // Aggregate before forwarding chunks so the data child can reuse whole-chunk statistics.
        // Each zone map cuts the chunk at its own zone boundaries.
        let compute_session = session.clone();
        let chunk_zone_maps = Arc::clone(&zone_maps);
        let mut next_chunk_start = 0;

        let stream = stream
            .map(move |item| {
                // Assign offsets before spawning CPU tasks, while chunks are still in stream order.
                let chunk_start = next_chunk_start;

                if let Ok((_, chunk)) = &item {
                    next_chunk_start += chunk.len();
                }

                let zone_maps = Arc::clone(&chunk_zone_maps);
                let session = compute_session.clone();

                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk) = item?;

                    let mut exec_ctx = session.create_execution_ctx();
                    let aggregates = zone_maps
                        .iter()
                        .map(|zone_map| {
                            zone_map.aggregate_chunk(&chunk, chunk_start, &mut exec_ctx)
                        })
                        .collect::<VortexResult<Vec<_>>>()?;

                    Ok::<_, VortexError>((sequence_id, chunk, aggregates))
                })
            })
            .buffered(self.options.concurrency.get());

        // `buffered` preserves input order even when CPU tasks finish out of order.
        let merge_zone_maps = Arc::clone(&zone_maps);

        let stream = SequentialStreamAdapter::new(
            dtype.clone(),
            stream.map(move |item| {
                let (sequence_id, chunk, aggregates) = item?;
                for (zone_map, aggregates) in merge_zone_maps.iter().zip_eq(aggregates) {
                    zone_map.merge_chunk(aggregates)?;
                }

                Ok((sequence_id, chunk))
            }),
        )
        .sendable();

        // The eof used for the data child should appear _before_ our own stats tables.
        let data_eof = eof.split_off();
        let data_layout = self
            .child
            .write_stream(
                ctx.clone(),
                Arc::clone(&segment_sink),
                stream,
                data_eof,
                session,
            )
            .await?;

        // We must defer creating the stats table LayoutWriters until now, because the DType of
        // a table depends on which stats were successfully computed. A zone map with no stats,
        // such as any zone map of an empty stream, is left out.
        let mut exec_ctx = session.create_execution_ctx();
        let mut finished: Vec<Option<(StructArray, Arc<[AggregateFnRef]>, NonZeroUsize)>> =
            zone_maps
                .iter()
                .map(|zone_map| zone_map.finish(&mut exec_ctx))
                .collect::<VortexResult<Vec<_>>>()?;

        // Merge any rolled-up aggregates from fixed-size zone maps into their whole-column maps.
        if let Some(total_rows) = NonZeroUsize::new(usize::try_from(data_layout.row_count())?) {
            for (idx, rollup_list) in rollups.iter().enumerate() {
                if rollup_list.is_empty() {
                    continue;
                }
                let mut entries: Vec<(AggregateFnRef, vortex_array::ArrayRef)> = Vec::new();
                if let Some((direct_table, direct_aggs, _)) = finished[idx].take() {
                    for (pos, agg) in direct_aggs.iter().enumerate() {
                        entries.push((agg.clone(), direct_table.unmasked_field(pos).clone()));
                    }
                }
                for (agg, src_idx) in rollup_list {
                    let Some((src_table, src_aggs, _)) = &finished[*src_idx] else {
                        continue;
                    };
                    if let Some(arr) = rollup_aggregate_from_zone_table(
                        &dtype,
                        src_table,
                        src_aggs,
                        agg,
                        &mut exec_ctx,
                    )? {
                        entries.push((agg.clone(), arr));
                    }
                }
                if !entries.is_empty() {
                    entries.sort_unstable_by_key(|(agg, _)| agg.to_string());
                    let aggregate_fns: Arc<[AggregateFnRef]> =
                        entries.iter().map(|(agg, _)| agg.clone()).collect();
                    let names: Vec<FieldName> = entries
                        .iter()
                        .map(|(agg, _)| FieldName::from(agg.to_string()))
                        .collect();
                    let fields: Vec<_> = entries.into_iter().map(|(_, arr)| arr).collect();
                    let table = StructArray::try_new(names.into(), fields, 1, Validity::NonNullable)?;
                    finished[idx] = Some((table, aggregate_fns, total_rows));
                }
            }
        }

        let mut written = Vec::new();
        for zone_table in finished {
            let Some((zone_table, aggregate_fns, zone_len)) = zone_table else {
                continue;
            };
            let stats_stream = zone_table
                .into_array()
                .to_array_stream()
                .sequenced(eof.split_off());
            let zones_layout = self
                .stats
                .write_stream(
                    ctx.clone(),
                    Arc::clone(&segment_sink),
                    stats_stream,
                    eof.split_off(),
                    session,
                )
                .await?;
            written.push((zones_layout, zone_len, aggregate_fns));
        }

        if written.is_empty() {
            return Ok(data_layout);
        }
        Ok(ZonedLayout::try_new_with_zone_maps(data_layout, written)?.into_layout())
    }
}

fn default_zoned_aggregate_fns(dtype: &DType) -> Arc<[AggregateFnRef]> {
    let (max, min) = match dtype {
        DType::Utf8(_) | DType::Binary(_) => {
            let max_bytes = default_bounded_stat_max_bytes();
            (
                BoundedMax.bind(BoundedMaxOptions { max_bytes }),
                BoundedMin.bind(BoundedMinOptions { max_bytes }),
            )
        }
        _ => (
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Min.bind(NumericalAggregateOpts::skip_nans()),
        ),
    };

    // Zone maps store statistics that can rule out matches.
    Arc::from([
        max,
        min,
        NanCount.bind(EmptyOptions),
        NullCount.bind(EmptyOptions),
    ])
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use futures::stream;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
    use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::min::Min;
    use vortex_array::aggregate_fn::fns::sum::Sum;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::builder_with_capacity_in;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::validity::Validity;
    use vortex_buffer::BufferAllocatorRef;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_expr::root;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;
    use crate::LayoutId;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::file_stats::contains_variant;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::schema::aggregate_state_dtype;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::variant(DType::Variant(Nullability::Nullable))]
    #[case::variant_in_struct(DType::Struct(
        StructFields::new(["v"].into(), vec![DType::Variant(Nullability::Nullable)]),
        Nullability::NonNullable,
    ))]
    fn zone_maps_hold_no_variant_state(#[case] dtype: DType) -> VortexResult<()> {
        let accumulator = AggregateStatsAccumulator::try_new(
            &dtype,
            NonZeroUsize::MIN,
            &default_zoned_aggregate_fns(&dtype),
        )?;
        for aggregate_fn in accumulator.aggregate_fns().iter() {
            let state = aggregate_state_dtype(&dtype, aggregate_fn).vortex_expect("kept state");
            assert!(!contains_variant(&state), "{aggregate_fn} keeps a variant");
        }
        Ok(())
    }

    /// Write three zones of primitives through `ctx`, returning the aggregates the zoned
    /// layout recorded.
    fn write_zones(ctx: LayoutWriterContext) -> VortexResult<Vec<String>> {
        Ok(write_layout(ctx)?.as_::<Zoned>().zone_maps()[0]
            .aggregate_fns()
            .iter()
            .map(|aggregate_fn| aggregate_fn.id().to_string())
            .collect())
    }

    /// Write three zones of primitives through `ctx`, returning the resulting layout.
    fn write_layout(ctx: LayoutWriterContext) -> VortexResult<LayoutRef> {
        write_chunks(ctx, &[3, 3, 3])
    }

    fn write_chunks(ctx: LayoutWriterContext, chunk_lens: &[usize]) -> VortexResult<LayoutRef> {
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3),
        );
        let (mut ptr, eof) = SequenceId::root().split();
        let mut next_val = 0i32;
        let items = chunk_lens
            .iter()
            .map(|&len| {
                let start = next_val;
                next_val += i32::try_from(len).vortex_expect("chunk len fits i32");
                let array = PrimitiveArray::from_iter(start..next_val).into_array();
                Ok((ptr.advance(), array))
            })
            .collect::<Vec<_>>();
        let stream = SequentialStreamAdapter::new(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            stream::iter(items),
        )
        .sendable();

        block_on(|handle: Handle| async move {
            let session = VortexSession::empty()
                .with::<LayoutSession>()
                .with::<RuntimeSession>()
                .with_handle(handle);
            strategy
                .write_stream(
                    ctx,
                    Arc::new(TestSegments::default()),
                    stream,
                    eof,
                    &session,
                )
                .await
        })
    }

    #[test]
    fn unrestricted_context_writes_the_default_aggregates() -> VortexResult<()> {
        let written = write_zones(LayoutWriterContext::new(ArrayContext::empty()))?;
        assert!(written.contains(&Min.id().to_string()));
        assert!(written.contains(&Max.id().to_string()));
        assert!(
            !written.contains(&Sum.id().to_string()),
            "wrote {written:?}"
        );
        Ok(())
    }

    /// A field of a nullable struct is written unmasked, so no aggregate over it is exact and no
    /// zone map is written.
    #[test]
    fn a_nullable_ancestor_writes_no_zone_map() -> VortexResult<()> {
        let layout =
            write_layout(LayoutWriterContext::new(ArrayContext::empty()).with_nullable_ancestor())?;
        assert!(!layout.is::<Zoned>());
        Ok(())
    }

    #[test]
    fn a_permitted_set_covering_the_defaults_writes_them() -> VortexResult<()> {
        let ctx = LayoutWriterContext::new(ArrayContext::empty()).with_allowed_aggregates(
            HashSet::from_iter([Min.id(), Max.id(), NanCount.id(), NullCount.id()]),
        );
        assert!(write_zones(ctx)?.contains(&Max.id().to_string()));
        Ok(())
    }

    #[test]
    fn a_forbidden_aggregate_fails_the_write() {
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_aggregates(HashSet::from_iter([Min.id()]));
        let error = write_zones(ctx).expect_err("the default aggregates are not all permitted");
        assert!(
            error.to_string().contains("not permitted by ctx"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn default_aggregates_bound_variable_length_min_max() {
        let aggregate_fns = default_zoned_aggregate_fns(&DType::Utf8(Nullability::NonNullable));

        assert_eq!(
            aggregate_fns[0].as_::<BoundedMax>().max_bytes,
            default_bounded_stat_max_bytes()
        );
        assert_eq!(
            aggregate_fns[1].as_::<BoundedMin>().max_bytes,
            default_bounded_stat_max_bytes()
        );
    }

    #[test]
    fn default_aggregates_keep_fixed_width_min_max_exact() {
        let aggregate_fns = default_zoned_aggregate_fns(&PType::I32.into());

        assert!(aggregate_fns[0].is::<Max>());
        assert!(aggregate_fns[1].is::<Min>());
        assert!(aggregate_fns[2].is::<NanCount>());
    }

    /// Zone maps never carry a sum, whether or not the dtype could hold one.
    #[rstest]
    #[case::summable(PType::I32.into())]
    #[case::not_summable(DType::Extension(
        Timestamp::new(TimeUnit::Microseconds, Nullability::Nullable).erased(),
    ))]
    fn default_aggregates_never_record_sum(#[case] dtype: DType) {
        let aggregate_fns = default_zoned_aggregate_fns(&dtype);

        assert!(
            aggregate_fns
                .iter()
                .all(|aggregate_fn| !aggregate_fn.is::<Sum>())
        );
    }

    fn zone_len(zone_len: u32) -> NonZeroU32 {
        NonZeroU32::new(zone_len).vortex_expect("non zero")
    }

    /// Options that write the default zone map of `zone_len`-row zones for every column.
    fn zoned(zone_len: u32) -> ZonedLayoutOptions {
        ZonedLayoutOptions::with_zone_len(self::zone_len(zone_len))
    }

    /// Builds the rows in a range of a test column.
    type Column = fn(Range<usize>) -> ArrayRef;

    /// The first `ROWS` rows of `column`, as one array for each `len` rows.
    fn arrays_of(column: Column, len: usize) -> Vec<ArrayRef> {
        (0..ROWS)
            .step_by(len)
            .map(|start| column(start..(start + len).min(ROWS)))
            .collect()
    }

    fn write(
        strategy: impl LayoutStrategy,
        array: ArrayRef,
    ) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
        write_with(ArrayContext::empty().into(), strategy, array)
    }

    fn write_with(
        ctx: LayoutWriterContext,
        strategy: impl LayoutStrategy,
        array: ArrayRef,
    ) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        let sink = Arc::clone(&segments);
        let layout = block_on(|handle: Handle| async move {
            let session = VortexSession::empty()
                .with::<LayoutSession>()
                .with::<RuntimeSession>()
                .with_handle(handle);
            strategy
                .write_stream(ctx, sink, stream, eof, &session)
                .await
        })?;
        Ok((segments, layout))
    }

    /// Reads the table of zone map `idx` of the zoned `layout`.
    fn zone_table(
        layout: &LayoutRef,
        segments: &Arc<dyn SegmentSource>,
        idx: usize,
    ) -> VortexResult<ArrayRef> {
        let zones = &layout.children()?[idx + 1];
        block_on(|handle: Handle| async move {
            let session = VortexSession::empty()
                .with::<LayoutSession>()
                .with::<RuntimeSession>()
                .with_handle(handle);
            let reader = zones.new_reader(
                "".into(),
                Arc::clone(segments),
                &session,
                &Default::default(),
            )?;
            let row_count = zones.row_count();
            reader
                .projection_evaluation(
                    &(0..row_count),
                    &root().bind(reader.dtype())?,
                    MaskFuture::new_true(usize::try_from(row_count)?),
                )?
                .await
        })
    }

    /// The table that zone map `idx` of `layout` should hold for `column`: the partials of each
    /// aggregate the zone map kept, computed over the rows of each zone as one array, so nothing
    /// is merged.
    fn expected_zone_table(
        layout: &LayoutRef,
        column: Column,
        idx: usize,
    ) -> VortexResult<ArrayRef> {
        let zone_map = &layout.as_::<Zoned>().zone_maps()[idx];
        let mut ctx = SESSION.create_execution_ctx();
        let zones = arrays_of(column, zone_map.zone_len());
        let column_dtype = zones[0].dtype();

        let mut names = Vec::new();
        let mut fields = Vec::new();
        for aggregate_fn in zone_map.aggregate_fns().iter() {
            let dtype = aggregate_state_dtype(column_dtype, aggregate_fn)
                .vortex_expect("kept state")
                .as_nullable();
            let mut builder =
                builder_with_capacity_in(&dtype, zones.len(), BufferAllocatorRef::static_ref());
            for zone in &zones {
                let mut accumulator = aggregate_fn.accumulator(column_dtype)?;
                accumulator.accumulate(zone, &mut ctx)?;
                builder.append_scalar(&accumulator.partial_scalar()?.cast(&dtype)?)?;
            }
            names.push(FieldName::from(aggregate_fn.to_string()));
            fields.push(builder.finish());
        }

        let nzones = zones.len();
        let table = StructArray::try_new(names.into(), fields, nzones, Validity::NonNullable)?;
        Ok(table.into_array())
    }

    /// The number of rows in the columns below: ten 5-row zones and a final zone of 2 rows.
    const ROWS: usize = 52;

    /// Whether row `i` of the columns below is null. Rows `10..15` are one zone that is all null.
    /// Rows 15 and 20 each start a zone and are followed by a chunk boundary in one of the
    /// chunkings below, so each is a piece that is all null in a zone that also holds values.
    fn is_null_row(i: usize) -> bool {
        (10..=15).contains(&i) || i == 20
    }

    fn nullable_ints(rows: Range<usize>) -> ArrayRef {
        PrimitiveArray::from_option_iter(rows.map(|i| {
            (!is_null_row(i)).then(|| i32::try_from((i * 37) % 23).vortex_expect("fits i32"))
        }))
        .into_array()
    }

    /// Every third string is longer than the bound of the default min and max, so some zones
    /// record a truncated bound.
    fn nullable_strings(rows: Range<usize>) -> ArrayRef {
        let long_suffix = "x".repeat(default_bounded_stat_max_bytes().get() + 16);
        VarBinViewArray::from_iter_nullable_str(rows.map(|i| {
            (!is_null_row(i)).then(|| {
                let suffix = if i % 3 == 0 { long_suffix.as_str() } else { "" };
                format!("{:02}{suffix}", (i * 37) % 23)
            })
        }))
        .into_array()
    }

    /// The zone table holds the aggregates of each zone's rows, however the input is chunked.
    #[rstest]
    fn zones_need_not_line_up_with_chunks(
        #[values(nullable_ints as Column, nullable_strings as Column)] column: Column,
        // Chunks smaller than a zone, larger than a zone, and unaligned with the zones.
        #[values(3, 16, 7)] chunk_len: usize,
    ) -> VortexResult<()> {
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(5),
        );
        let chunks = ChunkedArray::from_iter(arrays_of(column, chunk_len)).into_array();
        let (segments, layout) = write(strategy, chunks)?;

        assert_eq!(layout.as_::<Zoned>().zone_maps()[0].zone_len(), 5);
        assert_eq!(
            layout.as_::<Zoned>().child_row_count(1),
            ROWS.div_ceil(5) as u64
        );
        assert_arrays_eq!(
            zone_table(&layout, &segments, 0)?,
            expected_zone_table(&layout, column, 0)?,
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// Each zone map of a column has its own zone length and aggregates, and its table holds the
    /// aggregates of its own zones, however the input is chunked.
    #[rstest]
    fn each_zone_map_has_its_own_zones(
        // Chunks smaller than the zones, larger than the zones, and unaligned with either.
        #[values(3, 16, 7)] chunk_len: usize,
    ) -> VortexResult<()> {
        let max_only =
            ZoneMapOptions::new(zone_len(8), [Max.bind(NumericalAggregateOpts::skip_nans())]);
        let mut zone_maps = default_zone_maps(nullable_ints(0..1).dtype(), zone_len(5));
        zone_maps.push(max_only);
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default()
                .override_zone_maps_for_field(FieldPath::root(), zone_maps),
        );
        let chunks = ChunkedArray::from_iter(arrays_of(nullable_ints, chunk_len)).into_array();
        let (segments, layout) = write(strategy, chunks)?;

        let zoned = layout.as_::<Zoned>();
        let zone_lens: Vec<_> = zoned.zone_maps().iter().map(|z| z.zone_len()).collect();
        assert_eq!(zone_lens, [5, 8]);
        assert_eq!(zoned.zone_maps()[1].aggregate_fns().len(), 1);
        for idx in 0..2 {
            assert_arrays_eq!(
                zone_table(&layout, &segments, idx)?,
                expected_zone_table(&layout, nullable_ints, idx)?,
                &mut SESSION.create_execution_ctx()
            );
        }
        Ok(())
    }

    /// A chunk with no rows adds nothing to any zone. The zoned writer used to reject it.
    #[rstest]
    #[case::between_zones(&[3, 0, 3])]
    #[case::inside_a_zone(&[2, 0, 4])]
    #[case::first(&[0, 3, 3])]
    #[case::last(&[3, 3, 0])]
    fn empty_chunks_add_no_zones(#[case] chunk_lens: &[usize]) -> VortexResult<()> {
        let layout = write_chunks(LayoutWriterContext::new(ArrayContext::empty()), chunk_lens)?;

        assert_eq!(layout.row_count(), 6);
        assert_eq!(layout.as_::<Zoned>().child_row_count(1), 2);
        Ok(())
    }

    /// A stream with no rows has no zones, so the data child is written without a zone map.
    #[test]
    fn a_stream_of_empty_chunks_writes_no_zone_map() -> VortexResult<()> {
        let layout = write_chunks(LayoutWriterContext::new(ArrayContext::empty()), &[0])?;

        assert_eq!(layout.row_count(), 0);
        assert!(!layout.is::<Zoned>());
        Ok(())
    }

    /// The zone length and the aggregates of the zone map that `column` was written with, if any.
    fn zone_map_of(column: &LayoutRef) -> Option<(usize, Vec<AggregateFnRef>)> {
        let zone_map = column.as_opt::<Zoned>()?.zone_maps().first()?;
        Some((zone_map.zone_len(), zone_map.aggregate_fns().to_vec()))
    }

    /// A column takes the zone maps set for exactly its path. A path to a struct sets none for
    /// the fields nested under it.
    #[test]
    fn field_overrides_choose_each_column_zone_map() -> VortexResult<()> {
        let column = || buffer![1i32, 2, 3, 4, 5, 6].into_array();
        let array = StructArray::from_fields(&[
            ("a", column()),
            ("b", column()),
            (
                "c",
                StructArray::from_fields(&[("d", column()), ("e", column())])?.into_array(),
            ),
        ])?
        .into_array();
        let max = Max.bind(NumericalAggregateOpts::skip_nans());
        let max_only = ZoneMapOptions::new(zone_len(2), [max.clone()]);
        let zoned = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3)
                .override_zone_maps_for_field(FieldPath::from_name("b"), [max_only])
                .override_zone_maps_for_field(FieldPath::from_name("c"), [])
                .override_zone_maps_for_field(
                    FieldPath::from_name("c").push("d"),
                    default_zone_maps(column().dtype(), zone_len(6)),
                ),
        );
        let (_, layout) = write(
            TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), Arc::new(zoned)),
            array,
        )?;

        let columns = layout.children()?;
        let nested = columns[2].children()?;
        let zone_len = |column: &LayoutRef| zone_map_of(column).map(|(zone_len, _)| zone_len);
        assert_eq!(zone_len(&columns[0]), Some(3));
        assert_eq!(zone_map_of(&columns[1]), Some((2, vec![max])));
        assert_eq!(zone_len(&nested[0]), Some(6));
        assert_eq!(zone_len(&nested[1]), Some(3));
        Ok(())
    }

    /// Neither `vortex.zoned` nor the legacy `vortex.stats` holds more than one zone table, so a
    /// write that does not permit `vortex.zoned.v2` fails for a column with several zone maps.
    #[rstest]
    #[case::legacy_stats(LegacyStats.id(), "cannot be written as legacy vortex.stats")]
    #[case::zoned(Zoned.id(), "need layout vortex.zoned.v2")]
    fn several_zone_maps_need_vortex_zoned_v2(#[case] permitted: LayoutId, #[case] expected: &str) {
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([permitted]));
        let two_zone_maps = |dtype: &DType| {
            let mut zone_maps = default_zone_maps(dtype, zone_len(3));
            zone_maps.extend(default_zone_maps(dtype, zone_len(5)));
            zone_maps
        };
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().override_type_zone_maps_with(two_zone_maps),
        );

        let error = write_with(ctx, strategy, buffer![1i32, 2, 3].into_array())
            .err()
            .vortex_expect("several zone maps must fail the write");

        assert!(error.to_string().contains(expected), "{error}");
    }

    /// A dtype override replaces the zone maps of the dtypes it matches and leaves the others
    /// alone, and a later override takes precedence over an earlier one.
    #[test]
    fn type_overrides_choose_zone_maps_by_dtype() -> VortexResult<()> {
        let array = StructArray::from_fields(&[
            ("ints", buffer![1i32, 2, 3, 4, 5, 6].into_array()),
            ("floats", buffer![1f64, 2., 3., 4., 5., 6.].into_array()),
            (
                "strings",
                VarBinViewArray::from_iter_str(["a", "b", "c", "d", "e", "f"]).into_array(),
            ),
        ])?
        .into_array();
        let nan_count = NanCount.bind(EmptyOptions);
        let nan_count_only = ZoneMapOptions::new(zone_len(2), [nan_count.clone()]);
        let options = zoned(3)
            .override_zone_maps_for_type(DType::is_primitive, [])
            .override_zone_maps_for_type(DType::is_float, [nan_count_only])
            .override_zone_maps_for_type(DType::is_utf8, []);
        let zoned = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            options,
        );
        let (_, layout) = write(
            TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), Arc::new(zoned)),
            array,
        )?;

        let columns = layout.children()?;
        assert_eq!(zone_map_of(&columns[0]), None);
        assert_eq!(zone_map_of(&columns[1]), Some((2, vec![nan_count])));
        assert_eq!(zone_map_of(&columns[2]), None);
        Ok(())
    }

    /// The zone maps name exactly the aggregates to store, so one that the column's dtype has
    /// no state for fails the write and is not left out.
    #[test]
    fn an_aggregate_without_state_for_the_dtype_fails_the_write() {
        let sum = Sum.bind(NumericalAggregateOpts::default());
        let with_sum = move |dtype: &DType| {
            default_zone_maps(dtype, zone_len(3))
                .into_iter()
                .map(|zone_map| zone_map.with_aggregate(sum.clone()))
                .collect()
        };
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3).override_type_zone_maps_with(with_sum),
        );
        let strings = VarBinViewArray::from_iter_str(["a", "b", "c"]).into_array();

        let error = write(strategy, strings)
            .err()
            .vortex_expect("a string column has no sum");

        assert!(
            error.to_string().contains("has no zone map state"),
            "{error}"
        );
    }

    #[test]
    fn whole_column_zone_map_rolls_up_shared_aggregates() -> VortexResult<()> {
        use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;

        let column = PrimitiveArray::from_option_iter([
            Some(10i64),
            None,
            Some(30),
            Some(5),
            Some(42),
            None,
            Some(18),
        ])
        .into_array();
        let size_agg = UncompressedSizeInBytes.bind(EmptyOptions);
        let size_agg_clone = size_agg.clone();
        // Mix rolled-up aggregates (Min/Max/NullCount shared with 3-row zones_1) with a direct
        // whole-column-only aggregate (UncompressedSizeInBytes).
        let options = ZonedLayoutOptions::default().override_type_zone_maps_with(move |dtype| {
            let mut maps = default_zone_maps(dtype, zone_len(3));
            if let Some(whole) = default_file_stats_zone_map(dtype) {
                maps.insert(0, whole.with_aggregate(size_agg_clone.clone()));
            }
            maps
        });
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            options,
        );
        let (segments, layout) = write(strategy, column)?;
        let zoned_layout = layout.as_::<Zoned>();
        let zone_maps = zoned_layout.zone_maps();
        assert_eq!(zone_maps.len(), 2);
        // zones_0 is the 1-row whole-column file-stats map; zones_1 is the 3-row fine map.
        assert_eq!(zone_maps[0].zone_len(), 7);
        assert_eq!(zone_maps[1].zone_len(), 3);

        let children = layout.children()?;
        let whole_zones_layout = &children[1];
        assert_eq!(whole_zones_layout.row_count(), 1);
        let fine_zones_layout = &children[2];
        assert_eq!(fine_zones_layout.row_count(), 3);

        let mut ctx = SESSION.create_execution_ctx();
        let reader = whole_zones_layout.new_reader(
            "zones_0".into(),
            Arc::new(segments) as Arc<dyn SegmentSource>,
            &SESSION,
            &crate::LayoutReaderContext::default(),
        )?;
        let bound_root = root().bind(whole_zones_layout.dtype())?;
        let table = block_on(|_| async move {
            reader
                .projection_evaluation(&(0..1), &bound_root, MaskFuture::new_true(1))?
                .await
        })?
        .execute::<StructArray>(&mut ctx)?;

        let mut find_scalar = |agg: AggregateFnRef| -> VortexResult<vortex_array::scalar::Scalar> {
            let pos = zone_maps[0]
                .aggregate_fns()
                .iter()
                .position(|a| a == &agg)
                .vortex_expect("aggregate present");
            table.unmasked_field(pos).execute_scalar(0, &mut ctx)
        };
        let min_agg = Min.bind(NumericalAggregateOpts::skip_nans());
        let max_agg = Max.bind(NumericalAggregateOpts::skip_nans());
        let null_agg = NullCount.bind(EmptyOptions);

        assert_eq!(find_scalar(min_agg)?.as_primitive().as_::<i64>(), Some(5));
        assert_eq!(find_scalar(max_agg)?.as_primitive().as_::<i64>(), Some(42));
        assert_eq!(find_scalar(null_agg)?.as_primitive().as_::<u64>(), Some(2));
        assert!(
            find_scalar(size_agg)?
                .as_primitive()
                .as_::<u64>()
                .is_some_and(|bytes| bytes > 0)
        );
        Ok(())
    }
}
