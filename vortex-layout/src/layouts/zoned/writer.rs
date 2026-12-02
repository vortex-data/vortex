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
use parking_lot::Mutex;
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
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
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
use crate::layouts::file_stats::contains_variant;
use crate::layouts::zoned::AggregateStatsAccumulator;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::LegacyStatsAccumulator;
use crate::layouts::zoned::LegacyStatsLayout;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::legacy_stat_values;
use crate::layouts::zoned::schema::aggregate_state_dtype;
use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// The number of rows in each zone of a default zone map.
// SAFETY: 8192 is not zero.
const DEFAULT_ZONE_LEN: NonZeroU32 = unsafe { NonZeroU32::new_unchecked(8192) };

/// Chooses the zone maps of a column from its dtype.
type ZoneMapChooser = dyn Fn(&DType) -> Vec<ZoneMapOptions> + Send + Sync;

/// Configuration for building zoned layouts: the zone maps written for each column.
///
/// A column gets the zone maps set for its field path with
/// [`Self::override_zone_maps_for_field`], or else those chosen from its dtype. By default the
/// dtype chooses [`default_zone_maps`]. An empty list writes no zone map.
///
/// Every aggregate of a chosen zone map is stored. A write fails for a column whose dtype an
/// aggregate has no state for: no aggregate is left out silently. The legacy `vortex.stats`
/// layout is the exception, since it stores a fixed set of statistics: a write that falls back
/// to it takes only the zone length from the column's zone map.
///
/// **Note**: a column holds at most one zone map for now, so a write fails for a column with
/// more.
///
/// The input chunks need not line up with the zones: the writer cuts each chunk at the zone
/// boundaries and merges the partials of zones that span chunks.
///
/// The legacy `vortex.stats` writer is the exception. It writes one zone per input chunk, so
/// its input must be partitioned into non-empty chunks of the zone length, with at most one
/// final partial chunk, and writing fails if a chunk violates these bounds.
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

/// One zone map: a table holding one row of aggregate partials per `zone_len` rows.
#[derive(Clone, Debug)]
pub struct ZoneMapOptions {
    /// The number of rows in each zone. Only the final zone may be shorter.
    zone_len: NonZeroU32,
    /// The aggregate partials to store for each zone.
    aggregates: Arc<[AggregateFnRef]>,
}

impl ZoneMapOptions {
    /// A zone map of `zone_len`-row zones holding exactly `aggregates`.
    pub fn new(zone_len: NonZeroU32, aggregates: impl Into<Arc<[AggregateFnRef]>>) -> Self {
        Self {
            zone_len,
            aggregates: aggregates.into(),
        }
    }

    /// Store `aggregate` after the aggregates this zone map already holds.
    pub fn with_aggregate(mut self, aggregate: AggregateFnRef) -> Self {
        self.aggregates = self.aggregates.iter().cloned().chain([aggregate]).collect();
        self
    }

    /// The number of rows in each zone. Only the final zone may be shorter.
    pub fn zone_len(&self) -> NonZeroU32 {
        self.zone_len
    }

    /// The aggregate partials stored for each zone.
    pub fn aggregates(&self) -> &[AggregateFnRef] {
        &self.aggregates
    }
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
        .filter(|aggregate_fn| has_zone_map_state(dtype, aggregate_fn))
        .cloned()
        .collect::<Vec<_>>();
    if aggregates.is_empty() {
        return Vec::new();
    }
    vec![ZoneMapOptions::new(zone_len, aggregates)]
}

/// Whether a zone map of a `dtype` column can store `aggregate_fn`.
fn has_zone_map_state(dtype: &DType, aggregate_fn: &AggregateFnRef) -> bool {
    aggregate_state_dtype(dtype, aggregate_fn)
        // A variant state has no builder, so a zone map cannot hold it.
        .is_some_and(|state_dtype| !contains_variant(&state_dtype))
}

/// Writes a data child plus an auxiliary per-zone stats child, choosing the zone map of each
/// column by its field path and dtype.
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
        let zone_map_options = self.options.zone_maps(ctx.field_path(), stream.dtype());
        let Some(first_zone_map) = zone_map_options.first() else {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        };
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

        // Neither the zoned layout nor the legacy layout holds more than one zone table.
        vortex_ensure!(
            zone_map_options.len() == 1,
            "A column holds at most one zone map, got {}",
            zone_map_options.len()
        );

        // Readers before `vortex.zoned` only know the legacy `vortex.stats` layout. If the write
        // does not permit either layout, the column gets no zone map.
        if !ctx.allows_layout(&Zoned.id()) {
            if ctx.allows_layout(&LegacyStats.id()) {
                return self
                    .write_legacy_stream(
                        ctx,
                        segment_sink,
                        stream,
                        eof,
                        NonZeroUsize::try_from(first_zone_map.zone_len)?,
                        session,
                    )
                    .await;
            }

            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let dtype = stream.dtype().clone();
        let zone_maps = zone_map_options
            .iter()
            .map(|zone| {
                // The options name exactly the aggregates to store. One that this dtype has no
                // state for fails the write: dropping it silently would leave a file that prunes
                // worse than the caller asked for, with nothing in the output saying so.
                for aggregate_fn in zone.aggregates.iter() {
                    vortex_ensure!(
                        has_zone_map_state(&dtype, aggregate_fn),
                        "Aggregate {} has no zone map state for a column of dtype {}",
                        aggregate_fn.id(),
                        dtype
                    );
                }
                let zone_len = NonZeroUsize::try_from(zone.zone_len)?;
                AggregateStatsAccumulator::try_new(&dtype, zone_len, &zone.aggregates)
            })
            .collect::<VortexResult<Arc<[_]>>>()?;
        // An aggregate the context forbids fails the write too, like a forbidden array or
        // layout.
        for aggregate_fn in zone_maps
            .iter()
            .flat_map(|zone_map| zone_map.aggregate_fns().to_vec())
        {
            if !ctx.allows_aggregate(&aggregate_fn.id()) {
                vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
            }
        }

        // The chunks need not line up with the zones: each chunk is aggregated in pieces that
        // end at the zone boundaries inside it, and the pieces of a zone are merged. A chunk is
        // passed on only once its pieces are aggregated, so a chunk that is one piece has the
        // statistics that the aggregates cache on it before the data child reads it.
        let compute_session = session.clone();
        let chunk_zone_maps = Arc::clone(&zone_maps);
        let mut chunk_start = 0;
        let stream = stream
            .map(move |item| {
                // This runs in stream order, so each chunk knows the row it starts at.
                let start = chunk_start;
                if let Ok((_, chunk)) = &item {
                    chunk_start += chunk.len();
                }
                let zone_maps = Arc::clone(&chunk_zone_maps);
                let session = compute_session.clone();
                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk) = item?;
                    let mut exec_ctx = session.create_execution_ctx();
                    let aggregates = zone_maps
                        .iter()
                        .map(|zone_map| zone_map.aggregate_chunk(&chunk, start, &mut exec_ctx))
                        .collect::<VortexResult<Vec<_>>>()?;
                    Ok::<_, VortexError>((sequence_id, chunk, aggregates))
                })
            })
            .buffered(self.options.concurrency.get());

        // Accumulate zone stats in stream order so each zone table stays aligned with the data
        // child.
        let merge_zone_maps = Arc::clone(&zone_maps);
        let stream = SequentialStreamAdapter::new(
            dtype.clone(),
            stream.map(move |item| {
                let (sequence_id, chunk, aggregates) = item?;
                for (zone_map, aggregates) in merge_zone_maps.iter().zip_eq(aggregates) {
                    zone_map.merge(aggregates)?;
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
        // a table depends on which stats were successfully computed. A zone map with no stats
        // (e.g. the stream is empty) is left out.
        let mut exec_ctx = session.create_execution_ctx();
        let finished = zone_maps
            .iter()
            .map(|zone_map| {
                let table = zone_map.as_array(&mut exec_ctx)?;
                Ok(table.map(|(table, aggregate_fns)| (zone_map.zone_len(), table, aggregate_fns)))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let mut written = Vec::new();
        for (zone_len, table, aggregate_fns) in finished.into_iter().flatten() {
            let stats_stream = table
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
            written.push((zone_len, aggregate_fns, zones_layout));
        }

        // The builder allows at most one zone map for a column. Without any stats, we just
        // return the child layout.
        let Some((zone_len, aggregate_fns, zones_layout)) = written.pop() else {
            return Ok(data_layout);
        };
        Ok(ZonedLayout::try_new(data_layout, zones_layout, zone_len, aggregate_fns)?.into_layout())
    }
}

impl ZonedStrategy {
    /// Writes the data child and a legacy `vortex.stats` zone map, which readers before
    /// `vortex.zoned` can read.
    async fn write_legacy_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        block_size: NonZeroUsize,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let stats_accumulator = Arc::new(Mutex::new(LegacyStatsAccumulator::new(stream.dtype())));
        let stats = stats_accumulator.lock().stats();

        let compute_session = session.clone();
        let stream_dtype = stream.dtype().clone();
        let concurrency = self.options.concurrency.get();
        let stream = validate_zone_chunks(stream, block_size)
            .map(move |item| {
                let stats = Arc::clone(&stats);
                let session = compute_session.clone();
                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk) = item?;
                    let values =
                        legacy_stat_values(&chunk, &stats, &mut session.create_execution_ctx())?;
                    Ok::<_, VortexError>((sequence_id, chunk, values))
                })
            })
            .buffered(concurrency);

        // Add the zone stats in stream order, so that the zone table rows align with the data
        // child.
        let stats_accumulator2 = Arc::clone(&stats_accumulator);
        let stream = SequentialStreamAdapter::new(
            stream_dtype,
            stream.map(move |item| {
                let (sequence_id, chunk, values) = item?;
                stats_accumulator2.lock().push_values(values)?;
                Ok((sequence_id, chunk))
            }),
        )
        .sendable();

        // The data child must come before the zone table in the file.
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

        let mut exec_ctx = session.create_execution_ctx();
        let Some((stats_array, stats)) = stats_accumulator.lock().as_array(&mut exec_ctx)? else {
            return Ok(data_layout);
        };

        let stats_stream = stats_array
            .into_array()
            .to_array_stream()
            .sequenced(eof.split_off());
        let zones_layout = self
            .stats
            .write_stream(ctx, Arc::clone(&segment_sink), stats_stream, eof, session)
            .await?;

        Ok(LegacyStatsLayout::try_new(data_layout, zones_layout, block_size, stats)?.into_layout())
    }
}

/// Enforces the zoned chunk invariant on an incoming stream: every chunk must be non-empty and at
/// most `block_size` rows, and at most the final chunk may have fewer than `block_size` rows.
struct ZoneChunkValidator {
    block_size: usize,
    chunk_index: usize,
    partial_chunk: Option<(usize, usize)>,
}

impl ZoneChunkValidator {
    fn new(block_size: NonZeroUsize) -> Self {
        Self {
            block_size: block_size.get(),
            chunk_index: 0,
            partial_chunk: None,
        }
    }

    fn validate_chunk(&mut self, chunk_len: usize) -> VortexResult<()> {
        let idx = self.chunk_index;
        self.chunk_index += 1;

        if let Some((partial_idx, partial_len)) = self.partial_chunk {
            vortex_bail!(
                "ZonedStrategy received chunk {idx} ({chunk_len} rows) after partial chunk \
                 {partial_idx} ({partial_len} rows, block_size = {}); only the final chunk may \
                 have fewer than block_size rows",
                self.block_size,
            );
        }

        if chunk_len == 0 {
            vortex_bail!(
                "ZonedStrategy received empty chunk {idx} (block_size = {}); chunks must be \
                 non-empty",
                self.block_size,
            );
        }

        if chunk_len > self.block_size {
            vortex_bail!(
                "ZonedStrategy received chunk {idx} with {chunk_len} rows exceeding block_size {}",
                self.block_size,
            );
        }

        if chunk_len < self.block_size {
            self.partial_chunk = Some((idx, chunk_len));
        }

        Ok(())
    }
}

/// Wraps `stream` so each chunk is checked in stream order before stats are computed for it.
fn validate_zone_chunks(
    stream: SendableSequentialStream,
    block_size: NonZeroUsize,
) -> SendableSequentialStream {
    let dtype = stream.dtype().clone();
    let mut validator = ZoneChunkValidator::new(block_size);
    SequentialStreamAdapter::new(
        dtype,
        stream.map(move |item| {
            let (sequence_id, chunk) = item?;
            validator.validate_chunk(chunk.len())?;
            Ok((sequence_id, chunk))
        }),
    )
    .sendable()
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
    use vortex_array::extension::datetime::TimeUnit;
    use vortex_array::extension::datetime::Timestamp;
    use vortex_array::validity::Validity;
    use vortex_buffer::BufferAllocatorRef;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_expr::root;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::LegacyStats;
    use crate::layouts::zoned::Zoned;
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
        Ok(write_layout(ctx)?
            .as_::<Zoned>()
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

    /// The legacy stats writer writes one zone per chunk, so it rejects chunks that are not
    /// zones.
    #[test]
    fn legacy_write_stream_rejects_invalid_chunk_bounds() {
        let cases: &[(&[usize], &str)] = &[
            (&[0], "empty chunk 0"),
            (&[3, 0, 3], "empty chunk 1"),
            (&[3, 4], "chunk 1 with 4 rows exceeding block_size 3"),
            (&[3, 1, 3], "chunk 2 (3 rows) after partial chunk 1 (1 rows"),
            (&[2, 0], "chunk 1 (0 rows) after partial chunk 0 (2 rows"),
        ];
        for &(chunk_lens, expected_msg) in cases {
            let ctx = LayoutWriterContext::new(ArrayContext::empty())
                .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
            let err = write_chunks(ctx, chunk_lens)
                .expect_err("misaligned chunk bounds must fail the write");
            assert!(
                err.to_string().contains(expected_msg),
                "chunk_lens={chunk_lens:?}: expected {expected_msg:?}, got: {err}"
            );
        }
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

    /// Reads the zone table of the zoned `layout`.
    fn zone_table(layout: &LayoutRef, segments: &Arc<dyn SegmentSource>) -> VortexResult<ArrayRef> {
        let zones = &layout.children()?[1];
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

    /// The zone table that `layout` should hold for `column`: the partials of each aggregate the
    /// layout kept, computed over the rows of each zone as one array, so nothing is merged.
    fn expected_zone_table(layout: &LayoutRef, column: Column) -> VortexResult<ArrayRef> {
        let zoned_layout = layout.as_::<Zoned>();
        let mut ctx = SESSION.create_execution_ctx();
        let zones = arrays_of(column, zoned_layout.zone_len());
        let column_dtype = zones[0].dtype();

        let mut names = Vec::new();
        let mut fields = Vec::new();
        for aggregate_fn in zoned_layout.aggregate_fns().iter() {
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

        assert_eq!(layout.as_::<Zoned>().zone_len(), 5);
        assert_eq!(layout.as_::<Zoned>().nzones(), ROWS.div_ceil(5));
        assert_arrays_eq!(
            zone_table(&layout, &segments)?,
            expected_zone_table(&layout, column)?,
            &mut SESSION.create_execution_ctx()
        );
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
        assert_eq!(layout.as_::<Zoned>().nzones(), 2);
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
        let max_only = ZoneMapOptions::new(zone_len(2), [max]);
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
        let zone_len = |column: &LayoutRef| column.as_opt::<Zoned>().map(|zoned| zoned.zone_len());
        assert_eq!(zone_len(&columns[0]), Some(3));
        assert_eq!(zone_len(&columns[1]), Some(2));
        assert_eq!(zone_len(&nested[0]), Some(6));
        assert_eq!(zone_len(&nested[1]), Some(3));
        assert_eq!(
            columns[1]
                .as_::<Zoned>()
                .aggregate_fns()
                .iter()
                .map(|aggregate_fn| aggregate_fn.id())
                .collect::<Vec<_>>(),
            [Max.id()]
        );
        Ok(())
    }

    /// Neither `vortex.zoned` nor the legacy `vortex.stats` holds more than one zone table.
    #[rstest]
    #[case::zoned(LayoutWriterContext::new(ArrayContext::empty()))]
    #[case::legacy(
        LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]))
    )]
    fn several_zone_maps_per_column_are_rejected(#[case] ctx: LayoutWriterContext) {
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

        assert!(
            error.to_string().contains("at most one zone map"),
            "{error}"
        );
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
        let nan_count_only = ZoneMapOptions::new(zone_len(2), [NanCount.bind(EmptyOptions)]);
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
        assert!(columns[0].as_opt::<Zoned>().is_none());
        let floats = columns[1].as_::<Zoned>();
        assert_eq!(floats.zone_len(), 2);
        assert_eq!(
            floats
                .aggregate_fns()
                .iter()
                .map(|aggregate_fn| aggregate_fn.id())
                .collect::<Vec<_>>(),
            [NanCount.id()]
        );
        assert!(columns[2].as_opt::<Zoned>().is_none());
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
}
