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
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::BoundedMaxOptions;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::bounded_min::BoundedMinOptions;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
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
use crate::layouts::zoned::AggregateStatsAccumulator;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::legacy_stats::LegacyStatsStrategy;
use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
use crate::layouts::zoned::schema::zone_map_state_dtype;
use crate::layouts::zoned::zoned_v1_id;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// The number of rows in each zone of a default zone map.
const DEFAULT_ZONE_LEN: NonZeroU32 = NonZeroU32::new(8192).unwrap();

/// Says whether an override by dtype applies to a column of a dtype.
type DTypeMatcher = dyn Fn(&DType) -> bool + Send + Sync;

/// The aggregates stored in a zone map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ZoneMapAggregates {
    /// The default pruning aggregates that have a state for the dtype of the column: a null
    /// count, a NaN count for floating point columns, and a min and max, which are truncated for
    /// `Utf8` and `Binary` columns.
    ///
    /// A column whose dtype none of them has a state for gets no zone map, and the write does not
    /// report it.
    #[default]
    Default,
    /// Exactly these aggregates.
    ///
    /// They are not filtered by dtype: a write fails for a column whose dtype one of them has no
    /// state for, rather than leaving it out. An empty list writes no zone map.
    Explicit(Arc<[AggregateFnRef]>),
}

/// One zone map: a table holding one row of aggregate partials per `zone_len` rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZoneMapOptions {
    /// The number of rows in each zone. Only the final zone may be shorter.
    zone_len: NonZeroU32,
    /// The aggregate partials to store for each zone.
    aggregates: ZoneMapAggregates,
}

impl Default for ZoneMapOptions {
    /// The default pruning aggregates in 8,192-row zones.
    fn default() -> Self {
        Self::with_zone_len(DEFAULT_ZONE_LEN)
    }
}

impl ZoneMapOptions {
    /// A zone map of `zone_len`-row zones holding the default pruning aggregates for the dtype of
    /// its column: see [`ZoneMapAggregates::Default`].
    pub fn with_zone_len(zone_len: NonZeroU32) -> Self {
        Self {
            zone_len,
            aggregates: ZoneMapAggregates::Default,
        }
    }

    /// A zone map of `zone_len`-row zones holding exactly `aggregates`: see
    /// [`ZoneMapAggregates::Explicit`]. An aggregate that is listed more than once is stored once.
    pub fn new(zone_len: NonZeroU32, aggregates: impl IntoIterator<Item = AggregateFnRef>) -> Self {
        let mut unique: Vec<AggregateFnRef> = Vec::new();
        for aggregate in aggregates {
            if !unique.contains(&aggregate) {
                unique.push(aggregate);
            }
        }
        Self {
            zone_len,
            aggregates: ZoneMapAggregates::Explicit(unique.into()),
        }
    }

    /// The number of rows in each zone. Only the final zone may be shorter.
    pub fn zone_len(&self) -> NonZeroU32 {
        self.zone_len
    }

    /// The aggregate partials stored for each zone.
    pub fn aggregates(&self) -> &ZoneMapAggregates {
        &self.aggregates
    }
}

/// Configuration for building zoned layouts: the zone maps written for each column.
///
/// A column gets the zone maps set for its field path with [`Self::with_field`], or else those of
/// the last [`Self::with_type`] that matches its dtype, or else the default ones. The default is
/// one zone map of the default pruning aggregates in 8,192-row zones, unless
/// [`Self::with_zone_len`] or [`Self::with_default_zone_maps`] sets another. An empty list writes
/// no zone map.
///
/// A zone map stores either the default pruning aggregates for the dtype of its column or exactly
/// the aggregates it lists: see [`ZoneMapAggregates`]. An aggregate that has no value for any zone
/// of a column is not stored for that column.
///
/// **Note**: a column is written with at most one zone map for now, so a write that permits a
/// zoned layout fails for a column with more.
///
/// The input chunks need not line up with the zones: the writer cuts each chunk at the zone
/// boundaries and merges the partials of zones that span chunks.
///
/// When the write permits only the legacy `vortex.stats` layout, the writer takes only the zone
/// length from the column's zone map, since that layout stores a fixed set of statistics. It
/// writes one zone per input chunk, so its input must be partitioned into non-empty chunks of the
/// zone length, with at most one final partial chunk, and writing fails if a chunk violates these
/// bounds.
///
/// ```
/// # use std::num::NonZeroU32;
/// #
/// # use vortex_aggregates::max::Max;
/// # use vortex_array::aggregate_fn::AggregateFnVTableExt;
/// # use vortex_array::aggregate_fn::NumericalAggregateOpts;
/// # use vortex_array::dtype::DType;
/// # use vortex_array::dtype::FieldPath;
/// # use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
/// # use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
/// #
/// let zone_len = NonZeroU32::new(65_536).unwrap();
/// let max_only = ZoneMapOptions::new(zone_len, [Max.bind(NumericalAggregateOpts::skip_nans())]);
/// let options = ZonedLayoutOptions::default()
///     // No zone maps for binary columns.
///     .without_type(DType::is_binary)
///     // The default aggregates in coarse zones for string columns.
///     .with_type(DType::is_utf8, [ZoneMapOptions::with_zone_len(zone_len)])
///     // One coarse zone map holding only the max for the column `id`.
///     .with_field(FieldPath::from_name("id"), [max_only]);
/// ```
#[derive(Clone)]
pub struct ZonedLayoutOptions {
    /// The zone maps of a column that no override covers.
    default: Vec<ZoneMapOptions>,
    /// The zone maps of the columns whose dtype an override matches. A later override takes
    /// precedence over an earlier one.
    type_overrides: Vec<(Arc<DTypeMatcher>, Vec<ZoneMapOptions>)>,
    /// The zone maps of the column at exactly a path, whatever its dtype.
    field_overrides: HashMap<FieldPath, Vec<ZoneMapOptions>>,
    /// Number of chunks to compute aggregate partials in parallel.
    concurrency: NonZeroUsize,
}

impl Default for ZonedLayoutOptions {
    /// The default pruning aggregates in 8,192-row zones for every column.
    fn default() -> Self {
        Self::with_zone_len(DEFAULT_ZONE_LEN)
    }
}

/// Shows the zone maps of an override by dtype. Its matcher is a closure, which has nothing to
/// show.
struct TypeOverrideDebug<'a>(&'a [ZoneMapOptions]);

impl Debug for TypeOverrideDebug<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("")
            .field(&format_args!("<matcher>"))
            .field(&self.0)
            .finish()
    }
}

impl Debug for ZonedLayoutOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let type_overrides = self
            .type_overrides
            .iter()
            .map(|(_, zone_maps)| TypeOverrideDebug(zone_maps))
            .collect::<Vec<_>>();
        f.debug_struct("ZonedLayoutOptions")
            .field("default", &self.default)
            .field("type_overrides", &type_overrides)
            .field("field_overrides", &self.field_overrides)
            .field("concurrency", &self.concurrency)
            .finish()
    }
}

impl ZonedLayoutOptions {
    /// The default pruning aggregates in `zone_len`-row zones for every column.
    pub fn with_zone_len(zone_len: NonZeroU32) -> Self {
        Self {
            default: vec![ZoneMapOptions::with_zone_len(zone_len)],
            type_overrides: Vec::new(),
            field_overrides: HashMap::new(),
            concurrency: NonZeroUsize::new(get_available_parallelism().unwrap_or(1))
                .unwrap_or(NonZeroUsize::MIN),
        }
    }

    /// No zone maps for any column, for [`Self::with_type`] and [`Self::with_field`] to add them
    /// to the columns that need them.
    pub fn empty() -> Self {
        Self::default().with_default_zone_maps([])
    }

    /// Write `zone_maps` for the columns that no override by dtype or by field path covers. An
    /// empty list writes no zone map. The overrides stay as they are, whether they are set
    /// before or after.
    pub fn with_default_zone_maps(
        mut self,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        self.default = zone_maps.into_iter().collect();
        self
    }

    /// Write `zone_maps` for the columns whose dtype satisfies `matches`, and leave the zone
    /// maps of every other dtype as they are. An empty list writes no zone map.
    ///
    /// Every matching dtype gets the same zone maps, so each explicit aggregate must have a
    /// state for each of them.
    ///
    /// A later override takes precedence over an earlier one that matches the same dtype.
    pub fn with_type(
        mut self,
        matches: impl Fn(&DType) -> bool + Send + Sync + 'static,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        let zone_maps = zone_maps.into_iter().collect();
        self.type_overrides.push((Arc::new(matches), zone_maps));
        self
    }

    /// Write no zone map for the columns whose dtype satisfies `matches`.
    pub fn without_type(self, matches: impl Fn(&DType) -> bool + Send + Sync + 'static) -> Self {
        self.with_type(matches, [])
    }

    /// Write `zone_maps` for the column at exactly `field_path`, whatever its dtype. An empty
    /// list writes no zone map. Setting the same path again replaces its zone maps.
    ///
    /// A path does not apply to the columns nested under it: a zone length counts the rows of
    /// the column it is set for. A struct has no zone maps of its own, so a path to a struct
    /// matches nothing.
    ///
    /// The path of a list column is that of its lists, and [`Field::ElementType`] extends it to
    /// their elements, which a [`ListLayoutStrategy`] writes as a column of their own. Without
    /// that strategy the list is written as one column, and a path to its elements matches
    /// nothing.
    ///
    /// No path addresses a stream that is not a column: the validity of a struct, the offsets and
    /// validity of a list, or a zone table. They get the zone maps that their dtype has. The
    /// indexes of a column, and the codes and values of its dictionary, keep its path.
    ///
    /// A path that no column is written at is ignored, and the write does not report it.
    ///
    /// [`Field::ElementType`]: vortex_array::dtype::Field::ElementType
    /// [`ListLayoutStrategy`]: crate::layouts::list::writer::ListLayoutStrategy
    pub fn with_field(
        mut self,
        field_path: impl Into<FieldPath>,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        let zone_maps = zone_maps.into_iter().collect();
        self.field_overrides.insert(field_path.into(), zone_maps);
        self
    }

    /// Write no zone map for the column at exactly `field_path`.
    pub fn without_field(self, field_path: impl Into<FieldPath>) -> Self {
        self.with_field(field_path, [])
    }

    /// Set the number of chunks whose aggregate partials are computed in parallel.
    pub fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// The zone maps to write for the `dtype` column at `field_path`, each as its zone length and
    /// its aggregates: those of its field override, or else of the last override that matches
    /// its dtype, or else the default ones. A stream that is not a column has no path, and so no
    /// field override.
    ///
    /// Default aggregates are narrowed to those with a state for `dtype`. Explicit aggregates are
    /// returned as they are, for the writer to check once it knows that it writes a zone map. A
    /// zone map with no aggregates has no table to write, and is left out.
    fn resolve(
        &self,
        field_path: Option<&FieldPath>,
        dtype: &DType,
    ) -> Vec<(NonZeroU32, Arc<[AggregateFnRef]>)> {
        let field_override = field_path.and_then(|field_path| self.field_overrides.get(field_path));
        let type_override = || {
            let overrides = self.type_overrides.iter().rev();
            overrides
                .filter(|(matches, _)| matches(dtype))
                .map(|(_, zone_maps)| zone_maps)
                .next()
        };
        let zone_maps = field_override
            .or_else(type_override)
            .unwrap_or(&self.default);

        zone_maps
            .iter()
            .filter_map(|zone_map| {
                let aggregates = match &zone_map.aggregates {
                    ZoneMapAggregates::Default => default_aggregates_with_state(dtype),
                    ZoneMapAggregates::Explicit(aggregates) => Arc::clone(aggregates),
                };
                (!aggregates.is_empty()).then_some((zone_map.zone_len, aggregates))
            })
            .collect()
    }
}

/// The default pruning aggregates that have a zone map state for a column of `dtype`.
fn default_aggregates_with_state(dtype: &DType) -> Arc<[AggregateFnRef]> {
    // A zone map aggregates the nullable column: see `AggregateStatsAccumulator::try_new`.
    let column_dtype = dtype.as_nullable();
    default_zoned_aggregate_fns(dtype)
        .iter()
        .filter(|aggregate_fn| zone_map_state_dtype(&column_dtype, aggregate_fn).is_some())
        .cloned()
        .collect()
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
        let chosen = self.options.resolve(ctx.field_path(), stream.dtype());
        if chosen.is_empty() {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }
        // Fields of a nullable struct are written unmasked, so an aggregate over all their rows
        // sees values the logical column does not contain. Each chunk carries the definedness on its
        // rows, and each zone aggregates its logical column, null in the undefined rows.

        // A layout with one zone map is written as `vortex.zoned`, so that is the ID the write
        // must permit, not the in-memory ID of the layout. Readers before `vortex.zoned` only
        // know the legacy `vortex.stats` layout. If the write does not permit either layout, the
        // column gets no zone map, however many were chosen for it.
        let allows_zoned = ctx.allows_layout(&zoned_v1_id());
        if !allows_zoned && !ctx.allows_layout(&LegacyStats.id()) {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        // Neither `vortex.zoned` nor the legacy `vortex.stats` layout holds more than one zone
        // table.
        let [(zone_len, aggregates)] = chosen.as_slice() else {
            vortex_bail!(
                "A column is written with at most one zone map, got {}",
                chosen.len()
            );
        };
        let zone_len = NonZeroUsize::try_from(*zone_len)?;

        if !allows_zoned {
            let legacy = LegacyStatsStrategy::new(
                Arc::clone(&self.child),
                Arc::clone(&self.stats),
                zone_len,
                self.options.concurrency,
            );
            return legacy
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let dtype = stream.dtype().clone();
        // Explicit aggregates are exactly the ones to store. One that this dtype has no state
        // for fails the write: dropping it silently would leave a file that prunes worse than
        // the caller asked for, with nothing in the output saying so. The accumulator aggregates
        // the nullable column, so that is the dtype an aggregate needs a state for.
        let column_dtype = dtype.as_nullable();
        for aggregate_fn in aggregates.iter() {
            vortex_ensure!(
                zone_map_state_dtype(&column_dtype, aggregate_fn).is_some(),
                "Aggregate {} has no zone map state for a column of dtype {}",
                aggregate_fn.id(),
                dtype
            );
        }
        let zone_map = AggregateStatsAccumulator::try_new(&dtype, zone_len, aggregates)?;

        // An aggregate the context forbids fails the write too, like a forbidden array or
        // layout.
        for aggregate_fn in zone_map.aggregate_fns().iter() {
            if !ctx.allows_aggregate(&aggregate_fn.id()) {
                vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
            }
        }

        // Aggregate before forwarding chunks so the data child can reuse whole-chunk statistics.
        let compute_session = session.clone();
        let chunk_zone_map = zone_map.clone();
        let mut next_chunk_start = 0;

        let stream = stream
            .map(move |item| {
                // Assign offsets before spawning CPU tasks, while chunks are still in stream order.
                let chunk_start = next_chunk_start;

                if let Ok(chunk) = &item {
                    next_chunk_start += chunk.array().len();
                }

                let zone_map = chunk_zone_map.clone();
                let session = compute_session.clone();

                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk, defined) = item?.into_parts();

                    let aggregates = zone_map.aggregate_chunk(
                        &chunk,
                        &defined,
                        chunk_start,
                        &mut session.create_execution_ctx(),
                    )?;

                    Ok::<_, VortexError>((sequence_id, chunk, defined, aggregates))
                })
            })
            .buffered(self.options.concurrency.get());

        // `buffered` preserves input order even when CPU tasks finish out of order.
        let merge_zone_map = zone_map.clone();

        let stream = SequentialStreamAdapter::new(
            dtype,
            stream.map(move |item| {
                let (sequence_id, chunk, defined, aggregates) = item?;
                merge_zone_map.merge_chunk(aggregates)?;

                // The data child receives the same rows, and their definedness, e.g. for a list
                // writer to drop the elements of undefined lists.
                SequentialChunk::try_new(sequence_id, chunk, defined)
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

        let mut exec_ctx = session.create_execution_ctx();

        let Some((zone_table, aggregate_fns)) = zone_map.finish(&mut exec_ctx)? else {
            return Ok(data_layout);
        };

        // We must defer creating the stats table LayoutWriter until now, because the DType of
        // the table depends on which stats were successfully computed.
        let stats_stream = zone_table
            .into_array()
            .to_array_stream()
            .sequenced(eof.split_off());
        // The zone table is not the column, so no field path addresses it.
        let zones_layout = self
            .stats
            .write_stream(
                ctx.without_field_path(),
                Arc::clone(&segment_sink),
                stats_stream,
                eof,
                session,
            )
            .await?;

        Ok(ZonedLayout::try_new(data_layout, zones_layout, zone_len, aggregate_fns)?.into_layout())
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
    use vortex_aggregates::bounded_max::BoundedMax;
    use vortex_aggregates::bounded_min::BoundedMin;
    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_aggregates::sum::Sum;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::definedness::Definedness;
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
    use vortex_array::stats::Stat;
    use vortex_array::validity::Validity;
    use vortex_buffer::BufferAllocatorRef;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_expr::root;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::file_stats::contains_variant;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::ZonedMetadata;
    use crate::layouts::zoned::schema::aggregate_state_dtype;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;
    use crate::test::read_zone_field;
    use crate::test::read_zone_stats;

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
        let chunks = [
            buffer![1, 2, 3].into_array(),
            buffer![4, 5, 6].into_array(),
            buffer![7, 8, 9].into_array(),
        ];
        Ok(write_chunks(ctx, chunks.map(|chunk| (chunk, Definedness::new_true(3))))?.0)
    }

    fn write_chunk_lens(ctx: LayoutWriterContext, chunk_lens: &[usize]) -> VortexResult<LayoutRef> {
        let mut next_val = 0i32;
        let chunks = chunk_lens.iter().map(|&len| {
            let start = next_val;
            next_val += i32::try_from(len).vortex_expect("chunk len fits i32");
            let array = PrimitiveArray::from_iter(start..next_val).into_array();
            (array, Definedness::new_true(len))
        });
        Ok(write_chunks(ctx, chunks)?.0)
    }

    /// Write `chunks`, each with the definedness on its rows, as zones of three rows through `ctx`,
    /// returning the resulting layout and the segments it was written to.
    fn write_chunks(
        ctx: LayoutWriterContext,
        chunks: impl IntoIterator<Item = (ArrayRef, Definedness)>,
    ) -> VortexResult<(LayoutRef, Arc<TestSegments>)> {
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3),
        );
        let (mut ptr, eof) = SequenceId::root().split();
        let chunks: Vec<_> = chunks.into_iter().collect();
        let dtype = chunks[0].0.dtype().clone();
        let chunks: Vec<_> = chunks
            .into_iter()
            .map(|(chunk, defined)| SequentialChunk::try_new(ptr.advance(), chunk, defined))
            .collect();
        let stream = SequentialStreamAdapter::new(dtype, stream::iter(chunks)).sendable();

        let segments = Arc::new(TestSegments::default());
        let segments2 = Arc::clone(&segments);
        let layout = block_on(|handle: Handle| async move {
            let session = VortexSession::empty()
                .with::<LayoutSession>()
                .with::<RuntimeSession>()
                .with_handle(handle);
            strategy
                .write_stream(ctx, segments2, stream, eof, &session)
                .await
        })?;
        Ok((layout, segments))
    }

    /// Under a nullable ancestor, each zone aggregates its logical column, null in the rows the
    /// ancestor nulls out, so undefined values never widen the zone's bounds and count as nulls.
    #[test]
    fn defined_zones_aggregate_only_defined_rows() -> VortexResult<()> {
        let (layout, segments) = write_chunks(
            LayoutWriterContext::new(ArrayContext::empty()),
            [
                (
                    PrimitiveArray::from_option_iter([Some(1), Some(2), Some(3)]).into_array(),
                    Definedness::new_true(3),
                ),
                (
                    PrimitiveArray::from_option_iter([Some(-40), None, Some(6)]).into_array(),
                    Definedness::try_new(Mask::new_true(3), Mask::from_iter([false, true, true]))?,
                ),
                (
                    PrimitiveArray::from_option_iter([Some(7), Some(80), None]).into_array(),
                    Definedness::try_new(Mask::new_true(3), Mask::from_iter([true, false, false]))?,
                ),
            ],
        )?;
        assert!(layout.is::<Zoned>());
        // The metadata tells readers that the zone statistics describe the logical column.
        let serialized =
            crate::LayoutPlugin::serialize(&Zoned, layout.as_ref(), &VortexSession::empty())?;
        assert!(ZonedMetadata::deserialize(&serialized.metadata)?.logical_stats);

        let mut exec_ctx = VortexSession::empty().create_execution_ctx();
        let min = read_zone_stats(&layout, &segments, &Min.bind(Default::default()))?;
        assert_arrays_eq!(
            min,
            PrimitiveArray::from_option_iter([Some(1i32), Some(6), Some(7)]),
            &mut exec_ctx
        );
        let max = read_zone_stats(&layout, &segments, &Max.bind(Default::default()))?;
        assert_arrays_eq!(
            max,
            PrimitiveArray::from_option_iter([Some(3i32), Some(6), Some(7)]),
            &mut exec_ctx
        );
        // Undefined rows are null: the second zone has its own null and one undefined row, the
        // third zone two undefined rows, one of which is also null.
        let null_count = read_zone_stats(&layout, &segments, &NullCount.bind(EmptyOptions))?;
        assert_arrays_eq!(
            null_count,
            PrimitiveArray::from_option_iter([Some(0u64), Some(2), Some(2)]),
            &mut exec_ctx
        );
        Ok(())
    }

    /// A write that permits only the legacy stats layout records the logical values too.
    #[test]
    fn legacy_zones_aggregate_only_defined_rows() -> VortexResult<()> {
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
        let (layout, segments) = write_chunks(
            ctx,
            [
                (
                    PrimitiveArray::from_option_iter([Some(1), Some(2), Some(3)]).into_array(),
                    Definedness::new_true(3),
                ),
                (
                    PrimitiveArray::from_option_iter([Some(-40), None, Some(6)]).into_array(),
                    Definedness::try_new(Mask::new_true(3), Mask::from_iter([false, true, true]))?,
                ),
                (
                    PrimitiveArray::from_option_iter([Some(7), Some(80), None]).into_array(),
                    Definedness::try_new(Mask::new_true(3), Mask::from_iter([true, false, false]))?,
                ),
            ],
        )?;
        assert!(layout.is::<LegacyStats>());

        let mut exec_ctx = VortexSession::empty().create_execution_ctx();
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::Min.name())?,
            PrimitiveArray::from_option_iter([Some(1i32), Some(6), Some(7)]),
            &mut exec_ctx
        );
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::Max.name())?,
            PrimitiveArray::from_option_iter([Some(3i32), Some(6), Some(7)]),
            &mut exec_ctx
        );
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::NullCount.name())?,
            PrimitiveArray::from_option_iter([Some(0u64), Some(2), Some(2)]),
            &mut exec_ctx
        );

        // Non-nullable chunks whose definedness introduces undefined rows transition to nullable
        // inside `LegacyStatsStrategy::write_stream`.
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
        let (layout, segments) = write_chunks(
            ctx,
            [
                (buffer![1i32, 2, 3].into_array(), Definedness::new_true(3)),
                (
                    buffer![-40i32, 5, 6].into_array(),
                    Definedness::try_new(Mask::new_true(3), Mask::from_iter([false, true, true]))?,
                ),
            ],
        )?;
        assert!(layout.is::<LegacyStats>());
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::Min.name())?,
            PrimitiveArray::from_option_iter([Some(1i32), Some(5)]),
            &mut exec_ctx
        );
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::Max.name())?,
            PrimitiveArray::from_option_iter([Some(3i32), Some(6)]),
            &mut exec_ctx
        );
        assert_arrays_eq!(
            read_zone_field(&layout, &segments, Stat::NullCount.name())?,
            PrimitiveArray::from_option_iter([Some(0u64), Some(1)]),
            &mut exec_ctx
        );
        Ok(())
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
        let zone_map = &layout.as_::<Zoned>().zone_maps()[0];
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
        let layout = write_chunk_lens(LayoutWriterContext::new(ArrayContext::empty()), chunk_lens)?;

        assert_eq!(layout.row_count(), 6);
        assert_eq!(layout.as_::<Zoned>().child_row_count(1), 2);
        Ok(())
    }

    /// A stream with no rows has no zones, so the data child is written without a zone map.
    #[test]
    fn a_stream_of_empty_chunks_writes_no_zone_map() -> VortexResult<()> {
        let layout = write_chunk_lens(LayoutWriterContext::new(ArrayContext::empty()), &[0])?;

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
                .with_field(FieldPath::from_name("b"), [max_only])
                .without_field(FieldPath::from_name("c"))
                .with_field(
                    FieldPath::from_name("c").push("d"),
                    [ZoneMapOptions::with_zone_len(zone_len(6))],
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

    /// Neither `vortex.zoned` nor the legacy `vortex.stats` holds more than one zone table.
    #[rstest]
    #[case::zoned(LayoutWriterContext::new(ArrayContext::empty()))]
    #[case::legacy(
        LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]))
    )]
    fn several_zone_maps_per_column_are_rejected(#[case] ctx: LayoutWriterContext) {
        let two_zone_maps = [3, 5].map(|rows| ZoneMapOptions::with_zone_len(zone_len(rows)));
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_default_zone_maps(two_zone_maps),
        );

        let error = write_with(ctx, strategy, buffer![1i32, 2, 3].into_array())
            .err()
            .vortex_expect("several zone maps must fail the write");

        assert!(
            error.to_string().contains("at most one zone map"),
            "{error}"
        );
    }

    /// A write that permits no zoned layout writes no zone map, so it does not matter that a
    /// column has more of them than a layout holds.
    #[test]
    fn several_zone_maps_write_none_where_no_zoned_layout_is_permitted() -> VortexResult<()> {
        let two_zone_maps = [3, 5].map(|rows| ZoneMapOptions::with_zone_len(zone_len(rows)));
        let strategy = ZonedStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_default_zone_maps(two_zone_maps),
        );
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([Flat.id()]));

        let (_, layout) = write_with(ctx, strategy, buffer![1i32, 2, 3].into_array())?;

        assert!(layout.is::<Flat>());
        Ok(())
    }

    /// The zone table of a column is not that column, so the field override of the column does
    /// not reach a zoned strategy that writes the zone table.
    #[test]
    fn a_field_path_does_not_address_the_zone_table() -> VortexResult<()> {
        let max = Max.bind(NumericalAggregateOpts::skip_nans());
        let max_only = ZoneMapOptions::new(zone_len(2), [max]);
        let options = zoned(3).with_field(FieldPath::root(), [max_only]);
        let zone_tables = ZonedStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            options.clone(),
        );
        let strategy = ZonedStrategy::new(FlatLayoutStrategy::default(), zone_tables, options);

        let (_, layout) = write(strategy, buffer![1i32, 2, 3, 4, 5, 6].into_array())?;

        assert_eq!(zone_map_of(&layout).map(|(len, _)| len), Some(2));
        let zone_table = &layout.children()?[1];
        assert_eq!(zone_map_of(zone_table).map(|(len, _)| len), Some(3));
        Ok(())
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
            .without_type(DType::is_primitive)
            .with_type(DType::is_float, [nan_count_only])
            .without_type(DType::is_utf8);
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

    /// The default zone maps are those of the columns that no override covers, so replacing
    /// them keeps an override by dtype that was set before.
    #[test]
    fn default_zone_maps_leave_type_overrides_alone() -> VortexResult<()> {
        let array = StructArray::from_fields(&[
            ("ints", buffer![1i32, 2, 3, 4, 5, 6].into_array()),
            (
                "strings",
                VarBinViewArray::from_iter_str(["a", "b", "c", "d", "e", "f"]).into_array(),
            ),
        ])?
        .into_array();
        let options = zoned(3)
            .without_type(DType::is_utf8)
            .with_default_zone_maps([ZoneMapOptions::with_zone_len(zone_len(2))]);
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
        let zone_len = |column: &LayoutRef| zone_map_of(column).map(|(zone_len, _)| zone_len);
        assert_eq!(zone_len(&columns[0]), Some(2));
        assert_eq!(zone_len(&columns[1]), None);
        Ok(())
    }

    /// Empty options write a zone map only for the columns that an override names.
    #[test]
    fn empty_options_write_only_the_zone_maps_of_overrides() -> VortexResult<()> {
        let column = || buffer![1i32, 2, 3, 4, 5, 6].into_array();
        let array = StructArray::from_fields(&[("a", column()), ("b", column())])?.into_array();
        let by_twos = [ZoneMapOptions::with_zone_len(zone_len(2))];
        let options = ZonedLayoutOptions::empty().with_field(FieldPath::from_name("b"), by_twos);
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
        let zone_len = |column: &LayoutRef| zone_map_of(column).map(|(zone_len, _)| zone_len);
        assert_eq!(zone_len(&columns[0]), None);
        assert_eq!(zone_len(&columns[1]), Some(2));
        Ok(())
    }

    /// A zone map with no aggregates has no table to write, so it does not count as one of the
    /// zone maps of its column.
    #[test]
    fn a_zone_map_without_aggregates_is_not_written() -> VortexResult<()> {
        let zone_maps = [
            ZoneMapOptions::new(zone_len(2), []),
            ZoneMapOptions::with_zone_len(zone_len(3)),
        ];
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_field(FieldPath::root(), zone_maps),
        );

        let (_, layout) = write(strategy, buffer![1i32, 2, 3].into_array())?;

        assert_eq!(zone_map_of(&layout).map(|(zone_len, _)| zone_len), Some(3));
        Ok(())
    }

    /// An aggregate that a zone map lists more than once is stored once.
    #[test]
    fn a_repeated_aggregate_is_stored_once() {
        let max = Max.bind(NumericalAggregateOpts::skip_nans());
        let zone_map = ZoneMapOptions::new(zone_len(3), [max.clone(), max.clone()]);
        assert_eq!(zone_map, ZoneMapOptions::new(zone_len(3), [max]));
    }

    /// The zone maps name exactly the aggregates to store, so one that the column's dtype has
    /// no state for fails the write and is not left out.
    #[test]
    fn an_aggregate_without_state_for_the_dtype_fails_the_write() {
        let sum = Sum.bind(NumericalAggregateOpts::default());
        let with_sum = ZoneMapOptions::new(zone_len(3), [sum]);
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3).with_field(FieldPath::root(), [with_sum]),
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
