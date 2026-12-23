//! Write-time assembly for zoned layouts.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use itertools::Itertools;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::BoundedMaxOptions;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::bounded_min::BoundedMinOptions;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_aggregates::variant_keys::VariantKeys;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::dtype::DType;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::layouts::zoned::AggregateStatsAccumulator;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::default_bounded_stat_max_bytes;
use crate::layouts::zoned::legacy_stats::LegacyStatsStrategy;
use crate::layouts::zoned::schema::zone_map_state_dtype;
use crate::layouts::zoned::zoned_v1_id;
use crate::layouts::zoned::zoned_v2_id;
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
type DTypeMatcher = Arc<dyn Fn(&DType) -> bool + Send + Sync>;

/// The aggregates stored in a zone map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ZoneMapAggregates {
    /// The default pruning aggregates that have a state for the dtype of the column: a null
    /// count, a NaN count for floating point columns, and a min and max, which are truncated for
    /// `Utf8` and `Binary` columns. Variant fields at any depth can also track their
    /// object keys when the write edition permits it. Containers with Variant storage
    /// support only their own null count.
    ///
    /// A column whose dtype none of them has a state for gets no zone map, and the write does not
    /// report it.
    #[default]
    Default,
    /// Exactly these aggregates.
    ///
    /// The write fails if the writer cannot compute or store an aggregate for the column's
    /// dtype. An empty list writes no zone map.
    Explicit(Arc<[AggregateFnRef]>),
}

impl ZoneMapAggregates {
    fn resolve(&self, dtype: &DType, ctx: &LayoutWriterContext) -> Option<Arc<[AggregateFnRef]>> {
        let aggregates = match self {
            Self::Default => default_aggregates_with_state(dtype, ctx),
            Self::Explicit(aggregates) => Arc::clone(aggregates),
        };
        (!aggregates.is_empty()).then_some(aggregates)
    }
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
        Self::default_with_zone_len(DEFAULT_ZONE_LEN)
    }
}

impl ZoneMapOptions {
    /// A zone map of `zone_len`-row zones holding the default pruning aggregates for the dtype of
    /// its column: see [`ZoneMapAggregates::Default`].
    pub fn default_with_zone_len(zone_len: NonZeroU32) -> Self {
        Self {
            zone_len,
            aggregates: ZoneMapAggregates::Default,
        }
    }

    /// A zone map of `zone_len`-row zones holding exactly `aggregates`: see
    /// [`ZoneMapAggregates::Explicit`].
    pub fn new(zone_len: NonZeroU32, aggregates: impl IntoIterator<Item = AggregateFnRef>) -> Self {
        Self {
            zone_len,
            aggregates: ZoneMapAggregates::Explicit(aggregates.into_iter().collect()),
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
/// A column gets the zone maps of the last [`Self::with_type_zone_maps`] that matches its dtype,
/// or else the default ones. The default is one zone map of the default pruning aggregates in
/// 8,192-row zones, unless [`Self::with_one_default_zone`] or [`Self::with_default_zone_maps`]
/// sets another. An empty list writes no zone map.
///
/// A zone map stores either the default pruning aggregates for the dtype of its column or exactly
/// the aggregates it lists: see [`ZoneMapAggregates`]. An aggregate that has no value for any zone
/// of a column is not stored for that column.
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
/// # use std::num::NonZeroU32;
/// #
/// # use vortex_aggregates::max::Max;
/// # use vortex_array::aggregate_fn::AggregateFnVTableExt;
/// # use vortex_array::aggregate_fn::NumericalAggregateOpts;
/// # use vortex_array::dtype::DType;
/// # use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
/// # use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
/// #
/// let zone_len = NonZeroU32::new(65_536).unwrap();
/// let max_only = ZoneMapOptions::new(zone_len, [Max.bind(NumericalAggregateOpts::skip_nans())]);
/// let options = ZonedLayoutOptions::default()
///     // No zone maps for binary columns.
///     .with_type_zone_maps(DType::is_binary, [])
///     // The default aggregates in coarse zones for string columns.
///     .with_type_zone_maps(DType::is_utf8, [ZoneMapOptions::default_with_zone_len(zone_len)])
///     // One coarse zone map holding only the max for floating point columns.
///     .with_type_zone_maps(DType::is_float, [max_only]);
/// ```
#[derive(Clone)]
pub struct ZonedLayoutOptions {
    /// The zone maps of a column that no override covers.
    default: Vec<ZoneMapOptions>,
    file_stats: Option<ZoneMapAggregates>,
    /// The zone maps of the columns whose dtype an override matches. A later override takes
    /// precedence over an earlier one.
    type_overrides: Vec<(DTypeMatcher, Vec<ZoneMapOptions>)>,
    /// Number of chunks to compute aggregate partials in parallel.
    concurrency: NonZeroUsize,
}

impl Default for ZonedLayoutOptions {
    /// The default pruning aggregates in 8,192-row zones for every column.
    fn default() -> Self {
        Self::with_one_default_zone(DEFAULT_ZONE_LEN)
    }
}

impl ZonedLayoutOptions {
    /// The default pruning aggregates in `zone_len`-row zones for every column.
    pub fn with_one_default_zone(zone_len: NonZeroU32) -> Self {
        Self {
            default: vec![ZoneMapOptions::default_with_zone_len(zone_len)],
            type_overrides: Vec::new(),
            file_stats: None,
            concurrency: NonZeroUsize::new(get_available_parallelism().unwrap_or(1))
                .unwrap_or(NonZeroUsize::MIN),
        }
    }

    /// Write `zone_maps` for the columns that no override by dtype covers. An empty list writes
    /// no zone map. The overrides stay as they are, whether they are set before or after.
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
    pub fn with_type_zone_maps(
        mut self,
        matches: impl Fn(&DType) -> bool + Send + Sync + 'static,
        zone_maps: impl IntoIterator<Item = ZoneMapOptions>,
    ) -> Self {
        let zone_maps = zone_maps.into_iter().collect();
        self.type_overrides.push((Arc::new(matches), zone_maps));
        self
    }

    /// Set the number of chunks whose aggregate partials are computed in parallel.
    pub fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Prepend a summary of the column with its default aggregates. A column
    /// longer than the wire format's maximum zone width uses one row per
    /// `u32::MAX` input rows, plus a final row for any remainder.
    pub fn with_file_stats(mut self) -> Self {
        self.file_stats = Some(ZoneMapAggregates::Default);
        self
    }

    /// Choose the aggregates for the whole column independently of the pruning zones.
    pub fn with_file_stats_aggregates(
        mut self,
        aggregates: impl IntoIterator<Item = AggregateFnRef>,
    ) -> Self {
        self.file_stats = Some(ZoneMapAggregates::Explicit(
            aggregates.into_iter().collect(),
        ));
        self
    }

    /// The zone maps to write for a column of `dtype`, each as its zone length and its
    /// aggregates: those of the last override that matches the dtype, or else the default ones.
    ///
    /// Default aggregates are narrowed to those with a state for `dtype`. Explicit aggregates are
    /// returned as they are, for the writer to check once it knows that it writes a zone map. A
    /// zone map with no aggregates has no table to write, and is left out.
    fn resolve(
        &self,
        dtype: &DType,
        ctx: &LayoutWriterContext,
    ) -> Vec<(NonZeroU32, Arc<[AggregateFnRef]>)> {
        let type_override = self
            .type_overrides
            .iter()
            .rev()
            .find(|(matches, _)| matches(dtype))
            .map(|(_, zone_maps)| zone_maps);
        let zone_maps = type_override.unwrap_or(&self.default);

        zone_maps
            .iter()
            .filter_map(|zone_map| {
                Some((zone_map.zone_len, zone_map.aggregates.resolve(dtype, ctx)?))
            })
            .collect()
    }
}

/// The default pruning aggregates that have a zone map state for a column of `dtype`.
fn default_aggregates_with_state(
    dtype: &DType,
    ctx: &LayoutWriterContext,
) -> Arc<[AggregateFnRef]> {
    // A zone map aggregates the nullable column: see `AggregateStatsAccumulator::try_new`.
    let column_dtype = dtype.as_nullable();
    // Older editions keep their existing statistics. Explicit requests are still
    // checked against the write context below.
    let keys = dtype
        .is_variant()
        .then(|| VariantKeys.bind(EmptyOptions))
        .filter(|keys| ctx.allows_aggregate(&keys.id()));
    default_pruning_aggregate_fns(dtype)
        .iter()
        .chain(keys.iter())
        .filter(|aggregate_fn| zone_map_state_dtype(&column_dtype, aggregate_fn).is_some())
        .cloned()
        .collect()
}

/// Writes a data child plus an auxiliary per-zone stats child for each zone map, choosing the
/// zone maps of each column by its dtype.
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
        let chosen = self.options.resolve(stream.dtype(), &ctx);
        let file_stats = self
            .options
            .file_stats
            .as_ref()
            .and_then(|aggs| aggs.resolve(stream.dtype(), &ctx));
        if chosen.is_empty() && file_stats.is_none() {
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

        if file_stats.is_some() && !ctx.allows_layout(&zoned_v2_id()) {
            vortex_bail!("Whole-column zone maps require {}", zoned_v2_id());
        }
        if !allows_zoned {
            // The legacy layout holds one zone table.
            let [(zone_len, _)] = chosen.as_slice() else {
                vortex_bail!(
                    "{} zone maps for one column cannot be written as legacy vortex.stats",
                    chosen.len()
                );
            };
            let legacy = LegacyStatsStrategy::new(
                Arc::clone(&self.child),
                Arc::clone(&self.stats),
                NonZeroUsize::try_from(*zone_len)?,
                self.options.concurrency,
            );
            return legacy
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
        // Keep the whole-column accumulator last so it can reuse fine-zone partials.
        let has_file_stats = file_stats.is_some();
        let zone_maps = chosen
            .into_iter()
            .map(|(len, aggs)| {
                AggregateStatsAccumulator::try_new(&dtype, NonZeroUsize::try_from(len)?, aggs)
            })
            .chain(file_stats.map(|aggs| {
                AggregateStatsAccumulator::try_new(
                    &dtype,
                    NonZeroUsize::try_from(NonZeroU32::MAX)?,
                    aggs,
                )
            }))
            .collect::<VortexResult<Arc<[_]>>>()?;

        // An aggregate the context forbids fails the write too, like a forbidden array or
        // layout.
        for zone_map in zone_maps.iter() {
            for aggregate_fn in zone_map.aggregate_fns() {
                if !ctx.allows_aggregate(&aggregate_fn.id()) {
                    vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
                }
            }
        }

        // Aggregate before forwarding chunks so the data child can reuse whole-chunk statistics.
        // Each zone map cuts the chunk at its own zone boundaries.
        let compute_session = session.clone();
        let chunk_zone_maps = Arc::clone(&zone_maps);
        let mut next_chunk_start = 0;

        let stream = stream
            .map(move |item| {
                // Assign offsets before spawning CPU tasks, while chunks are still in stream order.
                let chunk_start = next_chunk_start;

                if let Ok(chunk) = &item {
                    next_chunk_start += chunk.array().len();
                }

                let zone_maps = Arc::clone(&chunk_zone_maps);
                let session = compute_session.clone();

                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk, defined) = item?.into_parts();

                    let mut exec_ctx = session.create_execution_ctx();
                    let fine = &zone_maps[..zone_maps.len() - usize::from(has_file_stats)];
                    let mut aggregates = fine
                        .iter()
                        .map(|zone_map| {
                            zone_map.aggregate_chunk(&chunk, &defined, chunk_start, &mut exec_ctx)
                        })
                        .collect::<VortexResult<Vec<_>>>()?;

                    if has_file_stats {
                        aggregates.push(zone_maps[fine.len()].aggregate_file_chunk(
                            &chunk,
                            &defined,
                            chunk_start,
                            fine,
                            &aggregates,
                            &mut exec_ctx,
                        )?);
                    }
                    Ok::<_, VortexError>((sequence_id, chunk, defined, aggregates))
                })
            })
            .buffered(self.options.concurrency.get());

        // `buffered` preserves input order even when CPU tasks finish out of order.
        let merge_zone_maps = Arc::clone(&zone_maps);

        let stream = SequentialStreamAdapter::new(
            dtype,
            stream.map(move |item| {
                let (sequence_id, chunk, defined, aggregates) = item?;
                for (zone_map, aggregates) in merge_zone_maps.iter().zip_eq(aggregates) {
                    zone_map.merge_chunk(aggregates)?;
                }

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

        // The last zone can be partial. Only an empty stream has no zones to write.
        let mut zone_tables = zone_maps
            .iter()
            .map(|zone_map| Ok((zone_map.zone_len(), zone_map.finish()?)))
            .collect::<VortexResult<Vec<_>>>()?;

        if has_file_stats && data_layout.row_count() > 0 {
            zone_tables.rotate_right(1);
            let width = data_layout.row_count().min(u64::from(u32::MAX));
            zone_tables[0].0 = NonZeroUsize::try_from(usize::try_from(width)?)?;
        }

        let mut written = Vec::new();
        for (zone_len, zone_table) in zone_tables {
            let Some(table) = zone_table else {
                continue;
            };
            let stats_stream = table
                .array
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
            written.push((zones_layout, zone_len, table.aggregate_fns));
        }

        if written.is_empty() {
            return Ok(data_layout);
        }
        Ok(ZonedLayout::try_new_with_zone_maps(data_layout, written)?.into_layout())
    }
}

pub(crate) fn default_pruning_aggregate_fns(dtype: &DType) -> [AggregateFnRef; 4] {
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
    [
        max,
        min,
        NanCount.bind(EmptyOptions),
        NullCount.bind(EmptyOptions),
    ]
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::LazyLock;

    use futures::stream;
    use rstest::rstest;
    use vortex_aggregates::bounded_max::BoundedMax;
    use vortex_aggregates::bounded_min::BoundedMin;
    use vortex_aggregates::count::Count;
    use vortex_aggregates::first::First;
    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_aggregates::sum::Sum;
    use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::definedness::Definedness;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::builder_with_capacity_in;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::dtype::proto::dtype as pb;
    use vortex_array::dtype::proto::dtype::d_type::DtypeType;
    use vortex_array::scalar::Scalar;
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
    use crate::LayoutId;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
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
    #[case::variant_in_list(DType::List(
        Arc::new(DType::Variant(Nullability::Nullable)),
        Nullability::Nullable
    ))]
    #[case::variant_in_union(DType::Union(
        UnionVariants::new(["v"].into(), vec![DType::Variant(Nullability::Nullable)])
            .vortex_expect("valid union"),
        Nullability::NonNullable
    ))]
    #[case::variant_storage(variant_extension())]
    fn variant_zone_stats_respect_type_and_edition(#[case] dtype: DType) {
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let mut expected = vec![NullCount.bind(EmptyOptions)];
        if dtype.is_variant() {
            expected.push(VariantKeys.bind(EmptyOptions));
        }
        assert_eq!(
            default_aggregates_with_state(&dtype, &ctx).as_ref(),
            expected
        );
        let restricted = ctx.with_allowed_aggregates(HashSet::from_iter([NullCount.id()]));
        assert_eq!(
            default_aggregates_with_state(&dtype, &restricted).as_ref(),
            &[NullCount.bind(EmptyOptions)]
        );
        assert!(zone_map_state_dtype(&dtype, &First.bind(EmptyOptions)).is_none());
        // Count has a u64 state, so filtering out Variant states alone would let it through.
        assert!(zone_map_state_dtype(&dtype, &Count.bind(Default::default())).is_none());
    }

    fn variant_extension() -> DType {
        let session = VortexSession::empty();
        session.allow_unknown();
        let storage = pb::DType {
            dtype_type: Some(DtypeType::Variant(pb::Variant { nullable: true })),
        };
        let extension = pb::Extension {
            id: "test.variant".to_string(),
            storage_dtype: Some(Box::new(storage)),
            metadata: None,
        };
        DType::from_proto(
            &pb::DType {
                dtype_type: Some(DtypeType::Extension(Box::new(extension))),
            },
            &session,
        )
        .vortex_expect("variant-backed extension")
    }

    #[rstest]
    fn variant_zones_count_only_sql_nulls(#[values(false, true)] legacy: bool) -> VortexResult<()> {
        let mut ctx = LayoutWriterContext::new(ArrayContext::empty());
        if legacy {
            ctx = ctx.with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
        }
        let sql_null = Scalar::null(DType::Variant(Nullability::Nullable));
        let variant_null = Scalar::variant(Scalar::null(DType::Null)).into_nullable();
        let (layout, segments) = write_chunks(
            ctx,
            [
                (
                    ConstantArray::new(variant_null, 3).into_array(),
                    Definedness::new_true(3),
                ),
                (
                    ConstantArray::new(sql_null, 2).into_array(),
                    Definedness::new_true(2),
                ),
            ],
        )?;
        let counts = if legacy {
            read_zone_field(&layout, &segments, Stat::NullCount.name())?
        } else {
            read_zone_stats(&layout, &segments, &NullCount.bind(EmptyOptions))?
        };
        assert_arrays_eq!(
            counts,
            PrimitiveArray::from_option_iter([Some(0u64), Some(2)]),
            &mut VortexSession::empty().create_execution_ctx()
        );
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
    fn default_zone_maps_omit_list_bounds() {
        let dtype = DType::list(PType::I32, Nullability::Nullable);
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let defaults = default_aggregates_with_state(&dtype, &ctx);

        assert!(!defaults.contains(&Min.bind(Default::default())));
        assert!(!defaults.contains(&Max.bind(Default::default())));
    }

    #[test]
    fn default_aggregates_bound_variable_length_min_max() {
        let aggregate_fns = default_pruning_aggregate_fns(&DType::Utf8(Nullability::NonNullable));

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
        let aggregate_fns = default_pruning_aggregate_fns(&PType::I32.into());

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
        let aggregate_fns = default_pruning_aggregate_fns(&dtype);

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
        ZonedLayoutOptions::with_one_default_zone(self::zone_len(zone_len))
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
        let by_fives = ZoneMapOptions::default_with_zone_len(zone_len(5));
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_default_zone_maps([by_fives, max_only]),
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

    /// Neither `vortex.zoned` nor the legacy `vortex.stats` holds more than one zone table, so a
    /// write that does not permit `vortex.zoned.v2` fails for a column with several zone maps.
    #[rstest]
    #[case::legacy_stats(LegacyStats.id(), "cannot be written as legacy vortex.stats")]
    #[case::zoned(zoned_v1_id(), "need layout vortex.zoned.v2")]
    fn several_zone_maps_need_vortex_zoned_v2(#[case] permitted: LayoutId, #[case] expected: &str) {
        let ctx = LayoutWriterContext::new(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([permitted]));
        let two_zone_maps =
            [3, 5].map(|rows| ZoneMapOptions::default_with_zone_len(zone_len(rows)));
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_default_zone_maps(two_zone_maps),
        );

        let error = write_with(ctx, strategy, buffer![1i32, 2, 3].into_array())
            .err()
            .vortex_expect("several zone maps must fail the write");

        assert!(error.to_string().contains(expected), "{error}");
    }

    /// A write that permits no zoned layout writes no zone map, so it does not matter that a
    /// column has more of them than a layout holds.
    #[test]
    fn several_zone_maps_write_none_where_no_zoned_layout_is_permitted() -> VortexResult<()> {
        let two_zone_maps =
            [3, 5].map(|rows| ZoneMapOptions::default_with_zone_len(zone_len(rows)));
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
            .with_type_zone_maps(DType::is_primitive, [])
            .with_type_zone_maps(DType::is_float, [nan_count_only])
            .with_type_zone_maps(DType::is_utf8, []);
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
            .with_type_zone_maps(DType::is_utf8, [])
            .with_default_zone_maps([ZoneMapOptions::default_with_zone_len(zone_len(2))]);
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

    /// With no default zone maps, only the columns that an override matches get a zone map.
    #[test]
    fn no_default_zone_maps_write_only_the_zone_maps_of_overrides() -> VortexResult<()> {
        let array = StructArray::from_fields(&[
            ("ints", buffer![1i32, 2, 3, 4, 5, 6].into_array()),
            ("floats", buffer![1f64, 2., 3., 4., 5., 6.].into_array()),
        ])?
        .into_array();
        let by_twos = [ZoneMapOptions::default_with_zone_len(zone_len(2))];
        let options = ZonedLayoutOptions::default()
            .with_default_zone_maps([])
            .with_type_zone_maps(DType::is_float, by_twos);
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
            ZoneMapOptions::default_with_zone_len(zone_len(3)),
        ];
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::default().with_default_zone_maps(zone_maps),
        );

        let (_, layout) = write(strategy, buffer![1i32, 2, 3].into_array())?;

        assert_eq!(zone_map_of(&layout).map(|(zone_len, _)| zone_len), Some(3));
        Ok(())
    }

    #[rstest]
    #[case::string_sum(
        Sum.bind(NumericalAggregateOpts::default()),
        VarBinViewArray::from_iter_str(["a", "b", "c"]).into_array(),
    )]
    #[case::list_min(Min.bind(NumericalAggregateOpts::default()), {
        let element = DType::from(PType::I32);
        let list = Scalar::list(element, vec![1i32.into()], Nullability::Nullable);
        ConstantArray::new(list, 3).into_array()
    })]
    fn unsupported_explicit_aggregate_fails_the_write(
        #[case] aggregate: AggregateFnRef,
        #[case] array: ArrayRef,
    ) {
        let zone_map = ZoneMapOptions::new(zone_len(3), [aggregate]);
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned(3).with_default_zone_maps([zone_map]),
        );

        let error = write(strategy, array)
            .err()
            .vortex_expect("the requested aggregate has no zone map state for this dtype");

        assert!(
            error.to_string().contains("has no zone map state"),
            "{error}"
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn file_zones_split_chunks_at_the_wire_limit() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let width = NonZeroUsize::try_from(NonZeroU32::MAX)?;
        let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let file = AggregateStatsAccumulator::try_new(
            &dtype,
            width,
            Arc::from([NullCount.bind(EmptyOptions)]),
        )?;
        // A constant represents the first four billion rows without allocating them.
        let mut start = 0;
        for len in [width.get() - 1, 3] {
            let chunk = ConstantArray::new(Scalar::null(dtype.clone()), len).into_array();
            let states = file.aggregate_file_chunk(
                &chunk,
                &Definedness::new_true(len),
                start,
                &[],
                &[],
                &mut ctx,
            )?;
            file.merge_chunk(states)?;
            start += len;
        }
        let table = file.finish()?.vortex_expect("nonempty input").array;
        assert_eq!(table.len(), 2);
        let counts = table.unmasked_field(0);
        for (row, count) in [u64::from(u32::MAX), 2].into_iter().enumerate() {
            assert_eq!(
                counts
                    .execute_scalar(row, &mut ctx)?
                    .as_primitive()
                    .as_::<u64>(),
                Some(count)
            );
        }
        Ok(())
    }

    #[test]
    fn whole_column_zone_map_rolls_up_shared_aggregates() -> VortexResult<()> {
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
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let mut aggregates = default_aggregates_with_state(column.dtype(), &ctx).to_vec();
        aggregates.push(size_agg.clone());
        let options = ZonedLayoutOptions::with_one_default_zone(zone_len(3))
            .with_file_stats_aggregates(aggregates);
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
        let table = zone_table(&layout, &segments, 0)?.execute::<StructArray>(&mut ctx)?;

        let mut find_scalar = |agg: AggregateFnRef| -> VortexResult<Scalar> {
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
