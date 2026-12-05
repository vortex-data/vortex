//! Write-time assembly for zoned layouts.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use parking_lot::Mutex;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMinOptions;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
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
use crate::layouts::zoned::LegacyStatsAccumulator;
use crate::layouts::zoned::LegacyStatsLayout;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::legacy_stat_values;
use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Configuration for building zoned layouts.
///
/// The input chunks need not line up with the zones: the writer cuts each chunk at the zone
/// boundaries and merges the partials of zones that span chunks.
///
/// The legacy `vortex.stats` writer is the exception. It writes one zone per input chunk, so
/// its input must be partitioned into non-empty chunks of `block_size` rows, with at most one
/// final partial chunk of fewer than `block_size` rows, and writing fails if a chunk violates
/// these bounds.
pub struct ZonedLayoutOptions {
    /// The number of rows in each zone. Only the final zone may be shorter.
    pub block_size: NonZeroUsize,
    /// The aggregate partials to collect for each zone.
    ///
    /// If set, this list replaces the defaults. Otherwise, the writer uses min, max, NaN
    /// count, and null count where the input dtype supports them.
    pub aggregate_fns: Option<Arc<[AggregateFnRef]>>,
    /// Number of chunks to compute aggregate partials in parallel.
    pub concurrency: NonZeroUsize,
}

impl Default for ZonedLayoutOptions {
    fn default() -> Self {
        Self {
            block_size: unsafe { NonZeroUsize::new_unchecked(8192) },
            aggregate_fns: None,
            concurrency: unsafe {
                NonZeroUsize::new_unchecked(get_available_parallelism().unwrap_or(1))
            },
        }
    }
}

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
        let aggregate_fns = self
            .options
            .aggregate_fns
            .clone()
            .unwrap_or_else(|| default_zoned_aggregate_fns(stream.dtype()));
        // Fields of a nullable struct are written unmasked, so an aggregate over all their rows
        // sees values the logical column does not contain. Each chunk carries the definedness on its
        // rows, and each zone aggregates its logical column, null in the undefined rows.

        // Readers before `vortex.zoned` only know the legacy `vortex.stats` layout. If the write
        // does not permit either layout, the column gets no zone map.
        if !ctx.allows_layout(&Zoned.id()) {
            if ctx.allows_layout(&LegacyStats.id()) {
                return self
                    .write_legacy_stream(ctx, segment_sink, stream, eof, session)
                    .await;
            }

            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let block_size = self.options.block_size;
        let dtype = stream.dtype().clone();
        let zone_map = AggregateStatsAccumulator::try_new(&dtype, block_size, &aggregate_fns)?;

        // The accumulator has dropped the aggregates this dtype cannot hold, leaving the ones
        // this write would record. An aggregate the context forbids fails the write, like a
        // forbidden array or layout: dropping it silently would leave a file that prunes worse
        // than the caller asked for, with nothing in the output saying so.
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
        let zones_layout = self
            .stats
            .write_stream(ctx, Arc::clone(&segment_sink), stats_stream, eof, session)
            .await?;

        Ok(
            ZonedLayout::try_new(data_layout, zones_layout, block_size, aggregate_fns)?
                .into_layout(),
        )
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
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let stats_accumulator = Arc::new(Mutex::new(LegacyStatsAccumulator::new(stream.dtype())));
        let stats = stats_accumulator.lock().stats();

        let block_size = self.options.block_size;
        let compute_session = session.clone();
        let stream_dtype = stream.dtype().clone();
        let concurrency = self.options.concurrency.get();
        let stream = validate_zone_chunks(stream, block_size)
            .map(move |item| {
                let stats = Arc::clone(&stats);
                let session = compute_session.clone();
                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk, defined) = item?.into_parts();
                    // The legacy stats all describe the logical values: the present rows, null where
                    // they are undefined. The logical chunk is temporary, so the stats it caches
                    // are not cached on the stored chunk.
                    let batch = DefinedBatch::try_new(&chunk, &defined)?;
                    let values = legacy_stat_values(
                        batch.logical()?,
                        &stats,
                        &mut session.create_execution_ctx(),
                    )?;
                    Ok::<_, VortexError>((sequence_id, chunk, defined, values))
                })
            })
            .buffered(concurrency);

        // Add the zone stats in stream order, so that the zone table rows align with the data
        // child.
        let stats_accumulator2 = Arc::clone(&stats_accumulator);
        let stream = SequentialStreamAdapter::new(
            stream_dtype,
            stream.map(move |item| {
                let (sequence_id, chunk, defined, values) = item?;
                stats_accumulator2.lock().push_values(values)?;
                SequentialChunk::try_new(sequence_id, chunk, defined)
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
            let (sequence_id, chunk, defined) = item?.into_parts();
            validator.validate_chunk(chunk.len())?;
            SequentialChunk::try_new(sequence_id, chunk, defined)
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
    use vortex_array::aggregate_fn::definedness::Definedness;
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
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::LegacyStats;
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
        Ok(write_layout(ctx)?
            .as_::<Zoned>()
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
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(3).vortex_expect("non zero"),
                ..Default::default()
            },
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
            let err = write_chunk_lens(ctx, chunk_lens)
                .expect_err("misaligned chunk bounds must fail the write");
            assert!(
                err.to_string().contains(expected_msg),
                "chunk_lens={chunk_lens:?}: expected {expected_msg:?}, got: {err}"
            );
        }
    }

    /// Options that write one zone map of `zone_len`-row zones.
    fn zoned(zone_len: usize) -> ZonedLayoutOptions {
        ZonedLayoutOptions {
            block_size: NonZeroUsize::new(zone_len).vortex_expect("non zero"),
            ..Default::default()
        }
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
                .write_stream(ArrayContext::empty().into(), sink, stream, eof, &session)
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
        let layout = write_chunk_lens(LayoutWriterContext::new(ArrayContext::empty()), chunk_lens)?;

        assert_eq!(layout.row_count(), 6);
        assert_eq!(layout.as_::<Zoned>().nzones(), 2);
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
}
