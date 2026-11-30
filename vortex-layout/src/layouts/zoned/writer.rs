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
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMinOptions;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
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
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::LegacyStatsAccumulator;
use crate::layouts::zoned::LegacyStatsLayout;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::legacy_stat_values;
use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
use crate::layouts::zoned::zone_cut::ZoneMapAccumulator;
use crate::layouts::zoned::zone_cut::piece_partials;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialArrayStreamExt;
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
    /// If unset, the writer chooses pruning aggregates from the input dtype.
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
            .unwrap_or_else(|| default_zoned_aggregate_fns(stream.dtype(), session));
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
        let zone_map = ZoneMapAccumulator::try_new(&dtype, block_size, &aggregate_fns)?;
        // The accumulator has dropped the aggregates this dtype cannot hold, leaving the ones
        // this write would record. An aggregate the context forbids fails the write, like a
        // forbidden array or layout: dropping it silently would leave a file that prunes worse
        // than the caller asked for, with nothing in the output saying so.
        let aggregate_fns = zone_map.aggregate_fns();
        for aggregate_fn in aggregate_fns.iter() {
            if !ctx.allows_aggregate(&aggregate_fn.id()) {
                vortex_bail!("Aggregate {} not permitted by ctx", aggregate_fn.id());
            }
        }
        let zone_map = Arc::new(Mutex::new(zone_map));

        // The chunks need not line up with the zones: each chunk is aggregated in pieces that
        // end at the zone boundaries inside it, and the pieces of a zone are merged. A chunk is
        // passed on only once its partials are done, so the statistics that the aggregates cache
        // on a chunk are there before the data child reads it.
        let compute_session = session.clone();
        let mut chunk_start = 0;
        let stream = stream
            .map(move |item| {
                // This runs in stream order, so each chunk knows the row it starts at.
                let start = chunk_start;
                if let Ok((_, chunk)) = &item {
                    chunk_start += chunk.len();
                }
                let aggregate_fns = Arc::clone(&aggregate_fns);
                let session = compute_session.clone();
                session.handle().spawn_cpu(move || {
                    let (sequence_id, chunk) = item?;
                    let pieces = piece_partials(
                        &chunk,
                        start,
                        block_size,
                        &aggregate_fns,
                        &mut session.create_execution_ctx(),
                    )?;
                    Ok::<_, VortexError>((sequence_id, chunk, pieces))
                })
            })
            .buffered(self.options.concurrency.get());

        // Accumulate zone stats in stream order so the auxiliary table stays aligned with the
        // data child.
        let zone_map2 = Arc::clone(&zone_map);
        let stream = SequentialStreamAdapter::new(
            dtype,
            stream.map(move |item| {
                let (sequence_id, chunk, pieces) = item?;
                let mut zone_map = zone_map2.lock();
                for (len, partials) in pieces {
                    zone_map.push_piece(len, partials)?;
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

        let mut exec_ctx = session.create_execution_ctx();
        let Some(zone_map) = zone_map.lock().finish(&mut exec_ctx)? else {
            // If we have no stats (e.g. the DType doesn't support them), then we just return the
            // child layout.
            return Ok(data_layout);
        };

        // We must defer creating the stats table LayoutWriter until now, because the DType of
        // the table depends on which stats were successfully computed.
        let stats_stream = zone_map
            .table
            .into_array()
            .to_array_stream()
            .sequenced(eof.split_off());
        let zones_layout = self
            .stats
            .write_stream(ctx, Arc::clone(&segment_sink), stats_stream, eof, session)
            .await?;

        Ok(ZonedLayout::try_new(
            data_layout,
            zones_layout,
            block_size,
            zone_map.aggregate_fns,
        )?
        .into_layout())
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

fn default_zoned_aggregate_fns(dtype: &DType, session: &VortexSession) -> Arc<[AggregateFnRef]> {
    let (max, min) = match dtype {
        DType::Utf8(_) | DType::Binary(_) => (
            BoundedMax.bind(BoundedMaxOptions {
                max_bytes: default_bounded_stat_max_bytes(),
            }),
            BoundedMin.bind(BoundedMinOptions {
                max_bytes: default_bounded_stat_max_bytes(),
            }),
        ),
        _ => (
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Min.bind(NumericalAggregateOpts::skip_nans()),
        ),
    };

    // Sum is deliberately absent: zone maps exist to prune, and a zone sum prunes nothing.
    // Its semantics are also unsettled - null-on-empty was changed in #9113 and reverted in
    // #9324 - so it is not a stat to record in every zone of every file, let alone freeze
    // into an edition. File-level statistics still record a sum by default (see
    // `file_stats::default_pruning_aggregate_fns`).
    let mut aggregate_fns = vec![
        max,
        min,
        NanCount.bind(EmptyOptions),
        NullCount.bind(EmptyOptions),
    ];

    // Stats from spatial extension types are discovered from the registry at runtime instead.
    aggregate_fns.extend(session.aggregate_fns().zone_stat_defaults(dtype));

    aggregate_fns.into()
}

#[cfg(test)]
mod tests {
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
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::extension::datetime::TimeUnit;
    use vortex_array::extension::datetime::Timestamp;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_expr::root;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::file_stats::contains_variant;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::AggregateStatsAccumulator;
    use crate::layouts::zoned::LegacyStats;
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
    fn zone_maps_hold_no_variant_state(#[case] dtype: DType) {
        let session = VortexSession::empty().with::<LayoutSession>();
        let accumulator =
            AggregateStatsAccumulator::new(&dtype, &default_zoned_aggregate_fns(&dtype, &session));
        for aggregate_fn in accumulator.aggregate_fns().iter() {
            let state = aggregate_state_dtype(&dtype, aggregate_fn).vortex_expect("kept state");
            assert!(!contains_variant(&state), "{aggregate_fn} keeps a variant");
        }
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
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(3).vortex_expect("non zero"),
                ..Default::default()
            },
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
        let aggregate_fns =
            default_zoned_aggregate_fns(&DType::Utf8(Nullability::NonNullable), &SESSION);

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
        let aggregate_fns = default_zoned_aggregate_fns(&PType::I32.into(), &SESSION);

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
        let aggregate_fns = default_zoned_aggregate_fns(&dtype, &VortexSession::empty());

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

    /// Options that write one zone map of `zone_len`-row zones.
    fn zoned(zone_len: usize) -> ZonedLayoutOptions {
        ZonedLayoutOptions {
            block_size: NonZeroUsize::new(zone_len).vortex_expect("non zero"),
            ..Default::default()
        }
    }

    /// `values` as a chunked array of `chunk_len`-row chunks.
    fn chunked(values: &[i32], chunk_len: usize) -> ArrayRef {
        ChunkedArray::from_iter(
            values
                .chunks(chunk_len)
                .map(|chunk| chunk.iter().copied().collect::<Buffer<i32>>().into_array()),
        )
        .into_array()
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

    /// The zone table is the same however the input is chunked.
    #[rstest]
    #[case::chunks_smaller_than_zones(3)]
    #[case::chunks_larger_than_zones(16)]
    #[case::chunks_unaligned(7)]
    fn zones_need_not_line_up_with_chunks(#[case] chunk_len: usize) -> VortexResult<()> {
        let values: Vec<i32> = (0..50).map(|i| (i * 37) % 23).collect();
        let strategy = || {
            ZonedStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                FlatLayoutStrategy::default(),
                zoned(5),
            )
        };
        let (segments, layout) = write(strategy(), chunked(&values, chunk_len))?;
        // Chunks of exactly one zone each never combine partials.
        let (aligned_segments, aligned) = write(strategy(), chunked(&values, 5))?;

        assert_eq!(layout.as_::<Zoned>().zone_len(), 5);
        assert_arrays_eq!(
            zone_table(&layout, &segments)?,
            zone_table(&aligned, &aligned_segments)?,
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }
}
