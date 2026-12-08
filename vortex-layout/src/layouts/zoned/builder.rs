//! Write-time accumulation and builders for zoned layout stats tables.
//!
//! A _zone_ is a logical row range with one row of aggregate state in the zone table. Zones have a
//! fixed row count, except when the stream ends before the final zone fills. That zone records only
//! the remaining rows, without padding. Zone boundaries do not change the input chunks passed to the
//! data writer.
//!
//! A _piece_ is the nonempty intersection of a chunk and a zone. Its boundaries are the combined
//! chunk and zone boundaries. For 11 rows, a zone size of 5, and chunk sizes of 3, 6, and 2:
//!
//! ```text
//! Row      0   1   2   3   4   5   6   7   8   9  10
//!        ┌───────────┬───────────────────────┬───────┐
//! Chunks │     A     │           B           │   C   │
//!        ├───────────┴───────┬───────────────┴───┬───┤
//! Zones  │      Zone 0       │      Zone 1       │ 2 │ ← End of stream.
//!        ├───────────┬───────┼───────────────┬───┼───┤
//! Pieces │    A0     │  B0   │      B1       │C1 │C2 │
//!        └───────────┴───────┴───────────────┴───┴───┘
//!
//! Zone 0 ← merge(A0, B0)     5 rows
//! Zone 1 ← merge(B1, C1)     5 rows
//! Zone 2 ← C2               1 row, closed at end of stream
//! ```
//!
//! Here, `B0` is the part of chunk B in zone 0. Each piece contributes its row count and aggregate
//! state, not an array to concatenate.
//!
//! Pieces are aggregated independently so chunks can be processed in parallel. Their accumulator
//! states are merged in stream order, allowing zones to span chunks without assembling zone-sized
//! arrays. Empty chunks contribute no pieces or zones.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AccumulatorRef;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use crate::layouts::zoned::schema::zone_map_state_dtype;

/// Builds a zone table from chunks that need not align with zone boundaries.
///
/// Clones share the table, so aggregating tasks and the merging stream can each hold a handle.
#[derive(Clone)]
pub(crate) struct AggregateStatsAccumulator {
    dtype: DType,
    /// `Some(n)` for fixed-size zones of `n` rows; `None` for a single whole-column zone.
    zone_len: Option<NonZeroUsize>,
    /// The aggregates that the table keeps, in the order of the accumulators of each piece.
    aggregate_fns: Arc<[AggregateFnRef]>,
    table: Arc<Mutex<ZoneTable>>,
}

/// The aggregates of one chunk, with one [`ZonePiece`] for each zone that the chunk overlaps.
pub(crate) struct ChunkAggregates {
    /// The row of the stream that the chunk starts at.
    start: usize,
    /// Non-overlapping pieces that cover the chunk in row order. Empty for an empty chunk.
    pieces: Vec<ZonePiece>,
}

/// The rows of a chunk that lie in one zone, with one accumulator for each aggregate.
struct ZonePiece {
    /// Nonzero and no greater than the rows remaining in the zone.
    row_count: usize,
    accumulators: Vec<AccumulatorRef>,
}

/// The zones that are merged so far.
struct ZoneTable {
    /// The closed zones, with one builder for each aggregate.
    builders: Vec<AggregateStatsArrayBuilder>,
    /// The zone that is still receiving rows, with one accumulator for each aggregate.
    open: Vec<AccumulatorRef>,
    /// Total rows merged. The open zone holds the last `rows_merged % zone_len` rows.
    rows_merged: usize,
}

impl AggregateStatsAccumulator {
    /// Creates an empty table with fixed `zone_len`-row zones, omitting aggregates whose state
    /// cannot be stored for `dtype`.
    pub(crate) fn try_new(
        dtype: &DType,
        zone_len: NonZeroUsize,
        aggregate_fns: &[AggregateFnRef],
    ) -> VortexResult<Self> {
        Self::try_new_inner(dtype, Some(zone_len), aggregate_fns)
    }

    /// Creates an empty single-zone table summarizing the entire column, omitting aggregates whose
    /// state cannot be stored for `dtype`.
    pub(crate) fn try_new_whole_column(
        dtype: &DType,
        aggregate_fns: &[AggregateFnRef],
    ) -> VortexResult<Self> {
        Self::try_new_inner(dtype, None, aggregate_fns)
    }

    fn try_new_inner(
        dtype: &DType,
        zone_len: Option<NonZeroUsize>,
        aggregate_fns: &[AggregateFnRef],
    ) -> VortexResult<Self> {
        let initial_cap = if zone_len.is_some() { 1024 } else { 1 };
        let builders = aggregate_fns
            .iter()
            .filter_map(|aggregate_fn| {
                let partial_dtype = zone_map_state_dtype(dtype, aggregate_fn)?;
                Some(AggregateStatsArrayBuilder::new(
                    aggregate_fn.clone(),
                    &partial_dtype.as_nullable(),
                    initial_cap,
                ))
            })
            .collect::<Vec<_>>();

        let aggregate_fns: Arc<[AggregateFnRef]> = builders
            .iter()
            .map(|builder| builder.aggregate_fn.clone())
            .collect();

        let open = empty_accumulators(&aggregate_fns, dtype)?;

        Ok(Self {
            dtype: dtype.clone(),
            zone_len,
            aggregate_fns,
            table: Arc::new(Mutex::new(ZoneTable {
                builders,
                open,
                rows_merged: 0,
            })),
        })
    }

    /// Returns the retained aggregates in accumulator order.
    #[cfg(test)]
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        Arc::clone(&self.aggregate_fns)
    }

    /// Aggregates each piece of `chunk`, which starts at row `start` of the stream.
    pub(crate) fn aggregate_chunk(
        &self,
        chunk: &ArrayRef,
        start: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ChunkAggregates> {
        if chunk.is_empty() {
            return Ok(ChunkAggregates {
                start,
                pieces: Vec::new(),
            });
        }
        let pieces = match self.zone_len {
            Some(zone_len) => piece_ranges(zone_len.get(), start, chunk.len())
                .into_iter()
                .map(|range| self.aggregate_piece(chunk, range, ctx))
                .collect::<VortexResult<Vec<_>>>()?,
            None => vec![self.aggregate_piece(chunk, 0..chunk.len(), ctx)?],
        };

        Ok(ChunkAggregates { start, pieces })
    }

    /// `range` **must** be nonempty, within `chunk`, and contained in one logical zone.
    fn aggregate_piece(
        &self,
        chunk: &ArrayRef,
        range: Range<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ZonePiece> {
        let row_count = range.len();

        // Avoid slicing a whole chunk so cached statistics remain available to the data child.
        let rows = if row_count == chunk.len() {
            chunk.clone()
        } else {
            chunk.slice(range)?
        };

        let mut accumulators = empty_accumulators(&self.aggregate_fns, &self.dtype)?;

        for accumulator in &mut accumulators {
            accumulator.accumulate(&rows, ctx)?;
        }

        Ok(ZonePiece {
            row_count,
            accumulators,
        })
    }

    /// Merges the aggregates of the next chunk of the stream into the table.
    ///
    /// Chunks **must** be merged in stream order. Merging fails unless the first chunk starts at
    /// row zero and each subsequent chunk starts where the previous chunk ended.
    pub(crate) fn merge_chunk(&self, chunk: ChunkAggregates) -> VortexResult<()> {
        let mut table = self.table.lock();

        vortex_ensure_eq!(
            chunk.start,
            table.rows_merged,
            "chunks must be merged in stream order"
        );

        for piece in chunk.pieces {
            table.merge_piece(piece, self.zone_len)?;
        }

        Ok(())
    }

    /// Returns the table, including any final partial zone, its aggregates in field order, and its
    /// finalized zone length. Columns with no valid values are omitted. Returns `None` if no
    /// columns remain or the stream was empty.
    ///
    /// This drains the shared table. Call it **once**, after the last chunk is merged, and do not
    /// merge further chunks through any handle.
    pub(crate) fn finish(
        &self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(StructArray, Arc<[AggregateFnRef]>, NonZeroUsize)>> {
        let mut table = self.table.lock();
        if table.rows_merged == 0 {
            return Ok(None);
        }

        let (zone_len, zone_count) = match self.zone_len {
            Some(zone_len) => {
                if !table.rows_merged.is_multiple_of(zone_len.get()) {
                    table.close_zone()?;
                }
                (zone_len, table.rows_merged.div_ceil(zone_len.get()))
            }
            None => {
                table.close_zone()?;
                let Some(zone_len) = NonZeroUsize::new(table.rows_merged) else {
                    return Ok(None);
                };
                (zone_len, 1)
            }
        };

        let mut names = Vec::new();
        let mut fields = Vec::new();
        let mut aggregate_fns = Vec::new();

        for builder in table
            .builders
            .iter_mut()
            .sorted_unstable_by_key(|builder| builder.aggregate_fn.to_string())
        {
            let values = builder.finish();

            if values.all_invalid(ctx)? {
                continue;
            }

            aggregate_fns.push(builder.aggregate_fn.clone());
            names.extend(values.names);
            fields.extend(values.arrays);
        }

        if names.is_empty() {
            return Ok(None);
        }

        let array = StructArray::try_new(names.into(), fields, zone_count, Validity::NonNullable)?;

        Ok(Some((array, aggregate_fns.into(), zone_len)))
    }
}

/// Rolls up a single aggregate from a finer zone map's finished partial-state `table` into a
/// 1-row whole-column state array, avoiding a second pass over the raw data chunks.
///
/// Returns `Ok(None)` when `aggregate_fn` was omitted from `table` or its rolled-up state is null.
pub(crate) fn rollup_aggregate_from_zone_table(
    dtype: &DType,
    table: &StructArray,
    table_aggregates: &[AggregateFnRef],
    aggregate_fn: &AggregateFnRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(pos) = table_aggregates.iter().position(|a| a == aggregate_fn) else {
        return Ok(None);
    };
    let Some(partial_dtype) = zone_map_state_dtype(dtype, aggregate_fn) else {
        return Ok(None);
    };
    let field = table.unmasked_field(pos);
    let mut acc = aggregate_fn.accumulator(dtype)?;
    for row in 0..table.len() {
        let partial = field.execute_scalar(row, ctx)?;
        if !partial.is_null() {
            acc.combine_partials(&partial.cast(&partial_dtype)?)?;
        }
    }
    let merged = acc.flush()?.cast(&partial_dtype.as_nullable())?;
    if merged.is_null() {
        return Ok(None);
    }
    Ok(Some(ConstantArray::new(merged, 1).into_array()))
}

impl ZoneTable {
    /// Merges `piece` into the open zone, and closes the zone if `piece` fills it.
    fn merge_piece(
        &mut self,
        mut piece: ZonePiece,
        zone_len: Option<NonZeroUsize>,
    ) -> VortexResult<()> {
        // Merging into an empty accumulator takes the piece's state unchanged, so a zone arriving as
        // one piece records exactly the partials computed over it.
        for (open, accumulator) in self.open.iter_mut().zip_eq(&mut piece.accumulators) {
            open.merge_from(accumulator.as_mut())?;
        }

        self.rows_merged += piece.row_count;
        if let Some(zone_len) = zone_len
            && self.rows_merged.is_multiple_of(zone_len.get())
        {
            self.close_zone()?;
        }

        Ok(())
    }

    /// Appends the open zone to the builders, which leaves the open accumulators empty.
    fn close_zone(&mut self) -> VortexResult<()> {
        for (builder, open) in self.builders.iter_mut().zip_eq(&mut self.open) {
            builder.append_scalar(open.flush()?)?;
        }

        Ok(())
    }
}

/// Returns an empty accumulator over `dtype` for each of `aggregate_fns`.
fn empty_accumulators(
    aggregate_fns: &[AggregateFnRef],
    dtype: &DType,
) -> VortexResult<Vec<AccumulatorRef>> {
    aggregate_fns
        .iter()
        .map(|aggregate_fn| aggregate_fn.accumulator(dtype))
        .collect()
}

/// Returns the row ranges of a chunk of `chunk_len` rows that each lie within one zone of
/// `zone_len` rows, when the chunk starts at row `chunk_start` of the stream.
fn piece_ranges(zone_len: usize, chunk_start: usize, chunk_len: usize) -> Vec<Range<usize>> {
    let mut pieces = Vec::new();
    let mut offset = 0;
    while offset < chunk_len {
        let zone_rows_left = zone_len - (chunk_start + offset) % zone_len;
        let end = (offset + zone_rows_left).min(chunk_len);
        pieces.push(offset..end);
        offset = end;
    }
    pieces
}

struct AggregateStatsArrayBuilder {
    aggregate_fn: AggregateFnRef,
    dtype: DType,
    builder: Box<dyn ArrayBuilder>,
}

impl AggregateStatsArrayBuilder {
    fn new(aggregate_fn: AggregateFnRef, dtype: &DType, capacity: usize) -> Self {
        Self {
            aggregate_fn,
            dtype: dtype.clone(),
            builder: builder_with_capacity_in(
                dtype,
                capacity,
                vortex_buffer::BufferAllocatorRef::static_ref(),
            ),
        }
    }

    fn append_scalar(&mut self, value: Scalar) -> VortexResult<()> {
        self.builder.append_scalar(&value.cast(&self.dtype)?)
    }

    fn finish(&mut self) -> NamedArrays {
        NamedArrays {
            names: vec![self.aggregate_fn.to_string().into()],
            arrays: vec![self.builder.finish()],
        }
    }
}

/// Arrays with their associated names, reduced version of a `StructArray`.
struct NamedArrays {
    names: Vec<FieldName>,
    arrays: Vec<ArrayRef>,
}

impl NamedArrays {
    fn all_invalid(&self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        // By convention the first array is the logical validity signal for the stat column.
        self.arrays[0].all_invalid(ctx)
    }
}
