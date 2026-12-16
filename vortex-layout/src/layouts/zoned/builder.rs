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
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;

use crate::layouts::variant::contains_variant;
use crate::layouts::zoned::schema::aggregate_state_dtype;

/// Builds a zone table from chunks that need not align with zone boundaries.
///
/// Clones share the table, so aggregating tasks and the merging stream can each hold a handle.
#[derive(Clone)]
pub(crate) struct AggregateStatsAccumulator {
    dtype: DType,
    zone_len: NonZeroUsize,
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

/// Nonempty batches with the same aggregate columns in field order.
pub(crate) struct FinishedZoneTable {
    pub(crate) batches: Vec<ArrayRef>,
    pub(crate) aggregate_fns: Arc<[AggregateFnRef]>,
}

/// The zones that are merged so far.
struct ZoneTable {
    /// The closed zones, with one builder for each aggregate.
    builders: Vec<Box<dyn ArrayBuilder>>,
    /// Every batch has one column per selected aggregate, even for all-null partials.
    names: FieldNames,
    batches: Vec<ArrayRef>,
    /// Reuse the row of partials when checking whether the next zone fits.
    row: Vec<Scalar>,
    /// Estimated buffer slots used by the current batch, or None when the table
    /// has no Variant values or the layout cannot split the table into chunks.
    variant_slots: Option<usize>,
    /// The zone that is still receiving rows, with one accumulator for each aggregate.
    open: Vec<AccumulatorRef>,
    /// Total rows merged. The open zone holds the last `rows_merged % zone_len` rows.
    rows_merged: usize,
}

impl AggregateStatsAccumulator {
    /// Creates a table for the selected aggregates. Each must have a state for the nullable column.
    pub(crate) fn try_new(
        dtype: &DType,
        zone_len: NonZeroUsize,
        mut aggregate_fns: Arc<[AggregateFnRef]>,
        allow_chunked: bool,
    ) -> VortexResult<Self> {
        // Columns beneath a nullable ancestor may receive undefined rows (which become null), so
        // derive both the builders and accumulators from the nullable dtype; nullable accumulators
        // also accept non-nullable batches.
        let acc_dtype = dtype.as_nullable();

        // Fix the field order once, before creating any accumulators or builders.
        Arc::make_mut(&mut aggregate_fns).sort_by_cached_key(ToString::to_string);
        let names = aggregate_fns.iter().map(ToString::to_string).collect();

        // The writer has already filtered the defaults. Silently dropping an explicit aggregate
        // would leave the file with less pruning information than the caller requested.
        let builders = aggregate_fns
            .iter()
            .map(|aggregate_fn| {
                let Some(partial_dtype) = aggregate_state_dtype(&acc_dtype, aggregate_fn) else {
                    vortex_bail!(
                        "Aggregate {} has no zone map state for a column of dtype {}",
                        aggregate_fn.id(),
                        dtype
                    );
                };

                Ok(builder_with_capacity_in(
                    &partial_dtype.as_nullable(),
                    if zone_len == NonZeroUsize::MAX {
                        1
                    } else {
                        1024
                    },
                    vortex_buffer::BufferAllocatorRef::static_ref(),
                ))
            })
            .collect::<VortexResult<Vec<_>>>()?;

        let chunked = allow_chunked && builders.iter().any(|b| contains_variant(b.dtype()));
        let open = empty_accumulators(&aggregate_fns, &acc_dtype)?;

        Ok(Self {
            dtype: acc_dtype,
            zone_len,
            aggregate_fns,
            table: Arc::new(Mutex::new(ZoneTable {
                names,
                batches: Vec::new(),
                row: Vec::with_capacity(builders.len()),
                variant_slots: chunked.then_some(0),
                builders,
                open,
                rows_merged: 0,
            })),
        })
    }

    /// The number of rows in each zone of the table.
    pub(crate) fn zone_len(&self) -> NonZeroUsize {
        self.zone_len
    }

    /// Returns the aggregates in accumulator order.
    pub(crate) fn aggregate_fns(&self) -> &[AggregateFnRef] {
        &self.aggregate_fns
    }

    /// Aggregates the defined rows of each piece of `chunk`, which starts at row `start` of the
    /// stream.
    pub(crate) fn aggregate_chunk(
        &self,
        chunk: &ArrayRef,
        defined: &Definedness,
        start: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ChunkAggregates> {
        let mut pieces = Vec::new();

        for range in piece_ranges(self.zone_len.get(), start, chunk.len()) {
            pieces.push(self.aggregate_piece(chunk, defined, range, ctx)?);
        }

        Ok(ChunkAggregates { start, pieces })
    }

    /// Reuse partials from the chunk's fine zones. Only aggregates absent from every
    /// zone map need to look at the original rows.
    pub(crate) fn aggregate_file_chunk(
        &self,
        chunk: &ArrayRef,
        defined: &Definedness,
        start: usize,
        zones: &[Self],
        partials: &[ChunkAggregates],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ChunkAggregates> {
        if chunk.is_empty() {
            return Ok(ChunkAggregates {
                start,
                pieces: Vec::new(),
            });
        }
        let batch = DefinedBatch::try_new(chunk, defined)?;
        let mut accumulators = empty_accumulators(&self.aggregate_fns, &self.dtype)?;
        for (agg, acc) in self.aggregate_fns.iter().zip_eq(&mut accumulators) {
            let source = zones.iter().zip_eq(partials).find_map(|(zone, states)| {
                let idx = zone.aggregate_fns.iter().position(|f| f == agg)?;
                Some((states, idx))
            });
            if let Some((states, idx)) = source {
                for piece in &states.pieces {
                    acc.combine_partials(&piece.accumulators[idx].partial_scalar()?)?;
                }
            } else {
                acc.accumulate_defined(&batch, ctx)?;
            }
        }
        Ok(ChunkAggregates {
            start,
            pieces: vec![ZonePiece {
                row_count: chunk.len(),
                accumulators,
            }],
        })
    }

    /// `range` **must** be nonempty, within `chunk`, and contained in one logical zone.
    fn aggregate_piece(
        &self,
        chunk: &ArrayRef,
        defined: &Definedness,
        range: Range<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ZonePiece> {
        let row_count = range.len();

        // Avoid slicing a whole chunk so cached statistics remain available to the data child.
        let (rows, defined) = if row_count == chunk.len() {
            (chunk.clone(), defined.clone())
        } else {
            (chunk.slice(range.clone())?, defined.slice(range))
        };

        let batch = DefinedBatch::try_new(&rows, &defined)?;
        let mut accumulators = empty_accumulators(&self.aggregate_fns, &self.dtype)?;

        for accumulator in &mut accumulators {
            accumulator.accumulate_defined(&batch, ctx)?;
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

    /// Returns the table, including any final partial zone, and its aggregates in field order.
    /// Only an empty stream has no table.
    ///
    /// This drains the shared table. Call it **once**, after the last chunk is merged, and do not
    /// merge further chunks through any handle.
    pub(crate) fn finish(&self) -> VortexResult<Option<FinishedZoneTable>> {
        let mut table = self.table.lock();
        if !table.rows_merged.is_multiple_of(self.zone_len.get()) {
            table.close_zone()?;
        }
        table.finish_batch()?;
        if table.batches.is_empty() {
            return Ok(None);
        }
        Ok(Some(FinishedZoneTable {
            batches: std::mem::take(&mut table.batches),
            aggregate_fns: Arc::clone(&self.aggregate_fns),
        }))
    }
}

impl ZoneTable {
    /// Merges `piece` into the open zone, and closes the zone if `piece` fills it.
    fn merge_piece(&mut self, mut piece: ZonePiece, zone_len: NonZeroUsize) -> VortexResult<()> {
        // Merging into an empty accumulator takes the piece's state unchanged, so a zone arriving as
        // one piece records exactly the partials computed over it.
        for (open, accumulator) in self.open.iter_mut().zip_eq(&mut piece.accumulators) {
            open.merge_from(accumulator.as_mut())?;
        }

        self.rows_merged += piece.row_count;
        if self.rows_merged.is_multiple_of(zone_len.get()) {
            self.close_zone()?;
        }

        Ok(())
    }

    /// Appends the open zone to the builders, which leaves the open accumulators empty.
    fn close_zone(&mut self) -> VortexResult<()> {
        const BATCH_LIMIT: usize = u16::MAX as usize / 2;

        for open in &mut self.open {
            self.row.push(open.flush()?);
        }
        if let Some(used) = self.variant_slots {
            // Each Variant run can require a separate buffer. Leave half the u16 index
            // space for offsets, validity and the other aggregate columns. A zone is atomic.
            let slots = self
                .row
                .iter()
                .map(|v| scalar_slots(v.value()))
                .sum::<usize>();
            if used + slots > BATCH_LIMIT {
                self.finish_batch()?;
                if slots > BATCH_LIMIT {
                    // Keep each scalar intact. Expanding a list into Variant runs can
                    // exhaust the buffer indices even in a single-row batch.
                    let fields = self
                        .builders
                        .iter()
                        .zip_eq(self.row.drain(..))
                        .map(|(builder, value)| {
                            Ok(ConstantArray::new(value.cast(builder.dtype())?, 1).into_array())
                        })
                        .collect::<VortexResult<Vec<_>>>()?;
                    self.batches.push(
                        StructArray::try_new(self.names.clone(), fields, 1, Validity::NonNullable)?
                            .into_array(),
                    );
                    self.variant_slots = Some(0);
                    return Ok(());
                }
                self.variant_slots = Some(slots);
            } else {
                self.variant_slots = Some(used + slots);
            }
        }
        for (builder, value) in self.builders.iter_mut().zip_eq(self.row.drain(..)) {
            builder.append_scalar(&value.cast(builder.dtype())?)?;
        }
        Ok(())
    }

    fn finish_batch(&mut self) -> VortexResult<()> {
        if let Some(first) = self.builders.first()
            && !first.is_empty()
        {
            let len = first.len();
            let fields = self.builders.iter_mut().map(|builder| builder.finish());
            let batch =
                StructArray::try_new(self.names.clone(), fields, len, Validity::NonNullable)?;
            self.batches.push(batch.into_array());
        }
        Ok(())
    }
}

// A list or struct partial can append many Variants. A Variant's payload stays in one run.
fn scalar_slots(value: Option<&ScalarValue>) -> usize {
    match value {
        Some(ScalarValue::Tuple(items)) => items
            .iter()
            .map(|item| scalar_slots(item.as_ref()))
            .sum::<usize>()
            .max(1),
        Some(ScalarValue::Union(value)) => scalar_slots(value.child_value()),
        _ => 1,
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
        let end = offset.saturating_add(zone_rows_left).min(chunk_len);
        pieces.push(offset..end);
        offset = end;
    }
    pieces
}
