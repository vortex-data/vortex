// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cutting a stream of chunks into the zones of a zone map, whatever the chunk boundaries.

use std::mem;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AccumulatorRef;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::layouts::zoned::AggregateStatsAccumulator;
use crate::layouts::zoned::aggregate_partials;

/// The partials of one piece of a chunk, with the number of rows in the piece.
pub(super) type PiecePartials = (usize, Vec<Scalar>);

/// Computes the partials of `aggregate_fns` over each piece of `chunk` that lies within one zone
/// of `zone_len` rows. `chunk_start` is the row of the stream that the chunk starts at.
pub(super) fn piece_partials(
    chunk: &ArrayRef,
    chunk_start: usize,
    zone_len: NonZeroUsize,
    aggregate_fns: &[AggregateFnRef],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<PiecePartials>> {
    zone_pieces(zone_len.get(), chunk_start, chunk.len())
        .into_iter()
        .map(|piece| {
            let len = piece.len();
            // A zone that is the whole chunk is aggregated as the chunk itself, which caches
            // the statistics on it for the data child.
            let piece = if len == chunk.len() {
                chunk.clone()
            } else {
                chunk.slice(piece)?
            };
            Ok((len, aggregate_partials(&piece, aggregate_fns, ctx)?))
        })
        .collect()
}

/// Returns the row ranges of a chunk of `chunk_len` rows that each lie within one zone of
/// `zone_len` rows, when the chunk starts at row `chunk_start` of the stream.
fn zone_pieces(zone_len: usize, chunk_start: usize, chunk_len: usize) -> Vec<Range<usize>> {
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

/// Builds the table of one zone map from pieces of the stream that never cross one of its zone
/// boundaries.
///
/// The partials of the pieces of a zone are merged, so no zone is held as an array, however many
/// chunks it spans.
pub(super) struct ZoneMapAccumulator {
    zone_len: NonZeroUsize,
    table: AggregateStatsAccumulator,
    /// Merges the partials of two pieces of a zone, one accumulator for each aggregate of the
    /// table. They are empty between merges.
    mergers: Vec<AccumulatorRef>,
    /// The merged partials of the zone that is still receiving rows, if `open_len` is not zero.
    open_partials: Vec<Scalar>,
    open_len: usize,
}

impl ZoneMapAccumulator {
    pub(super) fn try_new(
        dtype: &DType,
        zone_len: NonZeroUsize,
        aggregate_fns: &[AggregateFnRef],
    ) -> VortexResult<Self> {
        let table = AggregateStatsAccumulator::new(dtype, aggregate_fns);
        // The table keeps only the aggregates that this dtype has a state for.
        let mergers = table
            .aggregate_fns()
            .iter()
            .map(|aggregate_fn| aggregate_fn.accumulator(dtype))
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(Self {
            zone_len,
            table,
            mergers,
            open_partials: Vec::new(),
            open_len: 0,
        })
    }

    /// The aggregates that the table keeps, in the order of the partials of a piece.
    pub(super) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        self.table.aggregate_fns()
    }

    /// Adds the next `len` rows of the stream, given the partials computed over them, one for
    /// each aggregate of the table. The rows must not cross a zone boundary.
    pub(super) fn push_piece(&mut self, len: usize, partials: Vec<Scalar>) -> VortexResult<()> {
        let zone_len = self.zone_len.get();
        vortex_ensure!(
            len > 0 && self.open_len + len <= zone_len,
            "a piece of {len} rows does not fit a zone of {zone_len} rows that holds {}",
            self.open_len
        );
        vortex_ensure_eq!(
            partials.len(),
            self.mergers.len(),
            "a piece must have one partial for each aggregate of the zone map"
        );

        if self.open_len == 0 {
            // The first piece of a zone has nothing to merge with, so a zone that arrives as one
            // piece records exactly the partials computed over it.
            self.open_partials = partials;
        } else {
            for ((merger, open), partial) in self
                .mergers
                .iter_mut()
                .zip_eq(self.open_partials.iter_mut())
                .zip_eq(partials)
            {
                merger.combine_partials(open)?;
                merger.combine_partials(&partial)?;
                *open = merger.flush()?;
            }
        }

        self.open_len += len;
        if self.open_len == zone_len {
            self.close_zone()?;
        }
        Ok(())
    }

    fn close_zone(&mut self) -> VortexResult<()> {
        self.open_len = 0;
        self.table.push_partials(mem::take(&mut self.open_partials))
    }

    /// Closes the final zone if the stream did not end on a zone boundary, and returns the
    /// finished zone map. Returns `None` if no aggregate produced a value.
    pub(super) fn finish(
        &mut self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<FinishedZoneMap>> {
        if self.open_len > 0 {
            self.close_zone()?;
        }
        Ok(self
            .table
            .as_array(ctx)?
            .map(|(table, aggregate_fns)| FinishedZoneMap {
                table,
                aggregate_fns,
            }))
    }
}

/// The table of a zone map, with the aggregates that its fields hold.
pub(super) struct FinishedZoneMap {
    pub(super) table: StructArray,
    pub(super) aggregate_fns: Arc<[AggregateFnRef]>,
}
