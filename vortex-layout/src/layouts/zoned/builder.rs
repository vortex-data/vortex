//! Write-time accumulation and builders for zoned layout stats tables.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AccumulatorRef;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::StructArray;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::layouts::file_stats::contains_variant;
use crate::layouts::zoned::schema::aggregate_state_dtype;

/// The rows of a chunk that lie inside one zone, with their aggregates.
pub(crate) struct ZonePiece {
    len: usize,
    /// One accumulator for each aggregate, holding the state of the rows of the piece.
    accumulators: Vec<AccumulatorRef>,
}

/// Builds the table of one zone map from pieces of the stream that never cross one of its zone
/// boundaries.
///
/// The accumulators of the pieces of a zone are merged, so no zone is held as an array, however
/// many chunks it spans.
pub(crate) struct AggregateStatsAccumulator {
    zone_len: NonZeroUsize,
    builders: Vec<AggregateStatsArrayBuilder>,
    /// The number of zones that are closed.
    length: usize,
    /// The state of the zone that is still receiving rows, one accumulator for each builder.
    /// They are empty if `open_len` is zero.
    open: Vec<AccumulatorRef>,
    open_len: usize,
}

impl AggregateStatsAccumulator {
    pub(crate) fn try_new(
        dtype: &DType,
        zone_len: NonZeroUsize,
        aggregate_fns: &[AggregateFnRef],
    ) -> VortexResult<Self> {
        let builders = aggregate_fns
            .iter()
            .filter_map(|aggregate_fn| {
                aggregate_state_dtype(dtype, aggregate_fn)
                    // A variant state has no builder, so a zone map cannot hold it.
                    .filter(|partial_dtype| !contains_variant(partial_dtype))
                    .map(|partial_dtype| {
                        AggregateStatsArrayBuilder::new(
                            aggregate_fn.clone(),
                            &partial_dtype.as_nullable(),
                            1024,
                        )
                    })
            })
            .collect::<Vec<_>>();
        let open = builders
            .iter()
            .map(|builder| builder.aggregate_fn.accumulator(dtype))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(Self {
            zone_len,
            builders,
            length: 0,
            open,
            open_len: 0,
        })
    }

    /// The aggregates that the table keeps, in the order of the accumulators of a piece.
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        self.builders
            .iter()
            .map(|builder| builder.aggregate_fn.clone())
            .collect::<Vec<_>>()
            .into()
    }

    /// Adds the next rows of the stream, which must not cross a zone boundary.
    pub(crate) fn push_piece(&mut self, mut piece: ZonePiece) -> VortexResult<()> {
        let zone_len = self.zone_len.get();
        vortex_ensure!(
            piece.len > 0 && self.open_len + piece.len <= zone_len,
            "a piece of {} rows does not fit a zone of {zone_len} rows that holds {}",
            piece.len,
            self.open_len
        );
        vortex_ensure_eq!(
            piece.accumulators.len(),
            self.open.len(),
            "a piece must have one accumulator for each aggregate of the zone map"
        );

        // Merging into an empty accumulator takes the state of the piece as it is, so a zone
        // that arrives as one piece records exactly the partials computed over it.
        for (open, accumulator) in self.open.iter_mut().zip_eq(&mut piece.accumulators) {
            open.merge_from(accumulator.as_mut())?;
        }

        self.open_len += piece.len;
        if self.open_len == zone_len {
            self.close_zone()?;
        }
        Ok(())
    }

    /// Appends the open zone to the table, leaving the open accumulators empty.
    fn close_zone(&mut self) -> VortexResult<()> {
        for (builder, open) in self.builders.iter_mut().zip_eq(&mut self.open) {
            builder.append_scalar(open.flush()?)?;
        }
        self.open_len = 0;
        self.length += 1;
        Ok(())
    }

    /// Closes the final zone if the stream did not end on a zone boundary, and returns the
    /// table with the aggregates that its fields hold. Returns `None` if no aggregate produced a
    /// value.
    pub(crate) fn as_array(
        &mut self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(StructArray, Arc<[AggregateFnRef]>)>> {
        if self.open_len > 0 {
            self.close_zone()?;
        }

        let mut names = Vec::new();
        let mut fields = Vec::new();
        let mut aggregate_fns = Vec::new();

        for builder in self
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

        let array = StructArray::try_new(names.into(), fields, self.length, Validity::NonNullable)?;
        Ok(Some((array, aggregate_fns.into())))
    }
}

/// Accumulates `array` into a new accumulator for each of `aggregate_fns`.
fn accumulate(
    array: &ArrayRef,
    aggregate_fns: &[AggregateFnRef],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<AccumulatorRef>> {
    aggregate_fns
        .iter()
        .map(|aggregate_fn| {
            let mut accumulator = aggregate_fn.accumulator(array.dtype())?;
            accumulator.accumulate(array, ctx)?;
            Ok(accumulator)
        })
        .collect()
}

/// Accumulates `aggregate_fns` over each piece of `chunk` that lies within one zone of `zone_len`
/// rows. `chunk_start` is the row of the stream that the chunk starts at.
pub(crate) fn zone_pieces(
    chunk: &ArrayRef,
    chunk_start: usize,
    zone_len: NonZeroUsize,
    aggregate_fns: &[AggregateFnRef],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<ZonePiece>> {
    piece_ranges(zone_len.get(), chunk_start, chunk.len())
        .into_iter()
        .map(|range| {
            let len = range.len();
            // A zone that is the whole chunk is aggregated as the chunk itself, which caches
            // the statistics on it for the data child.
            let piece = if len == chunk.len() {
                chunk.clone()
            } else {
                chunk.slice(range)?
            };
            Ok(ZonePiece {
                len,
                accumulators: accumulate(&piece, aggregate_fns, ctx)?,
            })
        })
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
