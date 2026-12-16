// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded lookahead for a Variant column's schema policy.

use std::collections::VecDeque;

use futures::TryStreamExt;
use futures::stream;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::VariantArray;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexResult;
use vortex_functions::variant_shred::VariantShred;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_mask::Mask;

use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Stop polling for more input when the chunks held for replay reach 1 MiB.
/// The current input chunk can itself exceed the budget.
pub(super) const MAX_BUFFERED_BYTES: u64 = 1 << 20;

/// Keep a single replay queue across samples. Chaining another stream at every refresh
/// would make polling (and dropping) the input recurse once per refresh.
pub(super) struct SamplingStream {
    input: SendableSequentialStream,
    replay: VecDeque<(SequentialChunk, BackpressureReservation)>,
}

impl SamplingStream {
    pub(super) fn new(input: SendableSequentialStream) -> Self {
        Self {
            input,
            replay: VecDeque::new(),
        }
    }

    pub(super) async fn try_next(&mut self) -> VortexResult<Option<SequentialChunk>> {
        if let Some((chunk, _reservation)) = self.replay.pop_front() {
            return Ok(Some(chunk));
        }
        self.input.try_next().await
    }
}

/// Only visible rows count toward the sample. Filtering keeps the column dtype even
/// when a nullable parent hides values of a non-nullable Variant field.
pub(super) fn sample_rows(
    chunk: &ArrayRef,
    defined: &Definedness,
    rows: usize,
) -> VortexResult<ArrayRef> {
    let visible = defined.present() & defined.defined();
    let len = visible.true_count();
    if rows == 0 {
        return chunk.slice(0..0);
    }
    if len <= rows {
        return if visible.all_true() {
            Ok(chunk.clone())
        } else {
            chunk.filter(visible)
        };
    }
    // Select ranks among visible rows first. Never include a row hidden by its parent.
    let indices = (0..rows).map(|i| {
        let rank = ((i as u128 * len as u128) / rows as u128) as usize;
        visible.rank(rank)
    });
    chunk.filter(Mask::from_indices(chunk.len(), indices))
}

/// Extend a short sample while retaining the original chunks and masks for replay.
pub(super) async fn extend_sample(
    first: (ArrayRef, Definedness),
    first_sample: ArrayRef,
    rows: usize,
    input: &mut SamplingStream,
    eof: SequencePointer,
    backpressure: &Backpressure,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let dtype = input.input.dtype().clone();
    let (first, first_defined) = first;
    let mut remaining = rows - first_sample.len();
    let mut sample = vec![first_sample];
    let mut bytes = first.nbytes();
    let mut buffered = vec![(first, first_defined, backpressure.reserve_pending(bytes))];

    let mut ids = loop {
        let Some(item) = input.try_next().await? else {
            // The exhausted producer may still own a sequence pointer preceding `eof`.
            input.input = SequentialStreamAdapter::new(dtype.clone(), stream::empty()).sendable();
            break eof;
        };
        let (id, mut chunk, defined) = item.into_parts();
        if !chunk.is_empty() {
            let variant = chunk.optimize_ctx(ctx)?.execute::<VariantArray>(ctx)?;
            if let Some(input) = VariantShred::shreddable_input(&variant, ctx)? {
                chunk = input.into_array();
                let visible = sample_rows(&chunk, &defined, remaining)?;
                remaining -= visible.len();
                if !visible.is_empty() {
                    sample.push(visible);
                }
            }
        }
        let size = chunk.nbytes();
        // Include a per-entry cost so empty or bufferless arrays cannot grow the queue forever.
        bytes = bytes
            .saturating_add(size)
            .saturating_add(size_of::<ArrayRef>() as u64);
        buffered.push((chunk, defined, backpressure.reserve_pending(size)));
        if remaining == 0 || bytes >= MAX_BUFFERED_BYTES {
            break id.descend();
        }
        // Dropping this ID lets sibling writers make progress while we poll the next batch.
    };

    // A refresh can begin partway through replay. Keep the untouched tail after this prefix.
    let mut prefix = VecDeque::with_capacity(buffered.len());
    for (chunk, defined, reservation) in buffered {
        let chunk = SequentialChunk::try_new(ids.advance(), chunk, defined)?;
        prefix.push_back((chunk, reservation));
    }
    prefix.append(&mut input.replay);
    input.replay = prefix;
    Ok(ChunkedArray::try_new(sample, dtype)?.into_array())
}
