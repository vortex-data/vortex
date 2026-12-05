// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded lookahead for a Variant column's schema policy.

use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_error::VortexResult;
use vortex_io::Backpressure;

use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Stop polling for more input when the chunks held for replay reach 1 MiB.
/// The current input chunk can itself exceed the budget.
pub(super) const MAX_BUFFERED_BYTES: u64 = 1 << 20;

/// Called only when the first unshredded chunk fits in the buffer and has fewer than `rows` rows.
pub(super) async fn sample_prefix(
    first: ArrayRef,
    first_defined: Definedness,
    rows: usize,
    mut input: SendableSequentialStream,
    eof: SequencePointer,
    backpressure: &Backpressure,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, SendableSequentialStream)> {
    let dtype = input.dtype().clone();
    let mut remaining = rows - first.len();
    let mut sample = vec![first.clone()];
    let mut bytes = first.nbytes();
    let mut buffered = vec![(first, first_defined, backpressure.reserve_pending(bytes))];

    let mut ids = loop {
        let Some(seq_chunk) = input.try_next().await? else {
            // The exhausted producer may still own a sequence pointer preceding `eof`.
            input = SequentialStreamAdapter::new(dtype.clone(), stream::empty()).sendable();
            break eof;
        };
        let (id, chunk, defined) = seq_chunk.into_parts();
        if !chunk.is_empty() {
            let variant = chunk.clone().execute::<VariantArray>(ctx)?;
            if variant.shredded().is_none() {
                let take = remaining.min(chunk.len());
                sample.push(chunk.slice(0..take)?);
                remaining -= take;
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

    let sample = ChunkedArray::try_new(sample, dtype.clone())?.into_array();
    let replay = stream::iter(
        buffered
            .into_iter()
            .map(move |(chunk, defined, _reservation)| {
                SequentialChunk::try_new(ids.advance(), chunk, defined)
            }),
    );
    let input = SequentialStreamAdapter::new(dtype, replay.chain(input)).sendable();
    Ok((sample, input))
}
