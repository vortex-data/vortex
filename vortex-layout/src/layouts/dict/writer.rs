// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::ready;
use std::mem;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;

use async_channel::SendError;
use async_channel::Sender;
use async_channel::TrySendError;
use async_channel::bounded;
use async_stream::stream;
use async_stream::try_stream;
use async_trait::async_trait;
use futures::FutureExt;
use futures::Stream;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::channel::oneshot;
use futures::future::BoxFuture;
use futures::pin_mut;
use futures::stream::BoxStream;
use futures::stream::iter;
use futures::stream::once;
use futures::try_join;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::builders::dict::DictConstraints;
use vortex_array::builders::dict::DictEncoder;
use vortex_array::builders::dict::dict_encode_by_frequency_with_constraints;
use vortex_array::builders::dict::dict_encoder_in;
use vortex_array::dtype::DType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_buffer::BitBufferMut;
use vortex_decimal_byte_parts::DecimalByteParts;
use vortex_decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::OwnedLayoutChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::compressed::CompressorPlugin;
use crate::layouts::dict::DictLayout;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStream;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Constraints for dictionary layout encoding.
///
/// Note that [`max_len`](Self::max_len) is limited to `u16` (65,535 entries) by design. Since
/// layout chunks are typically ~8k elements, having more than 64k unique values in a dictionary
/// means dictionary encoding provides little compression benefit. If a column has very high
/// cardinality, the fallback encoding strategy should be used instead.
#[derive(Clone)]
pub struct DictLayoutConstraints {
    /// Maximum size of the dictionary in bytes, measured on the values before compression. Once a
    /// dictionary reaches it, the remaining rows start a new dictionary.
    pub max_bytes: usize,
    /// Maximum dictionary length. Limited to `u16` because dictionaries with more than 64k unique
    /// values provide diminishing compression returns given typical chunk sizes (~8k elements).
    ///
    /// The codes dtype is chosen upfront and is at most [`PType::U16`]. Primitive and decimal
    /// dictionaries use [`PType::U8`] when `max_len <= 256` or the value domain fits in 256 entries
    /// including any null entry, where a decimal's value domain is that of the integer type its
    /// dictionary stores values in. String and binary dictionaries use [`PType::U8`] when
    /// `max_len <= 256`, as
    /// [`codes_ptype_for_max_len`](vortex_array::builders::dict::codes_ptype_for_max_len) picks.
    ///
    /// [`PType::U16`]: vortex_array::dtype::PType::U16
    /// [`PType::U8`]: vortex_array::dtype::PType::U8
    ///
    /// Vortex encoders must always produce unsigned integer codes; signed codes are only accepted for external compatibility.
    pub max_len: u16,
}

impl From<DictLayoutConstraints> for DictConstraints {
    fn from(value: DictLayoutConstraints) -> Self {
        DictConstraints {
            max_bytes: value.max_bytes,
            max_len: value.max_len as usize,
        }
    }
}

impl Default for DictLayoutConstraints {
    fn default() -> Self {
        Self {
            max_bytes: 2 * 1024 * 1024,
            max_len: u16::MAX,
        }
    }
}

#[derive(Clone)]
pub struct DictLayoutOptions {
    pub constraints: DictLayoutConstraints,
    /// Number of leading rows the probe compressor sees when deciding whether to use a dictionary.
    pub probe_len: usize,
}

impl Default for DictLayoutOptions {
    fn default() -> Self {
        Self {
            constraints: DictLayoutConstraints::default(),
            probe_len: 8192,
        }
    }
}

/// A layout strategy that encodes chunk into values and codes, if found
/// appropriate by the btrblocks compressor. Current implementation only
/// checks the first [`probe_len`](DictLayoutOptions::probe_len) rows to decide whether to apply
/// dict layout and encodes chunks into dictionaries. When the dict constraints are hit, a new
/// dictionary is created.
#[derive(Clone)]
pub struct DictStrategy {
    codes: Arc<dyn LayoutStrategy>,
    values: Arc<dyn LayoutStrategy>,
    fallback: Arc<dyn LayoutStrategy>,
    options: DictLayoutOptions,
    probe_compressor: Arc<dyn CompressorPlugin>,
}

impl DictStrategy {
    pub fn new<Codes: LayoutStrategy, Values: LayoutStrategy, Fallback: LayoutStrategy>(
        codes: Codes,
        values: Values,
        fallback: Fallback,
        options: DictLayoutOptions,
        probe_compressor: Arc<dyn CompressorPlugin>,
    ) -> Self {
        Self {
            codes: Arc::new(codes),
            values: Arc::new(values),
            fallback: Arc::new(fallback),
            options,
            probe_compressor,
        }
    }
}

#[async_trait]
impl LayoutStrategy for DictStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        // Fallback if dtype is not supported
        if !dict_layout_supported(stream.dtype()) {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let options = self.options.clone();
        let dtype = stream.dtype().clone();

        // 0. decide if chunks are eligible for dict encoding
        let (stream, sample) = peek_probe_sample(stream, options.probe_len).await?;
        let stream = SequentialStreamAdapter::new(dtype.clone(), stream).sendable();

        let constraints: DictConstraints = options.constraints.into();

        // The probe is the first compression of the column, long before the first full chunk.
        // Record it, so that the size estimate of the write has a ratio early. The codes have
        // a different form and ratio than the values, so keep the codes part of the probe for
        // the codes scopes.
        let (codes_probe, initial_encoder) = match sample {
            None => (None, None), // empty stream
            Some(sample) => {
                let mut exec_ctx = session.create_execution_ctx();
                let compressed = self
                    .probe_compressor
                    .compress_chunk(&sample, &mut exec_ctx)?;
                let sample_size =
                    u64::try_from(uncompressed_size_in_bytes(&sample, &mut exec_ctx)?)
                        .map_err(|e| vortex_err!("probe size does not fit in u64: {e}"))?;
                ctx.backpressure()
                    .record_ratio(sample_size, compressed.nbytes());

                let codes_probe = probe_dict_codes(&compressed).map(|codes| {
                    let element_size = codes.dtype().element_size().unwrap_or(1) as u64;
                    (codes.len() as u64 * element_size, codes.nbytes())
                });
                let initial_encoder = if codes_probe.is_some() {
                    seed_encoder_from_sample(&sample, &constraints, &mut exec_ctx)?
                } else {
                    None
                };
                (codes_probe, initial_encoder)
            }
        };
        let should_fallback = codes_probe.is_none();
        if should_fallback {
            // first chunk did not compress to dict, or did not exist. Skip dict layout
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        // 1. from a chunk stream, create a stream that yields codes
        // followed by a single value chunk when dict constraints are hit.
        // (a1, a2) -> (code(c1), code(c2), values(v1), code(c3), ...)
        let dict_stream = dict_encode_stream(
            stream,
            constraints,
            initial_encoder,
            session.create_execution_ctx(),
        );

        // Wrap up the dict stream to yield pairs of (codes_stream, values_future).
        // Each of these pairs becomes a child dict layout.
        let runs = DictionaryTransformer::new(dict_stream);

        let handle = session.handle();
        let dtype2 = dtype.clone();
        let child_layouts = stream! {
            pin_mut!(runs);

            while let Some(run) = runs.next().await {
                let (codes_stream, values_fut) = match run {
                    Ok(run) => run,
                    Err(e) => {
                        yield async move { Err(e) }.boxed();
                        break;
                    }
                };
                let codes = Arc::clone(&self.codes);
                let codes_eof = eof.split_off();
                let ctx2 = ctx.clone().with_child_scope();
                if let Some((uncompressed, compressed)) = codes_probe {
                    ctx2.backpressure().record_ratio(uncompressed, compressed);
                }
                let segment_sink2 = Arc::clone(&segment_sink);
                let session2 = session.clone();
                let codes_fut = handle.spawn_nested(move |_| async move {
                    codes.write_stream(
                        ctx2,
                        segment_sink2,
                        codes_stream.sendable(),
                        codes_eof,
                        &session2,
                    ).await
                });

                // Whether a present, defined row references every value of this run, known once
                // the run's values arrive.
                let all_values_referenced = Arc::new(AtomicBool::new(false));
                let values_fut = {
                    let all_values_referenced = Arc::clone(&all_values_referenced);
                    values_fut
                        .inspect(move |values| {
                            if let Ok(values) = values {
                                all_values_referenced
                                    .store(values.definedness().all_true(), Ordering::Release);
                            }
                        })
                        .boxed()
                };
                let values = Arc::clone(&self.values);
                let values_eof = eof.split_off();
                let ctx2 = ctx.clone().with_child_scope();
                let segment_sink2 = Arc::clone(&segment_sink);
                let dtype2 = dtype2.clone();
                let session2 = session.clone();
                let values_layout = handle.spawn_nested(move |_| async move {
                    values.write_stream(
                        ctx2,
                        segment_sink2,
                        SequentialStreamAdapter::new(dtype2, once(values_fut)).sendable(),
                        values_eof,
                        &session2,
                    ).await
                });

                yield async move {
                    let (codes_layout, values_layout) = try_join!(codes_fut, values_layout)?;
                    Ok((codes_layout, values_layout, all_values_referenced.load(Ordering::Acquire)))
                }.boxed();
            }
        };

        let mut child_layouts = child_layouts
            .buffered(usize::MAX)
            .map(|result| {
                let (codes_layout, values_layout, all_values_referenced) = result?;
                Ok::<_, VortexError>(
                    DictLayout::new_with_all_values_referenced(
                        values_layout,
                        codes_layout,
                        all_values_referenced,
                    )
                    .into_layout(),
                )
            })
            .try_collect::<Vec<_>>()
            .await?;

        if child_layouts.len() == 1 {
            return Ok(child_layouts.remove(0));
        }

        let row_count = child_layouts.iter().map(|child| child.row_count()).sum();
        Ok(ChunkedLayout::new(
            row_count,
            dtype,
            OwnedLayoutChildren::layout_children(child_layouts),
        )
        .into_layout())
    }
}

enum DictionaryChunk {
    /// The encoded codes, carrying the input chunk's definedness.
    Codes(SequentialChunk),
    Values(SequentialChunk),
}

type DictionaryStream = BoxStream<'static, VortexResult<DictionaryChunk>>;

fn dict_encode_stream(
    input: SendableSequentialStream,
    constraints: DictConstraints,
    initial_encoder: Option<Box<dyn DictEncoder>>,
    mut exec_ctx: ExecutionCtx,
) -> DictionaryStream {
    Box::pin(try_stream! {
        let mut state = DictStreamState::new(initial_encoder, constraints);

        let input = input.peekable();
        pin_mut!(input);

        while let Some(item) = input.next().await {
            let (sequence_id, chunk, defined) = item?.into_parts();

            // labeler potentially creates sub sequences, we must
            // create it on both arms to avoid having a SequencePointer
            // between await points
            match input.as_mut().peek().await {
                Some(_) => {
                    let mut labeler = DictChunkLabeler::new(sequence_id);
                    let chunks = state.encode(&mut labeler, chunk, defined, &mut exec_ctx)?;
                    drop(labeler);
                    for dict_chunk in chunks {
                        yield dict_chunk;
                    }
                }
                None => {
                    // this is the last element, encode and drain chunks
                    let mut labeler = DictChunkLabeler::new(sequence_id);
                    let encoded = state.encode(&mut labeler, chunk, defined, &mut exec_ctx)?;
                    let drained = state.drain_values(&mut labeler)?;
                    drop(labeler);
                    for dict_chunk in encoded.into_iter().chain(drained.into_iter()) {
                        yield dict_chunk;
                    }
                }
            }
        }
    })
}

struct ActiveRun {
    encoder: Box<dyn DictEncoder>,
    /// The values of the current dictionary run that a present, defined row references.
    referenced: BitBufferMut,
}

impl ActiveRun {
    fn new(encoder: Box<dyn DictEncoder>, max_len: usize) -> Self {
        Self {
            encoder,
            // Encoders always admit the first entry, even when `max_len == 0`.
            referenced: BitBufferMut::new_unset(max_len.max(1)),
        }
    }
}

struct DictStreamState {
    active: Option<ActiveRun>,
    constraints: DictConstraints,
}

impl DictStreamState {
    fn new(encoder: Option<Box<dyn DictEncoder>>, constraints: DictConstraints) -> Self {
        Self {
            active: encoder.map(|encoder| ActiveRun::new(encoder, constraints.max_len)),
            constraints,
        }
    }

    fn encode(
        &mut self,
        labeler: &mut DictChunkLabeler,
        chunk: ArrayRef,
        defined: Definedness,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<DictionaryChunk>> {
        let mut res = Vec::new();
        let mut to_be_encoded = Some(chunk);
        // The codes of each encoded prefix take the definedness on its rows.
        let mut row = 0;
        let mut codes_definedness = |encoded: &ArrayRef| {
            let start = row;
            row += encoded.len();
            defined.slice(start..row)
        };

        while let Some(remaining) = to_be_encoded.take() {
            let ActiveRun {
                encoder,
                mut referenced,
            } = match self.active.take() {
                Some(active) => active,
                None => ActiveRun::new(
                    dict_encoder_in(&remaining, &self.constraints, exec_ctx.allocator().clone()),
                    self.constraints.max_len,
                ),
            };

            match encode_chunk(encoder, &remaining, exec_ctx)? {
                EncodingState::Continue((encoder, encoded)) => {
                    let codes_defined = codes_definedness(&encoded);
                    mark_referenced(&mut referenced, &encoded, &codes_defined, exec_ctx)?;
                    res.push(labeler.codes(encoded, codes_defined)?);
                    self.active = Some(ActiveRun {
                        encoder,
                        referenced,
                    });
                }
                EncodingState::Done((values, encoded, unencoded)) => {
                    let codes_defined = codes_definedness(&encoded);
                    mark_referenced(&mut referenced, &encoded, &codes_defined, exec_ctx)?;
                    res.push(labeler.codes(encoded, codes_defined)?);
                    let values_defined = values_definedness(referenced, values.len());
                    res.push(labeler.values(values, values_defined)?);
                    to_be_encoded = Some(unencoded);
                }
            }
        }
        Ok(res)
    }

    fn drain_values(
        &mut self,
        labeler: &mut DictChunkLabeler,
    ) -> VortexResult<Option<DictionaryChunk>> {
        let Some(ActiveRun {
            mut encoder,
            referenced,
        }) = self.active.take()
        else {
            return Ok(None);
        };

        let values = encoder.reset();
        let values_defined = values_definedness(referenced, values.len());
        labeler.values(values, values_defined).map(Some)
    }
}

/// Mark the values that the present, defined rows of `codes` reference.
fn mark_referenced(
    referenced: &mut BitBufferMut,
    codes: &ArrayRef,
    defined: &Definedness,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let rows = defined.present() & defined.defined();
    if rows.all_false() {
        return Ok(());
    }

    let codes = codes.clone().execute::<PrimitiveArray>(exec_ctx)?;
    match_each_unsigned_integer_ptype!(codes.ptype(), |C| {
        mark_codes(referenced, codes.as_slice::<C>(), &rows);
    });
    Ok(())
}

/// The definedness on the `len` values of the dictionary run that just ended.
///
/// A value is absent unless a present, defined row references it. The other values only hold
/// stored rows that are not in the logical column, and must not widen the values' statistics.
fn values_definedness(mut referenced: BitBufferMut, len: usize) -> Definedness {
    referenced.truncate(len);
    Definedness::try_new(Mask::from_buffer(referenced.freeze()), Mask::new_true(len))
        .vortex_expect("referenced mask matches values length")
}

struct DictChunkLabeler {
    sequence_pointer: SequencePointer,
}

impl DictChunkLabeler {
    fn new(starting_id: SequenceId) -> Self {
        let sequence_pointer = starting_id.descend();
        Self { sequence_pointer }
    }

    fn codes(&mut self, chunk: ArrayRef, defined: Definedness) -> VortexResult<DictionaryChunk> {
        Ok(DictionaryChunk::Codes(SequentialChunk::try_new(
            self.sequence_pointer.advance(),
            chunk,
            defined,
        )?))
    }

    fn values(&mut self, chunk: ArrayRef, defined: Definedness) -> VortexResult<DictionaryChunk> {
        let values = SequentialChunk::try_new(self.sequence_pointer.advance(), chunk, defined)?;
        Ok(DictionaryChunk::Values(values))
    }
}

type SequencedChunk = VortexResult<SequentialChunk>;

type PendingCodesSend = BoxFuture<'static, Result<(), SendError<SequencedChunk>>>;
type DictionaryRun = (SendableSequentialStream, BoxFuture<'static, SequencedChunk>);

enum TransformerState {
    Idle,
    Active {
        codes_tx: Sender<SequencedChunk>,
        codes_err_tx: oneshot::Sender<VortexError>,
        values_tx: oneshot::Sender<SequencedChunk>,
        pending_send: Option<PendingCodesSend>,
    },
    /// The active group's codes receiver was dropped; discard remaining codes until `Values`
    /// closes the group so they do not start a bogus new dictionary group.
    Discarding,
    Done,
}

struct DictionaryTransformer {
    input: DictionaryStream,
    state: TransformerState,
}

impl DictionaryTransformer {
    fn new(input: DictionaryStream) -> Self {
        Self {
            input,
            state: TransformerState::Idle,
        }
    }

    fn enter_discarding(&mut self) {
        if let TransformerState::Active { values_tx, .. } =
            mem::replace(&mut self.state, TransformerState::Discarding)
        {
            drop(values_tx.send(Err(vortex_err!("codes receiver dropped"))));
        }
    }

    fn fail_and_finish(&mut self, err: VortexError) -> Poll<Option<VortexResult<DictionaryRun>>> {
        if let TransformerState::Active {
            codes_err_tx,
            values_tx,
            ..
        } = mem::replace(&mut self.state, TransformerState::Done)
        {
            drop(codes_err_tx.send(err.clone()));
            drop(values_tx.send(Err(err.clone())));
        }
        Poll::Ready(Some(Err(err)))
    }
}

impl Stream for DictionaryTransformer {
    type Item = VortexResult<DictionaryRun>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if matches!(self.state, TransformerState::Done) {
            return Poll::Ready(None);
        }

        loop {
            if let TransformerState::Active { pending_send, .. } = &mut self.state
                && let Some(mut send_fut) = pending_send.take()
            {
                match send_fut.poll_unpin(cx) {
                    Poll::Ready(Ok(())) => {}
                    Poll::Ready(Err(_)) => {
                        self.enter_discarding();
                    }
                    Poll::Pending => {
                        *pending_send = Some(send_fut);
                        return Poll::Pending;
                    }
                }
            }

            match self.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(DictionaryChunk::Codes(chunk)))) => match &mut self.state {
                    TransformerState::Idle => {
                        let (codes_tx, codes_rx) = bounded::<SequencedChunk>(1);
                        let (codes_err_tx, codes_err_rx) = oneshot::channel::<VortexError>();
                        let (values_tx, values_rx) = oneshot::channel();

                        let codes_dtype = chunk.array().dtype().clone();
                        codes_tx.try_send(Ok(chunk)).ok().vortex_expect(
                            "fresh bounded(1) channel with live receiver cannot fail",
                        );

                        self.state = TransformerState::Active {
                            codes_tx,
                            codes_err_tx,
                            values_tx,
                            pending_send: None,
                        };

                        // Chain a oneshot error tail after `codes_rx` so mid-group errors and
                        // incomplete-group EOFs still reach the codes consumer without blocking
                        // when the bounded(1) channel is full.
                        let codes_err_tail =
                            once(async move { codes_err_rx.await.ok().map(Err) }).filter_map(ready);
                        let codes_stream = SequentialStreamAdapter::new(
                            codes_dtype,
                            codes_rx.chain(codes_err_tail).boxed(),
                        )
                        .sendable();
                        let values_future = async move {
                            values_rx
                                .await
                                .map_err(|e| vortex_err!("values sender dropped: {}", e))
                                .flatten()
                        }
                        .boxed();

                        return Poll::Ready(Some(Ok((codes_stream, values_future))));
                    }
                    TransformerState::Active {
                        codes_tx,
                        pending_send,
                        ..
                    } => match codes_tx.try_send(Ok(chunk)) {
                        Ok(()) => {}
                        Err(TrySendError::Full(chunk)) => {
                            let tx = codes_tx.clone();
                            *pending_send = Some(Box::pin(async move { tx.send(chunk).await }));
                        }
                        Err(TrySendError::Closed(_)) => {
                            self.enter_discarding();
                        }
                    },
                    TransformerState::Discarding => {}
                    TransformerState::Done => vortex_panic!("checked before loop"),
                },
                Poll::Ready(Some(Ok(DictionaryChunk::Values(values)))) => {
                    match mem::replace(&mut self.state, TransformerState::Idle) {
                        TransformerState::Active {
                            codes_tx,
                            values_tx,
                            ..
                        } => {
                            let result = if codes_tx.is_closed() {
                                Err(vortex_err!("codes receiver dropped"))
                            } else {
                                Ok(values)
                            };
                            drop(values_tx.send(result));
                        }
                        TransformerState::Discarding => {}
                        TransformerState::Idle => {
                            return self.fail_and_finish(vortex_err!(
                                "Unexpected dictionary values without active group"
                            ));
                        }
                        TransformerState::Done => vortex_panic!("checked before loop"),
                    }
                }
                Poll::Ready(Some(Err(e))) => {
                    return self.fail_and_finish(e);
                }
                Poll::Ready(None) => match self.state {
                    TransformerState::Active { .. } | TransformerState::Discarding => {
                        return self.fail_and_finish(vortex_err!("Incomplete dictionary group"));
                    }
                    TransformerState::Idle => {
                        self.state = TransformerState::Done;
                        return Poll::Ready(None);
                    }
                    TransformerState::Done => vortex_panic!("checked before loop"),
                },
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Peeks chunks until they hold `probe_len` rows, returning the stream with those chunks back in
/// front and its first `probe_len` rows, or `None` if the stream is empty.
async fn peek_probe_sample(
    mut stream: BoxStream<'static, SequencedChunk>,
    probe_len: usize,
) -> VortexResult<(BoxStream<'static, SequencedChunk>, Option<ArrayRef>)> {
    let mut peeked = Vec::new();
    let mut peeked_len = 0;
    while peeked_len < probe_len {
        let Some(item) = stream.next().await else {
            break;
        };
        let item = item?;
        peeked_len += item.array().len();
        peeked.push(item);
    }
    let sample_len = peeked_len.min(probe_len);
    let sample = match peeked.as_slice() {
        [] => return Ok((stream, None)),
        [chunk] => chunk.array().slice(0..sample_len)?,
        [first, ..] => ChunkedArray::try_new(
            peeked.iter().map(|chunk| chunk.array().clone()),
            first.array().dtype().clone(),
        )?
        .into_array()
        .slice(0..sample_len)?,
    };
    let stream = iter(peeked.into_iter().map(Ok)).chain(stream).boxed();
    Ok((stream, Some(sample)))
}

/// Returns the probe dictionary's codes array when the probe compressor chose a dictionary.
///
/// Byte parts with only a most significant part can also hold the dictionary, under an integer
/// `Widen` when compression narrowed that part. The dictionary then holds the unscaled decimals
/// with the same codes, so the column gets a dict layout either way. Byte parts with lower parts
/// do not count, because a dictionary of one part says little about the distinct count of the
/// whole decimals.
fn probe_dict_codes(compressed: &ArrayRef) -> Option<ArrayRef> {
    if let Some(dict) = compressed.as_opt::<Dict>() {
        return Some(dict.codes().clone());
    }

    let parts = compressed.as_opt::<DecimalByteParts>()?;
    if !parts.lower_parts().is_empty() {
        return None;
    }

    let stored = WidenArray::to_stored_integer(parts.msp());
    stored.as_opt::<Dict>().map(|dict| dict.codes().clone())
}

/// Pre-seeds a [`DictEncoder`] with the probe sample's distinct entries ordered by descending
/// frequency (ties broken by first-seen order).
///
/// Returns `Ok(None)` when the sample is empty or its distinct entries exceed `constraints`.
/// Every seeded entry comes from the leading rows that `peek_probe_sample` placed back in front
/// of the stream, so the first dictionary run is guaranteed to reference every seeded entry.
fn seed_encoder_from_sample(
    sample: &ArrayRef,
    constraints: &DictConstraints,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Box<dyn DictEncoder>>> {
    let Some(sorted) = dict_encode_by_frequency_with_constraints(sample, constraints, ctx)? else {
        return Ok(None);
    };
    if sorted.values().is_empty() {
        return Ok(None);
    }

    let mut encoder = dict_encoder_in(sample, constraints, ctx.allocator().clone());
    let seeded = encoder.encode(sorted.values(), ctx)?;
    if seeded.len() < sorted.values().len() {
        return Ok(None);
    }
    Ok(Some(encoder))
}

pub fn dict_layout_supported(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Primitive(..) | DType::Decimal(..) | DType::Utf8(_) | DType::Binary(_)
    )
}

enum EncodingState {
    Continue((Box<dyn DictEncoder>, ArrayRef)),
    // (values, encoded, unencoded)
    Done((ArrayRef, ArrayRef, ArrayRef)),
}

/// Mark the values that the codes of `rows` reference.
fn mark_codes<C: Copy + Into<u64>>(referenced: &mut BitBufferMut, codes: &[C], rows: &Mask) {
    let mut mark = |codes: &[C]| {
        for &code in codes {
            referenced.set(usize::try_from(code.into()).vortex_expect("code fits usize"));
        }
    };

    match rows.slices() {
        AllOr::All => mark(codes),
        AllOr::None => {}
        AllOr::Some(slices) => {
            for &(start, end) in slices {
                mark(&codes[start..end]);
            }
        }
    }
}

fn encode_chunk(
    mut encoder: Box<dyn DictEncoder>,
    chunk: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<EncodingState> {
    let encoded = encoder.encode(chunk, ctx)?.into_array();
    match remainder(chunk, encoded.len(), ctx.session())? {
        None => Ok(EncodingState::Continue((encoder, encoded))),
        Some(unencoded) => Ok(EncodingState::Done((encoder.reset(), encoded, unencoded))),
    }
}

fn remainder(
    array: &ArrayRef,
    encoded_len: usize,
    session: &VortexSession,
) -> VortexResult<Option<ArrayRef>> {
    if encoded_len < array.len() {
        Ok(Some(
            array
                .slice(encoded_len..array.len())?
                .optimize_ctx(session)?,
        ))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Poll;

    use futures::StreamExt;
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::definedness::Definedness;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::WidenArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::dict::DictConstraints;
    use vortex_array::builders::dict::dict_encode;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::session::ArraySession;
    use vortex_buffer::buffer;
    use vortex_decimal_byte_parts::DecimalByteParts;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_error::vortex_panic;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::DictChunkLabeler;
    use super::DictLayoutOptions;
    use super::DictStrategy;
    use super::DictStreamState;
    use super::DictionaryChunk;
    use super::DictionaryTransformer;
    use super::dict_encode_stream;
    use super::probe_dict_codes;
    use crate::LayoutStrategy;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::dict::Dict;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStream;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::new_session;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<ArraySession>());

    /// Regression test for a bug where the codes stream dtype was hardcoded to U16 instead of
    /// using the actual codes dtype from the array. When `max_len <= 255`, the dict encoder
    /// produces U8 codes, but the stream was incorrectly typed as U16, causing a dtype mismatch
    /// assertion failure in [`SequentialStreamAdapter`].
    #[tokio::test]
    async fn test_dict_transformer_uses_u8_for_small_dictionaries() -> VortexResult<()> {
        // Use max_len = 100 to force U8 codes (since 100 <= 255).
        let constraints = DictConstraints {
            max_bytes: 1024 * 1024,
            max_len: 100,
        };

        // Create a simple string array with a few unique values.
        let arr = VarBinArray::from(vec!["hello", "world", "hello", "world"]).into_array();

        // Wrap into a sequential stream.
        let mut pointer = SequenceId::root();
        let input_stream = SequentialStreamAdapter::new(
            arr.dtype().clone(),
            futures::stream::once(async move {
                Ok(SequentialChunk::fully_defined(pointer.advance(), arr))
            }),
        )
        .sendable();

        // Encode into dict chunks.
        let dict_stream = dict_encode_stream(
            input_stream,
            constraints,
            None,
            SESSION.create_execution_ctx(),
        );

        // Transform into codes/values streams.
        let mut transformer = DictionaryTransformer::new(dict_stream);

        // Get the first (and only) run.
        let (codes_stream, _values_fut) = transformer
            .next()
            .await
            .expect("expected at least one dictionary run")?;

        // The key assertion: codes stream dtype should be U8, not U16.
        assert_eq!(
            codes_stream.dtype(),
            &DType::Primitive(PType::U8, NonNullable),
            "codes stream should use U8 dtype for small dictionaries, not U16"
        );
        Ok(())
    }

    /// Test that the codes stream uses U16 dtype when the dictionary has more than 255 entries.
    #[tokio::test]
    async fn test_dict_transformer_uses_u16_for_large_dictionaries() -> VortexResult<()> {
        // Use max_len = 1000 to allow U16 codes (since 1000 > 255).
        let constraints = DictConstraints {
            max_bytes: 1024 * 1024,
            max_len: 1000,
        };

        // Create an array with more than 255 distinct values to force U16 codes.
        let values: Vec<String> = (0..300).map(|i| format!("value_{i}")).collect();
        let arr =
            VarBinArray::from(values.iter().map(|s| s.as_str()).collect::<Vec<_>>()).into_array();

        // Wrap into a sequential stream.
        let mut pointer = SequenceId::root();
        let input_stream = SequentialStreamAdapter::new(
            arr.dtype().clone(),
            futures::stream::once(async move {
                Ok(SequentialChunk::fully_defined(pointer.advance(), arr))
            }),
        )
        .sendable();

        // Encode into dict chunks.
        let dict_stream = dict_encode_stream(
            input_stream,
            constraints,
            None,
            SESSION.create_execution_ctx(),
        );

        // Transform into codes/values streams.
        let mut transformer = DictionaryTransformer::new(dict_stream);

        // Get the first (and only) run.
        let (codes_stream, _values_fut) = transformer
            .next()
            .await
            .expect("expected at least one dictionary run")?;

        // Codes stream dtype should be U16 since we have more than 255 distinct values.
        assert_eq!(
            codes_stream.dtype(),
            &DType::Primitive(PType::U16, NonNullable),
            "codes stream should use U16 dtype for dictionaries with >255 entries"
        );
        Ok(())
    }

    fn encoded_row_count(chunks: &[DictionaryChunk]) -> usize {
        chunks
            .iter()
            .map(|chunk| match chunk {
                DictionaryChunk::Codes(chunk) => chunk.array().len(),
                DictionaryChunk::Values(_) => 0,
            })
            .sum()
    }

    /// A 49-byte value plus its 16-byte `BinaryView` exceeds the 64-byte budget of an empty
    /// dictionary. Encoding must still make progress instead of looping forever.
    #[test]
    fn test_encode_value_larger_than_dictionary_budget_terminates() -> VortexResult<()> {
        let mut state = DictStreamState::new(
            None,
            DictConstraints {
                max_bytes: 64,
                max_len: 100,
            },
        );

        let value = "x".repeat(49);
        let chunk = VarBinArray::from(vec![value.as_str()]).into_array();
        let mut labeler = DictChunkLabeler::new(SequenceId::root().advance());
        let defined = Definedness::new_true(chunk.len());
        let encoded = state.encode(
            &mut labeler,
            chunk,
            defined,
            &mut SESSION.create_execution_ctx(),
        )?;

        assert_eq!(encoded_row_count(&encoded), 1);
        Ok(())
    }

    /// A value that only absent or undefined rows hold is absent from the values, so it does not
    /// widen their statistics.
    #[test]
    fn test_values_of_absent_and_undefined_rows_are_absent() -> VortexResult<()> {
        let mut state = DictStreamState::new(
            None,
            DictConstraints {
                max_bytes: 1024,
                max_len: 100,
            },
        );

        // Only the rows holding "a" are present and defined: "b" is undefined, "c" is absent.
        let chunk = VarBinArray::from(vec!["a", "b", "a", "c"]).into_array();
        let defined = Definedness::try_new(
            Mask::from_iter([true, true, true, false]),
            Mask::from_iter([true, false, true, true]),
        )?;
        let mut labeler = DictChunkLabeler::new(SequenceId::root().advance());
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = state.encode(&mut labeler, chunk, defined, &mut ctx)?;
        assert!(
            encoded
                .iter()
                .all(|chunk| matches!(chunk, DictionaryChunk::Codes { .. }))
        );

        let Some(DictionaryChunk::Values(values)) = state.drain_values(&mut labeler)? else {
            vortex_panic!("expected one dictionary");
        };
        assert_arrays_eq!(
            values.array(),
            VarBinViewArray::from_iter_str(["a", "b", "c"]),
            &mut ctx
        );
        assert_eq!(
            values.definedness(),
            &Definedness::try_new(Mask::from_iter([true, false, false]), Mask::new_true(3))?
        );
        Ok(())
    }

    /// Each dictionary run starts with a fresh referenced bitmap when the previous run splits.
    #[rstest]
    #[case::two_entries(
        2,
        &["a", "b", "c", "d"],
        &[true, false, false, true],
        &[(&["a", "b"][..], &[true, false][..]), (&["c", "d"][..], &[false, true][..])],
    )]
    #[case::zero_max_len(
        0,
        &["a", "b"],
        &[true, false],
        &[(&["a"][..], &[true][..]), (&["b"][..], &[false][..])],
    )]
    fn test_values_definedness_resets_across_dictionary_runs(
        #[case] max_len: usize,
        #[case] input: &[&str],
        #[case] defined: &[bool],
        #[case] expected: &[(&[&str], &[bool])],
    ) -> VortexResult<()> {
        let mut state = DictStreamState::new(
            None,
            DictConstraints {
                max_bytes: 1024,
                max_len,
            },
        );

        let chunk = VarBinArray::from(input.to_vec()).into_array();
        let defined = Definedness::try_new(
            Mask::new_true(input.len()),
            Mask::from_iter(defined.iter().copied()),
        )?;
        let mut labeler = DictChunkLabeler::new(SequenceId::root().advance());
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = state.encode(&mut labeler, chunk, defined, &mut ctx)?;
        let drained: Vec<_> = state.drain_values(&mut labeler)?.into_iter().collect();

        let value_chunks: Vec<_> = encoded
            .iter()
            .chain(&drained)
            .filter_map(|chunk| match chunk {
                DictionaryChunk::Values(values) => Some(values),
                DictionaryChunk::Codes(_) => None,
            })
            .collect();
        assert_eq!(value_chunks.len(), expected.len());

        for (actual, &(expected_values, expected_present)) in value_chunks.iter().zip(expected) {
            assert_arrays_eq!(
                actual.array(),
                VarBinViewArray::from_iter_str(expected_values.iter().copied()),
                &mut ctx
            );
            assert_eq!(
                actual.definedness(),
                &Definedness::try_new(
                    Mask::from_iter(expected_present.iter().copied()),
                    Mask::new_true(expected_values.len()),
                )?
            );
        }
        Ok(())
    }

    /// A chunk whose rows are all absent or undefined marks none of its dictionary values present.
    #[test]
    fn test_all_hidden_rows_mark_no_values_present() -> VortexResult<()> {
        let mut state = DictStreamState::new(
            None,
            DictConstraints {
                max_bytes: 1024,
                max_len: 100,
            },
        );

        let chunk = VarBinArray::from(vec!["a", "b"]).into_array();
        let defined = Definedness::try_new(
            Mask::from_iter([false, true]),
            Mask::from_iter([true, false]),
        )?;
        let mut labeler = DictChunkLabeler::new(SequenceId::root().advance());
        let mut ctx = SESSION.create_execution_ctx();
        state.encode(&mut labeler, chunk, defined, &mut ctx)?;

        let Some(DictionaryChunk::Values(values)) = state.drain_values(&mut labeler)? else {
            vortex_panic!("expected one dictionary");
        };
        assert_arrays_eq!(
            values.array(),
            VarBinViewArray::from_iter_str(["a", "b"]),
            &mut ctx
        );
        assert_eq!(
            values.definedness(),
            &Definedness::try_new(Mask::new_false(2), Mask::new_true(2))?
        );
        Ok(())
    }

    #[test]
    fn test_encode_splits_oversized_value_into_its_own_dictionary() -> VortexResult<()> {
        let mut state = DictStreamState::new(
            None,
            DictConstraints {
                max_bytes: 64,
                max_len: 100,
            },
        );

        let big = "x".repeat(49);
        let chunk = VarBinArray::from(vec!["a", big.as_str(), "b"]).into_array();
        let mut labeler = DictChunkLabeler::new(SequenceId::root().advance());
        let defined =
            Definedness::try_new(Mask::new_true(3), Mask::from_iter([true, false, true]))?;
        let encoded = state.encode(
            &mut labeler,
            chunk,
            defined,
            &mut SESSION.create_execution_ctx(),
        )?;
        let masks: Vec<_> = encoded
            .iter()
            .filter_map(|chunk| match chunk {
                DictionaryChunk::Codes(chunk) => Some(chunk.definedness().clone()),
                DictionaryChunk::Values(_) => None,
            })
            .collect();
        assert_eq!(
            masks,
            [
                Definedness::new_true(1),
                Definedness::try_new(Mask::new_true(1), Mask::new_false(1))?,
                Definedness::new_true(1),
            ]
        );
        let drained: Vec<_> = state.drain_values(&mut labeler)?.into_iter().collect();

        assert_eq!(encoded_row_count(&encoded) + encoded_row_count(&drained), 3);
        let dictionaries = encoded
            .iter()
            .chain(&drained)
            .filter_map(|chunk| match chunk {
                DictionaryChunk::Values(values) => Some(values.array()),
                DictionaryChunk::Codes(_) => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(dictionaries.len(), 3);
        let mut ctx = SESSION.create_execution_ctx();
        for (values, expected) in dictionaries.into_iter().zip(["a", big.as_str(), "b"]) {
            assert_arrays_eq!(values, VarBinArray::from(vec![expected]), &mut ctx);
        }
        Ok(())
    }

    /// The probe sees the first `probe_len` rows however the stream is chunked, and every chunk
    /// it peeked at is still written.
    #[rstest]
    #[case::small_chunks(10, 10, true)]
    #[case::shorter_than_probe(5, 10, false)]
    #[case::one_large_chunk(1, 200, true)]
    fn probe_samples_leading_rows(
        #[case] nchunks: usize,
        #[case] chunk_len: usize,
        #[case] dict: bool,
    ) -> VortexResult<()> {
        const PROBE_LEN: usize = 100;
        let probed_len = Arc::new(AtomicUsize::new(0));
        let probed_len2 = Arc::clone(&probed_len);
        // Dictionary-encodes only a full-size sample, so the decision shows how many rows it saw.
        let probe = move |chunk: &ArrayRef, ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
            probed_len2.store(chunk.len(), Ordering::Relaxed);
            if chunk.len() < PROBE_LEN {
                return Ok(chunk.clone());
            }
            let chunk = chunk.clone().execute::<Canonical>(ctx)?.into_array();
            Ok(dict_encode(&chunk, ctx)?.into_array())
        };
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: PROBE_LEN,
                ..Default::default()
            },
            Arc::new(probe),
        );

        let values =
            PrimitiveArray::from_iter((0i32..3).cycle().take(nchunks * chunk_len)).into_array();
        let dtype = values.dtype().clone();
        let (mut sequence_id, eof) = SequenceId::root().split();
        let chunks = (0..nchunks)
            .map(|i| {
                let chunk = values
                    .slice(i * chunk_len..(i + 1) * chunk_len)?
                    .optimize_ctx(&SESSION)?;
                Ok(SequentialChunk::fully_defined(sequence_id.advance(), chunk))
            })
            .collect::<Vec<VortexResult<_>>>();
        let segments = Arc::new(TestSegments::default());

        let actual = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(dtype, futures::stream::iter(chunks)).sendable(),
                    eof,
                    &session,
                )
                .await?;
            assert_eq!(layout.is::<Dict>(), dict);

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let row_count = layout.row_count();
            reader
                .projection_evaluation(
                    &(0..row_count),
                    &root().bind(reader.dtype())?,
                    MaskFuture::new_true(usize::try_from(row_count)?),
                )?
                .await
        })?;

        assert_eq!(
            probed_len.load(Ordering::Relaxed),
            PROBE_LEN.min(nchunks * chunk_len)
        );
        assert_arrays_eq!(actual, values, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// The probe counts a dictionary under byte parts with only a most significant part, also
    /// under an integer `Widen` there, and does not count one next to lower parts.
    #[rstest]
    #[case::msp(false, false, true)]
    #[case::widen_msp(true, false, true)]
    #[case::lower_parts(false, true, false)]
    fn probe_finds_dictionary_in_byte_parts(
        #[case] widen: bool,
        #[case] lower_part: bool,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let codes = buffer![0u8, 1, 0, 1].into_array();
        let msp = if widen {
            let dict = DictArray::try_new(codes, buffer![100i16, -5].into_array())?.into_array();
            WidenArray::try_new(dict, DType::Primitive(PType::I64, NonNullable))?.into_array()
        } else {
            DictArray::try_new(codes, buffer![100i64, -5].into_array())?.into_array()
        };

        let parts = if lower_part {
            DecimalByteParts::try_new_with_lower_parts(
                msp,
                vec![buffer![0u64; 4].into_array()],
                DecimalDType::new(38, 2),
            )?
        } else {
            DecimalByteParts::try_new(msp, DecimalDType::new(18, 2))?
        };

        assert_eq!(probe_dict_codes(&parts.into_array()).is_some(), expected);

        Ok(())
    }

    #[test]
    fn dict_strategy_propagates_first_encode_error() -> VortexResult<()> {
        let mut ctx = new_session().create_execution_ctx();
        let dtype = DType::Decimal(DecimalDType::new(38, 20), NonNullable);
        let good = PrimitiveArray::from_iter([1u64, 1, 1, 1])
            .into_array()
            .cast(dtype.clone())?
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        let bad = PrimitiveArray::from_iter([u64::MAX])
            .into_array()
            .cast(dtype.clone())?;
        let chunk = ChunkedArray::try_new([good, bad], dtype.clone())?.into_array();

        let probe = |sample: &ArrayRef, ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
            let canonical = sample.clone().execute::<Canonical>(ctx)?.into_array();
            Ok(dict_encode(&canonical, ctx)?.into_array())
        };
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: 2,
                ..Default::default()
            },
            Arc::new(probe),
        );
        let (mut seq, eof) = SequenceId::root().split();
        let input: Vec<VortexResult<_>> =
            vec![Ok(SequentialChunk::fully_defined(seq.advance(), chunk))];
        drop(seq);

        let err = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::new(TestSegments::default()),
                    SequentialStreamAdapter::new(dtype, futures::stream::iter(input)).sendable(),
                    eof,
                    &session,
                )
                .await
        })
        .expect_err("failed dictionary encode must return an error");

        assert!(
            err.to_string().contains("does not fit in precision"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn probe_seeds_dictionary_values_in_frequency_order() -> VortexResult<()> {
        let probe = |chunk: &ArrayRef, ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
            let chunk = chunk.clone().execute::<Canonical>(ctx)?.into_array();
            Ok(dict_encode(&chunk, ctx)?.into_array())
        };
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: 32,
                ..Default::default()
            },
            Arc::new(probe),
        );

        // Rare value appears first, hot value appears most often in the probe sample.
        let mut raw = vec!["rare"];
        raw.extend(iter::repeat_n("mid", 5));
        raw.extend(iter::repeat_n("hot", 26));
        let values = VarBinArray::from(raw).into_array();
        let dtype = values.dtype().clone();
        let (mut sequence_id, eof) = SequenceId::root().split();
        let seq = sequence_id.advance();
        let segments = Arc::new(TestSegments::default());

        let (dict_values, actual) = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        dtype,
                        futures::stream::once(async move {
                            Ok(SequentialChunk::fully_defined(seq, values))
                        }),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await?;
            let dict_layout = layout.as_::<Dict>();
            let values_layout = dict_layout.children().child(0, dict_layout.dtype())?;
            let values_reader = values_layout.new_reader(
                "".into(),
                Arc::<TestSegments>::clone(&segments),
                &session,
                &Default::default(),
            )?;
            let values_rows = values_layout.row_count();
            let dict_values = values_reader
                .projection_evaluation(
                    &(0..values_rows),
                    &root().bind(values_reader.dtype())?,
                    MaskFuture::new_true(usize::try_from(values_rows)?),
                )?
                .await?;

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let row_count = layout.row_count();
            let actual = reader
                .projection_evaluation(
                    &(0..row_count),
                    &root().bind(reader.dtype())?,
                    MaskFuture::new_true(usize::try_from(row_count)?),
                )?
                .await?;
            VortexResult::Ok((dict_values, actual))
        })?;

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            dict_values,
            VarBinArray::from(vec!["hot", "mid", "rare"]),
            &mut ctx
        );
        let mut expected_raw = vec!["rare"];
        expected_raw.extend(iter::repeat_n("mid", 5));
        expected_raw.extend(iter::repeat_n("hot", 26));
        assert_arrays_eq!(actual, VarBinArray::from(expected_raw), &mut ctx);
        Ok(())
    }

    #[test]
    fn layout_records_whether_visible_rows_reference_every_value() -> VortexResult<()> {
        // The last row holds the only reference to "c": hiding it leaves "c" unreferenced.
        for (defined, all_values_referenced) in [
            (Definedness::new_true(4), true),
            (
                Definedness::try_new(
                    Mask::from_iter([true, true, true, false]),
                    Mask::new_true(4),
                )?,
                false,
            ),
        ] {
            let probe = |chunk: &ArrayRef, ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
                let chunk = chunk.clone().execute::<Canonical>(ctx)?.into_array();
                Ok(dict_encode(&chunk, ctx)?.into_array())
            };
            let strategy = DictStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                FlatLayoutStrategy::default(),
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                DictLayoutOptions::default(),
                Arc::new(probe),
            );
            let values = VarBinArray::from(vec!["a", "b", "a", "c"]).into_array();
            let dtype = values.dtype().clone();
            let (mut sequence_id, eof) = SequenceId::root().split();
            let seq = sequence_id.advance();
            let layout = block_on(|handle| async move {
                let session = new_session().with_handle(handle);
                strategy
                    .write_stream(
                        ArrayContext::empty().into(),
                        Arc::new(TestSegments::default()),
                        SequentialStreamAdapter::new(
                            dtype,
                            futures::stream::once(async move {
                                SequentialChunk::try_new(seq, values, defined)
                            }),
                        )
                        .sendable(),
                        eof,
                        &session,
                    )
                    .await
            })?;
            assert_eq!(
                layout.as_::<Dict>().has_all_values_referenced(),
                all_values_referenced
            );
        }
        Ok(())
    }

    fn codes_chunk(seq_id: SequenceId, codes: &[u8]) -> VortexResult<DictionaryChunk> {
        Ok(DictionaryChunk::Codes(SequentialChunk::fully_defined(
            seq_id,
            PrimitiveArray::from_iter(codes.iter().copied()).into_array(),
        )))
    }

    fn values_chunk(seq_id: SequenceId, values: &[i32]) -> VortexResult<DictionaryChunk> {
        Ok(DictionaryChunk::Values(SequentialChunk::fully_defined(
            seq_id,
            PrimitiveArray::from_iter(values.iter().copied()).into_array(),
        )))
    }

    #[tokio::test]
    async fn test_dict_transformer_first_chunk_available_without_repoll() -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let chunks = vec![
            codes_chunk(seq.advance(), &[0, 1]),
            values_chunk(seq.advance(), &[10, 20]),
        ];

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (mut codes_stream, _values_fut) =
            transformer.next().await.expect("expected first group")?;

        // First codes chunk is already buffered before polling `transformer` again.
        let Poll::Ready(Some(first_chunk)) = futures::poll!(codes_stream.next()) else {
            vortex_panic!("expected first codes chunk to be immediately ready");
        };
        let (_, first_chunk, _) = first_chunk?.into_parts();
        assert_arrays_eq!(
            first_chunk,
            buffer![0u8, 1],
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dict_transformer_backpressure_and_concurrent_streaming() -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let chunks = vec![
            codes_chunk(seq.advance(), &[0, 1]),
            codes_chunk(seq.advance(), &[1, 0]),
            values_chunk(seq.advance(), &[10, 20]),
            codes_chunk(seq.advance(), &[0]),
            codes_chunk(seq.advance(), &[0, 0]),
            values_chunk(seq.advance(), &[30]),
        ];

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (mut codes1, values1) = transformer.next().await.expect("expected first group")?;

        // `bounded(1)` is full with the first chunk, so polling again applies backpressure.
        assert!(futures::poll!(transformer.next()).is_pending());

        let (_, chunk1, _) = codes1
            .next()
            .await
            .expect("expected first codes chunk")?
            .into_parts();

        // Draining the first slot unblocks chunk 2, completes group 1, and yields group 2.
        let (codes2, values2) = transformer.next().await.expect("expected second group")?;

        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(chunk1, buffer![0u8, 1], &mut ctx);
        let rest1: Vec<_> = codes1.try_collect().await?;
        assert_eq!(rest1.len(), 1);
        assert_arrays_eq!(rest1[0].array().clone(), buffer![1u8, 0], &mut ctx);
        let (_, vals1, _) = values1.await?.into_parts();
        assert_arrays_eq!(vals1, buffer![10i32, 20], &mut ctx);

        // Drive group 2 concurrently with `transformer`.
        let (codes2_chunks, vals2, ()) =
            futures::try_join!(codes2.try_collect::<Vec<_>>(), values2, async {
                assert!(transformer.next().await.is_none());
                Ok(())
            },)?;
        assert_eq!(codes2_chunks.len(), 2);
        assert_arrays_eq!(codes2_chunks[0].array().clone(), buffer![0u8], &mut ctx);
        assert_arrays_eq!(codes2_chunks[1].array().clone(), buffer![0u8, 0], &mut ctx);
        assert_arrays_eq!(vals2.array().clone(), buffer![30i32], &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::both_alive(false, false)]
    #[case::values_dropped(false, true)]
    #[case::codes_dropped(true, false)]
    #[case::both_dropped(true, true)]
    #[tokio::test]
    async fn test_dict_transformer_mid_group_error_propagates(
        #[case] drop_codes: bool,
        #[case] drop_values: bool,
    ) -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let chunks = vec![
            codes_chunk(seq.advance(), &[0, 1]),
            Err(vortex_err!("upstream boom")),
        ];

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (codes_stream, values_fut) =
            transformer.next().await.expect("expected active group")?;

        let codes_stream = (!drop_codes).then_some(codes_stream);
        let values_fut = (!drop_values).then_some(values_fut);

        // `bounded(1)` is still full with the first chunk; error must still deliver without blocking.
        let outer_err = transformer
            .next()
            .await
            .expect("outer stream must yield upstream error")
            .err()
            .expect("expected upstream error on outer stream");
        assert!(
            outer_err.to_string().contains("upstream boom"),
            "unexpected outer error: {outer_err}"
        );
        assert!(transformer.next().await.is_none());

        if let Some(mut codes_stream) = codes_stream {
            let (_, first, _) = codes_stream
                .next()
                .await
                .expect("expected first chunk")?
                .into_parts();
            assert_arrays_eq!(first, buffer![0u8, 1], &mut SESSION.create_execution_ctx());

            let codes_err = codes_stream
                .next()
                .await
                .expect("codes stream must see upstream error, not clean EOF")
                .expect_err("expected upstream error on codes stream");
            assert!(
                codes_err.to_string().contains("upstream boom"),
                "unexpected codes error: {codes_err}"
            );
            assert!(codes_stream.next().await.is_none());
        }

        if let Some(values_fut) = values_fut {
            let values_err = values_fut
                .await
                .expect_err("expected upstream error on values future");
            assert!(
                values_err.to_string().contains("upstream boom"),
                "unexpected values error: {values_err}"
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::drop_before_next_codes(3, false)]
    #[case::drop_while_pending_send(3, true)]
    #[case::single_chunk_group(1, false)]
    #[tokio::test]
    async fn test_dict_transformer_dropped_codes_receiver_skips_rest_of_group(
        #[case] group1_codes_chunks: u8,
        #[case] drop_while_pending: bool,
    ) -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let mut chunks: Vec<_> = (0..group1_codes_chunks)
            .map(|c| codes_chunk(seq.advance(), &[c]))
            .collect();
        chunks.extend([
            values_chunk(seq.advance(), &[10, 20, 30]),
            codes_chunk(seq.advance(), &[0, 1]),
            values_chunk(seq.advance(), &[40, 50]),
        ]);

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (codes1, values1) = transformer.next().await.expect("expected first group")?;
        if drop_while_pending {
            assert!(futures::poll!(transformer.next()).is_pending());
        }
        drop(codes1);

        // Remaining codes for group 1 are discarded until Values closes it; no bogus group starts.
        let (codes2, values2) = transformer.next().await.expect("expected second group")?;
        assert!(transformer.next().await.is_none());

        let values1_err = values1
            .await
            .expect_err("dropped codes receiver must fail group 1 values");
        assert!(
            values1_err.to_string().contains("codes receiver dropped"),
            "unexpected values1 error: {values1_err}"
        );

        let mut ctx = SESSION.create_execution_ctx();
        let codes2_chunks: Vec<_> = codes2.try_collect().await?;
        assert_eq!(codes2_chunks.len(), 1);
        assert_arrays_eq!(codes2_chunks[0].array().clone(), buffer![0u8, 1], &mut ctx);
        let (_, vals2, _) = values2.await?.into_parts();
        assert_arrays_eq!(vals2, buffer![40i32, 50], &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::upstream_error(Some("discarding boom"), "discarding boom")]
    #[case::incomplete_eof(None, "Incomplete dictionary group")]
    #[tokio::test]
    async fn test_dict_transformer_discarding_terminal_event_errors(
        #[case] terminal_err: Option<&str>,
        #[case] expected_msg: &str,
    ) -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let mut chunks = vec![
            codes_chunk(seq.advance(), &[0]),
            codes_chunk(seq.advance(), &[1]),
        ];
        if let Some(msg) = terminal_err {
            chunks.push(Err(vortex_err!("{msg}")));
        }

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (codes1, values1) = transformer.next().await.expect("expected first group")?;
        drop(codes1);

        let err = transformer
            .next()
            .await
            .expect("expected terminal error while discarding")
            .err()
            .expect("expected error while discarding");
        assert!(
            err.to_string().contains(expected_msg),
            "unexpected error: {err}"
        );
        assert!(transformer.next().await.is_none());
        assert!(values1.await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_dict_transformer_orphan_values_errors() -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let chunks = vec![values_chunk(seq.advance(), &[10, 20])];

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let err = transformer
            .next()
            .await
            .expect("expected error on orphan values")
            .err()
            .expect("expected error on orphan values");
        assert!(
            err.to_string()
                .contains("Unexpected dictionary values without active group"),
            "unexpected error: {err}"
        );
        assert!(transformer.next().await.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn test_dict_transformer_incomplete_group_errors_all_consumers() -> VortexResult<()> {
        let mut seq = SequenceId::root();
        let chunks = vec![codes_chunk(seq.advance(), &[0, 1])];

        let mut transformer = DictionaryTransformer::new(futures::stream::iter(chunks).boxed());
        let (mut codes_stream, values_fut) =
            transformer.next().await.expect("expected active group")?;

        // `bounded(1)` is still full with the first chunk; EOF error must still deliver.
        let outer_err = transformer
            .next()
            .await
            .expect("expected incomplete group error")
            .err()
            .expect("expected incomplete group error on outer stream");
        assert!(
            outer_err
                .to_string()
                .contains("Incomplete dictionary group"),
            "unexpected outer error: {outer_err}"
        );
        assert!(transformer.next().await.is_none());

        let (_, first, _) = codes_stream
            .next()
            .await
            .expect("expected first chunk")?
            .into_parts();
        assert_arrays_eq!(first, buffer![0u8, 1], &mut SESSION.create_execution_ctx());
        let codes_err = codes_stream
            .next()
            .await
            .expect("expected incomplete group error on codes stream")
            .expect_err("expected incomplete group error on codes stream");
        assert!(
            codes_err
                .to_string()
                .contains("Incomplete dictionary group"),
            "unexpected codes error: {codes_err}"
        );
        assert!(codes_stream.next().await.is_none());

        let values_err = values_fut
            .await
            .expect_err("expected incomplete group error on values future");
        assert!(
            values_err
                .to_string()
                .contains("Incomplete dictionary group"),
            "unexpected values error: {values_err}"
        );
        Ok(())
    }
}
