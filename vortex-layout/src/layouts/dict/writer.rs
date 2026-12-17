// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::ready;
use std::mem;
use std::pin::Pin;
use std::sync::Arc;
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
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::builders::dict::DictConstraints;
use vortex_array::builders::dict::DictEncoder;
use vortex_array::builders::dict::dict_encoder_in;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::probe::probe_dictionary;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::OwnedLayoutChildren;
use crate::layouts::chunked::ChunkedLayout;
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

/// Which supported column data types [`DictStrategy`] may encode as a dictionary layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DictLayoutTypes {
    /// Enable dictionary layout probing for integer columns.
    pub integers: bool,
    /// Enable dictionary layout probing for floating-point columns.
    pub floats: bool,
    /// Enable dictionary layout probing for decimal columns.
    pub decimals: bool,
    /// Enable dictionary layout probing for UTF-8 string columns.
    pub utf8: bool,
    /// Enable dictionary layout probing for binary columns.
    pub binary: bool,
}

impl DictLayoutTypes {
    /// Enables dictionary layout probing for all supported data types.
    pub const fn all() -> Self {
        Self {
            integers: true,
            floats: true,
            decimals: true,
            utf8: true,
            binary: true,
        }
    }

    /// Disables dictionary layout probing for all data types.
    pub const fn none() -> Self {
        Self {
            integers: false,
            floats: false,
            decimals: false,
            utf8: false,
            binary: false,
        }
    }

    /// Returns whether `dtype` is enabled for dictionary layout probing.
    pub fn supports(&self, dtype: &DType) -> bool {
        match dtype {
            DType::Primitive(ptype, _) if ptype.is_int() => self.integers,
            DType::Primitive(ptype, _) if ptype.is_float() => self.floats,
            DType::Decimal(..) => self.decimals,
            DType::Utf8(_) => self.utf8,
            DType::Binary(_) => self.binary,
            _ => false,
        }
    }
}

impl Default for DictLayoutTypes {
    fn default() -> Self {
        Self::all()
    }
}

#[derive(Clone)]
pub struct DictLayoutOptions {
    pub constraints: DictLayoutConstraints,
    /// Number of leading rows probed when deciding whether to use a dictionary layout.
    pub probe_len: usize,
    /// Which column data types may use a dictionary layout.
    pub types: DictLayoutTypes,
}

impl Default for DictLayoutOptions {
    fn default() -> Self {
        Self {
            constraints: DictLayoutConstraints::default(),
            probe_len: 8192,
            types: DictLayoutTypes::default(),
        }
    }
}

/// A layout strategy that encodes chunks into shared values and codes when a cheap probe on the
/// first [`probe_len`](DictLayoutOptions::probe_len) rows shows dictionary encoding is worthwhile.
/// When the dict constraints are hit, a new dictionary is created.
#[derive(Clone)]
pub struct DictStrategy {
    codes: Arc<dyn LayoutStrategy>,
    values: Arc<dyn LayoutStrategy>,
    fallback: Arc<dyn LayoutStrategy>,
    options: DictLayoutOptions,
}

impl DictStrategy {
    pub fn new<Codes: LayoutStrategy, Values: LayoutStrategy, Fallback: LayoutStrategy>(
        codes: Codes,
        values: Values,
        fallback: Fallback,
        options: DictLayoutOptions,
    ) -> Self {
        Self {
            codes: Arc::new(codes),
            values: Arc::new(values),
            fallback: Arc::new(fallback),
            options,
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
        // Fallback if dtype is not supported, disabled, or probing is disabled (`probe_len == 0`).
        if !self.options.types.supports(stream.dtype()) || self.options.probe_len == 0 {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let options = self.options.clone();
        let dtype = stream.dtype().clone();

        // 0. Cheaply decide whether the leading rows are eligible for a shared dictionary layout.
        let Some(peeked) = peek_probe_sample(stream, options.probe_len).await? else {
            let empty = SequentialStreamAdapter::new(dtype, futures::stream::empty()).sendable();
            return self
                .fallback
                .write_stream(ctx, segment_sink, empty, eof, session)
                .await;
        };

        let constraints: DictConstraints = options.constraints.into();

        // Probe the sample and record its estimated ratio on backpressure before the first full
        // block is compressed. When accepted, reuse the frequency-ordered dictionary to seed the
        // encoder (and reuse its codes directly when the sample is the entire first chunk).
        let (codes_probe, initial_encoder, initial_chunk, stream) = {
            let mut exec_ctx = session.create_execution_ctx();
            let probe = probe_dictionary(&peeked.sample, &constraints, &mut exec_ctx)?;
            ctx.backpressure()
                .record_probe(probe.uncompressed_bytes, probe.estimated_bytes);

            if let Some(accepted) = probe.accepted {
                let mut encoder =
                    dict_encoder_in(&peeked.sample, &constraints, exec_ctx.allocator().clone());
                let codes_ptype = encoder.codes_ptype();
                let codes_uncompressed =
                    peeked.sample.len() as u64 * codes_ptype.byte_width() as u64;
                let codes_probe = (codes_uncompressed, accepted.codes_estimated_bytes);

                let seeded = encoder.encode(accepted.dict.values(), &mut exec_ctx)?;
                if seeded.len() == accepted.dict.values().len() {
                    if peeked.sample_is_single_chunk {
                        let (seq_id, _, defined) = peeked
                            .peeked
                            .into_iter()
                            .next()
                            .vortex_expect("single peeked chunk must exist")
                            .into_parts();
                        let codes_dtype = DType::Primitive(codes_ptype, Nullability::NonNullable);
                        let codes = if accepted.dict.codes().dtype() == &codes_dtype {
                            accepted.dict.codes().clone()
                        } else {
                            accepted
                                .dict
                                .codes()
                                .cast(codes_dtype)?
                                .execute::<PrimitiveArray>(&mut exec_ctx)?
                                .into_array()
                        };
                        let stream =
                            SequentialStreamAdapter::new(dtype.clone(), peeked.rest).sendable();
                        (
                            Some(codes_probe),
                            Some(encoder),
                            Some((seq_id, codes, defined)),
                            stream,
                        )
                    } else {
                        let stream = SequentialStreamAdapter::new(
                            dtype.clone(),
                            iter(peeked.peeked.into_iter().map(Ok)).chain(peeked.rest),
                        )
                        .sendable();
                        (Some(codes_probe), Some(encoder), None, stream)
                    }
                } else {
                    let stream = SequentialStreamAdapter::new(
                        dtype.clone(),
                        iter(peeked.peeked.into_iter().map(Ok)).chain(peeked.rest),
                    )
                    .sendable();
                    (Some(codes_probe), None, None, stream)
                }
            } else {
                let stream = SequentialStreamAdapter::new(
                    dtype.clone(),
                    iter(peeked.peeked.into_iter().map(Ok)).chain(peeked.rest),
                )
                .sendable();
                (None, None, None, stream)
            }
        };

        let Some(codes_probe) = codes_probe else {
            return self
                .fallback
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        };

        // 1. from a chunk stream, create a stream that yields codes
        // followed by a single value chunk when dict constraints are hit.
        // (a1, a2) -> (code(c1), code(c2), values(v1), code(c3), ...)
        let dict_stream = dict_encode_stream(
            stream,
            constraints,
            initial_encoder,
            initial_chunk,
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
                let (uncompressed, compressed) = codes_probe;
                ctx2.backpressure().record_probe(uncompressed, compressed);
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
                    try_join!(codes_fut, values_layout)
                }.boxed();
            }
        };

        let mut child_layouts = child_layouts
            .buffered(usize::MAX)
            .map(|result| {
                let (codes_layout, values_layout) = result?;
                // All values are referenced when created via dictionary encoding
                Ok::<_, VortexError>(DictLayout::new(values_layout, codes_layout).into_layout())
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
    initial_chunk: Option<(SequenceId, ArrayRef, Definedness)>,
    mut exec_ctx: ExecutionCtx,
) -> DictionaryStream {
    Box::pin(try_stream! {
        let mut state = DictStreamState::new(initial_encoder, constraints);

        let input = input.peekable();
        pin_mut!(input);

        if let Some((sequence_id, codes, defined)) = initial_chunk {
            let has_more = input.as_mut().peek().await.is_some();
            let mut labeler = DictChunkLabeler::new(sequence_id);
            let active = state.active.as_mut().vortex_expect("probe seeded the encoder");
            mark_referenced(&mut active.referenced, &codes, &defined, &mut exec_ctx)?;
            let first_codes = labeler.codes(codes, defined)?;
            let drained = if has_more {
                None
            } else {
                state.drain_values(&mut labeler)?
            };
            drop(labeler);
            yield first_codes;
            if let Some(dict_chunk) = drained {
                yield dict_chunk;
            }
        }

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

struct PeekedProbe {
    sample: ArrayRef,
    peeked: Vec<SequentialChunk>,
    rest: BoxStream<'static, SequencedChunk>,
    /// True when `peeked` holds a single chunk whose entire length is `sample`.
    sample_is_single_chunk: bool,
}

/// Peeks chunks until they hold `probe_len` rows, returning the leading `probe_len` rows along
/// with the peeked chunks and the remainder of the stream, or `None` if the stream is empty.
async fn peek_probe_sample(
    mut stream: BoxStream<'static, SequencedChunk>,
    probe_len: usize,
) -> VortexResult<Option<PeekedProbe>> {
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
    let (sample, sample_is_single_chunk) = match peeked.as_slice() {
        [] => return Ok(None),
        [chunk] if chunk.array().len() <= probe_len => (chunk.array().clone(), true),
        [chunk] => (chunk.array().slice(0..sample_len)?, false),
        [first, ..] => (
            ChunkedArray::try_new(
                peeked.iter().map(|chunk| chunk.array().clone()),
                first.array().dtype().clone(),
            )?
            .into_array()
            .slice(0..sample_len)?,
            false,
        ),
    };
    Ok(Some(PeekedProbe {
        sample,
        peeked,
        rest: stream,
        sample_is_single_chunk,
    }))
}

pub fn dict_layout_supported(dtype: &DType) -> bool {
    DictLayoutTypes::all().supports(dtype)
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
    use std::task::Poll;

    use futures::StreamExt;
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::definedness::Definedness;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::dict::DictConstraints;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::session::ArraySession;
    use vortex_buffer::buffer;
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
    use super::DictLayoutTypes;
    use super::DictStrategy;
    use super::DictStreamState;
    use super::DictionaryChunk;
    use super::DictionaryTransformer;
    use super::dict_encode_stream;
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

    /// The probe handles streams chunked smaller than, equal to, or larger than `probe_len`,
    /// preserving every row (including when the first chunk's codes are reused directly).
    #[rstest]
    #[case::small_chunks(10, 10)]
    #[case::shorter_than_probe(5, 10)]
    #[case::exact_probe_then_more(3, 100)]
    #[case::one_large_chunk(1, 200)]
    fn probe_samples_leading_rows(
        #[case] nchunks: usize,
        #[case] chunk_len: usize,
    ) -> VortexResult<()> {
        const PROBE_LEN: usize = 100;
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: PROBE_LEN,
                ..Default::default()
            },
        );

        let values = VarBinArray::from(
            (0..nchunks * chunk_len)
                .map(|i| ["books", "toys", "garden"][i % 3])
                .collect::<Vec<_>>(),
        )
        .into_array();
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
            assert!(layout.is::<Dict>());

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

        assert_arrays_eq!(actual, values, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[rstest]
    #[case::enabled(true)]
    #[case::disabled(false)]
    fn dict_strategy_respects_enabled_types(#[case] utf8_enabled: bool) -> VortexResult<()> {
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                types: DictLayoutTypes {
                    utf8: utf8_enabled,
                    ..DictLayoutTypes::all()
                },
                ..Default::default()
            },
        );

        let values = VarBinArray::from(
            (0..4096)
                .map(|i| ["books", "toys", "garden"][i % 3])
                .collect::<Vec<_>>(),
        )
        .into_array();
        let dtype = values.dtype().clone();
        let (mut sequence_id, eof) = SequenceId::root().split();
        let input: Vec<VortexResult<_>> =
            vec![Ok(SequentialChunk::fully_defined(sequence_id.advance(), values))];
        drop(sequence_id);

        let layout = block_on(|handle| async move {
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
        })?;

        assert_eq!(layout.is::<Dict>(), utf8_enabled);
        Ok(())
    }

    #[test]
    fn dict_strategy_zero_probe_len_forwards_to_fallback() -> VortexResult<()> {
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: 0,
                ..Default::default()
            },
        );

        let values = VarBinArray::from(
            (0..256)
                .map(|i| ["books", "toys", "garden"][i % 3])
                .collect::<Vec<_>>(),
        )
        .into_array();
        let dtype = values.dtype().clone();
        let (mut sequence_id, eof) = SequenceId::root().split();
        let input: Vec<VortexResult<_>> = vec![Ok(SequentialChunk::fully_defined(
            sequence_id.advance(),
            values.clone(),
        ))];
        drop(sequence_id);

        let segments = Arc::new(TestSegments::default());
        let segments_ref = Arc::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments_ref,
                    SequentialStreamAdapter::new(dtype, futures::stream::iter(input)).sendable(),
                    eof,
                    &session,
                )
                .await
        })?;

        assert!(!layout.is::<Dict>());
        assert_eq!(layout.row_count(), values.len() as u64);
        Ok(())
    }

    #[test]
    fn dict_strategy_propagates_first_encode_error() -> VortexResult<()> {
        let mut ctx = new_session().create_execution_ctx();
        let dtype = DType::Decimal(DecimalDType::new(38, 20), NonNullable);
        // Low-cardinality wide decimals so the leading probe selects a dict layout, followed by
        // an out-of-precision cast in the same chunk that fails when encoding the full chunk.
        let good = PrimitiveArray::from_iter((0..16usize).map(|i| [1u64, 1_000_000_000][i % 2]))
            .into_array()
            .cast(dtype.clone())?
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();
        let bad = PrimitiveArray::from_iter([u64::MAX])
            .into_array()
            .cast(dtype.clone())?;
        let chunk = ChunkedArray::try_new([good, bad], dtype.clone())?.into_array();

        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: 16,
                ..Default::default()
            },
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
        let strategy = DictStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            DictLayoutOptions {
                probe_len: 32,
                ..Default::default()
            },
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
