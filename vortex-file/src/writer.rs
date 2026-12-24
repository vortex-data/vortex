// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeSet;
use std::future::poll_fn;
use std::io;
use std::io::Write;
use std::panic::resume_unwind;
use std::sync::Arc;

use async_channel::SendError;
use async_channel::Sender;
use async_channel::bounded;
use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use futures::future::Fuse;
use futures::future::ready;
use futures::io::Cursor;
use futures::pin_mut;
use futures::select;
use itertools::Itertools;
use parking_lot::Mutex;
use vortex_aggregates::min::Min;
use vortex_array::ArrayContext;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::arrays::FixedSizeBinary;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::Map;
use vortex_array::arrays::Union;
use vortex_array::arrays::Variant;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_array::iter::ArrayIterator;
use vortex_array::iter::ArrayIteratorExt;
use vortex_array::session::ArraySessionExt;
use vortex_array::stream::ArrayStream;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::stream::SendableArrayStream;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_buffer::ByteBuffer;
use vortex_edition::ComponentKind;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_io::IoBuf;
use vortex_io::VortexWrite;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::JoinOutcome;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::LayoutContext;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::VTable;
use vortex_layout::layouts::file_stats::FileStatsSelection;
use vortex_layout::layouts::file_stats::accumulate_stats;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequentialChunk;
use vortex_layout::sequence::SequentialStreamAdapter;
use vortex_layout::sequence::SequentialStreamExt;
use vortex_session::SessionExt;
use vortex_session::VortexSession;
use vortex_session::registry::Id;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;
use vortex_utils::parallelism::get_available_parallelism;

use crate::Footer;
use crate::MAGIC_BYTES;
use crate::WriteStrategyBuilder;
use crate::encryption::DataEncryption;
use crate::encryption::ENCRYPTED_LAYOUT_ID;
use crate::encryption::Encrypted;
use crate::encryption::FileEncryption;
use crate::footer::FileStatistics;
use crate::footer::MAX_METADATA_KEY_BYTES;
use crate::footer::MAX_METADATA_SEGMENTS;
use crate::footer::SegmentSpec;
use crate::segments::writer::BufferedSegmentSink;

/// Configure a new writer, which can eventually be used to write an [`ArrayStream`] into a sink
/// that implements [`VortexWrite`].
///
/// Serialized arrays, layouts, extension dtypes, and zone-map aggregates are restricted to the
/// component IDs in the session's enabled editions unless edition enforcement is explicitly
/// disabled. An empty component set therefore forbids writing any component of that kind.
///
/// Construct with [`WriteOptionsSessionExt::write_options`] for normal use so the writer inherits
/// the session's runtime, array registry, and memory configuration.
pub struct VortexWriteOptions {
    session: VortexSession,
    strategy: Option<Arc<dyn LayoutStrategy>>,
    disable_editions: bool,
    backpressure: Backpressure,
    exclude_dtype: bool,
    /// The aggregates to compute for file-level statistics, per field.
    ///
    /// Fields without an explicit selection get pruning aggregates chosen from their dtype.
    file_statistics: FileStatsSelection,
    write_nested_statistics: bool,
    write_legacy_statistics: bool,
    metadata: HashMap<String, ByteBuffer>,
    deferred_metadata: DeferredMetadata,
    encryption: Option<FileEncryption>,
}

/// Extension trait for constructing [`VortexWriteOptions`] from a session.
pub trait WriteOptionsSessionExt: SessionExt {
    /// Create [`VortexWriteOptions`] for writing to a Vortex file.
    fn write_options(&self) -> VortexWriteOptions {
        VortexWriteOptions::new(self.session())
    }
}
impl<S: SessionExt> WriteOptionsSessionExt for S {}

impl VortexWriteOptions {
    /// Create a new [`VortexWriteOptions`] with the given session.
    pub fn new(session: VortexSession) -> Self {
        VortexWriteOptions {
            strategy: None,
            disable_editions: false,
            backpressure: Backpressure::new(),
            session,
            exclude_dtype: false,
            file_statistics: FileStatsSelection::new(),
            write_nested_statistics: false,
            write_legacy_statistics: true,
            metadata: HashMap::default(),
            deferred_metadata: DeferredMetadata::default(),
            encryption: None,
        }
    }

    /// Replace the default layout strategy with the provided one.
    ///
    /// The strategy controls repartitioning, statistics layout, compression, and leaf segment
    /// emission, and is used without being reconfigured from the enabled editions. Use
    /// [`WriteStrategyBuilder`] when only a small part of the default strategy needs customization.
    /// Unless edition enforcement is explicitly disabled, the final serialization context still
    /// rejects array IDs not permitted by the enabled editions, independently of which in-memory
    /// encodings a compressor produces.
    pub fn with_strategy(mut self, strategy: Arc<dyn LayoutStrategy>) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// Disable all edition enforcement for this write.
    ///
    /// The writer permits every serialized array ID registered in the session and does not
    /// restrict layout IDs, extension dtype IDs, or aggregate function IDs. This does not register
    /// missing implementations, and the resulting file may not be readable by other Vortex
    /// versions or configurations.
    pub fn disable_editions(mut self) -> Self {
        self.disable_editions = true;
        self
    }

    /// Returns the byte accounting of the write that these options start.
    ///
    /// The handle can be captured before calling [`Self::write`] and polled while the write runs.
    /// [`Writer::backpressure`] returns the same handle for the push-based API.
    pub fn backpressure(&self) -> Backpressure {
        self.backpressure.clone()
    }

    /// Exclude the DType from the Vortex file. You must provide the DType to the reader.
    // TODO(ngates): Should we store some sort of DType checksum to make sure the one passed at
    //  read-time is sane? I guess most layouts will have some reasonable validation.
    pub fn exclude_dtype(mut self) -> Self {
        self.exclude_dtype = true;
        self
    }

    /// Encrypt the file as configured by `encryption`.
    ///
    /// By default every segment, including the footer, is encrypted with the footer key, and only
    /// the postscript, which records segment locations and key metadata, is stored in plaintext.
    /// Readers must be opened with a matching
    /// [`FileDecryption`](crate::encryption::FileDecryption).
    ///
    /// The file-level statistics of a field are protected like its segments: encrypted with the
    /// field's own key when it has one, and with the footer key otherwise. A reader only sees the
    /// statistics of the fields it can decrypt. This holds for custom strategies too, since the
    /// keys are taken from the segments each field wrote.
    pub fn with_encryption(mut self, encryption: FileEncryption) -> Self {
        self.encryption = Some(encryption);
        self
    }

    /// Configure which statistics to compute at the file level for every field that
    /// [`Self::with_field_file_statistics`] does not configure.
    ///
    /// Pass an empty vector to record no statistics outside those fields; with no field
    /// configured either, file-level statistics are omitted. If left unset, the writer chooses
    /// pruning aggregates from each field's dtype.
    ///
    /// Like zone maps, file statistics only record aggregates the enabled editions include: the
    /// write fails if this asks for one they don't, while the defaults leave such aggregates out.
    pub fn with_file_statistics(mut self, file_statistics: Vec<AggregateFnRef>) -> Self {
        self.file_statistics = self.file_statistics.with_default(file_statistics);
        self
    }

    /// Configure which statistics to compute at the file level for the field at `path` and every
    /// field nested beneath it, in place of those from [`Self::with_file_statistics`].
    ///
    /// A deeper path takes precedence over a shallower one, and a repeated path replaces the
    /// previous statistics. Pass an empty vector to record nothing for the field. Fields nested
    /// beneath a nullable struct record their statistics over the logical column, which is null
    /// wherever an ancestor struct is null (aggregates that measure physical storage, such as
    /// `UncompressedSizeInBytes`, still cover the stored batch).
    ///
    /// The write fails if `path` does not name a field reachable through struct fields of the
    /// file dtype, or if it asks for an aggregate the enabled editions don't include.
    pub fn with_field_file_statistics(
        mut self,
        path: impl Into<FieldPath>,
        file_statistics: Vec<AggregateFnRef>,
    ) -> Self {
        self.file_statistics = self.file_statistics.with_field(path, file_statistics);
        self
    }

    /// Exclude legacy top-level-only statistics (`field_stats`) from the file, computing and
    /// writing only the full nested post-order statistics (`entry_sets` and `partials`).
    ///
    /// Nested statistics are only written if enabled with [`Self::include_nested_statistics`];
    /// otherwise no file-level statistics are written.
    ///
    /// Readers built before nested file stats existed only look at `field_stats` and reject a file
    /// whose `field_stats` doesn't have one entry per top-level struct field. To keep the file
    /// readable by them, `field_stats` is still written with one entry per field, each empty, so
    /// those readers find no usable statistics but can still read the data.
    pub fn exclude_legacy_statistics(mut self) -> Self {
        self.write_legacy_statistics = false;
        self
    }

    /// Include the full nested post-order statistics (`entry_sets` and `partials`) in the file,
    /// alongside the legacy top-level-only statistics (`field_stats`).
    ///
    /// By default only the legacy statistics are written, and readers see the file the way they
    /// see one written before nested file stats existed: with statistics for top-level fields
    /// only. Since the legacy format has a fixed slot per
    /// [`Stat`](vortex_array::stats::Stat), aggregates without one are not recorded.
    pub fn include_nested_statistics(mut self) -> Self {
        self.write_nested_statistics = true;
        self
    }

    /// Add a user-defined metadata segment (keyed, opaque bytes); a repeated key replaces the
    /// previous value. Keys and the segment count are validated against `MAX_METADATA_*`.
    pub fn with_metadata_segment(
        mut self,
        key: impl Into<String>,
        metadata: impl Into<ByteBuffer>,
    ) -> Self {
        let key = key.into();
        let metadata = metadata.into();
        self.metadata.insert(key, metadata);
        self
    }

    /// Add user-defined metadata segments to the file.
    ///
    /// If a key already exists, the previous segment for that key is replaced.
    pub fn with_metadata_segments<I, K, B>(mut self, metadata: I) -> Self
    where
        I: IntoIterator<Item = (K, B)>,
        K: Into<String>,
        B: Into<ByteBuffer>,
    {
        for (key, metadata) in metadata {
            self = self.with_metadata_segment(key, metadata);
        }
        self
    }

    /// Check the configured metadata segments against the `MAX_METADATA_*` limits.
    ///
    /// [`Self::write`] performs the same check, but only once the sink is already being written
    /// to. Callers that accept metadata from elsewhere (FFI bindings, for example) can use this to
    /// reject an invalid set before any bytes are produced.
    pub fn validate_metadata(&self) -> VortexResult<()> {
        validate_metadata_segments(&self.metadata)
    }

    /// Check the configured [`FileEncryption`] before any bytes are written.
    ///
    /// Encrypted files use the `vortex.encrypted` layout, so unless editions are disabled, the
    /// session must enable an edition that contains it, such as the `unstable` edition.
    pub fn validate_encryption(&self) -> VortexResult<()> {
        let Some(encryption) = &self.encryption else {
            return Ok(());
        };
        encryption.validate()?;
        if !self.disable_editions
            && !edition_filter(&self.session, ComponentKind::Layout).contains(&Encrypted.id())
        {
            vortex_bail!(
                "Encrypted files use the {ENCRYPTED_LAYOUT_ID} layout, which no enabled edition \
                 contains; enable the unstable edition on the session"
            );
        }
        Ok(())
    }

    /// Check that the enabled editions permit every edition-gated dtype nested in `dtype`.
    ///
    /// [`Self::write`] performs the same check before it writes any bytes, but callers that open or
    /// truncate the sink first can use this to reject the write before touching it. Does nothing
    /// when edition enforcement is disabled.
    pub fn validate_dtype(&self, dtype: &DType) -> VortexResult<()> {
        if self.disable_editions {
            return Ok(());
        }
        validate_dtype_editions(&self.session, dtype)
    }

    /// Returns a handle that adds metadata segments while the write runs.
    ///
    /// The write reads the handle after the input stream ends, immediately before the footer.
    /// Its segments replace the [`Self::with_metadata_segment`] segments that have the same key,
    /// and the `MAX_METADATA_*` limits apply to the merged set. The write ignores segments that
    /// you add after the input ends.
    pub fn deferred_metadata(&self) -> DeferredMetadata {
        self.deferred_metadata.clone()
    }
}

/// A shared handle that adds metadata segments to a write after the write starts.
#[derive(Clone, Default)]
pub struct DeferredMetadata {
    segments: Arc<Mutex<HashMap<String, ByteBuffer>>>,
}

impl DeferredMetadata {
    /// Add a metadata segment. A repeated key replaces the previous value.
    pub fn insert(&self, key: impl Into<String>, metadata: impl Into<ByteBuffer>) {
        self.segments.lock().insert(key.into(), metadata.into());
    }

    /// Add metadata segments. A repeated key replaces the previous value.
    pub fn extend<I, K, B>(&self, metadata: I)
    where
        I: IntoIterator<Item = (K, B)>,
        K: Into<String>,
        B: Into<ByteBuffer>,
    {
        self.segments.lock().extend(
            metadata
                .into_iter()
                .map(|(key, value)| (key.into(), value.into())),
        );
    }

    /// Remove all segments from the handle and return them.
    fn take(&self) -> HashMap<String, ByteBuffer> {
        std::mem::take(&mut *self.segments.lock())
    }
}

impl VortexWriteOptions {
    /// Drop into the blocking writer API using the given runtime.
    ///
    /// The returned adapter drives async writer internals on `runtime` while accepting ordinary
    /// [`std::io::Write`] sinks and [`ArrayIterator`] inputs.
    pub fn blocking<B: BlockingRuntime>(self, runtime: &B) -> BlockingWrite<'_, B> {
        BlockingWrite {
            options: self,
            runtime,
        }
    }

    /// Write an [`ArrayStream`] as a Vortex file.
    ///
    /// Note that buffers are flushed as soon as they are available with no buffering, the caller
    /// is responsible for deciding how to configure buffering on the underlying `Write` sink.
    ///
    /// When edition enforcement is enabled, the set of encodings permitted in the file is
    /// snapshotted from the session's enabled editions here, so editions enabled after this call
    /// do not affect the write.
    pub async fn write<W: VortexWrite + Unpin, S: ArrayStream + Send + 'static>(
        self,
        write: W,
        stream: S,
    ) -> VortexResult<WriteSummary> {
        self.write_internal(write, ArrayStreamExt::boxed(stream))
            .await
    }

    async fn write_internal<W: VortexWrite + Unpin>(
        self,
        write: W,
        stream: SendableArrayStream,
    ) -> VortexResult<WriteSummary> {
        validate_metadata_segments(&self.metadata)?;
        self.validate_encryption()?;

        let enforce_editions = !self.disable_editions;
        // The array context is built here, rather than when the options were constructed, so that
        // encodings registered on the session in between are still eligible for the file.
        let array_ctx = new_array_context(&self.session, enforce_editions);
        let ctx = LayoutWriterContext::with_backpressure(array_ctx, self.backpressure.clone());
        let ctx = if enforce_editions {
            ctx.with_allowed_aggregates(edition_filter(&self.session, ComponentKind::Aggregate))
                .with_allowed_layouts(edition_filter(&self.session, ComponentKind::Layout))
        } else {
            ctx
        };
        let strategy = match &self.strategy {
            Some(strategy) => Arc::clone(strategy),
            None => self.default_strategy(enforce_editions),
        };
        let dtype = stream.dtype().clone();
        if enforce_editions {
            validate_dtype_editions(&self.session, &dtype)?;
        }

        let (mut ptr, eof) = SequenceId::root().split();

        let stream = SequentialStreamAdapter::new(
            dtype.clone(),
            stream
                .try_filter(|chunk| ready(!chunk.is_empty()))
                .map(move |result| {
                    result.map(|chunk| SequentialChunk::fully_defined(ptr.advance(), chunk))
                }),
        )
        .sendable();
        let omit_statistics = self.file_statistics.is_empty()
            || (!self.write_nested_statistics && !self.write_legacy_statistics);
        let file_statistics = if omit_statistics {
            FileStatsSelection::new().with_default(vec![])
        } else {
            self.file_statistics.clone()
        };
        // When unset, `accumulate_stats` resolves each leaf's own default from its dtype, the way
        // `default_zoned_aggregate_fns` does for zoned layouts (e.g. bounded min/max for
        // variable-length columns), rather than a single dtype-blind default applied uniformly.
        // Editions before the aggregates (for example `core2025.10.0`) do not permit `Min`, so the
        // nested statistics would have no min and max. Readers of these editions use only the
        // legacy format, so these editions get the legacy statistics only.
        let write_nested_statistics =
            self.write_nested_statistics && ctx.allows_aggregate(&Min.id());

        let (file_stats, stream) = accumulate_stats(
            stream,
            file_statistics,
            &self.session,
            write_nested_statistics,
            self.write_legacy_statistics,
            &ctx,
        )?;

        // File offsets are local to this sink. Backpressure exposes progress to observers.
        let mut write = Cursor::new(self.backpressure.track_output(write));
        write.write_all(ByteBuffer::copy_from(MAGIC_BYTES)).await?;

        // Create a channel to send buffers from the segment sink to the output stream. Encrypted
        // segments are sent before they are encrypted, so the channel's capacity bounds how many
        // are encrypted in parallel.
        let capacity = if self.encryption.is_some() {
            get_available_parallelism().unwrap_or(1)
        } else {
            1
        };
        let (send, recv_stream) = bounded(capacity);

        let segments: SegmentSinkRef =
            Arc::new(BufferedSegmentSink::new(send, self.backpressure.clone()));

        // The footer key encrypts the footer, and the data through a `vortex.encrypted` layout
        // at the root, whatever the strategy. Field keys encrypt their fields through
        // `vortex.encrypted` layouts that the struct writers insert.
        let data_encryption = self
            .encryption
            .as_ref()
            .map(|encryption| DataEncryption::new(encryption, &dtype))
            .transpose()?;
        let (strategy, ctx2) = match &data_encryption {
            None => (strategy, ctx.clone()),
            Some(encryption) => encryption.wrap(strategy, ctx.clone()),
        };

        // We spawn the layout future so it is driven in the background while we write the
        // buffer stream, so we don't need to poll it until all buffers have been drained.
        let session = self.session.clone();
        let layout_fut = self.session.handle().spawn_nested(move |_| async move {
            strategy
                .write_stream(ctx2, segments, stream, eof, &session)
                .await
        });

        // Write segments as they arrive, and record where each one is.
        let mut segment_specs = Vec::new();
        pin_mut!(recv_stream);
        while let Some(segment_buffer) = recv_stream.next().await {
            let segment = segment_buffer.resolve().await?;
            // Validate the sealed length before emitting any padding or segment bytes.
            let length = segment
                .buffers
                .iter()
                .try_fold(0u32, |total, buffer| {
                    total.checked_add(u32::try_from(buffer.len()).ok()?)
                })
                .ok_or_else(|| vortex_err!("segment buffer length exceeds maximum u32"))?;

            // Add any padding required to align the segment.
            let position = write.position();
            let padding = position.next_multiple_of(segment.alignment.as_usize() as u64) - position;
            if padding > 0 {
                write
                    .write_all(ByteBuffer::zeroed(usize::try_from(padding)?))
                    .await?;
            }

            let offset = write.position();
            for buffer in segment.buffers {
                if !buffer.is_empty() {
                    write.write_all(buffer).await?;
                }
            }
            segment_specs.push(SegmentSpec {
                offset,
                length,
                alignment: segment.alignment,
            });

            // The bytes are in the bytes written now, so they stop counting as buffered.
            drop(segment.reservation);
        }

        let layout = layout_fut.await?;
        let segment_specs: Arc<[SegmentSpec]> = segment_specs.into();
        let encrypted_fields = data_encryption
            .as_ref()
            .map(|encryption| encryption.check_layout(&layout, &encryption.segment_keys()))
            .transpose()?
            .unwrap_or_default();

        // The input stream has ended, so the deferred segments are complete.
        let mut metadata = self.metadata;
        metadata.extend(self.deferred_metadata.take());
        validate_metadata_segments(&metadata)?;

        // Assemble the Footer object now that we have all the segments.
        let statistics_encryption = StatisticsEncryption::new(&encrypted_fields, &dtype)?;
        let statistics = if omit_statistics {
            None
        } else if write_nested_statistics {
            Some(FileStatistics::new_with_dtype(
                file_stats.aggregate_stats()?.into(),
                file_stats.legacy_aggregate_stats()?.into(),
                &dtype,
            ))
        } else {
            Some(FileStatistics::new_legacy_only(
                file_stats.legacy_aggregate_stats()?.into(),
                &dtype,
            ))
        }
        .map(|statistics| {
            statistics.with_field_stats(&statistics_encryption.omitted, None, &dtype)
        });
        let mut footer = Footer::new(
            Arc::clone(&layout),
            segment_specs,
            statistics,
            ReadContext::new(ctx.array_ctx().to_ids()),
        );
        if let Some(encryption) = &data_encryption {
            footer = footer
                .with_encryption_specs(encryption.specs().into())?
                .with_statistics_encryption(statistics_encryption.keyed)?;
        }

        // Emit the footer buffers and EOF.
        let mut serializer = footer.clone().into_serializer(&self.session);
        if let Some(encryption) = &data_encryption {
            serializer = serializer
                .with_cipher(encryption.footer_cipher().clone())
                .with_key_ciphers(
                    encryption
                        .field_ciphers()
                        .map(|(index, cipher)| (index, cipher.clone()))
                        .collect(),
                );
        }
        let (footer_buffers, metadata, approx_byte_size) = serializer
            .with_layout_context(new_layout_context(&self.session, enforce_editions))
            .with_metadata_segments(metadata)
            .with_offset(write.position())
            .with_exclude_dtype(self.exclude_dtype)
            .serialize_with_metadata()?;
        footer = footer
            .with_metadata_segments(metadata)
            .with_approx_byte_size(approx_byte_size);

        for buffer in footer_buffers {
            write.write_all(buffer).await?;
        }

        write.flush().await?;

        Ok(WriteSummary {
            footer,
            size: write.position(),
        })
    }

    /// The default layout strategy.
    fn default_strategy(&self, enforce_editions: bool) -> Arc<dyn LayoutStrategy> {
        let mut compressor = BtrBlocksCompressorBuilder::from_session(&self.session);
        if !enforce_editions {
            compressor = compressor.disable_editions();
        }
        WriteStrategyBuilder::from_session(&self.session)
            .with_btrblocks_builder(compressor)
            .build()
    }

    /// Create a push-based [`Writer`] that can be used to incrementally write arrays to the file.
    ///
    /// Each pushed chunk must have dtype `dtype`. Call [`Writer::finish`] to close the input stream,
    /// flush remaining buffers, and receive the [`WriteSummary`].
    pub fn writer<'w, W: VortexWrite + Unpin + 'w>(self, write: W, dtype: DType) -> Writer<'w> {
        // Create a channel for sending arrays to the layout task. Each queued array carries the
        // reservation that counts it as uncompressed. The layout task takes the array from the
        // channel and drops the reservation, and the strategies count the array from then on.
        let (arrays_send, arrays_recv) = bounded::<QueuedArray>(1);
        let arrays_recv = arrays_recv.map(|(array, reservation)| {
            drop(reservation);
            array
        });

        let arrays = ArrayStreamExt::boxed(ArrayStreamAdapter::new(dtype, arrays_recv));

        let backpressure = self.backpressure.clone();
        let deferred_metadata = self.deferred_metadata.clone();
        let future = self.write(write, arrays).boxed().fuse();

        Writer {
            arrays: Some(arrays_send),
            future,
            terminal_error: None,
            backpressure,
            deferred_metadata,
        }
    }

    /// Like [`Self::writer`], but keeps writing to `write` between pushes.
    pub fn spawn_writer<W: VortexWrite + Unpin + 'static>(
        self,
        write: W,
        dtype: DType,
    ) -> Writer<'static> {
        let handle = self.session.handle();
        let mut writer = self.writer(write, dtype);
        let mut task = handle.spawn(writer.future);
        writer.future = async move {
            match poll_fn(|cx| task.poll_join(cx)).await {
                JoinOutcome::Completed(result) => result,
                JoinOutcome::Panicked(panic) => resume_unwind(panic),
                JoinOutcome::Aborted => Err(vortex_err!(
                    "The runtime dropped the write task before it finished"
                )),
            }
        }
        .boxed()
        .fuse();
        writer
    }
}

/// Where the file-level statistics of each top-level field are stored, so that no reader sees
/// the statistics of a field it cannot decrypt.
struct StatisticsEncryption {
    /// Fields whose statistics are encrypted with the key at the given encryption spec index,
    /// in a segment of their own.
    keyed: Vec<(u32, u16)>,
    /// Fields whose statistics are omitted, because their data uses several field keys.
    omitted: Vec<u32>,
}

impl StatisticsEncryption {
    /// Route the statistics of each top-level field by the field keys of the
    /// `vortex.encrypted` layouts in it, given as their field and the index of their key's spec.
    ///
    /// A field without a field key keeps its statistics in the shared statistics segment, which
    /// the footer key encrypts. A field with one field key, at the field or nested in it, has its
    /// statistics encrypted with that key.
    fn new(encrypted_fields: &[(FieldPath, u16)], dtype: &DType) -> VortexResult<Self> {
        let mut result = Self {
            keyed: Vec::new(),
            omitted: Vec::new(),
        };
        let Some(fields) = dtype.as_struct_fields_opt() else {
            return Ok(result);
        };

        let mut field_keys: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); fields.nfields()];
        for (path, key) in encrypted_fields {
            let Some(Field::Name(name)) = path.parts().first() else {
                continue;
            };
            if let Some(index) = fields.find(name) {
                field_keys[index].insert(*key);
            }
        }

        for (index, mut keys) in field_keys.into_iter().enumerate() {
            let field = u32::try_from(index)?;
            match keys.len() {
                0 => {}
                1 => result
                    .keyed
                    .push((field, keys.pop_first().vortex_expect("one key"))),
                _ => {
                    tracing::warn!(
                        "Omitting the file statistics of field {} as its data is encrypted with \
                         several field keys",
                        fields.names()[index]
                    );
                    result.omitted.push(field);
                }
            }
        }
        Ok(result)
    }
}
fn new_array_context(session: &VortexSession, enforce_editions: bool) -> ArrayContext {
    // NOTE(os): Set up an array context with all eligible serialized IDs pre-populated.
    // This is preferred for now over having an empty context here, because only the
    // serialised array order is deterministic. The serialisation of arrays are done
    // parallel and with an empty context they can register their encodings to the context
    // in different order, changing the written bytes from run to run.

    // The registry keys are exactly the serialized IDs that can be produced by the plugins
    // registered in the session. Intersected with the serialized IDs the enabled editions permit,
    // this is the set of IDs that can be written. Only seed the array context with these IDs, and
    // only allow compressor schemes that produce arrays with serialized IDs within this set.
    let registered: HashSet<ArrayId> = session
        .arrays()
        .registry()
        .read(|registry| registry.keys().copied().collect());
    let serialized_ids: Vec<ArrayId> = if enforce_editions {
        // Must filter by the set of serialized IDs supported by registered plugins. Otherwise,
        // we could enable an ID that will never be written.
        session
            .enabled_component_ids(ComponentKind::Array)
            .into_iter()
            .filter(|id| registered.contains(id))
            .collect()
    } else {
        registered.into_iter().collect()
    };
    let array_ctx = ArrayContext::new(serialized_ids.iter().copied().sorted().collect());
    if enforce_editions {
        // Only permit serialized IDs in the enabled editions.
        array_ctx.with_allowed_ids(serialized_ids.into_iter().collect())
    } else {
        array_ctx
    }
}

/// The ids of `kind` the enabled editions permit.
fn edition_filter(session: &VortexSession, kind: ComponentKind) -> HashSet<Id> {
    session.enabled_component_ids(kind).into_iter().collect()
}

/// Validate edition-gated dtypes nested in the file schema.
///
/// Built-in dtypes are tracked in editions by their canonical array ID under
/// [`ComponentKind::Array`], so checking them here prevents empty or constant files from writing a
/// disallowed schema without ever serializing the corresponding array.
fn validate_dtype_editions(session: &VortexSession, dtype: &DType) -> VortexResult<()> {
    let allowed_dtypes = edition_filter(session, ComponentKind::DType);
    let allowed_arrays = edition_filter(session, ComponentKind::Array);

    fn check_array_id(allowed_arrays: &HashSet<Id>, id: ArrayId, name: &str) -> VortexResult<()> {
        vortex_ensure!(
            allowed_arrays.contains(&id),
            "{name} DType not permitted by enabled editions"
        );

        Ok(())
    }

    fn validate(
        dtype: &DType,
        allowed_dtypes: &HashSet<Id>,
        allowed_arrays: &HashSet<Id>,
    ) -> VortexResult<()> {
        match dtype {
            DType::List(element, _) => validate(element, allowed_dtypes, allowed_arrays),
            DType::FixedSizeList(element, ..) => {
                check_array_id(allowed_arrays, FixedSizeList.id(), "FixedSizeList")?;
                validate(element, allowed_dtypes, allowed_arrays)
            }
            DType::FixedSizeBinary(..) => {
                check_array_id(allowed_arrays, FixedSizeBinary.id(), "FixedSizeBinary")
            }
            DType::Map(map, _) => {
                check_array_id(allowed_arrays, Map.id(), "Map")?;
                validate(&map.key_dtype(), allowed_dtypes, allowed_arrays)?;
                validate(&map.value_dtype(), allowed_dtypes, allowed_arrays)
            }
            DType::Variant(_) => check_array_id(allowed_arrays, Variant.id(), "Variant"),
            DType::Struct(fields, _) => {
                for field in fields.fields() {
                    validate(&field, allowed_dtypes, allowed_arrays)?;
                }

                Ok(())
            }
            DType::Union(variants, _) => {
                check_array_id(allowed_arrays, Union.id(), "Union")?;
                for variant in variants.variants() {
                    validate(&variant, allowed_dtypes, allowed_arrays)?;
                }

                Ok(())
            }
            DType::Extension(extension) => {
                vortex_ensure!(
                    allowed_dtypes.contains(&extension.id()),
                    "Extension DType {} not permitted by enabled editions",
                    extension.id()
                );

                validate(extension.storage_dtype(), allowed_dtypes, allowed_arrays)
            }
            DType::Null
            | DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_) => Ok(()),
        }
    }

    validate(dtype, &allowed_dtypes, &allowed_arrays)
}

/// The context every layout in the file is interned through.
fn new_layout_context(session: &VortexSession, enforce_editions: bool) -> LayoutContext {
    let context = LayoutContext::default();
    if enforce_editions {
        context.with_allowed_ids(edition_filter(session, ComponentKind::Layout))
    } else {
        context
    }
}

fn validate_metadata_segments(metadata: &HashMap<String, ByteBuffer>) -> VortexResult<()> {
    if metadata.len() > MAX_METADATA_SEGMENTS {
        vortex_bail!(
            "Vortex files may contain at most {} metadata segments; got {} metadata segments. Metadata keys must be non-empty and at most {} bytes",
            MAX_METADATA_SEGMENTS,
            metadata.len(),
            MAX_METADATA_KEY_BYTES
        );
    }

    for key in metadata.keys() {
        if key.is_empty() {
            vortex_bail!(
                "Vortex metadata keys must be non-empty and at most {} bytes; files may contain at most {} metadata segments",
                MAX_METADATA_KEY_BYTES,
                MAX_METADATA_SEGMENTS
            );
        }

        let key_bytes = key.len();
        if key_bytes > MAX_METADATA_KEY_BYTES {
            vortex_bail!(
                "Vortex metadata key {key:?} is {key_bytes} bytes, but keys must be at most {} bytes; files may contain at most {} metadata segments",
                MAX_METADATA_KEY_BYTES,
                MAX_METADATA_SEGMENTS
            );
        }
    }

    Ok(())
}

/// An array in the input queue of a [`Writer`], with the reservation that counts it as
/// uncompressed.
type QueuedArray = (VortexResult<ArrayRef>, BackpressureReservation);

/// An async API for writing Vortex files.
///
/// The writer and the futures of [`Self::push`], [`Self::push_stream`] and [`Self::finish`] are
/// `Send`, so a task on a multi-threaded executor can hold the writer across `.await` points.
pub struct Writer<'w> {
    // The input channel for sending arrays to the writer.
    arrays: Option<Sender<QueuedArray>>,
    // The writer task that ultimately produces the footer.
    future: Fuse<BoxFuture<'w, VortexResult<WriteSummary>>>,
    // The first terminal error observed from the writer task.
    terminal_error: Option<VortexError>,
    // The byte accounting shared with the layout strategies for this write.
    backpressure: Backpressure,
    // The metadata segments that the write adds to the footer after the last chunk.
    deferred_metadata: DeferredMetadata,
}

impl Writer<'_> {
    /// Push a new chunk into the writer.
    pub async fn push(&mut self, chunk: ArrayRef) -> VortexResult<()> {
        if let Some(err) = &self.terminal_error {
            return Err(err.clone());
        }

        let arrays = self.arrays.clone().vortex_expect("missing arrays sender");
        let reservation = self.backpressure.reserve_pending(chunk.nbytes());
        let send_fut = async move { arrays.send((Ok(chunk), reservation)).await }.fuse();
        pin_mut!(send_fut);

        // We poll the writer future to continue writing bytes to the output, while waiting for
        // enough room to push the next chunk into the channel.
        select! {
            result = send_fut => {
                // If the send future failed, the writer has failed or panicked.
                if result.is_err() {
                    return Err(self.handle_failed_task().await);
                }
            },
            result = &mut self.future => {
                // Under normal operation, the writer future should never complete until
                // finish() is called. Therefore, we can assume the writer has failed.
                return Err(self.record_terminal_outcome(result));
            }
        }

        Ok(())
    }

    /// Push an entire [`ArrayStream`] into the writer, consuming it.
    ///
    /// A task is spawned to consume the stream and push it into the writer, with the current
    /// thread being used to write buffers to the output.
    pub async fn push_stream(&mut self, mut stream: SendableArrayStream) -> VortexResult<()> {
        if let Some(err) = &self.terminal_error {
            return Err(err.clone());
        }

        let arrays = self.arrays.clone().vortex_expect("missing arrays sender");
        let backpressure = self.backpressure.clone();
        let stream_fut = async move {
            while let Some(chunk) = stream.next().await {
                let bytes = chunk.as_ref().map_or(0, |chunk| chunk.nbytes());
                arrays
                    .send((chunk, backpressure.reserve_pending(bytes)))
                    .await?;
            }
            Ok::<_, SendError<QueuedArray>>(())
        }
        .fuse();
        pin_mut!(stream_fut);

        // We poll the writer future to continue writing bytes to the output, while waiting for
        // enough room to push the stream into the channel.
        select! {
            result = stream_fut => {
                if let Err(_send_err) = result {
                    // If the send future failed, the writer has failed or panicked.
                    return Err(self.handle_failed_task().await);
                }
            }

            result = &mut self.future => {
                // Under normal operation, the writer future should never complete until
                // finish() is called. Therefore, we can assume the writer has failed.
                return Err(self.record_terminal_outcome(result));
            }
        }

        Ok(())
    }

    /// Returns the byte accounting of the write: the written, buffered and pending bytes, and
    /// the estimated file size.
    pub fn backpressure(&self) -> &Backpressure {
        &self.backpressure
    }

    /// Returns the number of bytes written to the file so far.
    pub fn bytes_written(&self) -> u64 {
        self.backpressure.written_bytes()
    }

    /// Returns the number of compressed bytes that the writer holds and did not yet send to the
    /// file.
    ///
    /// This count does not include the data that the writer did not compress yet. Use
    /// [`Self::estimated_size`] for an estimate of the file size. See [`Backpressure`].
    pub fn buffered_bytes(&self) -> u64 {
        self.backpressure.buffered_bytes()
    }

    /// Returns an estimate of the size of the file if the write finished now.
    ///
    /// The estimate is the bytes written, plus the compressed bytes that the writer holds, plus
    /// the bytes that the writer did not compress yet multiplied by the compression ratio that
    /// the write measured so far. It does not include the footer. See [`Backpressure`].
    ///
    /// The estimate goes up as the writer accepts data. It can go down a small amount when the
    /// measured compression ratio changes. [`WriteSummary::size`] gives the final size.
    pub fn estimated_size(&self) -> u64 {
        self.backpressure.estimated_size()
    }

    /// Finish writing the Vortex file, flushing any remaining buffers and returning the
    /// new file's footer.
    pub async fn finish(mut self) -> VortexResult<WriteSummary> {
        if let Some(err) = self.terminal_error.take() {
            return Err(err);
        }

        // Drop the input channel to signal EOF.
        drop(self.arrays.take());

        // Await the future task.
        self.future.await
    }

    /// Finish writing the Vortex file and add the given metadata segments to its footer.
    ///
    /// See [`VortexWriteOptions::deferred_metadata`] for the merge and limit rules.
    pub async fn finish_with_metadata<I, K, B>(self, metadata: I) -> VortexResult<WriteSummary>
    where
        I: IntoIterator<Item = (K, B)>,
        K: Into<String>,
        B: Into<ByteBuffer>,
    {
        self.deferred_metadata.extend(metadata);
        self.finish().await
    }

    /// Record the first terminal outcome from the writer future and close the input channel.
    fn record_terminal_outcome(&mut self, result: VortexResult<WriteSummary>) -> VortexError {
        let err = match result {
            Ok(_) => vortex_err!("Internal error: writer future completed early"),
            Err(e) => e,
        };
        drop(self.arrays.take());
        self.terminal_error.get_or_insert(err).clone()
    }

    /// Assuming the writer task has failed, await it to get the error.
    async fn handle_failed_task(&mut self) -> VortexError {
        let result = (&mut self.future).await;
        self.record_terminal_outcome(result)
    }
}

/// Blocking adapter for [`VortexWriteOptions`].
pub struct BlockingWrite<'rt, B: BlockingRuntime> {
    options: VortexWriteOptions,
    runtime: &'rt B,
}

impl<'rt, B: BlockingRuntime> BlockingWrite<'rt, B> {
    /// Write a Vortex file into the given `Write` sink.
    ///
    /// The iterator is converted to an [`ArrayStream`] and driven to completion on
    /// the configured blocking runtime.
    pub fn write<W: Write + Unpin + Send>(
        self,
        write: W,
        iter: impl ArrayIterator + Send + 'static,
    ) -> VortexResult<WriteSummary> {
        self.runtime.block_on(async move {
            self.options
                .write(BlockingWriteAdapter(write), iter.into_array_stream())
                .await
        })
    }

    /// Create a blocking push-based writer for chunks with dtype `dtype`.
    pub fn writer<'w, W: Write + Unpin + Send + 'w>(
        self,
        write: W,
        dtype: DType,
    ) -> BlockingWriter<'rt, 'w, B> {
        BlockingWriter {
            writer: self.options.writer(BlockingWriteAdapter(write), dtype),
            runtime: self.runtime,
        }
    }
}

/// A blocking adapter around a [`Writer`], allowing incremental writing of arrays to a Vortex file.
pub struct BlockingWriter<'rt, 'w, B: BlockingRuntime> {
    runtime: &'rt B,
    writer: Writer<'w>,
}

impl<B: BlockingRuntime> BlockingWriter<'_, '_, B> {
    /// Push one array chunk into the file.
    pub fn push(&mut self, chunk: ArrayRef) -> VortexResult<()> {
        self.runtime.block_on(self.writer.push(chunk))
    }

    /// Returns the number of bytes written to the sink so far.
    pub fn bytes_written(&self) -> u64 {
        self.writer.bytes_written()
    }

    /// Returns the number of compressed bytes that the writer holds and did not yet send to the
    /// file. See [`Writer::buffered_bytes`].
    pub fn buffered_bytes(&self) -> u64 {
        self.writer.buffered_bytes()
    }

    /// Returns an estimate of the size of the file if the write finished now. See
    /// [`Writer::estimated_size`].
    pub fn estimated_size(&self) -> u64 {
        self.writer.estimated_size()
    }

    /// Finish writing and return the written file summary.
    pub fn finish(self) -> VortexResult<WriteSummary> {
        self.runtime.block_on(self.writer.finish())
    }

    /// Blocking version of [`Writer::finish_with_metadata`].
    pub fn finish_with_metadata<I, K, V>(self, metadata: I) -> VortexResult<WriteSummary>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<ByteBuffer>,
    {
        self.runtime
            .block_on(self.writer.finish_with_metadata(metadata))
    }
}

// TODO(ngates): this blocking API may change, for now we just run blocking I/O inline.
struct BlockingWriteAdapter<W>(W);

impl<W: Write + Unpin + Send> VortexWrite for BlockingWriteAdapter<W> {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        self.0.write_all(buffer.as_slice())?;
        Ok(buffer)
    }

    fn flush(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(self.0.flush())
    }

    fn shutdown(&mut self) -> impl Future<Output = io::Result<()>> + Send {
        ready(Ok(()))
    }
}

/// Summary returned after a Vortex file is written.
pub struct WriteSummary {
    footer: Footer,
    size: u64,
    // TODO(ngates): add a checksum
}

impl WriteSummary {
    /// The footer of the written Vortex file.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// The total size of the written Vortex file in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The total number of rows in the written Vortex file.
    pub fn row_count(&self) -> u64 {
        self.footer.row_count()
    }

    /// Returns the compressed size in bytes of each top-level column in schema order.
    ///
    /// A column's size includes every physical segment attributed to its layout subtree,
    /// including auxiliary segments such as zone maps and dictionaries; see
    /// [`Footer::compressed_field_sizes`] for the exact attribution semantics and for sizes of
    /// nested fields. Bytes not attributable to a specific column (e.g. top-level struct
    /// validity) are not included in any column's size.
    ///
    /// For a non-struct file, the returned vector contains a single entry for the root column.
    pub fn compressed_column_sizes(&self) -> VortexResult<Vec<u64>> {
        let sizes = self.footer.compressed_field_sizes()?;
        let Some(fields) = self.footer.dtype().as_struct_fields_opt() else {
            return Ok(vec![sizes.total()]);
        };
        Ok(fields
            .names()
            .iter()
            .map(|name| {
                sizes
                    .get(&FieldPath::from_name(name.clone()))
                    .unwrap_or_default()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VTable;
    use vortex_array::arrays::Bool;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::MapDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::UnionVariants;
    use vortex_buffer::ByteBuffer;
    use vortex_edition::ComponentKind;
    use vortex_edition::Edition;
    use vortex_edition::EditionDeclaration;
    use vortex_edition::EditionId;
    use vortex_edition::EditionInclusion;
    use vortex_edition::EditionMember;
    use vortex_edition::EditionSession;
    use vortex_edition::EditionSessionExt;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::*;

    #[test]
    fn array_context_only_permits_enabled_encodings() -> VortexResult<()> {
        const EDITION: EditionId = EditionId::new("test", 2026, 7, 0);
        static DECLARATION: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[EditionMember::array(&"vortex.primitive")],
        };

        let session = VortexSession::empty().with::<EditionSession>();
        session.register_edition(&DECLARATION)?;
        session.enable_edition(EDITION)?;

        let ctx = new_array_context(&session, true);
        assert_eq!(ctx.to_ids(), [Primitive.id()]);
        assert!(ctx.intern(&Bool.id()).is_none());
        Ok(())
    }

    /// An edition may enable an encoding whose plugin is not registered on the session. Nothing
    /// could serialize it, so it is neither seeded into the table nor offered to the compressor.
    #[test]
    fn array_context_skips_enabled_but_unregistered_encodings() -> VortexResult<()> {
        const EDITION: EditionId = EditionId::new("test", 2026, 9, 0);
        static DECLARATION: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[
                EditionMember::array(&"vortex.primitive"),
                EditionMember::array(&"vortex.alp"),
            ],
        };

        let session = VortexSession::empty().with::<EditionSession>();
        session.register_edition(&DECLARATION)?;
        session.enable_edition(EDITION)?;

        let ctx = new_array_context(&session, true);
        assert_eq!(ctx.to_ids(), [Primitive.id()]);
        static ALP: CachedId = CachedId::new("vortex.alp");
        assert!(ctx.intern(&ALP).is_none());
        Ok(())
    }

    #[test]
    fn disabling_editions_allows_all_registered_array_ids() {
        let session = VortexSession::empty();
        let registered_ids = session
            .arrays()
            .registry()
            .read(|registry| registry.keys().copied().sorted().collect::<Vec<_>>());

        let ctx = new_array_context(&session, false);
        assert_eq!(ctx.to_ids(), registered_ids);
        assert!(ctx.intern(&Bool.id()).is_some());
    }

    /// This test edition declares only arrays, so every other kind must forbid all components.
    #[test]
    fn kind_filters_are_active_when_empty() -> VortexResult<()> {
        const EDITION: EditionId = EditionId::new("test", 2026, 8, 0);
        static ARRAYS_ONLY: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[EditionMember::array(&"vortex.primitive")],
        };

        let session = VortexSession::empty().with::<EditionSession>();
        session.register_edition(&ARRAYS_ONLY)?;
        session.enable_edition(EDITION)?;
        assert!(edition_filter(&session, ComponentKind::Layout).is_empty());
        assert!(edition_filter(&session, ComponentKind::DType).is_empty());
        assert!(edition_filter(&session, ComponentKind::Aggregate).is_empty());
        assert!(
            new_layout_context(&session, true)
                .intern(&"vortex.flat".into())
                .is_none()
        );
        assert!(
            new_layout_context(&session, false)
                .intern(&"vortex.flat".into())
                .is_some()
        );

        session.editions().declare_inclusion(EditionInclusion::new(
            ComponentKind::Aggregate,
            "vortex.min",
            EDITION,
        ))?;
        let allowed = edition_filter(&session, ComponentKind::Aggregate);
        assert_eq!(allowed.len(), 1);
        assert!(allowed.contains(&Id::from("vortex.min")));
        Ok(())
    }

    #[test]
    fn dtype_filter_checks_nested_extension_dtypes() -> VortexResult<()> {
        use vortex_array::dtype::Nullability;
        use vortex_temporal::datetime::Date;
        use vortex_temporal::datetime::Time;
        use vortex_temporal::datetime::TimeUnit;

        const EDITION: EditionId = EditionId::new("test", 2026, 8, 0);
        static DECLARATION: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[EditionMember::dtype(&"vortex.date")],
        };

        let session = VortexSession::empty().with::<EditionSession>();
        vortex_temporal::initialize(&session);
        session.register_edition(&DECLARATION)?;
        session.enable_edition(EDITION)?;

        let date = DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased());
        let nested = DType::struct_([("date", date)], Nullability::NonNullable);
        validate_dtype_editions(&session, &nested)?;

        let time =
            DType::Extension(Time::new(TimeUnit::Seconds, Nullability::NonNullable).erased());
        let error = validate_dtype_editions(&session, &time)
            .expect_err("vortex.time is not in the enabled edition");
        assert!(error.to_string().contains("vortex.time"));
        let nested_time = DType::struct_([("time", time)], Nullability::NonNullable);
        let error = validate_dtype_editions(&session, &nested_time)
            .expect_err("nested vortex.time is not in the enabled edition");
        assert!(error.to_string().contains("vortex.time"));
        Ok(())
    }

    #[test]
    fn dtype_filter_checks_edition_gated_builtin_dtypes() -> VortexResult<()> {
        const BASE_EDITION: EditionId = EditionId::new("test", 2025, 5, 0);
        const FULL_EDITION: EditionId = EditionId::new("test", 2026, 10, 0);
        static BASE_DECLARATION: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: BASE_EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[],
        };
        static FULL_DECLARATION: EditionDeclaration = EditionDeclaration {
            edition: Edition {
                id: FULL_EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[
                EditionMember::array(&"vortex.fixed_size_list"),
                EditionMember::array(&"vortex.fixed_size_binary"),
                EditionMember::array(&"vortex.map"),
                EditionMember::array(&"vortex.variant"),
                EditionMember::array(&"vortex.union"),
            ],
        };

        let i32_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let gated_dtypes = [
            (
                "FixedSizeList",
                DType::FixedSizeList(Arc::new(i32_dtype.clone()), 3, Nullability::NonNullable),
            ),
            (
                "FixedSizeBinary",
                DType::FixedSizeBinary(16, Nullability::NonNullable),
            ),
            (
                "Map",
                DType::Map(
                    MapDType::try_new(i32_dtype.clone(), i32_dtype.clone(), false)?,
                    Nullability::NonNullable,
                ),
            ),
            ("Variant", DType::Variant(Nullability::NonNullable)),
            (
                "Union",
                DType::Union(
                    UnionVariants::new(["a"].into(), vec![i32_dtype])?,
                    Nullability::NonNullable,
                ),
            ),
        ];

        let base_session = VortexSession::empty().with::<EditionSession>();
        base_session.register_edition(&BASE_DECLARATION)?;
        base_session.enable_edition(BASE_EDITION)?;

        let full_session = VortexSession::empty().with::<EditionSession>();
        full_session.register_edition(&FULL_DECLARATION)?;
        full_session.enable_edition(FULL_EDITION)?;

        for (name, dtype) in gated_dtypes {
            let err = validate_dtype_editions(&base_session, &dtype)
                .expect_err("gated built-in dtype should be rejected when excluded");
            assert!(
                err.to_string().contains(name),
                "expected {name} error, got {err}"
            );

            let nested = DType::struct_([("col", dtype.clone())], Nullability::NonNullable);
            let err = validate_dtype_editions(&base_session, &nested)
                .expect_err("nested gated built-in dtype should be rejected when excluded");
            assert!(
                err.to_string().contains(name),
                "expected {name} error, got {err}"
            );

            validate_dtype_editions(&full_session, &dtype)?;
            validate_dtype_editions(&full_session, &nested)?;
        }

        Ok(())
    }

    fn write_options_with_keys(keys: &[String]) -> VortexWriteOptions {
        VortexSession::empty()
            .write_options()
            .with_metadata_segments(
                keys.iter()
                    .map(|key| (key.clone(), ByteBuffer::copy_from(b"value"))),
            )
    }

    #[rstest]
    #[case::empty_key(vec![String::new()], "non-empty")]
    #[case::oversized_key(vec!["k".repeat(MAX_METADATA_KEY_BYTES + 1)], "keys must be at most")]
    // The cap is on bytes, not characters.
    #[case::oversized_multibyte_key(
        vec!["é".repeat(MAX_METADATA_KEY_BYTES / "é".len() + 1)],
        "keys must be at most"
        )]
    #[case::too_many_segments(
        (0..=MAX_METADATA_SEGMENTS).map(|idx| format!("key-{idx}")).collect(),
        "at most 16 metadata segments"
        )]
    fn validate_metadata_rejects(#[case] keys: Vec<String>, #[case] expected: &str) {
        let Err(error) = write_options_with_keys(&keys).validate_metadata() else {
            panic!("metadata must be rejected for {keys:?}");
        };
        assert!(
            error.to_string().contains(expected),
            "error should mention {expected:?}, got: {error}"
        );
    }

    #[test]
    fn validate_metadata_accepts_the_limits() -> VortexResult<()> {
        // Distinct keys, each exactly at the key-length cap.
        let keys = (0..MAX_METADATA_SEGMENTS)
            .map(|idx| format!("{idx:0>width$}", width = MAX_METADATA_KEY_BYTES))
            .collect::<Vec<_>>();
        write_options_with_keys(&keys).validate_metadata()
    }

    #[test]
    fn validate_metadata_accepts_no_metadata() -> VortexResult<()> {
        write_options_with_keys(&[]).validate_metadata()
    }

    /// Callers hold a `Writer` inside `Send` futures; this only compiles while that holds.
    #[test]
    fn writer_and_its_futures_are_send() {
        fn assert_send<T: Send>(_: &T) {}

        let array = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let mut writer = VortexSession::empty()
            .write_options()
            .writer(Vec::<u8>::new(), array.dtype().clone());
        assert_send(&writer);
        assert_send(&writer.push(array.clone()));
        assert_send(&writer.push_stream(ArrayStreamExt::boxed(array.to_array_stream())));
        assert_send(&writer.finish());
    }
}
