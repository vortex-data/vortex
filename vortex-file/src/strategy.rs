// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the default layout strategy for a Vortex file.

use std::num::NonZeroUsize;
use std::sync::Arc;

use vortex_array::dtype::FieldPath;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::integer::IntDictScheme;
use vortex_edition::ComponentKind;
use vortex_edition::EditionSessionExt;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_layout::LayoutStrategy;
use vortex_layout::VTable;
use vortex_layout::layouts::buffered::BufferedStrategy;
use vortex_layout::layouts::cdc::CdcRepartitionStrategy;
pub use vortex_layout::layouts::cdc::ContentDefinedChunkingOptions;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::collect::CollectStrategy;
use vortex_layout::layouts::compressed::CompressingStrategy;
use vortex_layout::layouts::compressed::CompressorPlugin;
use vortex_layout::layouts::constant::ConstantStrategy;
use vortex_layout::layouts::dict::writer::DictLayoutConstraints;
use vortex_layout::layouts::dict::writer::DictLayoutOptions;
use vortex_layout::layouts::dict::writer::DictStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::list::List;
use vortex_layout::layouts::list::writer::ListLayoutStrategy;
use vortex_layout::layouts::repartition::RepartitionStrategy;
use vortex_layout::layouts::repartition::RepartitionWriterOptions;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::layouts::zoned::writer::ZonedStrategy;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

const ONE_MEG: u64 = 1 << 20;

/// How the compressor was configured on [`WriteStrategyBuilder`].
enum CompressorConfig {
    /// A [`BtrBlocksCompressorBuilder`] that [`WriteStrategyBuilder::build`] will finalize.
    /// `IntDictScheme` is automatically excluded when compressing dictionary codes to prevent
    /// recursive dictionary encoding.
    BtrBlocks(BtrBlocksCompressorBuilder),
    /// An opaque compressor used as-is for both data and stats compression.
    Opaque(Arc<dyn CompressorPlugin>),
}

/// The compressors that [`WriteStrategyBuilder::build`] derives from a [`CompressorConfig`].
struct Compressors {
    /// Compresses dictionary codes.
    codes: Arc<dyn CompressorPlugin>,
    /// Compresses everything else: chunks that dictionary encoding rejects, dictionary values and
    /// stats tables. It also probes columns for dictionary encoding by default.
    full: Arc<dyn CompressorPlugin>,
}

impl CompressorConfig {
    /// Builds the full compressor, keeping every scheme (including `IntDictScheme`).
    fn into_full(self) -> Arc<dyn CompressorPlugin> {
        match self {
            CompressorConfig::BtrBlocks(builder) => Arc::new(builder.build()),
            CompressorConfig::Opaque(compressor) => compressor,
        }
    }

    /// Splits the configured compressor into the codes and full compressors.
    ///
    /// The codes compressor excludes `IntDictScheme` because `DictStrategy` already
    /// dictionary-encoded the column, and dictionary-encoding its integer codes again would be
    /// redundant. The full compressor keeps every scheme, so chunks that `DictStrategy` rejects can
    /// still use integer dictionaries, e.g. for a decimal's most significant part. An opaque
    /// compressor is used as-is for both.
    fn into_compressors(self) -> Compressors {
        match self {
            CompressorConfig::BtrBlocks(builder) => Compressors {
                codes: Arc::new(
                    builder
                        .clone()
                        .exclude_schemes([IntDictScheme.id()])
                        .build(),
                ),
                full: Arc::new(builder.build()),
            },
            CompressorConfig::Opaque(compressor) => Compressors {
                codes: Arc::clone(&compressor),
                full: compressor,
            },
        }
    }
}

/// Coalesces chunks up to the data block target size, then compresses them with `compressor`
/// and passes them to `buffered`.
fn coalesce_then_compress(
    buffered: BufferedStrategy,
    compressor: Arc<dyn CompressorPlugin>,
    row_block_size: usize,
    data_block_target_bytes: Option<u64>,
) -> RepartitionStrategy {
    RepartitionStrategy::new(
        CompressingStrategy::new(buffered, compressor),
        RepartitionWriterOptions {
            // Write stream partitions roughly become segments. Because Vortex never reads less
            // than one segment, the size of segments and, therefore, partitions, must be small
            // enough to both (1) allow fine-grained random access reads and (2) allow
            // sufficient read concurrency for the desired throughput. One megabyte is small
            // enough to achieve this for S3 (Durner et al., "Exploiting Cloud Object Storage for
            // High-Performance Analytics", VLDB Vol 16, Iss 11).
            block_size_minimum: data_block_target_bytes.unwrap_or(0),
            block_len_multiple: row_block_size,
            block_size_target: data_block_target_bytes,
            canonicalize: true,
        },
    )
}

/// Build a new [writer strategy](LayoutStrategy) to compress and reorganize chunks of a Vortex
/// file.
///
/// Vortex provides an out-of-the-box file writer that optimizes the layout of chunks on-disk,
/// repartitioning and compressing them to strike a balance between size on-disk,
/// bulk decoding performance, and IOPS required to perform an indexed read.
///
/// The default pipeline first splits struct columns, repartitions rows into fixed-size row blocks,
/// computes zoned statistics, applies dictionary encoding where useful, coalesces chunks toward
/// segment-sized blocks, compresses arrays, buffers nearby chunks, and finally writes flat leaf
/// layouts.
pub struct WriteStrategyBuilder {
    compressor: CompressorConfig,
    row_block_size: usize,
    field_writers: HashMap<FieldPath, Arc<dyn LayoutStrategy>>,
    flat_strategy: Option<Arc<dyn LayoutStrategy>>,
    data_block_target_bytes: Option<u64>,
    dict_max_bytes: usize,
    /// Whether to write list fields using [`ListLayoutStrategy`].
    ///
    /// [`ListLayoutStrategy`]: vortex_layout::layouts::list::writer::ListLayoutStrategy
    use_list_layout: bool,
    probe_compressor: Option<Arc<dyn CompressorPlugin>>,
    content_defined_chunking: Option<ContentDefinedChunkingOptions>,
}

impl WriteStrategyBuilder {
    /// Create a new builder that compresses with the schemes registered on `session`. It can be
    /// further configured, and then finally built yielding the [`LayoutStrategy`].
    pub fn from_session(session: &VortexSession) -> Self {
        Self {
            compressor: CompressorConfig::BtrBlocks(BtrBlocksCompressorBuilder::from_session(
                session,
            )),
            row_block_size: 8192,
            field_writers: HashMap::new(),
            flat_strategy: None,
            data_block_target_bytes: Some(ONE_MEG),
            dict_max_bytes: DictLayoutConstraints::default().max_bytes,
            use_list_layout: session
                .enabled_component_ids(ComponentKind::Layout)
                .contains(&List.id()),
            probe_compressor: None,
            content_defined_chunking: None,
        }
    }

    /// Override the row block size used for row repartitioning and zoned statistics.
    ///
    /// Larger blocks reduce footer/statistics overhead. Smaller blocks can improve pruning and
    /// random-access locality.
    pub fn with_row_block_size(mut self, row_block_size: usize) -> Self {
        self.row_block_size = row_block_size;
        self
    }

    /// Override the target uncompressed byte size used to coalesce data blocks in the default
    /// pipeline.
    ///
    /// Passing `None` disables byte-size coalescing, so blocks retain the row granularity set by
    /// [`Self::with_row_block_size`]. Ignored when [`Self::with_content_defined_chunking`] is
    /// enabled.
    pub fn with_data_block_target_bytes(mut self, target_bytes: Option<u64>) -> Self {
        self.data_block_target_bytes = target_bytes;
        self
    }

    /// Override the maximum size of a dictionary's values, in bytes before compression.
    ///
    /// Once a dictionary reaches it, the remaining rows start a new dictionary. Larger
    /// dictionaries mean fewer of them, so a column's values and codes are written in longer
    /// contiguous runs, at the cost of a read of a few rows fetching and decoding a larger
    /// dictionary. Ignored when [`Self::with_content_defined_chunking`] is enabled.
    pub fn with_dict_max_bytes(mut self, max_bytes: usize) -> Self {
        self.dict_max_bytes = max_bytes;
        self
    }

    /// Override the compressor used to probe whether a column is dict-eligible.
    ///
    /// Ignored when [`Self::with_content_defined_chunking`] is enabled.
    pub fn with_probe_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.probe_compressor = Some(Arc::new(compressor));
        self
    }

    /// Experimental: partition columns at content-defined row boundaries via
    /// [`CdcRepartitionStrategy`], so edited versions of the same dataset stay mostly
    /// byte-identical and deduplicate well on content-addressed stores such as Hugging Face Xet.
    ///
    /// Zone maps are still written over fixed row blocks, and BtrBlocks' per-chunk dictionary
    /// schemes still apply. Cross-chunk dictionary encoding, byte-size coalescing, and segment
    /// buffering are omitted because each couples a chunk's bytes to data outside it.
    ///
    /// # Panics
    ///
    /// Panics if `options` fails [`ContentDefinedChunkingOptions::validate`].
    pub fn with_content_defined_chunking(mut self, options: ContentDefinedChunkingOptions) -> Self {
        options.validate().unwrap_or_else(|err| vortex_panic!(err));
        self.content_defined_chunking = Some(options);
        self
    }

    /// Override the write layout for a specific field somewhere in the nested schema tree.
    ///
    /// The field path is matched after the root struct is split into columns. This is useful when a
    /// column needs a custom compression/layout policy while the rest of the file uses defaults.
    pub fn with_field_writer(
        mut self,
        field: impl Into<FieldPath>,
        writer: Arc<dyn LayoutStrategy>,
    ) -> Self {
        self.field_writers.insert(field.into(), writer);
        self
    }

    /// Override the flat layout strategy used for leaf chunks.
    ///
    /// By default, this uses [`FlatLayoutStrategy`]. This can be used to substitute a custom
    /// layout strategy, e.g. one that inlines constant array buffers for GPU reads.
    pub fn with_flat_strategy(mut self, flat: Arc<dyn LayoutStrategy>) -> Self {
        self.flat_strategy = Some(flat);
        self
    }

    /// Override the default [`BtrBlocksCompressorBuilder`] used for compression.
    ///
    /// The builder produces two compressors: one for data and one for stats.
    /// An explicitly built compressor is used as configured.
    pub fn with_btrblocks_builder(mut self, builder: BtrBlocksCompressorBuilder) -> Self {
        self.compressor = CompressorConfig::BtrBlocks(builder);
        self
    }

    /// Set the compressor to an opaque [`CompressorPlugin`].
    ///
    /// The compressor is used as-is for both data and stats compression. Use this when the
    /// compressor is already fully configured and should not be modified by the builder.
    pub fn with_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.compressor = CompressorConfig::Opaque(Arc::new(compressor));
        self
    }

    /// Builds the canonical [`LayoutStrategy`] implementation, with the configured overrides
    /// applied.
    pub fn build(self) -> Arc<dyn LayoutStrategy> {
        let flat: Arc<dyn LayoutStrategy> = if let Some(flat) = self.flat_strategy {
            flat
        } else {
            Arc::new(FlatLayoutStrategy::default())
        };

        let chunked = ChunkedLayoutStrategy::new(Arc::clone(&flat));
        let (data, compress_then_flat): (Arc<dyn LayoutStrategy>, _) =
            if let Some(cdc_options) = self.content_defined_chunking {
                // Zone maps still apply: ZonedLayout maps rows to zones by zone length alone, so
                // the cuts may re-chunk the fixed row blocks below without depending on how those
                // blocks split the stream. With no dictionary codes to avoid re-encoding, chunks
                // get the full compressor, per-chunk dictionary schemes included.
                let full_compressor = self.compressor.into_full();
                let compress_then_flat =
                    CompressingStrategy::new(Arc::clone(&flat), Arc::clone(&full_compressor));
                let cdc = CdcRepartitionStrategy::new(
                    CompressingStrategy::new(chunked, full_compressor),
                    cdc_options,
                );
                (Arc::new(cdc), compress_then_flat)
            } else {
                // 6. buffer chunks so they end up with closer segment ids physically
                let buffered = BufferedStrategy::new(chunked, 2 * ONE_MEG); // 2MB

                // 4. coalesce chunks up to a minimum size, then 5. compress each chunk.
                // Dict codes and the chunks DictStrategy rejects get separate pipelines because
                // they use different compressors; see `CompressorConfig::into_compressors`.
                let compressors = self.compressor.into_compressors();
                let codes = coalesce_then_compress(
                    buffered.clone(),
                    compressors.codes,
                    self.row_block_size,
                    self.data_block_target_bytes,
                );
                let fallback = coalesce_then_compress(
                    buffered,
                    Arc::clone(&compressors.full),
                    self.row_block_size,
                    self.data_block_target_bytes,
                );

                // 2.1. | 3.1. compress stats tables and dict values.
                let compress_then_flat =
                    CompressingStrategy::new(Arc::clone(&flat), Arc::clone(&compressors.full));

                // 3. apply dict encoding or fallback
                let probe_compressor = self.probe_compressor.unwrap_or(compressors.full);
                let dict = DictStrategy::new(
                    codes,
                    compress_then_flat.clone(),
                    fallback,
                    DictLayoutOptions {
                        constraints: DictLayoutConstraints {
                            max_bytes: self.dict_max_bytes,
                            ..Default::default()
                        },
                        probe_len: self.row_block_size,
                    },
                    probe_compressor,
                );
                (Arc::new(dict), compress_then_flat)
            };

        let row_block_size = NonZeroUsize::new(self.row_block_size).vortex_expect("must be non 0");

        // 2. calculate stats for each row group
        let stats = ZonedStrategy::new(
            data,
            compress_then_flat.clone(),
            ZonedLayoutOptions {
                block_size: row_block_size,
                ..Default::default()
            },
        );

        // 1. repartition each column to fixed row counts
        let repartition = RepartitionStrategy::new(
            stats,
            RepartitionWriterOptions {
                // No minimum block size in bytes
                block_size_minimum: 0,
                // Always repartition into 8K row blocks
                block_len_multiple: self.row_block_size,
                block_size_target: None,
                canonicalize: false,
            },
        );

        // 0.1. write a column with one value in all rows as one constant chunk, without the
        // repartition steps that follow
        let constant = ConstantStrategy::new(repartition, Arc::clone(&flat));

        // 0. start with splitting columns
        let validity_strategy = CollectStrategy::new(compress_then_flat.clone());

        // Take any field overrides from the builder and apply them to the final strategy.
        let mut table_strategy =
            TableStrategy::new(Arc::new(validity_strategy), Arc::new(constant))
                .with_field_writers(self.field_writers);

        if self.use_list_layout {
            // We need a closure here to enable recursive application of list layout.
            table_strategy = table_strategy.with_list_layout_factory(
                move |list_layout: ListLayoutStrategy| -> Arc<dyn LayoutStrategy> {
                    let zoned = ZonedStrategy::new(
                        list_layout,
                        compress_then_flat.clone(),
                        ZonedLayoutOptions {
                            block_size: row_block_size,
                            ..Default::default()
                        },
                    );
                    Arc::new(RepartitionStrategy::new(
                        zoned,
                        RepartitionWriterOptions {
                            block_size_minimum: 0,
                            block_len_multiple: row_block_size.get(),
                            block_size_target: None,
                            canonicalize: false,
                        },
                    ))
                },
            );
        }

        Arc::new(table_strategy)
    }
}
