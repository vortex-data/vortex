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

/// Shared writer components passed to [`DataStrategy::build_data_strategy`].
pub struct DataStrategyContext {
    flat: Arc<dyn LayoutStrategy>,
    codes_compressor: Arc<dyn CompressorPlugin>,
    full_compressor: Arc<dyn CompressorPlugin>,
    row_block_size: usize,
}

impl DataStrategyContext {
    /// Leaf layout strategy used for serialized array chunks (defaults to [`FlatLayoutStrategy`]).
    pub fn flat_strategy(&self) -> &Arc<dyn LayoutStrategy> {
        &self.flat
    }

    /// Full compressor configured on the builder, including integer dictionary schemes.
    ///
    /// Use this for standalone data chunks, dictionary values, and statistics tables.
    pub fn full_compressor(&self) -> &Arc<dyn CompressorPlugin> {
        &self.full_compressor
    }

    /// Compressor configured for dictionary codes, excluding `IntDictScheme` when built from a
    /// [`BtrBlocksCompressorBuilder`] to avoid recursive integer dictionary encoding.
    pub fn codes_compressor(&self) -> &Arc<dyn CompressorPlugin> {
        &self.codes_compressor
    }

    /// Row block size configured for outer row repartitioning and zone maps.
    pub fn row_block_size(&self) -> usize {
        self.row_block_size
    }
}

/// Builds the per-column data [`LayoutStrategy`] placed inside each column's [`ZonedStrategy`].
///
/// [`WriteStrategyBuilder`] wraps columns in structural splitting ([`TableStrategy`]),
/// whole-column constant detection ([`ConstantStrategy`]), and fixed-size row blocks with zone
/// maps ([`RepartitionStrategy`] and [`ZonedStrategy`]). A [`DataStrategy`] controls how the data
/// stream beneath the zone map is partitioned, dictionary-encoded, compressed, and written.
///
/// Built-in implementations include:
/// - [`StandardDataStrategy`] (the default): cross-chunk dictionary encoding, byte-size block
///   coalescing, compression, and segment buffering.
/// - [`ContentDefinedChunkingOptions`]: content-defined chunk boundaries via
///   [`CdcRepartitionStrategy`], leaving out cross-chunk dictionaries, coalescing, and segment
///   buffering so edited versions of a dataset share most of their encoded bytes on
///   content-addressed stores such as Hugging Face Xet.
/// - Any `FnOnce(&DataStrategyContext) -> Arc<dyn LayoutStrategy>` closure for custom pipelines.
pub trait DataStrategy {
    /// Construct the column data [`LayoutStrategy`] from `ctx`.
    fn build_data_strategy(self, ctx: &DataStrategyContext) -> Arc<dyn LayoutStrategy>;
}

impl<F> DataStrategy for F
where
    F: FnOnce(&DataStrategyContext) -> Arc<dyn LayoutStrategy>,
{
    fn build_data_strategy(self, ctx: &DataStrategyContext) -> Arc<dyn LayoutStrategy> {
        self(ctx)
    }
}

/// Default column data pipeline for [`WriteStrategyBuilder`].
///
/// Applies [`DictStrategy`] where beneficial, coalesces chunks toward segment-sized blocks,
/// compresses arrays, buffers nearby segments, and writes leaf chunks.
pub struct StandardDataStrategy {
    data_block_target_bytes: Option<u64>,
    dict_max_bytes: usize,
    probe_compressor: Option<Arc<dyn CompressorPlugin>>,
}

impl Default for StandardDataStrategy {
    fn default() -> Self {
        Self {
            data_block_target_bytes: Some(ONE_MEG),
            dict_max_bytes: DictLayoutConstraints::default().max_bytes,
            probe_compressor: None,
        }
    }
}

impl StandardDataStrategy {
    /// Create a new [`StandardDataStrategy`] with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the target uncompressed byte size used to coalesce data blocks.
    ///
    /// Passing `None` disables byte-size coalescing, so blocks retain the row granularity set by
    /// [`WriteStrategyBuilder::with_row_block_size`].
    pub fn with_data_block_target_bytes(mut self, target_bytes: Option<u64>) -> Self {
        self.data_block_target_bytes = target_bytes;
        self
    }

    /// Override the maximum size of a dictionary's values, in bytes before compression.
    pub fn with_dict_max_bytes(mut self, max_bytes: usize) -> Self {
        self.dict_max_bytes = max_bytes;
        self
    }

    /// Override the compressor used to probe whether a column is dict-eligible.
    pub fn with_probe_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.probe_compressor = Some(Arc::new(compressor));
        self
    }
}

impl DataStrategy for StandardDataStrategy {
    fn build_data_strategy(self, ctx: &DataStrategyContext) -> Arc<dyn LayoutStrategy> {
        let flat = ctx.flat_strategy();
        let full_compressor = ctx.full_compressor();
        let compress_then_flat =
            CompressingStrategy::new(Arc::clone(flat), Arc::clone(full_compressor));

        // 7. for each chunk create a flat layout
        let chunked = ChunkedLayoutStrategy::new(Arc::clone(flat));
        // 6. buffer chunks so they end up with closer segment ids physically
        let buffered = BufferedStrategy::new(chunked, 2 * ONE_MEG); // 2MB

        // 4. coalesce chunks up to a minimum size, then 5. compress each chunk.
        // Dict codes and the chunks DictStrategy rejects get separate pipelines because they
        // use different compressors; see `CompressorConfig::into_compressors`.
        let codes = coalesce_then_compress(
            buffered.clone(),
            Arc::clone(ctx.codes_compressor()),
            ctx.row_block_size(),
            self.data_block_target_bytes,
        );
        let fallback = coalesce_then_compress(
            buffered,
            Arc::clone(full_compressor),
            ctx.row_block_size(),
            self.data_block_target_bytes,
        );

        // 3. apply dict encoding or fallback
        let probe_compressor = self
            .probe_compressor
            .unwrap_or_else(|| Arc::clone(full_compressor));
        Arc::new(DictStrategy::new(
            codes,
            compress_then_flat,
            fallback,
            DictLayoutOptions {
                constraints: DictLayoutConstraints {
                    max_bytes: self.dict_max_bytes,
                    ..Default::default()
                },
                probe_len: ctx.row_block_size(),
            },
            probe_compressor,
        ))
    }
}

/// Experimental: cut columns at content-defined boundaries via [`CdcRepartitionStrategy`], so
/// files written from edited versions of the same data stay mostly byte-identical and deduplicate
/// well on content-addressed stores such as Hugging Face Xet.
///
/// Zone maps are still written over fixed row blocks, and BtrBlocks' per-chunk dictionary schemes
/// still apply. Cross-chunk dictionary encoding, byte-size coalescing, and segment buffering are
/// left out because each couples a chunk's bytes to data outside it.
impl DataStrategy for ContentDefinedChunkingOptions {
    fn build_data_strategy(self, ctx: &DataStrategyContext) -> Arc<dyn LayoutStrategy> {
        // Zone maps still apply: ZonedLayout maps rows to zones by zone length alone, so the cuts
        // may re-chunk the fixed row blocks below, and they do not depend on how those blocks
        // split the stream. With no dictionary codes to avoid re-encoding, chunks get the full
        // compressor, per-chunk dictionary schemes included.
        let chunked = ChunkedLayoutStrategy::new(Arc::clone(ctx.flat_strategy()));
        Arc::new(CdcRepartitionStrategy::new(
            CompressingStrategy::new(chunked, Arc::clone(ctx.full_compressor())),
            self,
        ))
    }
}

/// Build a new [writer strategy](LayoutStrategy) to compress and reorganize chunks of a Vortex
/// file.
///
/// Vortex provides an out-of-the-box file writer that optimizes the layout of chunks on-disk,
/// repartitioning and compressing them to strike a balance between size on-disk,
/// bulk decoding performance, and IOPS required to perform an indexed read.
///
/// The default pipeline ([`StandardDataStrategy`]) first splits struct columns, repartitions rows
/// into fixed-size row blocks, computes zoned statistics, applies dictionary encoding where
/// useful, coalesces chunks toward segment-sized blocks, compresses arrays, buffers nearby chunks,
/// and finally writes flat leaf layouts.
///
/// Replace the inner column data pipeline with [`Self::with_data_strategy`], for example passing
/// [`ContentDefinedChunkingOptions`] to partition columns at content-defined boundaries while
/// keeping structural splitting, constant detection, zone maps, and compressor configuration.
pub struct WriteStrategyBuilder<D = StandardDataStrategy> {
    compressor: CompressorConfig,
    row_block_size: usize,
    field_writers: HashMap<FieldPath, Arc<dyn LayoutStrategy>>,
    flat_strategy: Option<Arc<dyn LayoutStrategy>>,
    /// Whether to write list fields using [`ListLayoutStrategy`].
    ///
    /// [`ListLayoutStrategy`]: vortex_layout::layouts::list::writer::ListLayoutStrategy
    use_list_layout: bool,
    data_strategy: D,
}

impl WriteStrategyBuilder<StandardDataStrategy> {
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
            use_list_layout: session
                .enabled_component_ids(ComponentKind::Layout)
                .contains(&List.id()),
            data_strategy: StandardDataStrategy::default(),
        }
    }

    /// Override the target uncompressed byte size used to coalesce data blocks.
    ///
    /// Passing `None` disables byte-size coalescing, so blocks retain the row granularity set by
    /// [`Self::with_row_block_size`].
    pub fn with_data_block_target_bytes(mut self, target_bytes: Option<u64>) -> Self {
        self.data_strategy = self
            .data_strategy
            .with_data_block_target_bytes(target_bytes);
        self
    }

    /// Override the maximum size of a dictionary's values, in bytes before compression.
    ///
    /// Once a dictionary reaches it, the remaining rows start a new dictionary. Larger
    /// dictionaries mean fewer of them, so a column's values and codes are written in longer
    /// contiguous runs, at the cost of a read of a few rows fetching and decoding a larger
    /// dictionary.
    pub fn with_dict_max_bytes(mut self, max_bytes: usize) -> Self {
        self.data_strategy = self.data_strategy.with_dict_max_bytes(max_bytes);
        self
    }

    /// Override the compressor used to probe whether a column is dict-eligible.
    pub fn with_probe_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.data_strategy = self.data_strategy.with_probe_compressor(compressor);
        self
    }
}

impl<D> WriteStrategyBuilder<D> {
    /// Replace the per-column data pipeline placed inside each column's [`ZonedStrategy`].
    ///
    /// For example, pass [`ContentDefinedChunkingOptions::default()`] to partition columns at
    /// content-defined boundaries for deduplication on content-addressed storage, while retaining
    /// outer table splitting, zone maps, and compressor settings.
    pub fn with_data_strategy<D2: DataStrategy>(
        self,
        data_strategy: D2,
    ) -> WriteStrategyBuilder<D2> {
        WriteStrategyBuilder {
            compressor: self.compressor,
            row_block_size: self.row_block_size,
            field_writers: self.field_writers,
            flat_strategy: self.flat_strategy,
            use_list_layout: self.use_list_layout,
            data_strategy,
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
}

impl<D: DataStrategy> WriteStrategyBuilder<D> {
    /// Builds the canonical [`LayoutStrategy`] implementation, with the configured overrides
    /// applied.
    pub fn build(self) -> Arc<dyn LayoutStrategy> {
        let flat: Arc<dyn LayoutStrategy> = if let Some(flat) = self.flat_strategy {
            flat
        } else {
            Arc::new(FlatLayoutStrategy::default())
        };

        // 2.1. | 3.1. compress stats tables and dict values.
        let compressors = self.compressor.into_compressors();
        let compress_then_flat =
            CompressingStrategy::new(Arc::clone(&flat), Arc::clone(&compressors.full));

        let data_ctx = DataStrategyContext {
            flat: Arc::clone(&flat),
            codes_compressor: compressors.codes,
            full_compressor: compressors.full,
            row_block_size: self.row_block_size,
        };
        let data = self.data_strategy.build_data_strategy(&data_ctx);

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
