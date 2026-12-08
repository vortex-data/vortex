// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the default layout strategy for a Vortex file.

use std::num::NonZeroU32;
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
use vortex_layout::layouts::zoned::zoned_v2_id;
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
    data_block_target_bytes: Option<u64>,
    dict_max_bytes: usize,
    field_writers: HashMap<FieldPath, Arc<dyn LayoutStrategy>>,
    flat_strategy: Option<Arc<dyn LayoutStrategy>>,
    probe_compressor: Option<Arc<dyn CompressorPlugin>>,
    /// Whether to write list fields using [`ListLayoutStrategy`].
    ///
    /// [`ListLayoutStrategy`]: vortex_layout::layouts::list::writer::ListLayoutStrategy
    use_list_layout: bool,
    zoned: Option<ZonedLayoutOptions>,
    default_file_stats_zone_maps: bool,
    file_stats_zone_maps: Option<bool>,
}

impl WriteStrategyBuilder {
    /// Create a new builder that compresses with the schemes registered on `session`. It can be
    /// further configured, and then finally built yielding the [`LayoutStrategy`].
    pub fn from_session(session: &VortexSession) -> Self {
        let enabled_layouts = session.enabled_component_ids(ComponentKind::Layout);
        Self {
            compressor: CompressorConfig::BtrBlocks(BtrBlocksCompressorBuilder::from_session(
                session,
            )),
            row_block_size: 8192,
            data_block_target_bytes: Some(ONE_MEG),
            dict_max_bytes: DictLayoutConstraints::default().max_bytes,
            field_writers: HashMap::new(),
            flat_strategy: None,
            probe_compressor: None,
            use_list_layout: enabled_layouts.contains(&List.id()),
            zoned: None,
            default_file_stats_zone_maps: enabled_layouts.contains(&zoned_v2_id()),
            file_stats_zone_maps: None,
        }
    }

    /// Override the row block size used for row repartitioning and, unless [`Self::with_zoned`]
    /// is set, the zone length of zoned statistics.
    ///
    /// Larger blocks reduce footer/statistics overhead. Smaller blocks can improve pruning and
    /// random-access locality.
    pub fn with_row_block_size(mut self, row_block_size: usize) -> Self {
        self.row_block_size = row_block_size;
        self
    }

    /// Override the zone maps written for each column.
    ///
    /// By default every column gets one zone map of [`Self::with_row_block_size`] rows holding the
    /// default pruning aggregates, as [`ZonedLayoutOptions::with_zone_len`] chooses them. Field
    /// paths are matched after the root struct is split into columns, as for
    /// [`Self::with_field_writer`].
    ///
    /// These options replace that default as a whole, zone length included:
    /// [`ZonedLayoutOptions::default`] has 8,192-row zones whatever the row block size is.
    pub fn with_zoned(mut self, zoned: ZonedLayoutOptions) -> Self {
        self.zoned = Some(zoned);
        self
    }

    /// Prepend a whole-column (single-zone) file-statistics zone map before each column's zone
    /// maps so file-level statistics and whole-file pruning are stored in `vortex.zoned.v2`.
    ///
    /// Enabled by default when [`Self::with_zoned`] is not set and the session's enabled editions
    /// permit `vortex.zoned.v2`. Requires `vortex.zoned.v2` to be permitted at write time.
    pub fn with_file_stats_zone_maps(mut self) -> Self {
        self.file_stats_zone_maps = Some(true);
        self
    }

    /// Do not prepend whole-column file-statistics zone maps even when the session's enabled
    /// editions permit `vortex.zoned.v2`.
    pub fn without_file_stats_zone_maps(mut self) -> Self {
        self.file_stats_zone_maps = Some(false);
        self
    }

    /// Override the target uncompressed byte size used to coalesce data blocks.
    ///
    /// Passing `None` disables byte-size coalescing, so blocks retain the row granularity set by
    /// [`Self::with_row_block_size`].
    pub fn with_data_block_target_bytes(mut self, target_bytes: Option<u64>) -> Self {
        self.data_block_target_bytes = target_bytes;
        self
    }

    /// Override the maximum size of a dictionary's values, in bytes before compression.
    ///
    /// Once a dictionary reaches it, the remaining rows start a new dictionary. Larger
    /// dictionaries mean fewer of them, so a column's values and codes are written in longer
    /// contiguous runs, at the cost of a read of a few rows fetching and decoding a larger
    /// dictionary.
    pub fn with_dict_max_bytes(mut self, max_bytes: usize) -> Self {
        self.dict_max_bytes = max_bytes;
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

    /// Override the compressor used to probe whether a column is dict-eligible.
    pub fn with_probe_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.probe_compressor = Some(Arc::new(compressor));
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

        // 7. for each chunk create a flat layout
        let chunked = ChunkedLayoutStrategy::new(Arc::clone(&flat));
        // 6. buffer chunks so they end up with closer segment ids physically
        let buffered = BufferedStrategy::new(chunked, 2 * ONE_MEG); // 2MB

        // 4. coalesce chunks up to a minimum size, then 5. compress each chunk.
        // Dict codes and the chunks DictStrategy rejects get separate pipelines because they use
        // different compressors; see `CompressorConfig::into_compressors`.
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
        let full_compressor = compressors.full;

        // 2.1. | 3.1. compress stats tables and dict values.
        let compress_then_flat =
            CompressingStrategy::new(Arc::clone(&flat), Arc::clone(&full_compressor));

        // 3. apply dict encoding or fallback
        let probe_compressor = if let Some(probe_compressor) = self.probe_compressor {
            probe_compressor
        } else {
            full_compressor
        };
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

        let row_block_size = NonZeroUsize::new(self.row_block_size).vortex_expect("must be non 0");
        let zoned = match self.zoned {
            Some(zoned) => {
                if self.file_stats_zone_maps == Some(true) {
                    zoned.with_file_stats()
                } else {
                    zoned
                }
            }
            None => {
                let zoned = ZonedLayoutOptions::with_zone_len(
                    NonZeroU32::try_from(row_block_size)
                        .vortex_expect("row block size must fit in a u32"),
                );
                if self
                    .file_stats_zone_maps
                    .unwrap_or(self.default_file_stats_zone_maps)
                {
                    zoned.with_file_stats()
                } else {
                    zoned
                }
            }
        };

        // 2. calculate stats for each row group
        let stats = ZonedStrategy::new(dict, compress_then_flat.clone(), zoned.clone());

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
                    let zoned =
                        ZonedStrategy::new(list_layout, compress_then_flat.clone(), zoned.clone());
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
