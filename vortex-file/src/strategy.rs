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
use vortex_functions::variant_shred::VariantShreddingPolicy;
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
    compression_concurrency: Option<usize>,
    row_block_size: usize,
    data_block_target_bytes: Option<u64>,
) -> RepartitionStrategy {
    RepartitionStrategy::new(
        compressing(buffered, compressor, compression_concurrency),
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

/// Creates a [`CompressingStrategy`], overriding its default concurrency when one is given.
fn compressing<S: LayoutStrategy>(
    child: S,
    compressor: Arc<dyn CompressorPlugin>,
    concurrency: Option<usize>,
) -> CompressingStrategy {
    let strategy = CompressingStrategy::new(child, compressor);
    match concurrency {
        Some(concurrency) => strategy.with_concurrency(concurrency),
        None => strategy,
    }
}

/// A field can replace its entire writer or just customize the table's Variant policy.
enum FieldWriter {
    Layout(Arc<dyn LayoutStrategy>),
    Variant(Arc<dyn VariantShreddingPolicy>),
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
    variant_shredding: Option<Arc<dyn VariantShreddingPolicy>>,
    row_block_size: usize,
    data_block_target_bytes: Option<u64>,
    dict_constraints: DictLayoutConstraints,
    column_buffer_bytes: u64,
    field_writers: HashMap<FieldPath, FieldWriter>,
    flat_strategy: Option<Arc<dyn LayoutStrategy>>,
    probe_compressor: Option<Arc<dyn CompressorPlugin>>,
    /// How many chunks each compressing stage compresses at once, or `None` for its default.
    compression_concurrency: Option<usize>,
    /// Whether to write list fields using [`ListLayoutStrategy`].
    ///
    /// [`ListLayoutStrategy`]: vortex_layout::layouts::list::writer::ListLayoutStrategy
    use_list_layout: bool,
}

impl WriteStrategyBuilder {
    /// Create a new builder that compresses with the schemes registered on `session`. It can be
    /// further configured, and then finally built yielding the [`LayoutStrategy`].
    pub fn from_session(session: &VortexSession) -> Self {
        Self {
            variant_shredding: None,
            compressor: CompressorConfig::BtrBlocks(BtrBlocksCompressorBuilder::from_session(
                session,
            )),
            row_block_size: 8192,
            data_block_target_bytes: Some(ONE_MEG),
            dict_constraints: DictLayoutConstraints::default(),
            column_buffer_bytes: 2 * ONE_MEG,
            field_writers: HashMap::new(),
            flat_strategy: None,
            probe_compressor: None,
            compression_concurrency: None,
            use_list_layout: session
                .enabled_component_ids(ComponentKind::Layout)
                .contains(&List.id()),
        }
    }

    /// Chooses typed fields for Variant columns when the write edition permits the Variant layout.
    /// By default the writer preserves the shredding supplied by the input.
    ///
    /// A policy may select a fixed schema, infer one from a bounded sample spanning input chunks
    /// (and re-sample on schema drift), or return `None` to leave a column unshredded. For
    /// example, to shred a `kind` string field across Variant columns:
    ///
    /// ```
    /// use vortex_array::dtype::{DType, Nullability::Nullable};
    /// use vortex_file::WriteStrategyBuilder;
    /// use vortex_functions::variant_shred::FixedShredding;
    /// # use vortex_session::VortexSession;
    /// # fn example(session: &VortexSession) {
    /// let schema = DType::struct_([("kind", DType::Utf8(Nullable))], Nullable);
    /// let strategy = WriteStrategyBuilder::from_session(session)
    ///     .with_variant_shredding(FixedShredding::new(schema))
    ///     .build();
    /// # }
    /// ```
    pub fn with_variant_shredding(mut self, policy: impl VariantShreddingPolicy) -> Self {
        self.variant_shredding = Some(Arc::new(policy));
        self
    }

    /// Overrides the default shredding policy beneath a named field in the table.
    /// The table dispatcher resolves the column before sampling. A policy sees only that
    /// column's values, so its schema is relative to each document. Other columns keep the
    /// default policy. Compression and layout settings are inherited from this builder.
    ///
    /// ```
    /// use vortex_array::dtype::{DType, Nullability::Nullable};
    /// use vortex_array::field_path;
    /// use vortex_file::WriteStrategyBuilder;
    /// use vortex_functions::variant_shred::FixedShredding;
    /// # use vortex_session::VortexSession;
    /// # fn example(session: &VortexSession) {
    /// let schema = DType::struct_([("kind", DType::Utf8(Nullable))], Nullable);
    /// let strategy = WriteStrategyBuilder::from_session(session)
    ///     .with_variant_shredding_for(field_path!(event.payload), FixedShredding::new(schema))
    ///     .build();
    /// # }
    /// ```
    ///
    /// Like [`Self::with_field_writer`], this replaces a previous override at the same path.
    ///
    /// # Panics
    ///
    /// Building panics on empty paths or when one override is an ancestor of another.
    pub fn with_variant_shredding_for(
        mut self,
        field: impl Into<FieldPath>,
        policy: impl VariantShreddingPolicy,
    ) -> Self {
        self.field_writers
            .insert(field.into(), FieldWriter::Variant(Arc::new(policy)));
        self
    }

    /// Override the row block size used for row repartitioning and zoned statistics.
    ///
    /// Larger blocks reduce footer/statistics overhead. Smaller blocks can improve pruning and
    /// random-access locality.
    ///
    /// The metadata of a zoned layout stores its zone length as a `u32`, so a row block of more
    /// rows is written with zones of `u32::MAX` rows. A write that permits only the legacy
    /// `vortex.stats` layout writes one zone per row block, and fails at a block that is longer
    /// than that.
    pub fn with_row_block_size(mut self, row_block_size: usize) -> Self {
        self.row_block_size = row_block_size;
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
        self.dict_constraints.max_bytes = max_bytes;
        self
    }

    /// Limit the number of distinct values in each shared dictionary (default 65,535).
    ///
    /// The writer chooses the code width up front. A limit above 65,536 opts into
    /// `u32` codes unless the column's value domain fits in a narrower type.
    /// The [byte budget](Self::with_dict_max_bytes) still applies independently.
    pub fn with_dict_max_len(mut self, max_len: u32) -> Self {
        self.dict_constraints.max_len = max_len;
        self
    }

    /// Override how many compressed bytes each column buffers so its chunks are written next to
    /// each other.
    ///
    /// Each column holds up to about twice this size. Larger values write longer contiguous runs;
    /// smaller values hold less memory. Defaults to 2 MiB.
    pub fn with_column_buffer_bytes(mut self, bytes: u64) -> Self {
        self.column_buffer_bytes = bytes;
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
        self.field_writers
            .insert(field.into(), FieldWriter::Layout(writer));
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

    /// Override how many chunks each compressing stage compresses at once.
    ///
    /// Each compressing stage hands chunks to [`spawn_cpu`] on the session's runtime handle and
    /// keeps up to this many in flight, which bounds the uncompressed chunks that stage holds.
    /// The limit is per stage, not for the whole write: each column has its own stages, and a
    /// dict-encoded column starts a new dictionary run whenever the dictionary reaches its size or
    /// length limit, each run with its own codes and values stages. The runs of a column, and the
    /// codes and values of each run, can compress at the same time. The probe that decides whether
    /// a column is dict-encoded (see [`Self::with_probe_compressor`]) runs inline on the writing
    /// task, outside any stage. The limit also leaves alone the other CPU work a write spawns, such
    /// as zone statistics (see [`ZonedLayoutOptions::with_concurrency`]) and file statistics,
    /// which still run up to one chunk per available core.
    ///
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores, even
    /// when the runtime has fewer worker threads.
    ///
    /// [`spawn_cpu`]: vortex_io::runtime::Handle::spawn_cpu
    pub fn with_compression_concurrency(mut self, concurrency: usize) -> Self {
        self.compression_concurrency = Some(concurrency);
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
        let buffered = BufferedStrategy::new(chunked, self.column_buffer_bytes);

        // 4. coalesce chunks up to a minimum size, then 5. compress each chunk.
        // Dict codes and the chunks DictStrategy rejects get separate pipelines because they use
        // different compressors; see `CompressorConfig::into_compressors`.
        let compressors = self.compressor.into_compressors();
        let codes = coalesce_then_compress(
            buffered.clone(),
            compressors.codes,
            self.compression_concurrency,
            self.row_block_size,
            self.data_block_target_bytes,
        );
        let fallback = coalesce_then_compress(
            buffered,
            Arc::clone(&compressors.full),
            self.compression_concurrency,
            self.row_block_size,
            self.data_block_target_bytes,
        );
        let full_compressor = compressors.full;

        // 2.1. | 3.1. compress stats tables and dict values.
        let compress_then_flat = compressing(
            Arc::clone(&flat),
            Arc::clone(&full_compressor),
            self.compression_concurrency,
        );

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
                constraints: self.dict_constraints,
                probe_len: self.row_block_size,
            },
            probe_compressor,
        );

        let row_block_size = NonZeroUsize::new(self.row_block_size).vortex_expect("must be non 0");
        let zone_len = NonZeroU32::try_from(row_block_size).unwrap_or(NonZeroU32::MAX);
        let zoned = ZonedLayoutOptions::with_one_default_zone(zone_len);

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

        let mut table_strategy =
            TableStrategy::new(Arc::new(validity_strategy), Arc::new(constant));

        if let Some(policy) = self.variant_shredding {
            table_strategy = table_strategy.with_variant_shredding(policy);
        }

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

        for (path, field) in self.field_writers {
            let writer: Arc<dyn LayoutStrategy> = match field {
                FieldWriter::Layout(writer) => writer,
                FieldWriter::Variant(policy) => Arc::new(
                    table_strategy
                        .child_dispatcher()
                        .with_variant_shredding(policy),
                ),
            };
            table_strategy = table_strategy.with_field_writer(path, writer);
        }
        Arc::new(table_strategy)
    }
}
