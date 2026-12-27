// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the default layout strategy for a Vortex file.

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Arc;

use vortex_array::dtype::FieldPath;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::PlanReuseOptions;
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
    BtrBlocks(Box<BtrBlocksCompressorBuilder>),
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

/// Explicit plan-reuse override configured on [`WriteStrategyBuilder`].
enum PlanReuseOverride {
    /// Inherit whatever reuse configuration the compressor builder or opaque plugin already has.
    Inherit,
    /// Disable stateful reuse across the entire tree (`with_plan_reuse(None)`).
    Disabled,
    /// Override the BtrBlocks compressor's [`PlanReuseOptions`].
    Options(PlanReuseOptions),
}

impl CompressorConfig {
    /// Splits the configured compressor into the codes and full compressors.
    ///
    /// The codes compressor excludes `IntDictScheme` because `DictStrategy` already
    /// dictionary-encoded the column, and dictionary-encoding its integer codes again would be
    /// redundant. The full compressor keeps every scheme, so chunks that `DictStrategy` rejects can
    /// still use integer dictionaries, e.g. for a decimal's most significant part. An opaque
    /// compressor is used as-is for both.
    fn into_compressors(self, plan_reuse: PlanReuseOverride) -> Compressors {
        match self {
            CompressorConfig::BtrBlocks(builder) => {
                let mut builder = *builder;
                match plan_reuse {
                    PlanReuseOverride::Inherit => {}
                    PlanReuseOverride::Disabled => {
                        builder = builder.with_plan_reuse(None);
                    }
                    PlanReuseOverride::Options(options) => {
                        builder = builder.with_plan_reuse(Some(options));
                    }
                }
                Compressors {
                    codes: Arc::new(
                        builder
                            .clone()
                            .exclude_schemes([IntDictScheme.id()])
                            .build(),
                    ),
                    full: Arc::new(builder.build()),
                }
            }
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
    stateful: bool,
    row_block_size: usize,
    data_block_target_bytes: Option<u64>,
) -> RepartitionStrategy {
    RepartitionStrategy::new(
        CompressingStrategy::new(buffered, compressor).with_stateful(stateful),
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
    plan_reuse: PlanReuseOverride,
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
            compressor: CompressorConfig::BtrBlocks(Box::new(
                BtrBlocksCompressorBuilder::from_session(session),
            )),
            row_block_size: 8192,
            data_block_target_bytes: Some(ONE_MEG),
            dict_constraints: DictLayoutConstraints::default(),
            column_buffer_bytes: 2 * ONE_MEG,
            field_writers: HashMap::new(),
            flat_strategy: None,
            probe_compressor: None,
            plan_reuse: PlanReuseOverride::Inherit,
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
        self.compressor = CompressorConfig::BtrBlocks(Box::new(builder));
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

    /// Configures cross-chunk plan reuse for BtrBlocks compression, or disables stateful per-column
    /// reuse with `None` (for both BtrBlocks and opaque compressor plugins).
    ///
    /// By default each column uses [`PlanReuseOptions::default`]. Passing `Some(options)` applies
    /// only when using the BtrBlocks compressor; opaque plugins configured via
    /// [`Self::with_compressor`] manage their own reuse options.
    pub fn with_plan_reuse(mut self, options: Option<PlanReuseOptions>) -> Self {
        self.plan_reuse = match options {
            Some(options) => PlanReuseOverride::Options(options),
            None => PlanReuseOverride::Disabled,
        };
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
        let buffered = BufferedStrategy::new(chunked, self.column_buffer_bytes);

        // 4. coalesce chunks up to a minimum size, then 5. compress each chunk.
        // Dict codes and the chunks DictStrategy rejects get separate pipelines because they use
        // different compressors; see `CompressorConfig::into_compressors`.
        let stateful = !matches!(self.plan_reuse, PlanReuseOverride::Disabled);
        let compressors = self.compressor.into_compressors(self.plan_reuse);
        let codes = coalesce_then_compress(
            buffered.clone(),
            compressors.codes,
            stateful,
            self.row_block_size,
            self.data_block_target_bytes,
        );
        let fallback = coalesce_then_compress(
            buffered,
            Arc::clone(&compressors.full),
            stateful,
            self.row_block_size,
            self.data_block_target_bytes,
        );
        let full_compressor = compressors.full;

        // 2.1. | 3.1. compress stats tables and dict values.
        let compress_then_flat =
            CompressingStrategy::new(Arc::clone(&flat), Arc::clone(&full_compressor))
                .with_stateful(stateful);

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
