// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adaptive, 100% standards-compliant Apache Parquet writer with per-column profiling,
//! multi-dimensional row clustering, NDV-aware Bloom filters, column swizzling, and automatic
//! `SortingColumn` metadata.
//!
//! `parquet-steelman` selects per-row-group, per-leaf-column encodings, adaptive dictionary
//! limits, and compression codecs using only standard Apache Parquet features readable by any
//! compliant Parquet engine.
//!
//! Two compression profiles are supported:
//! - [`CompressionProfile::Fast`]: O(sample) profiling inside the write path with `ZSTD(3)`,
//!   page-level statistics (column index + offset index), and point-lookup-friendly page bounds.
//! - [`CompressionProfile::Compact`]: BtrBlocks-style sample-trial recipe selection across
//!   candidate encodings, relaxed page bounds, and higher Zstd compression levels.
//!
//! Query-acceleration layout controls:
//! - [`RowOrder`]: `Preserve` (with opportunistic [`detect_sorting_columns`]), `LearnedSort`,
//!   explicit lexicographic `Sort`, Morton `ZOrder` (`1..=8` columns), and Skilling `Hilbert`
//!   (`1..=8` columns).
//! - [`BloomFilterConfig`]: NDV-aware Split-Block Bloom Filters (`Off` by default, `Columns`,
//!   or `Auto`).
//! - [`swizzle_columns`] / `SteelmanOptions::with_priority_columns`: place hot filter and
//!   projected columns contiguously at the front of each row group.
//! - [`StatisticsConfig`]: configurable min/max truncation for row-group `Statistics` and
//!   page-level `ColumnIndex`.

#![deny(missing_docs)]

pub mod bloom;
pub mod clustering;
mod compact;
mod error;
mod options;
mod profile;
mod schema;
mod sort;
pub mod stats;
pub mod swizzle;
mod writer;

pub use bloom::BloomFilterConfig;
pub use bloom::ColumnBloomFilterSpec;
pub use bloom::ColumnCardinality;
pub use bloom::DEFAULT_AUTO_BLOOM_FPP;
pub use bloom::DEFAULT_AUTO_BLOOM_MAX_NDV_RATIO;
pub use bloom::DEFAULT_AUTO_BLOOM_MIN_NDV;
pub use bloom::apply_bloom_filters;
pub use bloom::estimate_column_cardinalities;
pub use bloom::is_bloom_eligible_type;
pub use bloom::plan_bloom_filters;
pub use bloom::plan_bloom_filters_for_batches;
pub use bloom::size_bloom_ndv;
pub use clustering::MAX_CLUSTER_COLUMNS;
pub use clustering::bits_per_dimension;
pub use clustering::cluster_batches_hilbert;
pub use clustering::cluster_batches_zorder;
pub use clustering::common_sorting_columns;
pub use clustering::detect_sorting_columns;
pub use clustering::hilbert_decode_grid;
pub use clustering::hilbert_encode;
pub use clustering::hilbert_encode_grid;
pub use clustering::morton_decode_grid;
pub use clustering::morton_encode;
pub use clustering::morton_encode_grid;
pub use clustering::sort_batches_lex;
pub use clustering::sorting_columns_for_specs;
pub use error::Result;
pub use error::SteelmanError;
pub use options::COMPACT_DATA_PAGE_ROW_COUNT_LIMIT;
pub use options::COMPACT_DATA_PAGE_SIZE_LIMIT;
pub use options::COMPACT_DEFAULT_ZSTD_LEVEL;
pub use options::COMPACT_MAX_DICTIONARY_PAGE_SIZE_LIMIT;
pub use options::ColumnRecipe;
pub use options::CompressionProfile;
pub use options::DEFAULT_STATISTICS_TRUNCATE_LENGTH;
pub use options::FAST_DATA_PAGE_ROW_COUNT_LIMIT;
pub use options::FAST_DATA_PAGE_SIZE_LIMIT;
pub use options::FAST_DEFAULT_ZSTD_LEVEL;
pub use options::FAST_MAX_DICTIONARY_PAGE_SIZE_LIMIT;
pub use options::MIN_DICTIONARY_PAGE_SIZE_LIMIT;
pub use options::RowGroupReport;
pub use options::RowOrder;
pub use options::SteelmanOptions;
pub use options::WriteReport;
pub use sort::SortColumnSpec;
pub use sort::learn_sort_columns;
pub use sort::sort_batches_for_compression;
pub use sort::sort_batches_with_spec;
pub use stats::StatisticsConfig;
pub use swizzle::remap_sort_specs_for_swizzle;
pub use swizzle::swizzle_columns;
pub use swizzle::swizzle_permutation;
pub use writer::SteelmanWriter;
pub use writer::write_parquet_async;
