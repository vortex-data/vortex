// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adaptive, 100% standards-compliant Apache Parquet writer.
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
//! Optional [`RowOrder::LearnedSort`] reorders rows within row groups using a learned
//! multi-column lexicographic sort key exposed via [`learn_sort_columns`] and
//! [`sort_batches_for_compression`].

#![deny(missing_docs)]

mod compact;
mod error;
mod options;
mod profile;
mod schema;
mod sort;
mod writer;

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
pub use writer::SteelmanWriter;
pub use writer::write_parquet_async;
