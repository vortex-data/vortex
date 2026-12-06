// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Public configuration and diagnostic report types for `parquet-steelman`.

use parquet::basic::Compression;
use parquet::basic::Encoding;
use parquet::basic::Type as PhysicalType;
use parquet::basic::ZstdLevel;
use parquet::file::metadata::KeyValue;
use parquet::file::metadata::SortingColumn;
use parquet::file::properties::DEFAULT_MAX_ROW_GROUP_ROW_COUNT;
use parquet::file::properties::EnabledStatistics;
use parquet::file::properties::WriterVersion;
use parquet::schema::types::ColumnPath;

use crate::bloom::BloomFilterConfig;
use crate::bloom::ColumnBloomFilterSpec;
use crate::clustering::MAX_CLUSTER_COLUMNS;
use crate::error::Result;
use crate::error::SteelmanError;
use crate::sort::SortColumnSpec;
use crate::stats::StatisticsConfig;

/// Default maximum rows per data page in [`CompressionProfile::Fast`], matching standard
/// point-lookup-friendly Parquet guardrails.
pub const FAST_DATA_PAGE_ROW_COUNT_LIMIT: usize = 20_000;

/// Default maximum bytes per data page in [`CompressionProfile::Fast`] (1 MiB).
pub const FAST_DATA_PAGE_SIZE_LIMIT: usize = 1024 * 1024;

/// Minimum adaptive dictionary page size limit when dictionary encoding is selected (64 KiB).
pub const MIN_DICTIONARY_PAGE_SIZE_LIMIT: usize = 64 * 1024;

/// Default upper cap on adaptive dictionary page size in [`CompressionProfile::Fast`] (8 MiB).
pub const FAST_MAX_DICTIONARY_PAGE_SIZE_LIMIT: usize = 8 * 1024 * 1024;

/// Default upper cap on adaptive dictionary page size in [`CompressionProfile::Compact`] (16 MiB).
pub const COMPACT_MAX_DICTIONARY_PAGE_SIZE_LIMIT: usize = 16 * 1024 * 1024;

/// Default maximum rows per data page in [`CompressionProfile::Compact`].
pub const COMPACT_DATA_PAGE_ROW_COUNT_LIMIT: usize = 1024 * 1024;

/// Default maximum bytes per data page in [`CompressionProfile::Compact`] (64 MiB).
pub const COMPACT_DATA_PAGE_SIZE_LIMIT: usize = 64 * 1024 * 1024;

/// Default Zstd level in [`CompressionProfile::Fast`].
pub const FAST_DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Default Zstd level in [`CompressionProfile::Compact`].
pub const COMPACT_DEFAULT_ZSTD_LEVEL: i32 = 9;

/// Default truncation length in bytes for variable-width column statistics and column indexes.
pub const DEFAULT_STATISTICS_TRUNCATE_LENGTH: Option<usize> = Some(64);

/// Compression profile controlling the speed-versus-size tradeoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionProfile {
    /// General-purpose, query-friendly profile using `ZSTD(3)`, `EnabledStatistics::Page`,
    /// 20,000-row / 1 MiB page limits, and O(sample) per-leaf-column adaptive encoding selection.
    #[default]
    Fast,
    /// Archival / compact profile using sample-trial recipe selection across candidate encodings,
    /// relaxed page bounds, and higher Zstd compression levels.
    Compact,
}

/// Controls whether input row ordering is preserved, sorted, or multi-dimensionally clustered.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum RowOrder {
    /// Preserve the exact input row order.
    #[default]
    Preserve,
    /// Reorder rows within each row group using a learned multi-column lexicographic sort key.
    LearnedSort,
    /// Reorder rows using an explicit multi-column lexicographic sort specification.
    Sort(Vec<SortColumnSpec>),
    /// Cluster rows across `1..=8` columns along a Morton Z-order space-filling curve.
    ZOrder(Vec<String>),
    /// Cluster rows across `1..=8` columns along a multi-dimensional Hilbert space-filling curve.
    Hilbert(Vec<String>),
}

/// Configuration for writing Parquet files with `parquet-steelman`.
#[derive(Debug, Clone)]
pub struct SteelmanOptions {
    /// Compression profile (`Fast` or `Compact`).
    pub profile: CompressionProfile,
    /// Row ordering or multi-dimensional clustering policy.
    pub row_order: RowOrder,
    /// Maximum rows per row group.
    pub max_row_group_row_count: usize,
    /// Zstd compression level used for [`CompressionProfile::Fast`].
    pub fast_zstd_level: i32,
    /// Zstd compression level used for [`CompressionProfile::Compact`].
    pub compact_zstd_level: i32,
    /// Parquet writer version (`PARQUET_1_0` or `PARQUET_2_0`).
    pub writer_version: WriterVersion,
    /// Upper bound on adaptive dictionary page size in bytes.
    pub max_dictionary_page_size_limit: usize,
    /// Optional truncation length in bytes for row-group/page statistics min/max values.
    pub statistics_truncate_length: Option<usize>,
    /// Optional truncation length in bytes for column-index min/max values.
    pub column_index_truncate_length: Option<usize>,
    /// NDV-aware Split-Block Bloom Filter configuration (defaults to [`BloomFilterConfig::Off`]).
    pub bloom_filters: BloomFilterConfig,
    /// Optional hot filter/projected column names moved to the front of the Parquet schema and
    /// row groups via column swizzling for improved range-read coalescing.
    pub priority_columns: Vec<String>,
    /// Optional custom file-level key-value metadata.
    pub key_value_metadata: Option<Vec<KeyValue>>,
}

impl Default for SteelmanOptions {
    fn default() -> Self {
        Self::fast()
    }
}

impl SteelmanOptions {
    /// Construct options for [`CompressionProfile::Fast`] with [`RowOrder::Preserve`].
    pub fn fast() -> Self {
        Self {
            profile: CompressionProfile::Fast,
            row_order: RowOrder::Preserve,
            max_row_group_row_count: DEFAULT_MAX_ROW_GROUP_ROW_COUNT,
            fast_zstd_level: FAST_DEFAULT_ZSTD_LEVEL,
            compact_zstd_level: COMPACT_DEFAULT_ZSTD_LEVEL,
            writer_version: WriterVersion::PARQUET_1_0,
            max_dictionary_page_size_limit: FAST_MAX_DICTIONARY_PAGE_SIZE_LIMIT,
            statistics_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            column_index_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            bloom_filters: BloomFilterConfig::Off,
            priority_columns: Vec::new(),
            key_value_metadata: None,
        }
    }

    /// Construct options for [`CompressionProfile::Compact`] with [`RowOrder::Preserve`].
    pub fn compact() -> Self {
        Self {
            profile: CompressionProfile::Compact,
            row_order: RowOrder::Preserve,
            max_row_group_row_count: DEFAULT_MAX_ROW_GROUP_ROW_COUNT,
            fast_zstd_level: FAST_DEFAULT_ZSTD_LEVEL,
            compact_zstd_level: COMPACT_DEFAULT_ZSTD_LEVEL,
            writer_version: WriterVersion::PARQUET_1_0,
            max_dictionary_page_size_limit: COMPACT_MAX_DICTIONARY_PAGE_SIZE_LIMIT,
            statistics_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            column_index_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            bloom_filters: BloomFilterConfig::Off,
            priority_columns: Vec::new(),
            key_value_metadata: None,
        }
    }

    /// Set the row ordering policy.
    pub fn with_row_order(mut self, row_order: RowOrder) -> Self {
        self.row_order = row_order;
        self
    }

    /// Set the maximum number of rows per row group.
    pub fn with_max_row_group_row_count(mut self, max_rows: usize) -> Self {
        self.max_row_group_row_count = max_rows;
        self
    }

    /// Set the Parquet writer version (`PARQUET_1_0` or `PARQUET_2_0`).
    pub fn with_writer_version(mut self, writer_version: WriterVersion) -> Self {
        self.writer_version = writer_version;
        self
    }

    /// Set the Zstd level used by [`CompressionProfile::Fast`].
    pub fn with_fast_zstd_level(mut self, level: i32) -> Self {
        self.fast_zstd_level = level;
        self
    }

    /// Set the Zstd level used by [`CompressionProfile::Compact`].
    pub fn with_compact_zstd_level(mut self, level: i32) -> Self {
        self.compact_zstd_level = level;
        self
    }

    /// Set the upper bound on adaptive per-column dictionary page size in bytes.
    pub fn with_max_dictionary_page_size_limit(mut self, limit: usize) -> Self {
        self.max_dictionary_page_size_limit = limit;
        self
    }

    /// Set the truncation length in bytes for row-group/page statistics min/max values.
    pub fn with_statistics_truncate_length(mut self, max_length: Option<usize>) -> Self {
        self.statistics_truncate_length = max_length;
        self
    }

    /// Set the truncation length in bytes for column-index min/max values.
    pub fn with_column_index_truncate_length(mut self, max_length: Option<usize>) -> Self {
        self.column_index_truncate_length = max_length;
        self
    }

    /// Apply a [`StatisticsConfig`] controlling both `Statistics` and `ColumnIndex` truncation.
    pub fn with_statistics_config(mut self, config: StatisticsConfig) -> Self {
        self.statistics_truncate_length = config.statistics_truncate_length;
        self.column_index_truncate_length = config.column_index_truncate_length;
        self
    }

    /// Set the NDV-aware Split-Block Bloom Filter configuration.
    pub fn with_bloom_filters(mut self, bloom_filters: BloomFilterConfig) -> Self {
        self.bloom_filters = bloom_filters;
        self
    }

    /// Set hot filter/projected columns to move to the front of the Parquet schema and row groups.
    pub fn with_priority_columns(
        mut self,
        columns: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.priority_columns = columns.into_iter().map(Into::into).collect();
        self
    }

    /// Set custom file-level key-value metadata.
    pub fn with_key_value_metadata(mut self, metadata: Option<Vec<KeyValue>>) -> Self {
        self.key_value_metadata = metadata;
        self
    }

    /// Validate configuration invariants and construct the configured Zstd level.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_row_group_row_count == 0 {
            return Err(SteelmanError::InvalidArgument(
                "max_row_group_row_count must be greater than 0".to_string(),
            ));
        }
        if self.max_dictionary_page_size_limit < MIN_DICTIONARY_PAGE_SIZE_LIMIT {
            return Err(SteelmanError::InvalidArgument(format!(
                "max_dictionary_page_size_limit ({}) must be at least {MIN_DICTIONARY_PAGE_SIZE_LIMIT}",
                self.max_dictionary_page_size_limit
            )));
        }
        StatisticsConfig {
            statistics_truncate_length: self.statistics_truncate_length,
            column_index_truncate_length: self.column_index_truncate_length,
        }
        .validate()?;
        self.bloom_filters.validate()?;
        if let RowOrder::ZOrder(cols) | RowOrder::Hilbert(cols) = &self.row_order {
            if cols.is_empty() || cols.len() > MAX_CLUSTER_COLUMNS {
                return Err(SteelmanError::InvalidArgument(format!(
                    "space-filling curve clustering requires 1..={MAX_CLUSTER_COLUMNS} columns, got {}",
                    cols.len()
                )));
            }
            if cols.iter().any(String::is_empty) {
                return Err(SteelmanError::InvalidArgument(
                    "clustering column name must not be empty".to_string(),
                ));
            }
        }
        ZstdLevel::try_new(self.fast_zstd_level)?;
        ZstdLevel::try_new(self.compact_zstd_level)?;
        Ok(())
    }

    /// Resolve the active Zstd compression setting for this profile.
    pub(crate) fn active_zstd_compression(&self) -> Result<Compression> {
        let level = match self.profile {
            CompressionProfile::Fast => self.fast_zstd_level,
            CompressionProfile::Compact => self.compact_zstd_level,
        };
        Ok(Compression::ZSTD(ZstdLevel::try_new(level)?))
    }
}

/// Chosen Parquet encoding and compression settings for a single leaf column chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnRecipe {
    /// Parquet column path of the leaf column.
    pub column_path: ColumnPath,
    /// Parquet physical type of the leaf column.
    pub physical_type: PhysicalType,
    /// Whether dictionary encoding is enabled for this column chunk.
    pub dictionary_enabled: bool,
    /// Adaptive dictionary page size limit in bytes.
    pub dictionary_page_size_limit: usize,
    /// Primary encoding (when dictionary is disabled) or fallback encoding (when enabled).
    pub encoding: Encoding,
    /// Page compression codec.
    pub compression: Compression,
    /// Maximum rows per data page for this column chunk.
    pub data_page_row_count_limit: usize,
    /// Maximum bytes per data page for this column chunk.
    pub data_page_size_limit: usize,
    /// Statistics granularity written for this column chunk.
    pub statistics_enabled: EnabledStatistics,
}

/// Diagnostic summary for a single written Parquet row group.
#[derive(Debug, Clone)]
pub struct RowGroupReport {
    /// Zero-based row group ordinal.
    pub row_group_index: usize,
    /// Number of rows written to this row group.
    pub num_rows: usize,
    /// Explicit or learned sort keys applied to this row group.
    pub sort_columns: Vec<SortColumnSpec>,
    /// Parquet `SortingColumn` metadata detected or emitted for this row group.
    pub sorting_columns: Option<Vec<SortingColumn>>,
    /// NDV-sized Split-Block Bloom Filters written for this row group.
    pub bloom_filters: Vec<ColumnBloomFilterSpec>,
    /// Selected recipe for each leaf column in schema order.
    pub column_recipes: Vec<ColumnRecipe>,
    /// Compressed bytes written for each leaf column chunk in schema order.
    pub column_compressed_bytes: Vec<u64>,
}

/// Diagnostic report returned after writing a Parquet file.
#[derive(Debug, Clone)]
pub struct WriteReport {
    /// Total serialized Parquet file size in bytes (footer included).
    pub bytes_written: usize,
    /// Per-row-group recipes and compressed byte counts.
    pub row_groups: Vec<RowGroupReport>,
}
