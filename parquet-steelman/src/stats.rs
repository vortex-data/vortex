// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Truncated min/max statistics and `ColumnIndex` configuration for Parquet writers.
//!
//! Bounding min/max statistics to a configurable prefix length (64 bytes by default) prevents long
//! string and binary columns from bloating the Parquet footer and page-level `ColumnIndex` while
//! preserving valid spec-compliant prefix bounds for predicate pruning.

use parquet::file::properties::WriterPropertiesBuilder;

use crate::error::Result;
use crate::error::SteelmanError;
use crate::options::DEFAULT_STATISTICS_TRUNCATE_LENGTH;

/// Configuration for truncating variable-length min/max values in Parquet row-group `Statistics`
/// and page-level `ColumnIndex` structures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatisticsConfig {
    /// Maximum length for min/max values written in row-group and page header `Statistics`.
    /// `None` disables truncation; `Some(n)` requires `n > 0`.
    pub statistics_truncate_length: Option<usize>,
    /// Maximum length for min/max values written in page-level `ColumnIndex`.
    /// `None` disables truncation; `Some(n)` requires `n > 0`.
    pub column_index_truncate_length: Option<usize>,
}

impl Default for StatisticsConfig {
    fn default() -> Self {
        Self {
            statistics_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
            column_index_truncate_length: DEFAULT_STATISTICS_TRUNCATE_LENGTH,
        }
    }
}

impl StatisticsConfig {
    /// Truncate both row-group `Statistics` and page-level `ColumnIndex` min/max values to at most
    /// `max_length` bytes/characters.
    ///
    /// Returns [`SteelmanError::InvalidArgument`] if `max_length == 0`.
    pub fn truncated(max_length: usize) -> Result<Self> {
        let config = Self {
            statistics_truncate_length: Some(max_length),
            column_index_truncate_length: Some(max_length),
        };
        config.validate()?;
        Ok(config)
    }

    /// Disable min/max truncation in both `Statistics` and `ColumnIndex`.
    pub fn untruncated() -> Self {
        Self {
            statistics_truncate_length: None,
            column_index_truncate_length: None,
        }
    }

    /// Set the truncation length for row-group/page-header `Statistics`.
    pub fn with_statistics_truncate_length(mut self, max_length: Option<usize>) -> Self {
        self.statistics_truncate_length = max_length;
        self
    }

    /// Set the truncation length for page-level `ColumnIndex` bounds.
    pub fn with_column_index_truncate_length(mut self, max_length: Option<usize>) -> Self {
        self.column_index_truncate_length = max_length;
        self
    }

    /// Validate that neither truncation length is `Some(0)` (which `parquet-rs` panics on).
    pub fn validate(&self) -> Result<()> {
        if self.statistics_truncate_length == Some(0) {
            return Err(SteelmanError::InvalidArgument(
                "statistics_truncate_length must be None or Some(n) with n > 0".to_string(),
            ));
        }
        if self.column_index_truncate_length == Some(0) {
            return Err(SteelmanError::InvalidArgument(
                "column_index_truncate_length must be None or Some(n) with n > 0".to_string(),
            ));
        }
        Ok(())
    }

    /// Apply configured truncation lengths to `builder`.
    ///
    /// Callers should validate via [`Self::validate`] beforehand.
    pub fn apply(&self, builder: WriterPropertiesBuilder) -> WriterPropertiesBuilder {
        builder
            .set_statistics_truncate_length(self.statistics_truncate_length)
            .set_column_index_truncate_length(self.column_index_truncate_length)
    }
}
