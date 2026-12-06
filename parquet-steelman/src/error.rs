// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Error types for `parquet-steelman`.

use arrow_schema::ArrowError;
use parquet::errors::ParquetError;
use thiserror::Error;
use tokio::task::JoinError;

/// Result alias for `parquet-steelman` operations.
pub type Result<T> = std::result::Result<T, SteelmanError>;

/// Errors returned by `parquet-steelman` writing, profiling, and sorting APIs.
#[derive(Debug, Error)]
pub enum SteelmanError {
    /// Underlying Parquet encoding or metadata error.
    #[error("parquet error: {0}")]
    Parquet(#[from] ParquetError),
    /// Underlying Arrow compute, schema, or conversion error.
    #[error("arrow error: {0}")]
    Arrow(#[from] ArrowError),
    /// Underlying I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A spawned Tokio encoding or profiling task failed to join.
    #[error("background task failed: {0}")]
    TaskJoin(#[from] JoinError),
    /// Invalid configuration or input data.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}
