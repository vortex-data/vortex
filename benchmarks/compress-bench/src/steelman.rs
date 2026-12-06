// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Opt-in `parquet-steelman` compressor and size helper for `compress-bench`.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use anyhow::bail;
use async_trait::async_trait;
use bytes::Bytes;
use parquet_steelman::RowOrder;
use parquet_steelman::SteelmanOptions;
use parquet_steelman::write_parquet_async;
use vortex_bench::Format;
use vortex_bench::compress::Compressed;
use vortex_bench::compress::CompressedData;
use vortex_bench::compress::Compressor;
use vortex_bench::compress::Uncompressed;

use crate::parquet::parquet_decompress_read;

/// The size record name of `parquet-steelman` in compact profile, emitted alongside
/// `vortex-compact` when `--parquet-steelman` is enabled.
pub const PARQUET_STEELMAN_COMPACT_FORMAT: &str = "parquet-steelman-compact";

/// Compressor implementation backed by `parquet-steelman` (`CompressionProfile::Fast`,
/// `RowOrder::Preserve`).
///
/// All column profiling and recipe selection run inside [`Self::compress`] on the shared Tokio
/// runtime, and [`Self::decompress`] uses the exact [`parquet_decompress_read`] path used by
/// [`crate::parquet::ParquetCompressor`].
pub struct ParquetSteelmanCompressor {
    options: SteelmanOptions,
}

impl ParquetSteelmanCompressor {
    /// Construct a `Fast` row-order-preserving Steelman Parquet compressor.
    pub fn new() -> Self {
        Self {
            options: SteelmanOptions::fast().with_row_order(RowOrder::Preserve),
        }
    }

    /// Construct a Steelman Parquet compressor with explicit [`SteelmanOptions`].
    pub fn with_options(options: SteelmanOptions) -> Self {
        Self { options }
    }
}

impl Default for ParquetSteelmanCompressor {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Compressor for ParquetSteelmanCompressor {
    fn format(&self) -> Format {
        Format::Parquet
    }

    async fn load(&self, parquet_path: &Path) -> anyhow::Result<Uncompressed> {
        Uncompressed::read_arrow(parquet_path)
    }

    async fn compress(&self, input: &Uncompressed) -> anyhow::Result<Compressed> {
        let (schema, batches) = input.arrow()?;
        let (schema, batches) = (Arc::clone(schema), batches.to_vec());
        let options = self.options.clone();

        // Run the entire profiling + write pass inside the timed Tokio task so CPU time matches
        // the exact shared runtime budget used by Vortex and baseline Parquet.
        let start = Instant::now();
        let (buf, size) = tokio::spawn(async move {
            let mut buf = Vec::new();
            let report = write_parquet_async(schema, batches, &options, &mut buf).await?;
            anyhow::Ok((buf, report.bytes_written))
        })
        .await??;
        let elapsed = start.elapsed();

        Ok(Compressed {
            data: CompressedData::Bytes(Bytes::from(buf)),
            size: size as u64,
            elapsed,
        })
    }

    async fn decompress(&self, compressed: &Compressed) -> anyhow::Result<Duration> {
        let CompressedData::Bytes(buf) = &compressed.data else {
            bail!("Parquet decompression expects in-memory bytes");
        };
        let buf = buf.clone();

        let timer = Instant::now();
        tokio::spawn(parquet_decompress_read(buf)).await??;
        Ok(timer.elapsed())
    }
}

/// Return the size in bytes of `input` written with `parquet-steelman`'s
/// [`parquet_steelman::CompressionProfile::Compact`] profile and [`RowOrder::Preserve`].
pub async fn parquet_steelman_compact_size(input: &Uncompressed) -> anyhow::Result<u64> {
    let (schema, batches) = input.arrow()?;
    let (schema, batches) = (Arc::clone(schema), batches.to_vec());
    let options = SteelmanOptions::compact().with_row_order(RowOrder::Preserve);
    let size = tokio::spawn(async move {
        let mut buf = Vec::new();
        let report = write_parquet_async(schema, batches, &options, &mut buf).await?;
        anyhow::Ok(report.bytes_written)
    })
    .await??;
    Ok(size as u64)
}

#[cfg(test)]
mod tests {
    use arrow_array::Int64Array;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_steelman_compressor_roundtrips_through_parquet_decompress_read()
    -> anyhow::Result<()> {
        let rows = 4_000usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..rows as i64)),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("label_{}", i % 16)),
                )),
            ],
        )?;
        let input = Uncompressed::Arrow {
            schema,
            batches: vec![batch],
        };

        let compressor = ParquetSteelmanCompressor::new();
        assert_eq!(compressor.format(), Format::Parquet);
        let compressed = compressor.compress(&input).await?;
        assert!(compressed.size > 0);
        let _elapsed = compressor.decompress(&compressed).await?;

        let compact_bytes = parquet_steelman_compact_size(&input).await?;
        assert!(compact_bytes > 0);
        Ok(())
    }
}
