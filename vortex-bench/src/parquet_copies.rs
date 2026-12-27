// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Copies of a benchmark's base Parquet files in other formats, one output file for each input
//! file, in a directory of the format's name beside the base `parquet` directory.
//!
//! No query reads these copies. `data-gen --size-formats` writes them only so that
//! `scripts/capture-file-sizes.py` records their sizes.
//!
//! - [`SizeFormat::ArrowIpc`]: uncompressed Arrow IPC.
//! - [`SizeFormat::ParquetSnappy`]: the base Parquet with Snappy in place of zstd level 3, and
//!   every other writer setting the same. `compress-bench` records the same format for its
//!   datasets.
//!
//! Lance is also written for size only, by `lance-bench --data-only`, because only that binary
//! depends on Lance.

use std::fs;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use arrow_ipc::writer::FileWriter;
use clap::ValueEnum;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use tracing::info;

use crate::Format;
use crate::idempotent;
use crate::utils::parquet::ipc_reader;
use crate::utils::parquet::parquet_writer_properties;

/// A format that is written only to record its file size. No query reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SizeFormat {
    /// Uncompressed Arrow IPC, as `compress-bench` writes it.
    #[clap(name = "arrow-ipc")]
    ArrowIpc,
    /// The base Parquet with Snappy in place of zstd level 3.
    #[clap(name = "parquet-snappy")]
    ParquetSnappy,
}

/// Write `format` from the base Parquet files in `base_path`.
pub fn write_size_format(base_path: &Path, format: SizeFormat) -> Result<()> {
    match format {
        SizeFormat::ArrowIpc => copy_parquet_directory(
            base_path,
            Format::ArrowIpc.name(),
            Format::ArrowIpc.ext(),
            write_arrow_ipc,
        ),
        SizeFormat::ParquetSnappy => copy_parquet_directory(
            base_path,
            PARQUET_SNAPPY_DIR,
            Format::Parquet.ext(),
            write_snappy_parquet,
        ),
    }
}

/// The directory of [`SizeFormat::ParquetSnappy`], beside the base `parquet` directory.
const PARQUET_SNAPPY_DIR: &str = "parquet-snappy";

/// Write each Parquet file in `{base_path}/parquet/` with `write`, to `{base_path}/{name}/`, with
/// the extension `ext`.
///
/// The write is idempotent: an output file that exists is not written again.
fn copy_parquet_directory(
    base_path: &Path,
    name: &str,
    ext: &str,
    write: fn(&Path, &Path) -> Result<()>,
) -> Result<()> {
    let parquet_dir = base_path.join(Format::Parquet.name());
    let output_dir = base_path.join(name);
    let mut inputs = fs::read_dir(&parquet_dir)
        .with_context(|| format!("reading {}", parquet_dir.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    inputs.retain(|path| path.extension().is_some_and(|ext| ext == "parquet"));
    inputs.sort();

    info!(
        "Writing {} files as {} in {}",
        inputs.len(),
        name,
        output_dir.display()
    );
    for input in inputs {
        let stem = input
            .file_stem()
            .context("a Parquet file has no name")?
            .to_os_string();
        let mut output = output_dir.join(stem);
        output.set_extension(ext);
        idempotent(output.as_path(), |temp| write(&input, temp))
            .with_context(|| format!("writing {} as {}", input.display(), name))?;
    }
    Ok(())
}

/// Write the Parquet file `input` as an uncompressed Arrow IPC file, with view types written as
/// plain types and dictionary keys replaced by their values.
fn write_arrow_ipc(input: &Path, output: &Path) -> Result<()> {
    let reader = ipc_reader(input)?;
    let schema = Arc::clone(reader.schema());
    let mut writer = FileWriter::try_new(BufWriter::new(File::create(output)?), &schema)?;
    for batch in reader.build()? {
        writer.write(&batch?)?;
    }
    writer.finish()?;
    Ok(())
}

/// Write the Parquet file `input` again with Snappy. Every other setting is the shared writer's,
/// and the row groups are the input's, so the file differs from `input` only by its codec.
fn write_snappy_parquet(input: &Path, output: &Path) -> Result<()> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
    // Every row group but the last is full, so the first holds the input's row group size.
    let row_group_rows = builder
        .metadata()
        .row_groups()
        .first()
        .map(|row_group| row_group.num_rows())
        .context("the Parquet file has no row groups")?;
    let schema = Arc::clone(builder.schema());
    let props = parquet_writer_properties()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(usize::try_from(row_group_rows)?))
        .build();
    let mut writer = ArrowWriter::try_new(File::create(output)?, schema, Some(props))?;
    for batch in builder.build()? {
        writer.write(&batch?)?;
    }
    writer.close()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;
    use arrow_array::ArrayRef;
    use arrow_array::DictionaryArray;
    use arrow_array::Int64Array;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use arrow_array::StructArray;
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt32Type;
    use arrow_ipc::reader::FileReader;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use parquet::file::metadata::ParquetMetaData;

    use super::*;
    use crate::utils::parquet::has_current_layout;

    /// Write `rows` rows to `{base}/parquet/t.parquet`, in row groups of `row_group_rows`.
    fn write_base(base: &Path, rows: i64, row_group_rows: usize) -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..rows)),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("name-{}", i % 7)),
                )),
            ],
        )?;
        let dir = base.join(Format::Parquet.name());
        fs::create_dir_all(&dir)?;
        let props = parquet_writer_properties()
            .set_max_row_group_row_count(Some(row_group_rows))
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(dir.join("t.parquet"))?, schema, Some(props))?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(batch)
    }

    #[test]
    fn snappy_parquet_differs_from_the_base_only_by_the_codec() -> Result<()> {
        let base = tempfile::tempdir()?;
        let expected = write_base(base.path(), 1000, 300)?;

        write_size_format(base.path(), SizeFormat::ParquetSnappy)?;

        let read = |path: &Path| -> Result<_> {
            Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?)
        };
        let input = read(&base.path().join("parquet").join("t.parquet"))?;
        let output = read(&base.path().join("parquet-snappy").join("t.parquet"))?;
        let rows = |metadata: &ParquetMetaData| -> Vec<i64> {
            metadata
                .row_groups()
                .iter()
                .map(|rg| rg.num_rows())
                .collect()
        };
        assert_eq!(rows(output.metadata()), rows(input.metadata()));
        assert_eq!(rows(input.metadata()), vec![300, 300, 300, 100]);
        assert!(has_current_layout(output.metadata()));
        for column in output
            .metadata()
            .row_groups()
            .iter()
            .flat_map(|rg| rg.columns())
        {
            assert_eq!(column.compression(), Compression::SNAPPY);
        }
        let batches = output.build()?.collect::<Result<Vec<_>, _>>()?;
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches)?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn ipc_export_keeps_labels_when_row_group_dictionaries_change() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let parquet = dir.path().join("parquet");
        fs::create_dir(&parquet)?;
        let metrics = ["load_1m", "sys_mem_total"];
        let names = DictionaryArray::<UInt32Type>::from_iter(metrics);
        let labels = StructArray::from(vec![(
            Arc::new(Field::new("__name__", names.data_type().clone(), false)),
            Arc::new(names) as ArrayRef,
        )]);
        let batch = RecordBatch::try_from_iter([("labels", Arc::new(labels) as ArrayRef)])?;
        let props = parquet_writer_properties()
            .set_max_row_group_row_count(Some(1))
            .build();
        let file = File::create(parquet.join("samples.parquet"))?;
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
        writer.write(&batch)?;
        writer.close()?;

        write_size_format(dir.path(), SizeFormat::ArrowIpc)?;
        let file = File::open(dir.path().join("arrow-ipc/samples.arrow"))?;
        let mut actual = Vec::new();
        for batch in FileReader::try_new(file, None)? {
            let batch = batch?;
            let names = batch.column(0).as_struct().column(0).as_string::<i32>();
            actual.extend(names.iter().flatten().map(str::to_owned));
        }
        assert_eq!(actual, metrics);
        Ok(())
    }

    #[test]
    fn arrow_ipc_holds_the_same_rows() -> Result<()> {
        let base = tempfile::tempdir()?;
        let expected = write_base(base.path(), 100, 64)?;

        write_size_format(base.path(), SizeFormat::ArrowIpc)?;

        let output = base.path().join("arrow-ipc").join("t.arrow");
        let batches =
            FileReader::try_new(File::open(output)?, None)?.collect::<Result<Vec<_>, _>>()?;
        let actual = arrow_select::concat::concat_batches(&expected.schema(), &batches)?;
        assert_eq!(actual, expected);
        Ok(())
    }
}
