// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts JSONBench's gzipped NDJSON source files to Parquet files with a Variant column.

use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_schema::DataType;
use arrow_schema::Schema;
use flate2::read::MultiGzDecoder;
use parquet::arrow::ArrowWriter;
use parquet_variant_compute::json_to_variant;
use parquet_variant_compute::shred_variant;
use tracing::warn;

use super::COLUMN;
use crate::utils::parquet::parquet_writer_properties;

/// Documents parsed together, independently of the Parquet row group size.
const ROWS_PER_BATCH: usize = 65_536;

/// Converts the gzipped NDJSON file `json_gz` into a Parquet file at `parquet_path` with one
/// Variant column, shredded as `shredding` when given.
///
/// Skip malformed documents and documents beyond the Variant parser's nesting limit.
pub(super) fn convert_json_to_parquet(
    json_gz: &Path,
    parquet_path: &Path,
    shredding: Option<&DataType>,
    row_group_rows: usize,
) -> anyhow::Result<()> {
    let reader = BufReader::new(MultiGzDecoder::new(File::open(json_gz)?));
    let mut writer: Option<ArrowWriter<File>> = None;
    let mut skipped = 0usize;

    let mut lines = Vec::with_capacity(ROWS_PER_BATCH);
    let mut flush = |lines: &mut Vec<String>, skipped: &mut usize| -> anyhow::Result<()> {
        let batch = variant_batch(lines, shredding, skipped)?;
        lines.clear();
        let writer = match writer.as_mut() {
            Some(writer) => writer,
            None => {
                let properties = parquet_writer_properties()
                    .set_max_row_group_row_count(Some(row_group_rows))
                    .build();
                writer.insert(ArrowWriter::try_new(
                    File::create(parquet_path)?,
                    batch.schema(),
                    Some(properties),
                )?)
            }
        };
        writer.write(&batch)?;
        Ok(())
    };

    for line in reader.split(b'\n') {
        // An invalid byte in one document must not discard the rest of a source file.
        let Ok(line) = String::from_utf8(line?) else {
            skipped += 1;
            continue;
        };
        if line.trim().is_empty() {
            continue;
        }
        lines.push(line);
        if lines.len() == ROWS_PER_BATCH {
            flush(&mut lines, &mut skipped)?;
        }
    }
    if !lines.is_empty() {
        flush(&mut lines, &mut skipped)?;
    }

    if skipped > 0 {
        warn!(
            "Skipped {skipped} unsupported or invalid JSON documents in {}",
            json_gz.display()
        );
    }
    writer
        .ok_or_else(|| anyhow::anyhow!("{} holds no JSON documents", json_gz.display()))?
        .close()?;
    Ok(())
}

/// Parses `lines` into a single-column batch of Variant values.
fn variant_batch(
    lines: &[String],
    shredding: Option<&DataType>,
    skipped: &mut usize,
) -> anyhow::Result<RecordBatch> {
    let to_strings = |lines: &mut dyn Iterator<Item = &str>| {
        Arc::new(StringArray::from_iter_values(lines)) as ArrayRef
    };

    let strings = to_strings(&mut lines.iter().map(String::as_str));
    let variant = match json_to_variant(&strings) {
        Ok(variant) => variant,
        // Match the parser used by json_to_variant. IgnoredAny accepts deeply nested
        // documents that the Variant builder rejects, so retrying those fails the batch again.
        Err(_) => {
            let is_json = |line: &&str| serde_json::from_str::<serde_json::Value>(line).is_ok();
            let valid = to_strings(&mut lines.iter().map(String::as_str).filter(is_json));
            *skipped += lines.len() - valid.len();
            json_to_variant(&valid)?
        }
    };
    let variant = match shredding {
        Some(shredding) => shred_variant(&variant, shredding)?,
        None => variant,
    };

    let schema = Arc::new(Schema::new(vec![variant.field(COLUMN)]));
    Ok(RecordBatch::try_new(
        schema,
        vec![Arc::new(variant.into_inner())],
    )?)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use arrow_array::cast::AsArray;
    use arrow_schema::Field;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet_variant::VariantPath;
    use parquet_variant_compute::GetOptions;
    use parquet_variant_compute::variant_get;
    use parquet_variant_compute::variant_to_json;
    use rstest::rstest;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VariantArray;
    use vortex::array::arrays::struct_::StructArrayExt;
    use vortex::array::arrays::variant::VariantArraySlotsExt;
    use vortex::array::stream::ArrayStreamAdapter;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::ByteBufferMut;
    use vortex::encodings::parquet_variant::InferredShredding;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::file::WriteStrategyBuilder;
    use vortex::layout::layouts::variant::Variant as VariantLayout;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;

    use super::*;
    use crate::BenchmarkDataset;
    use crate::CompactionStrategy;
    use crate::Format;
    use crate::conversions::convert_benchmark_to_vortex;
    use crate::jsonbench::Shredding;
    use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;

    #[tokio::test]
    async fn inferred_vortex_preserves_later_mismatched_values() -> anyhow::Result<()> {
        let session = &crate::SESSION;
        crate::enable_unstable_bench_variant_edition();
        let documents = [r#"{"k":1,"extra":"a"}"#, r#"{"k":"1","other":true}"#];
        let chunks = documents
            .iter()
            .map(|line| -> anyhow::Result<_> {
                let mut skipped = 0;
                let batch = variant_batch(&[(*line).to_owned()], None, &mut skipped)?;
                assert_eq!(skipped, 0);
                let schema = batch.schema();
                Ok(session.arrow().from_arrow_record_batch(batch, &schema)?)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let stream = ArrayStreamAdapter::new(
            chunks[0].dtype().clone(),
            futures::stream::iter(chunks.into_iter().map(Ok)),
        );
        let mut bytes = ByteBufferMut::empty();
        let strategy = WriteStrategyBuilder::from_session(session)
            .with_variant_shredding(InferredShredding::default().with_max_sampled_rows(1))
            .build();
        let summary = session
            .write_options()
            .with_strategy(strategy)
            .write(&mut bytes, stream)
            .await?;
        assert_eq!(summary.row_count(), 2);
        let tree = summary.footer().layout().display_tree().to_string();
        assert!(tree.contains("vortex.variant"), "{tree}");
        let actual = session
            .open_options()
            .open_buffer(bytes)?
            .scan()?
            .into_array_stream()?
            .read_all()
            .await?;
        let mut ctx = session.create_execution_ctx();
        let table = actual.execute::<StructArray>(&mut ctx)?;
        let arrow = table
            .unmasked_field_by_name(COLUMN)?
            .clone()
            .execute_arrow(None, &mut ctx)?;
        let actual = variant_to_json(&arrow)?;
        for (row, expected) in documents.iter().enumerate() {
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(actual.value(row))?,
                serde_json::from_str::<serde_json::Value>(expected)?
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn conversion_shreds_untyped_parquet_with_the_writer_policy() -> anyhow::Result<()> {
        crate::enable_unstable_bench_variant_edition();
        for shredding in [Shredding::Inferred, Shredding::Hybrid, Shredding::None] {
            let dir = tempfile::tempdir()?;
            let input = dir.path().join("events.json.gz");
            let parquet_dir = dir.path().join(Format::Parquet.name());
            std::fs::create_dir(&parquet_dir)?;
            let mut gz = GzEncoder::new(File::create(&input)?, Compression::default());
            gz.write_all(
                concat!(
                    r#"{"kind":"commit","did":"a","time_us":1700000000000000,"commit":{"#,
                    r#""collection":"post","operation":"create","record":{"text":"x"}}}"#,
                    "\n",
                    r#"{"kind":"identity","did":"b","time_us":1700000000000001}"#,
                    "\n",
                )
                .as_bytes(),
            )?;
            gz.finish()?;
            convert_json_to_parquet(
                &input,
                &parquet_dir.join("events.parquet"),
                None,
                LOCAL_ROW_GROUP_ROWS,
            )?;
            let dataset = BenchmarkDataset::JsonBench {
                n_rows: 2,
                shredding,
            };
            convert_benchmark_to_vortex(dir.path(), CompactionStrategy::Default, &dataset).await?;
            let output = dir
                .path()
                .join(Format::OnDiskVortex.name())
                .join("events.vortex");
            let file = crate::SESSION
                .open_options()
                .open_buffer(std::fs::read(output)?)?;
            let layout = &file.footer().layout().children()?[0];
            if shredding == Shredding::None {
                assert!(!layout.is::<VariantLayout>());
                continue;
            }
            let schema = layout
                .as_::<VariantLayout>()
                .load_shredded_dtype(file.segment_source().as_ref(), &crate::SESSION)
                .await?;
            for name in ["kind", "did", "time_us", "commit"] {
                assert!(schema.as_struct_fields().field(name).is_some(), "{schema}");
            }

            // Nested fields live in the commit Variant's own shredded child.
            let mut ctx = crate::SESSION.create_execution_ctx();
            let table = file
                .scan()?
                .into_array_stream()?
                .read_all()
                .await?
                .execute::<StructArray>(&mut ctx)?;
            let data = table
                .unmasked_field_by_name(COLUMN)?
                .clone()
                .execute::<VariantArray>(&mut ctx)?;
            let fields = data
                .shredded()
                .ok_or_else(|| anyhow::anyhow!("missing shredded data"))?
                .clone()
                .execute::<StructArray>(&mut ctx)?;
            let commit = fields
                .unmasked_field_by_name("commit")?
                .clone()
                .execute::<VariantArray>(&mut ctx)?;
            let nested = commit
                .shredded()
                .ok_or_else(|| anyhow::anyhow!("missing shredded commit"))?
                .dtype()
                .as_struct_fields();
            assert!(nested.field("collection").is_some());
            assert!(nested.field("operation").is_some());
            assert_eq!(
                nested.field("record").is_some(),
                shredding == Shredding::Inferred
            );
        }
        Ok(())
    }

    #[rstest]
    #[case::unshredded(Shredding::None)]
    #[case::partial(Shredding::Partial)]
    #[case::query_fields(Shredding::QueryFields)]
    #[case::inferred(Shredding::Inferred)]
    #[case::hybrid(Shredding::Hybrid)]
    fn converts_ndjson_to_variant_parquet(#[case] shredding: Shredding) -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let json_gz = dir.path().join("events.json.gz");
        let parquet_path = dir.path().join("events.parquet");

        let mut encoder = GzEncoder::new(File::create(&json_gz)?, Compression::default());
        encoder.write_all(
            concat!(
                r#"{"did":"a","kind":"commit","commit":{"collection":"post","operation":"create"}}"#,
                "\n",
                "not json\n",
                "\n",
                r#"{"did":"b","kind":"identity"}"#,
                "\n",
            )
            .as_bytes(),
        )?;
        encoder.write_all(b"{\"did\":\"\xff\"}\n")?;
        let nested = format!("{}0{}", "[".repeat(140), "]".repeat(140));
        writeln!(encoder, "{{\"nested\":{nested}}}")?;
        encoder.finish()?;

        convert_json_to_parquet(
            &json_gz,
            &parquet_path,
            shredding.schema()?.as_ref(),
            LOCAL_ROW_GROUP_ROWS,
        )?;

        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&parquet_path)?)?;
        assert_eq!(
            reader.schema().field(0).extension_type_name(),
            Some("arrow.parquet.variant")
        );
        let batches = reader.build()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(batches.len(), 1);

        // The invalid and empty lines are dropped, and shredding does not change the values.
        let collection = variant_get(
            batches[0].column(0),
            GetOptions::new_with_path(VariantPath::try_from("commit.collection")?)
                .with_as_type(Some(Arc::new(Field::new("", DataType::Utf8, true)))),
        )?;
        let collection = collection.as_string::<i32>().iter().collect::<Vec<_>>();
        assert_eq!(collection, vec![Some("post"), None]);
        Ok(())
    }
}
