// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Parallel async Parquet writer with per-row-group, per-leaf-column adaptive encoding.

use std::io::Write;
use std::io::sink;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use parking_lot::Mutex;
use parquet::arrow::ArrowSchemaConverter;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_writer::ArrowColumnChunk;
use parquet::arrow::arrow_writer::ArrowRowGroupWriterFactory;
use parquet::arrow::arrow_writer::compute_leaves;
use parquet::file::properties::EnabledStatistics;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use tokio::runtime::Handle;

use crate::compact::select_row_group_recipes;
use crate::error::Result;
use crate::error::SteelmanError;
use crate::options::ColumnRecipe;
use crate::options::FAST_DATA_PAGE_ROW_COUNT_LIMIT;
use crate::options::FAST_DATA_PAGE_SIZE_LIMIT;
use crate::options::RowGroupReport;
use crate::options::RowOrder;
use crate::options::SteelmanOptions;
use crate::options::WriteReport;
use crate::schema::SchemaPlan;
use crate::sort::sort_single_window;

/// Output bytes buffered before being moved out of the shared buffer.
const BUFFER_FLUSH_BYTES: usize = 1024 * 1000;

/// Adaptive Parquet writer supporting [`crate::CompressionProfile::Fast`],
/// [`crate::CompressionProfile::Compact`], and optional [`RowOrder::LearnedSort`].
#[derive(Debug, Clone)]
pub struct SteelmanWriter {
    options: SteelmanOptions,
}

impl SteelmanWriter {
    /// Create a new [`SteelmanWriter`] with the provided [`SteelmanOptions`].
    pub fn new(options: SteelmanOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self { options })
    }

    /// Return the writer's configured options.
    pub fn options(&self) -> &SteelmanOptions {
        &self.options
    }

    /// Write `batches` to `buf` as a single standards-compliant Parquet file in parallel on the
    /// active Tokio runtime.
    pub async fn write_to_vec(
        &self,
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
        buf: &mut Vec<u8>,
    ) -> Result<WriteReport> {
        write_parquet_async(schema, batches, &self.options, buf).await
    }
}

/// Write `batches` to `buf` as one standards-compliant Parquet file using `options`, returning a
/// [`WriteReport`] detailing total bytes written and the per-column recipes chosen for every
/// row group.
pub async fn write_parquet_async(
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
    options: &SteelmanOptions,
    buf: &mut Vec<u8>,
) -> Result<WriteReport> {
    options.validate()?;

    let file_props = build_file_writer_properties(options)?;
    let output = SharedBuffer::default();
    let (mut file_writer, _base_factory) =
        ArrowWriter::try_new(output.clone(), Arc::clone(&schema), Some(file_props))?
            .into_serialized_writer()?;
    let schema_plan = Arc::new(SchemaPlan::try_new(&schema, file_writer.schema_descr())?);

    let row_group_windows = split_row_groups(batches, options.max_row_group_row_count);
    let mut parts = Vec::new();
    let mut reports = Vec::with_capacity(row_group_windows.len());

    for (row_group_index, window) in row_group_windows.into_iter().enumerate() {
        let (rg_batches, sort_columns) = match options.row_order {
            RowOrder::Preserve => (window, Vec::new()),
            RowOrder::LearnedSort => sort_single_window(&schema, &window)?,
        };
        let num_rows: usize = rg_batches.iter().map(RecordBatch::num_rows).sum();
        if num_rows == 0 {
            continue;
        }

        let recipes = select_row_group_recipes(&schema_plan, &rg_batches, options).await?;
        let rg_props = build_row_group_writer_properties(&recipes, options);
        let chunks = encode_row_group_parallel(
            Arc::clone(&schema),
            Arc::clone(&schema_plan),
            Arc::new(rg_batches),
            rg_props,
            row_group_index,
        )
        .await?;

        let mut column_compressed_bytes = Vec::with_capacity(chunks.len());
        let mut row_group_writer = file_writer.next_row_group()?;
        for chunk in chunks {
            let compressed = u64::try_from(chunk.close().metadata.compressed_size()).unwrap_or(0);
            column_compressed_bytes.push(compressed);
            chunk.append_to_row_group(&mut row_group_writer)?;
            output.flush_into(&mut parts, BUFFER_FLUSH_BYTES);
        }
        row_group_writer.close()?;

        reports.push(RowGroupReport {
            row_group_index,
            num_rows,
            sort_columns,
            column_recipes: recipes,
            column_compressed_bytes,
        });
    }

    file_writer.close()?;
    output.flush_into(&mut parts, 0);

    let bytes_written: usize = parts.iter().map(Vec::len).sum();
    buf.reserve_exact(bytes_written);
    for part in parts {
        buf.extend_from_slice(&part);
    }

    Ok(WriteReport {
        bytes_written,
        row_groups: reports,
    })
}

async fn encode_row_group_parallel(
    schema: Arc<Schema>,
    schema_plan: Arc<SchemaPlan>,
    batches: Arc<Vec<RecordBatch>>,
    rg_props: Arc<WriterProperties>,
    row_group_index: usize,
) -> Result<Vec<ArrowColumnChunk>> {
    let num_fields = schema_plan.top_level_fields.len();
    if num_fields == 0 {
        return Ok(Vec::new());
    }

    // Bound concurrent tasks to the Tokio worker count and work-steal top-level fields one at a
    // time inside each worker so peak compressor memory (e.g. ZSTD(9) on 1,000+-column tables
    // like statpopgen) stays proportional to worker count with zero straggler imbalance.
    let num_workers = Handle::current().metrics().num_workers().max(1);
    let max_tasks = num_workers.min(num_fields).max(1);
    let next_field = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(max_tasks);
    for _ in 0..max_tasks {
        let schema = Arc::clone(&schema);
        let batches = Arc::clone(&batches);
        let rg_props = Arc::clone(&rg_props);
        let next_field = Arc::clone(&next_field);

        handles.push(tokio::spawn(async move {
            let mut worker_chunks = Vec::new();
            loop {
                let field_index = next_field.fetch_add(1, Ordering::Relaxed);
                if field_index >= num_fields {
                    break;
                }
                let field = Arc::clone(&schema.fields()[field_index]);
                let single_schema = Arc::new(Schema::new(vec![Arc::clone(&field)]));
                let parquet_schema = ArrowSchemaConverter::new().convert(&single_schema)?;
                let temp_file = SerializedFileWriter::new(
                    sink(),
                    parquet_schema.root_schema_ptr(),
                    Arc::clone(&rg_props),
                )?;
                let factory =
                    ArrowRowGroupWriterFactory::try_new(&temp_file, Arc::clone(&single_schema))?;
                let mut writers = factory.create_column_writers(row_group_index)?;

                for batch in batches.iter() {
                    let leaves = compute_leaves(field.as_ref(), batch.column(field_index))?;
                    for (writer, leaf) in writers.iter_mut().zip(leaves.iter()) {
                        writer.write(leaf)?;
                    }
                }
                let mut field_chunks = Vec::with_capacity(writers.len());
                for writer in writers {
                    field_chunks.push(writer.close()?);
                }
                worker_chunks.push((field_index, field_chunks));
            }
            Result::Ok(worker_chunks)
        }));
    }

    let mut ordered: Vec<Option<Vec<ArrowColumnChunk>>> = (0..num_fields).map(|_| None).collect();
    for handle in handles {
        let worker_chunks = handle.await.map_err(SteelmanError::TaskJoin)??;
        for (field_index, field_chunks) in worker_chunks {
            ordered[field_index] = Some(field_chunks);
        }
    }

    let mut chunks = Vec::with_capacity(schema_plan.leaves.len());
    for field_chunks in ordered.into_iter().flatten() {
        chunks.extend(field_chunks);
    }
    Ok(chunks)
}

fn build_file_writer_properties(options: &SteelmanOptions) -> Result<WriterProperties> {
    let default_compression = options.active_zstd_compression()?;
    let mut builder = WriterProperties::builder()
        .set_writer_version(options.writer_version)
        .set_compression(default_compression)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_statistics_truncate_length(options.statistics_truncate_length)
        .set_column_index_truncate_length(options.column_index_truncate_length)
        .set_data_page_row_count_limit(FAST_DATA_PAGE_ROW_COUNT_LIMIT)
        .set_data_page_size_limit(FAST_DATA_PAGE_SIZE_LIMIT)
        .set_max_row_group_row_count(Some(options.max_row_group_row_count));

    if let Some(kv) = &options.key_value_metadata {
        builder = builder.set_key_value_metadata(Some(kv.clone()));
    }

    Ok(builder.build())
}

fn build_row_group_writer_properties(
    recipes: &[ColumnRecipe],
    options: &SteelmanOptions,
) -> Arc<WriterProperties> {
    let mut builder = WriterProperties::builder()
        .set_writer_version(options.writer_version)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_statistics_truncate_length(options.statistics_truncate_length)
        .set_column_index_truncate_length(options.column_index_truncate_length)
        .set_max_row_group_row_count(Some(options.max_row_group_row_count));

    for recipe in recipes {
        let path = recipe.column_path.clone();
        builder = builder
            .set_column_dictionary_enabled(path.clone(), recipe.dictionary_enabled)
            .set_column_dictionary_page_size_limit(path.clone(), recipe.dictionary_page_size_limit)
            .set_column_encoding(path.clone(), recipe.encoding)
            .set_column_compression(path.clone(), recipe.compression)
            .set_column_data_page_row_count_limit(path.clone(), recipe.data_page_row_count_limit)
            .set_column_data_page_size_limit(path.clone(), recipe.data_page_size_limit)
            .set_column_statistics_enabled(path, recipe.statistics_enabled);
    }

    Arc::new(builder.build())
}

fn split_row_groups(batches: Vec<RecordBatch>, max_rows: usize) -> Vec<Vec<RecordBatch>> {
    let mut groups = Vec::new();
    let mut current = Vec::new();
    let mut current_rows = 0usize;

    for mut batch in batches {
        while batch.num_rows() > 0 {
            let take = (max_rows - current_rows).min(batch.num_rows());
            current.push(batch.slice(0, take));
            current_rows += take;
            batch = batch.slice(take, batch.num_rows() - take);
            if current_rows >= max_rows {
                groups.push(std::mem::take(&mut current));
                current_rows = 0;
            }
        }
    }

    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

/// Shared output buffer moved into `parts` incrementally so no single buffer grows unboundedly.
#[derive(Clone, Default)]
struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

impl SharedBuffer {
    fn flush_into(&self, parts: &mut Vec<Vec<u8>>, min_bytes: usize) {
        let mut buffer = self.0.lock();
        if buffer.len() > min_bytes {
            let capacity = buffer.capacity();
            parts.push(std::mem::replace(
                &mut *buffer,
                Vec::with_capacity(capacity),
            ));
        }
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
