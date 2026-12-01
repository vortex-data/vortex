// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use futures::poll;
use rstest::rstest;
use tokio::sync::Semaphore;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::field_path;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::IoBuf;
use vortex_io::VortexWrite;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::buffered::BufferedStrategy;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::table::TableStrategy;

use super::SESSION;
use crate::MAGIC_BYTES;
use crate::WriteOptionsSessionExt;
use crate::WriteStrategyBuilder;

#[tokio::test]
async fn byte_counts_belong_to_the_writer() -> VortexResult<()> {
    let array = StructArray::from_fields(&[
        ("a", buffer![1u32, 2, 3, 4].into_array()),
        ("b", buffer![5u32, 6, 7, 8].into_array()),
    ])?
    .into_array();
    let leaf: Arc<dyn LayoutStrategy> = Arc::new(BufferedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        16,
    ));
    let strategy: Arc<dyn LayoutStrategy> = Arc::new(
        TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), Arc::clone(&leaf))
            .with_field_writer(field_path!(b), leaf),
    );
    let open = || {
        SESSION
            .write_options()
            .with_strategy(Arc::clone(&strategy))
            .writer(Vec::<u8>::new(), array.dtype().clone())
    };
    let mut first = open();
    let mut second = open();

    for _ in 0..3 {
        first.push(array.clone()).await?;
    }
    // Each leaf holds two 16-byte chunks. Segments queued for output also count.
    assert!(first.buffered_bytes() >= 64);
    assert!(first.bytes_written() > 0);
    // The write task of the second writer wrote only the magic bytes.
    assert!(second.estimated_size() <= MAGIC_BYTES.len() as u64);

    second.push(array).await?;
    assert!(second.estimated_size() > 0);
    second.finish().await?;
    first.finish().await?;
    Ok(())
}

fn random_values(index: usize) -> impl FnMut() -> u64 {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

const BATCH_ROWS: usize = 8192;
const CATEGORIES: [&str; 8] = [
    "electronics",
    "books",
    "garden",
    "toys",
    "groceries",
    "clothing",
    "sports",
    "automotive",
];

/// A batch of a compressible table with integer, float and string columns.
fn mixed_batch(index: usize) -> VortexResult<ArrayRef> {
    let mut next = random_values(index);

    let start = (index * BATCH_ROWS) as i64;
    let ids = PrimitiveArray::from_iter(start..start + BATCH_ROWS as i64);
    let quantities = PrimitiveArray::from_iter((0..BATCH_ROWS).map(|_| (next() % 100) as i32));
    let prices =
        PrimitiveArray::from_iter((0..BATCH_ROWS).map(|_| (next() % 10_000) as f64 / 100.0));
    let categories = VarBinViewArray::from_iter_str(
        (0..BATCH_ROWS).map(|_| CATEGORIES[(next() % CATEGORIES.len() as u64) as usize]),
    );

    Ok(StructArray::from_fields(&[
        ("id", ids.into_array()),
        ("quantity", quantities.into_array()),
        ("price", prices.into_array()),
        ("category", categories.into_array()),
    ])?
    .into_array())
}

#[tokio::test]
async fn estimate_stays_stable_and_finishes_at_file_size() -> VortexResult<()> {
    let strategy = WriteStrategyBuilder::from_session(&SESSION)
        .with_data_block_target_bytes(Some(64 << 10))
        .build();
    let first = mixed_batch(0)?;
    let mut writer = SESSION
        .write_options()
        .with_strategy(strategy)
        .writer(ByteBufferMut::empty(), first.dtype().clone());
    let backpressure = writer.backpressure().clone();
    writer.push(first).await?;
    let mut largest = 0;
    for index in 1..16 {
        writer.push(mixed_batch(index)?).await?;
        // The first compression sample replaces the initial uncompressed estimate.
        if backpressure.compression_ratio() < 1.0 {
            let estimate = writer.estimated_size();
            assert!(10 * estimate >= 9 * largest, "{estimate} after {largest}");
            largest = largest.max(estimate);
        }
    }

    assert!(largest > 0, "expected a compression sample");
    let estimate = writer.estimated_size();
    let (summary, buf) = writer.finish().await?;
    let size = summary.size();
    assert!(
        estimate.abs_diff(size) <= size / 5,
        "estimate {estimate}, size {size}"
    );
    assert_eq!(backpressure.pending_bytes(), 0);
    assert_eq!(backpressure.buffered_bytes(), 0);
    assert_eq!(backpressure.estimated_size(), buf.len() as u64);
    Ok(())
}

/// A batch of a table with a sequence column and two dictionary columns, in the default
/// batch size of the Iceberg writer.
fn dictionary_batch(index: usize) -> VortexResult<ArrayRef> {
    const ROWS: usize = 2048;

    let start = index * ROWS;
    let rows = start..start + ROWS;
    let ids = PrimitiveArray::from_iter(rows.clone().map(|row| row as i64));
    let categories = PrimitiveArray::from_iter(rows.clone().map(|row| (row % 16) as i32));
    let data = VarBinArray::from_iter(
        rows.map(|row| Some(format!("value-{}", row % 1000))),
        DType::Utf8(Nullability::Nullable),
    );

    Ok(StructArray::from_fields(&[
        ("id", ids.into_array()),
        ("category", categories.into_array()),
        ("data", data.into_array()),
    ])?
    .into_array())
}

/// Random floats and a constant string column.
fn constant_column_batch(index: usize) -> VortexResult<ArrayRef> {
    let mut next = random_values(index);

    let padding = "x".repeat(100);
    let values = PrimitiveArray::from_iter(
        (0..BATCH_ROWS).map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64),
    );
    let paddings = VarBinViewArray::from_iter_str((0..BATCH_ROWS).map(|_| padding.as_str()));

    Ok(StructArray::from_fields(&[
        ("value", values.into_array()),
        ("padding", paddings.into_array()),
    ])?
    .into_array())
}

#[rstest]
#[case::dictionary_codes(dictionary_batch, 64)]
#[case::constant_before_first_block(constant_column_batch, 8)]
#[case::constant_after_first_block(constant_column_batch, 24)]
#[tokio::test]
async fn estimated_size_tracks_compressed_output(
    #[case] batch: fn(usize) -> VortexResult<ArrayRef>,
    #[case] batches: usize,
) -> VortexResult<()> {
    let first = batch(0)?;
    let mut writer = SESSION
        .write_options()
        .writer(ByteBufferMut::empty(), first.dtype().clone());
    writer.push(first).await?;
    for index in 1..batches {
        writer.push(batch(index)?).await?;
    }

    let estimate = writer.estimated_size();
    let size = writer.finish().await?.0.size();
    assert!(
        estimate.abs_diff(size) <= size / 5,
        "estimate {estimate}, size {size}"
    );
    Ok(())
}

struct GatedWrite(Arc<Semaphore>);

impl VortexWrite for GatedWrite {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        self.0.acquire().await.map_err(io::Error::other)?.forget();
        Ok(buffer)
    }

    async fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn shutdown(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn slow_sink_backpressures_pushes_and_limit_one_completes() -> VortexResult<()> {
    let chunk = buffer![1u32, 2, 3, 4].into_array();
    let budget = Backpressure::with_limit(1);
    // One permit lets the magic bytes through; the first segment then waits in the sink.
    let permits = Arc::new(Semaphore::new(1));
    let mut writer = SESSION
        .write_options()
        .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
            FlatLayoutStrategy::default(),
        )))
        .with_backpressure(budget.clone())
        .writer(GatedWrite(Arc::clone(&permits)), chunk.dtype().clone());

    writer.push(chunk.clone()).await?;
    tokio::time::timeout(Duration::from_secs(5), async {
        while budget.in_progress_bytes() == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| vortex_err!("segment did not count as in progress"))?;

    let mut ready = pin!(writer.ready());
    assert!(poll!(ready.as_mut()).is_pending());
    {
        let mut second = pin!(writer.push(chunk));
        assert!(poll!(second.as_mut()).is_pending());
        permits.add_permits(Semaphore::MAX_PERMITS / 2);
        second.await?;
    }
    let (summary, _) = tokio::time::timeout(Duration::from_secs(5), writer.finish())
        .await
        .map_err(|_| vortex_err!("finish hung while a ready future was live"))??;
    assert!(poll!(ready.as_mut()).is_ready());
    assert_eq!(summary.row_count(), 8);
    assert_eq!(budget.in_progress_bytes(), 0);

    // Buffered dictionary segments waiting for EOF must not deadlock under a 1-byte limit.
    let dict = ChunkedArray::from_iter([dictionary_batch(0)?, dictionary_batch(1)?]).into_array();
    let mut buf = ByteBufferMut::empty();
    tokio::time::timeout(
        Duration::from_secs(10),
        SESSION
            .write_options()
            .with_strategy(
                WriteStrategyBuilder::from_session(&SESSION)
                    .with_data_block_target_bytes(Some(1))
                    .build(),
            )
            .with_backpressure(Backpressure::with_limit(1))
            .write(&mut buf, dict.to_array_stream()),
    )
    .await
    .map_err(|_| vortex_err!("dictionary write deadlocked under 1-byte limit"))??;
    Ok(())
}
