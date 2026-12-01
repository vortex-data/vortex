// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::poll_fn;
use std::sync::Arc;
use std::sync::LazyLock;
use std::task::Poll;
use std::thread;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::Field;
use futures::StreamExt;
use futures::TryStreamExt;
use parking_lot::Mutex;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_arrow::record_batch_fn;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_expr::Expression;
use vortex_expr::col;
use vortex_expr::root;
use vortex_io::runtime::IoStream;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::RuntimeSession;
use vortex_layout::scan::v2::ScanBuilder;
use vortex_layout::session::LayoutSession;
use vortex_scan::DataSourceScan;
use vortex_scan::PlanScan;
use vortex_session::VortexSession;

use super::ScanRunner;
use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::WriteOptionsSessionExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    crate::enable_all_registered_array_encodings(&session);
    session
});

async fn file() -> VortexResult<VortexFile> {
    let chunks = 8;
    let numbers = ChunkedArray::from_iter(
        (0..chunks).map(|chunk| buffer![chunk, chunk + 1, chunk + 2, chunk + 3].into_array()),
    )
    .into_array();
    let strings = ChunkedArray::from_iter(
        (0..chunks).map(|_| VarBinArray::from(vec!["a", "bb", "ccc", "dddd"]).into_array()),
    )
    .into_array();
    let array = StructArray::from_fields(&[("numbers", numbers), ("strings", strings)])?;
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.into_array().to_array_stream())
        .await?;
    SESSION.open_options().open_buffer(buf)
}

fn driver() -> ScanRunner {
    ScanRunner::new(TokioRuntime::current(), 2, true)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn record_batches_match_arrays() -> VortexResult<()> {
    let file = file().await?;
    let scan = || ScanBuilder::new(SESSION.clone(), file.scan_file());
    let schema = Arc::new(SESSION.arrow().to_arrow_schema(scan().dtype())?);
    let field = Field::new_struct("", schema.fields().clone(), false);

    let arrays: Vec<ArrayRef> = driver().run(scan()).try_collect().await?;
    let mut ctx = SESSION.create_execution_ctx();
    let expected = arrays
        .into_iter()
        .map(|array| {
            let arrow = array.execute_arrow(Some(&field), &mut ctx)?;
            Ok(RecordBatch::from(arrow.as_struct().clone()))
        })
        .collect::<VortexResult<Vec<_>>>()?;

    let derived: Vec<RecordBatch> = driver()
        .run_mapped(scan(), record_batch_fn(&SESSION, scan().dtype(), None)?)
        .try_collect()
        .await?;
    let given: Vec<RecordBatch> = driver()
        .run_mapped(
            scan(),
            record_batch_fn(&SESSION, scan().dtype(), Some(schema))?,
        )
        .try_collect()
        .await?;

    assert_eq!(derived, expected);
    assert_eq!(given, expected);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_reads_fieldless_nullable_struct() -> VortexResult<()> {
    let n = 10;
    for validity in [
        Validity::AllValid,
        Validity::from_iter((0..n).map(|i| i % 3 != 0)),
    ] {
        let empty = StructArray::try_new_with_dtype(vec![], StructFields::empty(), n, validity)?
            .into_array();
        let id = PrimitiveArray::from_iter(0..n as u64).into_array();
        let table = StructArray::from_fields(&[("id", id), ("c", empty.clone())])?.into_array();

        let mut buf = ByteBufferMut::empty();
        SESSION
            .write_options()
            .write(&mut buf, table.to_array_stream())
            .await?;
        let file = SESSION.open_options().open_buffer(buf)?;

        let run = |projection: Expression| {
            let file = file.clone();
            async move {
                let scan = ScanBuilder::new(SESSION.clone(), file.scan_file())
                    .with_projection(projection.bind(file.dtype())?.optimize_recursive()?);
                let dtype = scan.dtype().clone();
                ArrayStreamAdapter::new(dtype, driver().run(scan))
                    .read_all()
                    .await
            }
        };

        let mut ctx = SESSION.create_execution_ctx();
        let projected = run(col("c")).await?;
        assert_eq!(projected.len(), n);
        assert_arrays_eq!(projected, empty, &mut ctx);

        let full = run(root()).await?;
        assert_arrays_eq!(full, table, &mut ctx);
    }
    Ok(())
}

/// Physical reads of a V2 scan over a file whose segments coalesce.
mod parity {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use futures::FutureExt;
    use futures::TryStreamExt;
    use futures::future::BoxFuture;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::dtype::Nullability;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::VortexResult;
    use vortex_expr::Expression;
    use vortex_expr::col;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_expr::pack;
    use vortex_expr::root;
    use vortex_io::CoalesceConfig;
    use vortex_io::VortexReadAt;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_layout::scan::v2::ScanBuilder;

    use super::SESSION;
    use super::ScanRunner;
    use crate::OpenOptionsSessionExt;
    use crate::WriteOptionsSessionExt;

    /// An in-memory file with storage latency, coalescing, and a read counter.
    #[derive(Clone)]
    struct CountingReadAt {
        bytes: ByteBuffer,
        reads: Arc<AtomicU64>,
        read_bytes: Arc<AtomicU64>,
    }

    impl VortexReadAt for CountingReadAt {
        fn coalesce_config(&self) -> Option<CoalesceConfig> {
            Some(CoalesceConfig::new(64 << 10, 1 << 20))
        }

        fn concurrency(&self) -> usize {
            4
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            self.bytes.size()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.read_bytes.fetch_add(length as u64, Ordering::Relaxed);
            let read = self.bytes.read_at(offset, length, alignment);
            async move {
                tokio::time::sleep(Duration::from_millis(1)).await;
                read.await
            }
            .boxed()
        }
    }

    async fn file_bytes() -> VortexResult<ByteBuffer> {
        let mut rng = StdRng::seed_from_u64(7);
        let column = |rng: &mut StdRng| {
            ChunkedArray::from_iter((0..16).map(|_| {
                PrimitiveArray::from_iter((0..16_384).map(|_| rng.random::<i64>())).into_array()
            }))
            .into_array()
        };
        let array = StructArray::from_fields(&[
            ("a", column(&mut rng)),
            ("b", column(&mut rng)),
            ("c", column(&mut rng)),
            ("d", column(&mut rng)),
        ])?;
        let mut buf = ByteBufferMut::empty();
        SESSION
            .write_options()
            .write(&mut buf, array.into_array().to_array_stream())
            .await?;
        Ok(buf.freeze())
    }

    /// Reads and bytes read by a V2 scan with `projection` and `filter`, after the open.
    async fn scan_reads(
        bytes: &ByteBuffer,
        projection: Expression,
        filter: Option<Expression>,
        ordered: bool,
    ) -> VortexResult<(u64, u64, usize)> {
        let reader = CountingReadAt {
            bytes: bytes.clone(),
            reads: Arc::default(),
            read_bytes: Arc::default(),
        };
        let file = SESSION.open_options().open_read(reader.clone()).await?;
        let scan_file = file.scan_file();
        // The scheduler coalesces the file's reads itself, not a segment source behind it.
        assert!(scan_file.source.object.coalesce.is_some());
        reader.reads.store(0, Ordering::Relaxed);
        reader.read_bytes.store(0, Ordering::Relaxed);
        let scan = ScanBuilder::new(SESSION.clone(), scan_file)
            .with_projection(projection.bind(file.dtype())?)
            .with_some_filter(filter.map(|f| f.bind(file.dtype())).transpose()?);
        let arrays: Vec<ArrayRef> = ScanRunner::new(TokioRuntime::current(), 2, ordered)
            .run(scan)
            .try_collect()
            .await?;
        let rows = arrays.iter().map(|a| a.len()).sum();
        Ok((
            reader.reads.load(Ordering::Relaxed),
            reader.read_bytes.load(Ordering::Relaxed),
            rows,
        ))
    }

    fn fields(names: &[&'static str]) -> Expression {
        pack(
            names.iter().map(|n| (*n, col(*n))),
            Nullability::NonNullable,
        )
    }

    /// A scan through the session's I/O scheduler issues at most the given reads for exactly the
    /// given bytes, for this file, reader and coalescing, whether two workers each read one piece
    /// of the file in order or share it by stealing.
    #[rstest]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reads_coalesce_within_bounds(
        #[values(true, false)] ordered: bool,
    ) -> VortexResult<()> {
        let bytes = file_bytes().await?;
        let cases: Vec<(Expression, Option<Expression>, u64, u64)> = vec![
            (root(), None, 8, 8_389_984),
            (fields(&["a", "b"]), None, 4, 4_194_992),
            (fields(&["a", "c"]), None, 4, 4_194_992),
            (fields(&["d"]), None, 2, 2_097_496),
            (
                fields(&["a", "b"]),
                Some(gt(col("c"), lit(0i64))),
                6,
                6_292_488,
            ),
        ];
        for (projection, filter, max_reads, expected_bytes) in cases {
            let (reads, read_bytes, rows) =
                scan_reads(&bytes, projection.clone(), filter.clone(), ordered).await?;
            assert!(rows > 0);
            assert_eq!(read_bytes, expected_bytes, "{projection} where {filter:?}");
            assert!(
                reads <= max_reads,
                "{projection} where {filter:?}: {reads} reads, more than {max_reads}"
            );
        }
        Ok(())
    }
}

/// Several streams of one opened scan balance a single file by stealing: each row is returned
/// once, and more than one stream returns rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streams_of_one_file_share_its_work() -> VortexResult<()> {
    const CHUNKS: u64 = 64;
    const CHUNK_ROWS: u64 = 16_384;
    const STREAMS: usize = 4;
    let ids = ChunkedArray::from_iter((0..CHUNKS).map(|chunk| {
        PrimitiveArray::from_iter(chunk * CHUNK_ROWS..(chunk + 1) * CHUNK_ROWS).into_array()
    }))
    .into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(
            &mut buf,
            StructArray::from_fields(&[("id", ids)])?
                .into_array()
                .to_array_stream(),
        )
        .await?;
    let file = SESSION.open_options().open_buffer(buf)?;
    let scan = ScanBuilder::new(SESSION.clone(), file.scan_file())
        .with_projection(col("id").bind(file.dtype())?)
        .prepare()?;
    let scheduler = Arc::clone(scan.scheduler());
    let exec = Box::new(PlanScan::prepared(scan)?).open()?;
    let mut streams: Vec<_> = (0..STREAMS)
        .map(|_| {
            IoStream::new(
                exec.stream(),
                Arc::clone(&scheduler),
                TokioRuntime::current(),
            )
        })
        .collect();

    // Polled in turn on this task, so no stream runs ahead of the others for lack of a thread.
    let mut rows = vec![Vec::new(); STREAMS];
    let mut live = [true; STREAMS];
    while live.iter().any(|live| *live) {
        for (index, stream) in streams.iter_mut().enumerate() {
            if !live[index] {
                continue;
            }
            match poll_fn(|cx| Poll::Ready(stream.poll_next_unpin(cx))).await {
                Poll::Ready(Some(batch)) => {
                    let batch =
                        batch?.execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())?;
                    rows[index].extend_from_slice(batch.as_slice::<u64>());
                }
                Poll::Ready(None) => live[index] = false,
                Poll::Pending => {}
            }
        }
        tokio::task::yield_now().await;
    }

    assert!(exec.is_exhausted());
    let producing = rows.iter().filter(|rows| !rows.is_empty()).count();
    assert!(
        producing > 1,
        "rows per stream: {:?}",
        rows.iter().map(Vec::len).collect::<Vec<_>>()
    );
    let mut all: Vec<u64> = rows.into_iter().flatten().collect();
    all.sort_unstable();
    assert_eq!(all, (0..CHUNKS * CHUNK_ROWS).collect::<Vec<_>>());
    Ok(())
}

/// Per-batch mapping runs on the runner's worker tasks, not on the task polling its stream.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batches_are_mapped_off_the_polling_thread(
    #[values(true, false)] ordered: bool,
) -> VortexResult<()> {
    let file = file().await?;
    let polling = thread::current().id();
    let mapped_on = Arc::new(Mutex::new(Vec::new()));
    let map_fn = {
        let mapped_on = Arc::clone(&mapped_on);
        move |batch: ArrayRef| {
            mapped_on.lock().push(thread::current().id());
            Ok(batch)
        }
    };
    let batches: Vec<ArrayRef> = ScanRunner::new(TokioRuntime::current(), 2, ordered)
        .run_mapped(ScanBuilder::new(SESSION.clone(), file.scan_file()), map_fn)
        .try_collect()
        .await?;
    let mapped_on = mapped_on.lock();
    assert!(!batches.is_empty());
    assert_eq!(mapped_on.len(), batches.len());
    assert!(mapped_on.iter().all(|thread| *thread != polling));
    Ok(())
}

#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn map_fn_errors_end_the_stream(#[values(true, false)] ordered: bool) -> VortexResult<()> {
    let file = file().await?;
    let error = ScanRunner::new(TokioRuntime::current(), 2, ordered)
        .run_mapped(
            ScanBuilder::new(SESSION.clone(), file.scan_file()),
            |_| -> VortexResult<ArrayRef> { vortex_bail!("mapping failed") },
        )
        .try_collect::<Vec<_>>()
        .await
        .err()
        .ok_or_else(|| vortex_err!("the mapping error was lost"))?;
    assert!(error.to_string().contains("mapping failed"), "{error}");
    Ok(())
}

#[tokio::test]
async fn preparation_errors_are_the_first_item() -> VortexResult<()> {
    let file = file().await?;
    let other = DType::struct_(
        [("missing", DType::Bool(Nullability::NonNullable))],
        Nullability::NonNullable,
    );
    let scan = ScanBuilder::new(SESSION.clone(), file.scan_file())
        .with_projection(col("missing").bind(&other)?);
    let mut stream = ScanRunner::new(TokioRuntime::current(), 2, true).run(scan);
    assert!(stream.next().await.is_some_and(|item| item.is_err()));
    assert!(stream.next().await.is_none());
    Ok(())
}
