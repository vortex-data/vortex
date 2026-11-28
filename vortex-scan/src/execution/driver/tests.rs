// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use parking_lot::Mutex;
use rstest::rstest;
use tokio::sync::Notify;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_expr::checked_add;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::lit;
use vortex_expr::root;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use super::ChunkBudget;
use super::ScanDriver;
use crate::execution::SegmentLocation;
use crate::execution::cache::ScanCache;
use crate::execution::chunk::FILTERED_ROWS_PER_CHUNK;
use crate::execution::chunk::MAX_ROWS_PER_CHUNK;
use crate::execution::pipeline::synthetic::RowSource;
use crate::execution::pipeline::synthetic::SyntheticPlan;
use crate::execution::pipeline::synthetic::empty_segment;
use crate::execution::pipeline::synthetic::row_dtype;
use crate::plan::LazyPlanRef;
use crate::plan::PlanRef;
use crate::prepare::ScanBuilder;
use crate::source::ScanInput;
use crate::source::SegmentFuture;
use crate::source::SegmentId;
use crate::source::SegmentSource;
use crate::test::struct_plan;

struct NoSegments;

impl SegmentSource for NoSegments {
    fn request(&self, _id: SegmentId) -> SegmentFuture {
        Box::pin(async { vortex_bail!("an in-memory source must not request bytes") })
    }
}

fn builder() -> ScanBuilder {
    let plan = RowSource::plan(20, vec![4, 7, 9], None, false);
    ScanBuilder::new(
        VortexSession::empty().with_tokio(),
        ScanInput {
            dtype: plan.dtype().clone(),
            root: LazyPlanRef::ready(plan),
            locations: Arc::new([]),
            segments: Arc::new(NoSegments),
            cache: Some(ScanCache::default()),
        },
    )
}

fn driver() -> ScanDriver {
    let session = VortexSession::empty().with_tokio();
    ScanDriver::new(session.handle(), 2, true)
}

#[tokio::test]
async fn in_memory_source_uses_preparation_filter_projection_and_driver() -> VortexResult<()> {
    let builder = builder();
    let dtype = builder.dtype().clone();
    let builder = builder
        .with_some_filter(Some(gt(root(), lit(10_u64)).bind(&dtype)?))
        .with_projection(checked_add(root(), lit(100_u64)).bind(&dtype)?);
    let batches: Vec<ArrayRef> = driver().run(builder).try_collect().await?;
    let actual = ChunkedArray::try_new(batches, dtype)?.into_array();
    assert_arrays_eq!(
        actual,
        Buffer::from_iter(111_u64..120).into_array(),
        &mut VortexSession::empty().create_execution_ctx()
    );
    Ok(())
}

/// Per-batch output mapping must run on the driver's tasks: on the thread
/// polling the stream it is serialised, which is what slowed the decompress benchmark down.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prepared_batches_are_mapped_off_the_polling_thread(
    #[values(0, 2)] concurrency: usize,
) -> VortexResult<()> {
    let polling = thread::current().id();
    let mapped_on = Arc::new(Mutex::new(Vec::new()));
    let map_fn = {
        let mapped_on = Arc::clone(&mapped_on);
        move |batch: ArrayRef| {
            mapped_on.lock().push(thread::current().id());
            Ok(batch)
        }
    };

    let builder = builder();
    let driver = ScanDriver::new(builder.session().handle(), concurrency, true);
    let batches: Vec<ArrayRef> = driver
        .run_prepared(builder.prepare()?, map_fn)
        .try_collect()
        .await?;

    let mapped_on = mapped_on.lock();
    assert!(!batches.is_empty());
    assert_eq!(mapped_on.len(), batches.len());
    assert!(mapped_on.iter().all(|thread| *thread != polling));
    Ok(())
}

/// The concurrency bounds the chunks in flight in total, not per worker thread.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrency_bounds_chunks_in_flight_in_total(
    #[values(1, 2)] concurrency: usize,
) -> VortexResult<()> {
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let map_fn = {
        let (active, peak) = (Arc::clone(&active), Arc::clone(&peak));
        move |batch: ArrayRef| {
            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(batch)
        }
    };

    let chunks = 4;
    let plan = RowSource::plan(
        (chunks * MAX_ROWS_PER_CHUNK) as u64,
        Vec::new(),
        None,
        false,
    );
    let builder = ScanBuilder::new(
        VortexSession::empty().with_tokio(),
        ScanInput {
            dtype: plan.dtype().clone(),
            root: LazyPlanRef::ready(plan),
            locations: Arc::new([]),
            segments: Arc::new(NoSegments),
            cache: None,
        },
    );
    let driver = ScanDriver::new(builder.session().handle(), concurrency, true);
    let batches: Vec<ArrayRef> = driver
        .run_prepared(builder.prepare()?, map_fn)
        .try_collect()
        .await?;

    assert_eq!(batches.len(), chunks);
    assert!(peak.load(Ordering::SeqCst) <= concurrency);
    Ok(())
}

fn chunked_builder(chunks: usize) -> ScanBuilder {
    let plan = RowSource::plan(
        (chunks * MAX_ROWS_PER_CHUNK) as u64,
        Vec::new(),
        None,
        false,
    );
    ScanBuilder::new(
        VortexSession::empty().with_tokio(),
        ScanInput {
            dtype: plan.dtype().clone(),
            root: LazyPlanRef::ready(plan),
            locations: Arc::new([]),
            segments: Arc::new(NoSegments),
            cache: None,
        },
    )
}

/// Drivers sharing a budget run at most its chunks plus one of their own each, all together.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn shared_budget_bounds_chunks_in_flight_across_drivers() -> VortexResult<()> {
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let map_fn = {
        let (active, peak) = (Arc::clone(&active), Arc::clone(&peak));
        move |batch: ArrayRef| {
            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(batch)
        }
    };

    let (budget, drivers, chunks) = (ChunkBudget::new(1), 2, 4);
    let scans = (0..drivers).map(|_| {
        let builder = chunked_builder(chunks);
        let driver = ScanDriver::with_budget(builder.session().handle(), budget.clone(), true);
        let map_fn = map_fn.clone();
        async move {
            driver
                .run_prepared(builder.prepare()?, map_fn)
                .try_collect::<Vec<_>>()
                .await
        }
    });
    let batches = futures::future::try_join_all(scans).await?;

    assert!(batches.iter().all(|batches| batches.len() == chunks));
    assert!(peak.load(Ordering::SeqCst) <= 1 + drivers);
    Ok(())
}

/// A scan whose output nobody reads keeps its share of the budget, but the others still finish
/// on slots of their own.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_budget_lets_scans_finish_while_another_stalls(
    #[values(false, true)] ordered: bool,
) -> VortexResult<()> {
    let budget = ChunkBudget::new(1);
    let stalled_builder = chunked_builder(8);
    let mut stalled =
        ScanDriver::with_budget(stalled_builder.session().handle(), budget.clone(), ordered)
            .run_prepared(stalled_builder.prepare()?, Ok);
    stalled.next().await.transpose()?;

    let builder = chunked_builder(4);
    let driver = ScanDriver::with_budget(builder.session().handle(), budget, ordered);
    let batches = tokio::time::timeout(
        Duration::from_secs(10),
        driver
            .run_prepared(builder.prepare()?, Ok)
            .try_collect::<Vec<_>>(),
    )
    .await
    .map_err(|_| vortex_err!("the scan waited on the stalled one"))??;

    assert_eq!(batches.len(), 4);
    drop(stalled);
    Ok(())
}

#[derive(Default)]
struct Gate {
    open: AtomicBool,
    notify: Notify,
}

#[derive(Clone, Default)]
struct GatedSegments(Arc<Gate>);

impl GatedSegments {
    fn release(&self) {
        self.0.open.store(true, Ordering::SeqCst);
        self.0.notify.notify_waiters();
    }
}

impl SegmentSource for GatedSegments {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        assert_eq!(id, SegmentId::from(0));
        let gate = Arc::clone(&self.0);
        async move {
            loop {
                let notified = gate.notify.notified();
                if gate.open.load(Ordering::SeqCst) {
                    return Ok(empty_segment());
                }
                notified.await;
            }
        }
        .boxed()
    }
}

fn gated_locations() -> Arc<[SegmentLocation]> {
    Arc::new([SegmentLocation {
        offset: 0,
        length: 0,
        alignment: Alignment::new(1),
    }])
}

fn gated_row_plan(row_count: u64) -> PlanRef {
    SyntheticPlan::new(
        row_dtype(),
        row_count,
        Vec::new(),
        move |rows, mask, compiler| {
            let segment = (rows.start < MAX_ROWS_PER_CHUNK as u64).then_some(SegmentId::from(0));
            let inner = RowSource::plan(row_count, Vec::new(), segment, false);
            compiler.compile(&inner, rows, mask)
        },
    )
    .into_plan()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_driver_streams_prefixes_in_row_order() -> VortexResult<()> {
    let chunks = 6;
    let concurrency = 2;
    let gate = GatedSegments::default();
    let plan = gated_row_plan((chunks * MAX_ROWS_PER_CHUNK) as u64);
    let builder = ScanBuilder::new(
        VortexSession::empty().with_tokio(),
        ScanInput {
            dtype: plan.dtype().clone(),
            root: LazyPlanRef::ready(plan),
            locations: gated_locations(),
            segments: Arc::new(gate.clone()),
            cache: None,
        },
    );

    let mapped = Arc::new(AtomicUsize::new(0));
    let map_fn = {
        let mapped = Arc::clone(&mapped);
        let gate = gate.clone();
        move |batch: ArrayRef| {
            // Chunk 0 is blocked on `SegmentId::from(0)`, so chunk 1 maps first and releases it.
            if mapped.fetch_add(1, Ordering::SeqCst) == 0 {
                gate.release();
            }
            Ok(batch)
        }
    };

    let dtype = builder.dtype().clone();
    let driver = ScanDriver::new(builder.session().handle(), concurrency, true);
    let mut stream = driver.run_prepared(builder.prepare()?, map_fn);

    let first = stream
        .next()
        .await
        .ok_or_else(|| vortex_err!("expected first batch"))??;
    assert_eq!(mapped.load(Ordering::SeqCst), concurrency);
    assert_arrays_eq!(
        first,
        Buffer::from_iter(0_u64..MAX_ROWS_PER_CHUNK as u64).into_array(),
        &mut VortexSession::empty().create_execution_ctx()
    );

    let mut all = vec![first];
    all.extend(stream.try_collect::<Vec<_>>().await?);
    let actual = ChunkedArray::try_new(all, dtype)?.into_array();
    assert_arrays_eq!(
        actual,
        Buffer::from_iter(0_u64..(chunks * MAX_ROWS_PER_CHUNK) as u64).into_array(),
        &mut VortexSession::empty().create_execution_ctx()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_driver_sorts_morsels_within_a_chunk() -> VortexResult<()> {
    let rows = FILTERED_ROWS_PER_CHUNK;
    let gate = GatedSegments::default();
    let keep = RowSource::plan(rows as u64, Vec::new(), None, false);
    let values = gated_row_plan(rows as u64);
    let dtype = DType::Struct(
        StructFields::from_iter([("keep", row_dtype()), ("values", row_dtype())]),
        Nullability::NonNullable,
    );
    let plan = struct_plan(rows as u64, dtype.clone(), vec![keep, values]);
    let session = VortexSession::empty().with_tokio();
    let builder = ScanBuilder::new(
        session.clone(),
        ScanInput {
            dtype: dtype.clone(),
            root: LazyPlanRef::ready(plan),
            locations: gated_locations(),
            segments: Arc::new(gate.clone()),
            cache: None,
        },
    )
    .with_some_filter(Some(gt(get_item("keep", root()), lit(0_u64)).bind(&dtype)?))
    .with_projection(get_item("values", root()).bind(&dtype)?);

    let seen = Arc::new(AtomicUsize::new(0));
    let map_fn = {
        let seen = Arc::clone(&seen);
        move |batch: ArrayRef| {
            // Morsel 1 (`65_537..131_072`) has no gated segment, so it maps first and unblocks morsel 0.
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                gate.release();
            }
            Ok(batch)
        }
    };

    let batches: Vec<ArrayRef> = ScanDriver::new(session.handle(), 2, true)
        .run_prepared(builder.prepare()?, map_fn)
        .try_collect()
        .await?;
    assert_eq!(batches.len(), 2);
    let actual = ChunkedArray::try_new(batches, row_dtype())?.into_array();
    assert_arrays_eq!(
        actual,
        Buffer::from_iter(1_u64..rows as u64).into_array(),
        &mut VortexSession::empty().create_execution_ctx()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_driver_stops_after_first_error() -> VortexResult<()> {
    let builder = chunked_builder(3);
    let driver = ScanDriver::new(builder.session().handle(), 2, true);
    let mut stream = driver.run_prepared(builder.prepare()?, |batch| {
        let prim = batch
            .clone()
            .execute::<PrimitiveArray>(&mut VortexSession::empty().create_execution_ctx())?;
        if prim.as_slice::<u64>()[0] == MAX_ROWS_PER_CHUNK as u64 {
            vortex_bail!("chunk 1 failed");
        }
        Ok(batch)
    });

    let first = stream
        .next()
        .await
        .ok_or_else(|| vortex_err!("expected chunk 0"))??;
    assert_arrays_eq!(
        first,
        Buffer::from_iter(0_u64..MAX_ROWS_PER_CHUNK as u64).into_array(),
        &mut VortexSession::empty().create_execution_ctx()
    );

    let err = stream
        .next()
        .await
        .ok_or_else(|| vortex_err!("expected chunk 1 error"))?
        .expect_err("chunk 1 must fail");
    assert!(err.to_string().contains("chunk 1 failed"));
    assert!(stream.next().await.is_none());
    Ok(())
}
