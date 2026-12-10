// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;

use futures::StreamExt;
use rstest::rstest;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::StructArray;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_expr::lt_eq;
use vortex_functions::expr::dynamic;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::row_idx::row_idx;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::layouts::zoned::writer::ZonedStrategy;
use vortex_layout::layouts::zoned::writer::default_zone_maps;
use vortex_layout::scan::metrics::ScanMetrics;
use vortex_layout::scan::metrics::ScanUsage;
use vortex_layout::scan::split_by::SplitBy;
use vortex_mask::Mask;
use vortex_metrics::DefaultMetricsRegistry;
use vortex_metrics::MetricValue;
use vortex_metrics::MetricsRegistry;
use vortex_scan::selection::Selection;
use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;

use super::SESSION;
use super::pruning_aggregate_fns;
use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::WriteOptionsSessionExt;

async fn scan_file(values: [[i32; 2]; 4]) -> VortexResult<VortexFile> {
    let chunks = values
        .into_iter()
        .map(|[a, b]| StructArray::from_fields(&[("value", buffer![a, b].into_array())]))
        .collect::<VortexResult<Vec<_>>>()?;
    let dtype = chunks[0].dtype().clone();
    let array =
        ChunkedArray::try_new(chunks.into_iter().map(IntoArray::into_array), dtype)?.into_array();
    let zone_len = NonZeroU32::new(2).unwrap();
    let zoned = ZonedLayoutOptions::default()
        .override_default_zone_maps_with(move |dtype| default_zone_maps(dtype, zone_len));
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            zoned,
        )),
    );
    let mut buffer = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(strategy))
        .with_file_statistics(pruning_aggregate_fns())
        .write(&mut buffer, array.to_array_stream())
        .await?;
    SESSION.open_options().open_buffer(buffer)
}

fn assert_registry(registry: &DefaultMetricsRegistry, expected: [u64; 5]) {
    for (idx, name) in [
        "scan.splits.attempted",
        "scan.splits.pruned",
        "scan.splits.empty_after_predicate",
        "scan.file_scans.pruned",
        "scan.file_scans.attempted",
    ]
    .into_iter()
    .enumerate()
    {
        let actual: Vec<_> = registry
            .snapshot()
            .into_iter()
            .filter(|metric| metric.name() == name)
            .map(|metric| match metric.value() {
                MetricValue::Counter(counter) => counter.value(),
                _ => panic!("expected a counter"),
            })
            .collect();
        assert_eq!(actual, vec![expected[idx]], "{name}");
    }
}

fn assert_usage(usage: &ScanUsage, expected: [u64; 5]) {
    let counts = usage.snapshot();
    assert_eq!(
        [
            counts.splits_attempted,
            counts.splits_pruned,
            counts.splits_empty_after_predicate,
            counts.file_scans_pruned,
            counts.file_scans_attempted,
        ],
        expected,
    );
}

#[rstest]
#[case::statistics([[0, 1], [10, 11], [90, 91], [100, 101]], [4, 4, 0, 0, 1], None)]
#[case::predicate([[0, 100], [10, 90], [20, 80], [30, 70]], [4, 0, 4, 0, 1], None)]
#[case::statistics_with_limit([[0, 1], [10, 11], [90, 91], [100, 101]], [4, 4, 0, 0, 1], Some(3))]
#[case::predicate_with_limit([[0, 100], [10, 90], [20, 80], [30, 70]], [4, 0, 4, 0, 1], Some(3))]
#[tokio::test]
async fn test_scan_rejection_counters(
    #[case] values: [[i32; 2]; 4],
    #[case] expected: [u64; 5],
    #[case] limit: Option<u64>,
) -> VortexResult<()> {
    let file = scan_file(values).await?;
    let predicate = and(
        gt_eq(col("value"), lit(0i32)),
        and(
            eq(col("value"), lit(50i32)),
            lt_eq(col("value"), lit(101i32)),
        ),
    );
    assert!(!file.can_prune(&predicate)?);

    let registry = Arc::new(DefaultMetricsRegistry::default());
    let usage = Arc::new(ScanUsage::default());
    let scan = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_filter(predicate.bind(file.dtype())?)
        .with_some_limit(limit)
        .with_metrics_registry(Arc::<DefaultMetricsRegistry>::clone(&registry))
        .with_usage(Arc::clone(&usage))
        .map(|_| -> VortexResult<()> { panic!("rejected splits must not reach the mapper") })
        .prepare()?;

    for execution in 1..=2 {
        let stream = scan.execute_stream(None)?;
        futures::pin_mut!(stream);
        assert!(stream.next().await.is_none());

        assert_usage(&usage, expected.map(|count| count * execution));
        assert_registry(&registry, expected.map(|count| count * execution));
    }

    Ok(())
}

#[rstest]
#[case::row_index(eq(row_idx(), lit(20u64)), [4, 0, 4, 0, 1], 0)]
#[case::partial(eq(row_idx(), lit(3u64)), [4, 0, 3, 0, 1], 1)]
#[case::row_index_first(
    and(eq(row_idx(), lit(20u64)), eq(col("value"), lit(50i32))),
    [4, 0, 4, 0, 1],
    0,
)]
#[case::statistics_first(
    and(eq(col("value"), lit(50i32)), eq(row_idx(), lit(20u64))),
    [4, 4, 0, 0, 1],
    0,
)]
#[tokio::test]
async fn test_scan_row_index_rejection_counters(
    #[case] predicate: Expression,
    #[case] expected: [u64; 5],
    #[case] expected_rows: usize,
) -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let stream = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_filter(predicate.bind(file.dtype())?)
        .with_usage(Arc::clone(&usage))
        .into_stream()?;
    futures::pin_mut!(stream);

    let mut rows = 0;
    while let Some(array) = stream.next().await {
        rows += array?.len();
    }

    assert_eq!(rows, expected_rows);
    assert_usage(&usage, expected);
    Ok(())
}

#[tokio::test]
async fn test_scan_whole_file_rejection() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let predicate = and(eq(col("value"), lit(200i32)), eq(col("value"), lit(300i32)));
    assert!(file.can_prune(&predicate)?);

    let usage = Arc::new(ScanUsage::default());
    let scan = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_filter(predicate.bind(file.dtype())?)
        .with_usage(Arc::clone(&usage))
        .prepare()?;

    assert!(scan.execute(None)?.is_empty());
    assert_usage(&usage, [0, 0, 0, 1, 1]);

    assert!(scan.execute(None)?.is_empty());
    assert_usage(&usage, [0, 0, 0, 2, 2]);
    Ok(())
}

#[tokio::test]
async fn test_scan_lazy_whole_file_rejection() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let stream = file
        .scan()?
        .with_filter(eq(col("value"), lit(200i32)).bind(file.dtype())?)
        .with_usage(Arc::clone(&usage))
        .into_stream()?;
    assert_usage(&usage, [0, 0, 0, 0, 0]);

    futures::pin_mut!(stream);
    assert!(stream.next().await.is_none());
    assert_usage(&usage, [0, 0, 0, 1, 1]);
    Ok(())
}

#[rstest]
#[case::zero(0, 0, 0)]
#[case::partial(3, 3, 2)]
#[case::all(8, 8, 4)]
#[tokio::test]
async fn test_scan_limit_counters(
    #[case] limit: u64,
    #[case] rows: usize,
    #[case] attempted: u64,
) -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let mut stream = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_limit(limit)
        .with_usage(Arc::clone(&usage))
        .prepare()?
        .execute_stream(None)?;

    let mut actual_rows = 0;
    while let Some(array) = stream.next().await {
        actual_rows += array?.len();
    }

    assert_eq!(actual_rows, rows);
    assert_usage(&usage, [attempted, 0, 0, 0, u64::from(attempted != 0)]);
    Ok(())
}

#[rstest]
#[case::zero(0, 0)]
#[case::partial(3, 1)]
#[case::all(8, 1)]
#[tokio::test]
async fn test_scan_filtered_limit_counters(
    #[case] limit: u64,
    #[case] attempted: u64,
) -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let scan = file
        .scan()?
        .with_split_by(SplitBy::RowCount(8))
        .with_filter(gt_eq(col("value"), lit(0i32)).bind(file.dtype())?)
        .with_limit(limit)
        .with_usage(Arc::clone(&usage))
        .map(|array| Ok(array.len()))
        .prepare()?;

    for execution in 1..=2 {
        let mut stream = scan.execute_stream(None)?;
        let mut rows = 0;
        while let Some(count) = stream.next().await {
            rows += count?;
        }

        assert_eq!(rows as u64, limit);
        assert_usage(
            &usage,
            [attempted, 0, 0, 0, u64::from(attempted != 0)].map(|count| count * execution),
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_scan_empty_selection_counters() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let tasks = file
        .scan()?
        .with_selection(Selection::IncludeByIndex(StrictSortedBuffer::try_new(
            buffer![],
        )?))
        .with_filter(eq(col("value"), lit(200i32)).bind(file.dtype())?)
        .with_usage(Arc::clone(&usage))
        .build()?;

    assert!(tasks.is_empty());
    assert_usage(&usage, [0, 0, 0, 0, 0]);
    Ok(())
}

/// Counts are live: they appear when a task runs, not when the execution stops.
#[tokio::test]
async fn test_scan_unpolled_tasks() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let registry = Arc::new(DefaultMetricsRegistry::default());
    let usage = Arc::new(ScanUsage::default());
    let mut tasks = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_filter(eq(col("value"), lit(50i32)).bind(file.dtype())?)
        .with_metrics_registry(Arc::<DefaultMetricsRegistry>::clone(&registry))
        .with_usage(Arc::clone(&usage))
        .build()?;
    assert_eq!(tasks.len(), 4);
    assert_usage(&usage, [0, 0, 0, 0, 1]);
    assert_registry(&registry, [0, 0, 0, 0, 1]);

    assert!(tasks.remove(0).await?.is_none());
    assert_usage(&usage, [1, 1, 0, 0, 1]);
    assert_registry(&registry, [1, 1, 0, 0, 1]);

    drop(tasks);
    assert_usage(&usage, [1, 1, 0, 0, 1]);
    assert_registry(&registry, [1, 1, 0, 0, 1]);
    Ok(())
}

#[tokio::test]
async fn test_scan_dynamic_file_rejection() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let usage = Arc::new(ScanUsage::default());
    let bound = Arc::new(AtomicI32::new(50));
    let value = Arc::clone(&bound);
    let predicate = dynamic(
        CompareOperator::Gt,
        move || Some(value.load(Ordering::Relaxed).into()),
        file.dtype().as_struct_fields().field_by_index(0).unwrap(),
        true,
        col("value"),
    );
    let scan = file
        .scan()?
        .with_split_by(SplitBy::RowCount(2))
        .with_filter(and(predicate.clone(), predicate).bind(file.dtype())?)
        .with_usage(Arc::clone(&usage))
        .prepare()?;

    // Four splits observe the file rejection, but it counts once for the execution.
    let tasks = scan.execute(None)?;
    assert_eq!(tasks.len(), 4);
    bound.store(200, Ordering::Relaxed);
    for task in tasks {
        assert!(task.await?.is_none());
    }
    assert_usage(&usage, [4, 0, 0, 1, 1]);

    assert!(scan.execute(None)?.is_empty());
    assert_usage(&usage, [4, 0, 0, 2, 2]);

    bound.store(50, Ordering::Relaxed);
    let mut rows = 0;
    for task in scan.execute(None)? {
        if let Some(array) = task.await? {
            rows += array.len();
        }
    }
    assert_eq!(rows, 4);
    assert_usage(&usage, [8, 2, 0, 2, 3]);
    Ok(())
}

#[tokio::test]
async fn test_scan_registry_size_is_constant() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let registry = Arc::new(DefaultMetricsRegistry::default());
    let metrics = ScanMetrics::new(registry.as_ref());
    for _ in 0..100 {
        let scan = file
            .scan()?
            .with_split_by(SplitBy::RowCount(2))
            .with_filter(eq(col("value"), lit(50i32)).bind(file.dtype())?)
            .with_scan_metrics(metrics.clone())
            .prepare()?;
        for task in scan.execute(None)? {
            assert!(task.await?.is_none());
        }
        assert_eq!(registry.snapshot().len(), 5);
    }
    assert_registry(&registry, [400, 400, 0, 0, 100]);
    Ok(())
}

/// The caller decides the scope: scans that share a usage add up, other scans stay separate.
#[tokio::test]
async fn test_scan_usage_scope_is_caller_owned() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let registry = Arc::new(DefaultMetricsRegistry::default());
    let metrics = ScanMetrics::new(registry.as_ref());
    let query = Arc::new(ScanUsage::default());
    let other = Arc::new(ScanUsage::default());

    for usage in [&query, &query, &other] {
        let tasks = file
            .scan()?
            .with_split_by(SplitBy::RowCount(2))
            .with_filter(eq(col("value"), lit(50i32)).bind(file.dtype())?)
            .with_scan_metrics(metrics.clone())
            .with_usage(Arc::clone(usage))
            .build()?;
        for task in tasks {
            assert!(task.await?.is_none());
        }
    }

    assert_usage(&query, [8, 8, 0, 0, 2]);
    assert_usage(&other, [4, 4, 0, 0, 1]);
    assert_registry(&registry, [12, 12, 0, 0, 3]);
    Ok(())
}

/// A file handle with usage counts every segment read, also reads outside a scan, and its scans
/// add their split counts to the same usage.
#[tokio::test]
async fn test_file_usage_counts_segment_reads() -> VortexResult<()> {
    let file = scan_file([[0, 1], [10, 11], [90, 91], [100, 101]]).await?;
    let first = Arc::new(ScanUsage::default());
    let second = Arc::new(ScanUsage::default());

    for usage in [&first, &second] {
        let rows = file
            .clone()
            .with_usage(Arc::clone(usage))
            .scan()?
            .with_split_by(SplitBy::RowCount(2))
            .into_array_stream()?
            .read_all()
            .await?
            .len();
        assert_eq!(rows, 8);
    }

    let scanned = first.snapshot();
    assert_eq!(scanned, second.snapshot());
    assert_eq!(scanned.splits_attempted, 4);
    assert!(scanned.segments_requested > 0);
    assert!(scanned.bytes_requested >= scanned.segments_requested);

    let reader = file
        .clone()
        .with_usage(Arc::clone(&first))
        .layout_reader()?;
    let projection = col("value").bind(file.dtype())?;
    reader
        .projection_evaluation(&(0..8), &projection, MaskFuture::ready(Mask::new_true(8)))?
        .await?;

    let after = first.snapshot().since(&scanned);
    assert_eq!(after.splits_attempted, 0);
    assert!(after.segments_requested > 0);
    assert_eq!(second.snapshot(), scanned);
    Ok(())
}
