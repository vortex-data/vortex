// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;

use rstest::rstest;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::eq;
use vortex_expr::fill_null;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::lt_eq;
use vortex_expr::not;
use vortex_expr::not_eq;
use vortex_expr::numeric;
use vortex_expr::or;
use vortex_expr::pack;
use vortex_expr::root;
use vortex_expr::stats;
use vortex_functions::expr::dynamic;
use vortex_functions::expr::is_nan;
use vortex_functions::expr::is_null;
use vortex_functions::expr::list_contains;
use vortex_functions::expr::zip_expr;
use vortex_io::request::IoIntent;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::execution::SegmentLocation;
use crate::execution::row_chunks;
use crate::execution::scan_chunks;
use crate::execution::*;
use crate::plan::ConcatPlan;
use crate::plan::PlanRef;
use crate::plan::ZonedPlan;
use crate::plan::optimize::optimize_pruning;
use crate::plan::plan_row_idx_expression;
use crate::planning::driver::Batch;
use crate::planning::driver::Progress;
use crate::planning::driver::Run;
use crate::planning::planner::Planner;
use crate::planning::planner::PlannerOutput;
use crate::planning::planner::State;
use crate::planning::planner::WorkScope;
use crate::prepare::ScanBuilder;
use crate::prepare::filtered_rows_per_chunk;
use crate::row_idx::row_idx;
use crate::source::ScanInput;
use crate::strict_sorted_buffer::StrictSortedBuffer;
use crate::test::SESSION;
use crate::test::Store;
use crate::test::dict;
use crate::test::struct_plan;

const CHUNK_ROWS: usize = 1000;
const CHUNKS: usize = 4;

fn new_session() -> VortexSession {
    let session = VortexSession::empty();
    vortex_functions::initialize(&session);
    session
}

#[derive(Clone, Copy, Debug)]
enum Strategy {
    Flat,
    Table,
    ZonedTable,
}

async fn source(
    session: &VortexSession,
    strategy: Strategy,
) -> VortexResult<(Arc<Store>, PlanRef)> {
    source_chunks(session, strategy, CHUNKS).await
}

async fn source_chunks(
    _session: &VortexSession,
    strategy: Strategy,
    count: usize,
) -> VortexResult<(Arc<Store>, PlanRef)> {
    let store = Arc::new(Store::default());
    let arrays = (0..count)
        .map(|chunk| table_chunk(chunk * CHUNK_ROWS))
        .collect::<VortexResult<Vec<_>>>()?;
    let dtype = arrays[0].dtype().clone();
    let plan = match strategy {
        Strategy::Flat => {
            let plans = arrays
                .iter()
                .map(|array| store.flat(array))
                .collect::<VortexResult<_>>()?;
            ConcatPlan::try_new(dtype, plans)?.into_plan()
        }
        Strategy::Table | Strategy::ZonedTable => {
            let fields = dtype.as_struct_fields();
            let columns = fields
                .names()
                .iter()
                .map(|name| {
                    let chunks = arrays
                        .iter()
                        .map(|array| {
                            let array = array
                                .clone()
                                .execute::<StructArray>(&mut SESSION.create_execution_ctx())?;
                            store.flat(array.unmasked_field_by_name(name)?)
                        })
                        .collect::<VortexResult<_>>()?;
                    let column_dtype = fields.field(name).expect("fixture field exists");
                    let data = ConcatPlan::try_new(column_dtype, chunks)?.into_plan();
                    if matches!(strategy, Strategy::ZonedTable) && name.as_ref() == "ints" {
                        let max = Max.bind(NumericalAggregateOpts::skip_nans());
                        let maxima = (0..count)
                            .map(|chunk| i32::try_from((chunk + 1) * CHUNK_ROWS - 1).map(Some))
                            .collect::<Result<Vec<_>, _>>()?;
                        let maxima = PrimitiveArray::from_option_iter(maxima).into_array();
                        let table =
                            StructArray::from_fields(&[(max.to_string().as_str(), maxima)])?
                                .into_array();
                        let zones = store.flat(&table)?;
                        Ok(ZonedPlan::new(data, zones, CHUNK_ROWS, vec![max].into()).into_plan())
                    } else {
                        Ok(data)
                    }
                })
                .collect::<VortexResult<Vec<_>>>()?;
            struct_plan((count * CHUNK_ROWS) as u64, dtype, columns)
        }
    };
    Ok((store, plan))
}

fn scan_input(store: &Arc<Store>, plan: &PlanRef) -> VortexResult<ScanInput> {
    Ok(store.input(plan.clone()))
}

fn builder(
    session: &VortexSession,
    store: &Arc<Store>,
    plan: &PlanRef,
) -> VortexResult<ScanBuilder> {
    Ok(ScanBuilder::new(session.clone(), store.input(plan.clone())))
}

/// A table chunk of `CHUNK_ROWS` rows starting at row `start`: an integer, a nullable string and a
/// list column.
fn table_chunk(start: usize) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let rows = start..start + CHUNK_ROWS;
    let ints = Buffer::from_iter(
        rows.clone()
            .map(|row| i32::try_from(row).unwrap_or(i32::MAX)),
    );
    let strings = VarBinArray::from_iter(
        rows.map(|row| (row % 3 != 0).then(|| format!("row {row}"))),
        DType::Utf8(true.into()),
    );
    let elements = Buffer::from_iter((0..2 * CHUNK_ROWS).map(|i| i64::try_from(i).unwrap_or(0)));
    let offsets = Buffer::from_iter((0..=CHUNK_ROWS).map(|i| u32::try_from(2 * i).unwrap_or(0)));
    let lists = ListArray::try_new(
        elements.into_array(),
        offsets.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?;
    Ok(StructArray::from_fields(&[
        ("ints", ints.into_array()),
        ("strings", strings.into_array()),
        ("lists", lists.into_array()),
    ])?
    .into_array())
}

/// Composes a scan's planners the way an engine does: the pruning plans first when there is a filter,
/// continuing into the chunks of the rows they keep.
fn compose(scan: &Arc<PreparedScan>, rows: Range<u64>) -> Box<dyn Planner> {
    let chunks = {
        let scan = Arc::clone(scan);
        let rows = rows.clone();
        move |kept: Option<Mask>| -> Box<dyn Planner> {
            let selection = scan.selection().clone();
            Box::new(ChunkPlanner::new(scan, rows, selection, kept))
        }
    };
    if scan.filter().is_some() {
        Box::new(PrunePlanner::new(Arc::clone(scan), rows, Box::new(chunks)))
    } else {
        chunks(None)
    }
}

/// Runs `rows` of a prepared scan on one planning run, every spawned chunk admitted to it, and
/// returns its batches in row order, each with the rows it stands for.
async fn run_batches(scan: &Arc<PreparedScan>, rows: Range<u64>) -> VortexResult<Vec<Batch>> {
    run_planner(scan, compose(scan, rows.clone()), rows).await
}

/// Runs `planner` over `rows` of a prepared scan on one planning run, every spawned chunk
/// admitted to it, and returns its batches in row order.
async fn run_planner(
    scan: &Arc<PreparedScan>,
    planner: Box<dyn Planner>,
    rows: Range<u64>,
) -> VortexResult<Vec<Batch>> {
    let io = scan.io();
    let mut run = Run::new();
    run.admit(
        planner,
        WorkScope {
            file_ordinal: 0,
            rows,
        },
        io.session(),
    );
    let mut batches = Vec::new();
    loop {
        match run.advance()? {
            Progress::Batch(batch) => batches.push(batch),
            Progress::Spawn(scope, chunk) => {
                run.admit(chunk, scope, io.session());
            }
            Progress::RootDone(_) if run.live_roots() > 0 => {}
            Progress::RootDone(_) | Progress::Idle => break,
            Progress::Waiting => std::future::poll_fn(|cx| run.poll_completion(cx)).await?,
        }
    }
    batches.sort_by_key(|batch| batch.scope.rows.start);
    Ok(batches)
}

/// Runs `rows` of a prepared scan and returns its arrays.
async fn run_rows(scan: &Arc<PreparedScan>, rows: Range<u64>) -> VortexResult<Vec<ArrayRef>> {
    Ok(run_batches(scan, rows)
        .await?
        .into_iter()
        .map(|batch| batch.array)
        .collect())
}

/// Prepares and runs a whole scan, returning its arrays.
async fn run_scan(builder: ScanBuilder) -> VortexResult<Vec<ArrayRef>> {
    let scan = Arc::new(builder.prepare()?);
    let rows = scan.rows().clone();
    run_rows(&scan, rows).await
}

/// Prepares and runs a whole scan, returning its rows as one chunked array.
async fn collect_scan(dtype: DType, builder: ScanBuilder) -> VortexResult<ArrayRef> {
    Ok(ChunkedArray::try_new(run_scan(builder).await?, dtype)?.into_array())
}
#[rstest]
#[case::count_integer(lit(true), gt(get_item("ints", root()), lit(10)), 1_048_576)]
#[case::project_integer(
    get_item("ints", root()),
    gt(get_item("ints", root()), lit(10)),
    1_048_576
)]
#[case::bool_only(get_item("flags", root()), get_item("flags", root()), 1_048_576)]
#[case::mixed_fields(get_item("ints", root()), get_item("flags", root()), 1_048_576)]
#[case::constant_expressions(lit(1i32), lit(true), 131_072)]
#[case::filter_string(lit(true), eq(get_item("strings", root()), lit("row 10")), 131_072)]
#[case::project_string(
    get_item("strings", root()),
    gt(get_item("ints", root()), lit(10)),
    131_072
)]
#[case::wide_projection(root(), gt(get_item("ints", root()), lit(10)), 131_072)]
fn filtered_chunk_sizing(
    #[case] projection: Expression,
    #[case] filter: Expression,
    #[case] expected: usize,
) -> VortexResult<()> {
    let dtype = DType::struct_(
        [
            (
                "ints",
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ),
            ("flags", DType::Bool(Nullability::NonNullable)),
            ("strings", DType::Utf8(Nullability::NonNullable)),
        ],
        Nullability::NonNullable,
    );
    assert_eq!(
        filtered_rows_per_chunk(&dtype, &projection.bind(&dtype)?, &filter.bind(&dtype)?)?,
        expected,
    );
    Ok(())
}

/// Several fixed-width columns share the narrow budget while their values total 32 bytes a row.
#[rstest]
#[case::four_i64(4, 1_048_576)]
#[case::five_i64(5, 131_072)]
fn filtered_chunk_sizing_sums_fixed_widths(
    #[case] columns: usize,
    #[case] expected: usize,
) -> VortexResult<()> {
    let names = ["a", "b", "c", "d", "e"];
    let dtype = DType::struct_(
        names.map(|name| (name, DType::Primitive(PType::I64, Nullability::NonNullable))),
        Nullability::NonNullable,
    );
    let projection = pack(
        names[..columns]
            .iter()
            .map(|&name| (name, get_item(name, root()))),
        Nullability::NonNullable,
    );
    let filter = gt(get_item("a", root()), lit(10i64));
    assert_eq!(
        filtered_rows_per_chunk(&dtype, &projection.bind(&dtype)?, &filter.bind(&dtype)?)?,
        expected,
    );
    Ok(())
}

#[test]
fn filtered_chunk_sizing_falls_back_when_row_width_overflows() -> VortexResult<()> {
    let non_nullable = Nullability::NonNullable;
    // Each list doubles its child's width, without allocating any array values.
    let half_address_space = (0..usize::BITS - 1).fold(DType::Bool(non_nullable), |child, _| {
        DType::FixedSizeList(Arc::new(child), 2, non_nullable)
    });
    let list = DType::FixedSizeList(Arc::new(half_address_space.clone()), 2, non_nullable);
    let pair = DType::struct_(
        [("a", half_address_space.clone()), ("b", half_address_space)],
        non_nullable,
    );
    for dtype in [list, pair] {
        let projection = root().bind(&dtype)?;
        let filter = lit(true).bind(&dtype)?;
        let rows = filtered_rows_per_chunk(&dtype, &projection, &filter)?;
        assert_eq!(rows, 131_072);
    }
    Ok(())
}

#[rstest]
#[case::whole(0..150_000, vec![0..65_536, 65_536..131_072, 131_072..150_000])]
#[case::unaligned(10..140_000, vec![10..65_536, 65_536..131_072, 131_072..140_000])]
#[case::boundary(65_536..131_072, vec![65_536..131_072])]
#[case::empty(5..5, vec![])]
#[case::near_max(u64::MAX - 3..u64::MAX, vec![u64::MAX - 3..u64::MAX])]
fn fixed_row_chunks(#[case] rows: Range<u64>, #[case] expected: Vec<Range<u64>>) {
    assert_eq!(row_chunks(rows, 65_536), expected);
}

/// A scan joins a chunk at either edge of its rows that is under half a chunk to its neighbour,
/// so a partition whose edges fall off the chunk grid plans no sliver of a chunk.
#[rstest]
#[case::long_head_kept(10..140_000, 65_536, vec![10..65_536, 65_536..140_000])]
#[case::both_edges(60_000..140_000, 65_536, vec![60_000..140_000])]
#[case::interior_kept(60_000..270_000, 65_536, vec![60_000..131_072, 131_072..196_608, 196_608..270_000])]
#[case::single_near_max(u64::MAX - 100..u64::MAX, 65_536, vec![u64::MAX - 100..u64::MAX])]
#[case::near_max(
    u64::MAX - 100_000..u64::MAX,
    65_536,
    vec![u64::MAX - 100_000..u64::MAX - 65_535, u64::MAX - 65_535..u64::MAX],
)]
#[case::empty(5..5, 65_536, vec![])]
fn scans_join_short_edge_chunks(
    #[case] rows: Range<u64>,
    #[case] rows_per_chunk: usize,
    #[case] expected: Vec<Range<u64>>,
) {
    assert_eq!(
        scan_chunks(rows, rows_per_chunk).collect::<Vec<_>>(),
        expected
    );
}

#[rstest]
#[case::empty(0, 0, 65_536)]
#[case::single_chunk(1000, 100_000_000, 65_536)]
#[case::no_bytes(100_000, 0, 65_536)]
#[case::small_rows(1_000_000, 64_000_000, 65_536)]
#[case::large_rows(1_000_000, 384_000_000, 16_384)]
#[case::minimum(1_000_000, 2_000_000_000, 8192)]
fn chunk_byte_budget(#[case] rows: u64, #[case] bytes: u32, #[case] expected: usize) {
    let locations = [SegmentLocation {
        offset: 0,
        length: bytes,
        alignment: Alignment::none(),
    }];
    assert_eq!(rows_per_chunk(rows, &locations), expected);
}

#[test]
fn smaller_chunks_keep_file_alignment() {
    assert_eq!(
        row_chunks(7500..33_000, 16_384),
        [7500..16_384, 16_384..32_768, 32_768..33_000]
    );
}

#[tokio::test]
async fn dictionary_values_are_reused_between_splits() -> VortexResult<()> {
    let session = new_session().with_tokio();
    const STORED_CHUNK_ROWS: usize = 70_000;
    const STORED_CHUNKS: usize = 3;
    let segments = Arc::new(Store::default());
    let arrays = (0..STORED_CHUNKS)
        .map(|index| {
            let start = i32::try_from(index * STORED_CHUNK_ROWS)?;
            let end = start + i32::try_from(STORED_CHUNK_ROWS)?;
            segments.flat(&PrimitiveArray::from_iter(start..end).into_array())
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let dtype = DType::Primitive(PType::I32, false.into());
    let ints = ConcatPlan::try_new(dtype, arrays)?.into_plan();
    // Codes index the same values across fixed work chunks and stored chunk boundaries.
    let layout = dict(ints.clone(), ints);
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    // Without retained segments, so a chunk reads every codes chunk it overlaps.
    file.cache = Some(ScanCache::with_retained_bytes(0));
    let scan = Arc::new(ScanBuilder::new(session.clone(), file).prepare()?);
    let chunks = row_chunks(scan.rows().clone(), scan.chunk_rows);
    assert_eq!(
        chunks.len(),
        (STORED_CHUNKS * STORED_CHUNK_ROWS).div_ceil(MAX_ROWS_PER_CHUNK)
    );
    for (index, rows) in chunks.into_iter().enumerate() {
        let before = counted.requests();
        let arrays = run_rows(&scan, rows.clone()).await?;
        let reads = counted.requests() - before;
        let code_chunks =
            (rows.end - 1) / STORED_CHUNK_ROWS as u64 - rows.start / STORED_CHUNK_ROWS as u64 + 1;
        // The first chunk reads every values chunk once for the whole scan; its codes are one of
        // them, and the session shares that read. Later chunks read only their codes.
        assert_eq!(
            reads,
            if index == 0 {
                STORED_CHUNKS
            } else {
                usize::try_from(code_chunks)?
            }
        );
        let expected =
            PrimitiveArray::from_iter(i32::try_from(rows.start)?..i32::try_from(rows.end)?);
        assert_arrays_eq!(
            ChunkedArray::try_new(arrays, layout.dtype().clone())?.into_array(),
            expected,
            &mut session.create_execution_ctx()
        );
    }
    Ok(())
}

/// Work chunks that each overlap half of a stored segment read it once while the file's cache
/// retains segments, and once per chunk when it retains nothing.
#[rstest]
#[case::retained(None, 1)]
#[case::not_retained(Some(0), 2)]
#[tokio::test]
async fn chunks_sharing_a_segment_read_it_once(
    #[case] retained_bytes: Option<u64>,
    #[case] reads_per_segment: usize,
) -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Flat).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    file.cache =
        Some(retained_bytes.map_or_else(ScanCache::default, ScanCache::with_retained_bytes));
    let projection = get_item("ints", root()).bind(layout.dtype())?;
    let mut scan = ScanBuilder::new(session, file)
        .with_projection(projection)
        .prepare()?;
    let chunk_rows = CHUNK_ROWS / 2;
    scan.chunk_rows = chunk_rows;
    let scan = Arc::new(scan);

    // One chunk at a time, so no read is still in flight when the next chunk starts.
    for rows in row_chunks(scan.rows().clone(), chunk_rows) {
        run_rows(&scan, rows).await?;
    }
    assert_eq!(counted.requests(), CHUNKS * reads_per_segment);
    Ok(())
}

/// Retained segments belong to one scan: a second scan through the same cache reads every
/// segment again.
#[tokio::test]
async fn scans_sharing_a_cache_do_not_share_segments() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Flat).await?;
    let counted = Arc::clone(&segments);
    let cache = ScanCache::default();
    let projection = get_item("ints", root()).bind(layout.dtype())?;
    for scans in 1..=2 {
        let mut file = scan_input(&segments, &layout)?;
        file.cache = Some(cache.clone());
        let scan = Arc::new(
            ScanBuilder::new(session.clone(), file)
                .with_projection(projection.clone())
                .prepare()?,
        );
        for rows in row_chunks(scan.rows().clone(), scan.chunk_rows) {
            run_rows(&scan, rows).await?;
        }
        assert_eq!(counted.requests(), CHUNKS * scans);
    }
    Ok(())
}

#[tokio::test]
async fn every_row_is_returned() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let chunks = run_scan(builder(&session, &segments, &layout)?).await?;
    let rows: usize = chunks.iter().map(|chunk| chunk.len()).sum();
    assert_eq!(rows, CHUNKS * CHUNK_ROWS);
    Ok(())
}

#[tokio::test]
async fn primitive_column() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let dtype = layout.dtype().clone();
    let actual = collect_scan(
        DType::Primitive(PType::I32, false.into()),
        builder(&session, &segments, &layout)?
            .with_projection(get_item("ints", root()).bind(&dtype)?)
            .with_row_range(990..1010),
    )
    .await?;
    assert_arrays_eq!(
        actual,
        PrimitiveArray::from_iter(990i32..1010),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

/// Stored chunk boundaries do not subdivide a fixed work chunk.
#[rstest]
#[tokio::test]
async fn work_chunks_ignore_layout_boundaries(
    #[values(Strategy::Flat, Strategy::Table, Strategy::ZonedTable)] strategy: Strategy,
) -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, strategy).await?;
    let scan = Arc::new(builder(&session, &segments, &layout)?.prepare()?);
    assert_eq!(
        row_chunks(scan.rows().clone(), scan.chunk_rows),
        vec![0..(CHUNKS * CHUNK_ROWS) as u64]
    );
    let arrays = run_rows(&scan, scan.rows().clone()).await?;
    assert_eq!(arrays.len(), 1);
    assert_eq!(arrays[0].len(), CHUNKS * CHUNK_ROWS);
    Ok(())
}

async fn chunked_ints(_session: &VortexSession, segments: &Arc<Store>) -> VortexResult<PlanRef> {
    let arrays = (0..3i32)
        .map(|index| {
            segments.flat(&PrimitiveArray::from_iter(index * 10..index * 10 + 10).into_array())
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let dtype = DType::Primitive(PType::I32, false.into());
    Ok(ConcatPlan::try_new(dtype, arrays)?.into_plan())
}

/// A shared [`ScanCache`] keeps dictionary values between scans; without one, each scan reads
/// them again.
#[rstest]
#[case::cached(true, 1)]
#[case::uncached(false, 4)]
#[tokio::test]
async fn scan_cache_reuses_values_between_scans(
    #[case] cached: bool,
    #[case] second_scan_reads: usize,
) -> VortexResult<()> {
    let session = new_session().with_tokio();
    let segments = Arc::new(Store::default());
    let values = chunked_ints(&session, &segments).await?;
    let codes = chunked_ints(&session, &segments).await?;
    let layout = dict(values, codes);
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    // Without retained segments, so only the values come from the cache.
    file.cache = cached.then(|| ScanCache::with_retained_bytes(0));

    let mut reads = Vec::new();
    for _ in 0..2 {
        let before = counted.requests();
        let scan = ScanBuilder::new(session.clone(), file.clone())
            .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(vec![12u64, 15]))?);
        let actual = collect_scan(layout.dtype().clone(), scan).await?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter([12i32, 15]),
            &mut session.create_execution_ctx()
        );
        reads.push(counted.requests() - before);
    }
    // Every values chunk and the one selected codes chunk, then only the codes chunk if cached.
    assert_eq!(reads, vec![4, second_scan_reads]);
    Ok(())
}

#[tokio::test]
async fn selected_split_scope_is_bounded_before_projection() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let scan = Arc::new(
        builder(&session, &segments, &layout)?
            .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(vec![7, 2001]))?)
            .prepare()?,
    );
    let mut chunks = ChunkPlanner::new(
        Arc::clone(&scan),
        scan.rows().clone(),
        scan.selection().clone(),
        None,
    );
    let PlannerOutput::Spawn(scope, _) = chunks.compute()? else {
        vortex_bail!("the selected rows were not planned");
    };
    assert_eq!(scope.rows, 7..2002);
    assert!(matches!(chunks.compute()?, PlannerOutput::Done));
    Ok(())
}

/// A repeated projection reuses its optimized plan, so later scans find the dictionary values the
/// first one kept instead of reading them again.
#[tokio::test]
async fn repeated_projections_reuse_their_values() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let segments = Arc::new(Store::default());
    let values = chunked_ints(&session, &segments).await?;
    let codes = chunked_ints(&session, &segments).await?;
    let layout = dict(values, codes);
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    // Without retained segments, so only the values come from the cache.
    file.cache = Some(ScanCache::with_retained_bytes(0));

    let projection = gt(root(), lit(15i32)).bind(layout.dtype())?;
    let mut reads = Vec::new();
    for _ in 0..3 {
        let before = counted.requests();
        let scan = ScanBuilder::new(session.clone(), file.clone())
            .with_projection(projection.clone())
            .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(vec![12u64, 18]))?);
        let actual = collect_scan(projection.dtype().clone(), scan).await?;
        assert_arrays_eq!(
            actual,
            BoolArray::from_iter([false, true]),
            &mut session.create_execution_ctx()
        );
        reads.push(counted.requests() - before);
    }
    assert_eq!(reads, vec![4, 1, 1]);
    Ok(())
}

/// Pruning runs once before any chunk is planned: rows every pruning plan excludes are never
/// given a chunk, and a scan whose zones all fail plans nothing.
#[rstest]
#[case::tail(2_999, Some(3_000..4_000))]
#[case::nothing(10_000, None)]
#[tokio::test]
async fn pruned_rows_get_no_chunk(
    #[case] above: i32,
    #[case] expected: Option<Range<u64>>,
) -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::ZonedTable).await?;
    let scan = Arc::new(
        builder(&session, &segments, &layout)?
            .with_some_filter(Some(
                gt(get_item("ints", root()), lit(above)).bind(layout.dtype())?,
            ))
            .prepare()?,
    );
    let batches = run_batches(&scan, scan.rows().clone()).await?;
    assert_eq!(
        batches
            .iter()
            .map(|batch| batch.scope.rows.clone())
            .collect::<Vec<_>>(),
        expected.into_iter().collect::<Vec<_>>()
    );
    Ok(())
}

#[tokio::test]
async fn filters_prune_as_their_simplified_form() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let empty = Scalar::list(
        Arc::new(DType::Primitive(PType::I32, false.into())),
        vec![],
        false.into(),
    );
    let needle = numeric(NumericOperator::Div, lit(1i32), get_item("ints", root()));
    let filter = zip_expr(lit(false), lit(false), list_contains(lit(empty), needle));
    let scan = Arc::new(
        builder(&session, &segments, &layout)?
            .with_some_filter(Some(filter.bind(layout.dtype())?))
            .prepare()?,
    );
    assert!(run_batches(&scan, scan.rows().clone()).await?.is_empty());
    Ok(())
}

/// The proof of `is_not_null` over a non-null literal compares the null count to the row count of
/// a zone. Without a zone map to supply that row count, it cannot prune and keeps every row.
#[tokio::test]
async fn row_count_proofs_without_zones_keep_every_row() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let filter = is_not_null(zip_expr(
        lit(Scalar::from(Some(false))),
        lit(Scalar::from(Some(1u16))),
        fill_null(lit(Scalar::from(Some(2u16))), lit(Scalar::from(Some(3u16)))),
    ));
    let scan =
        builder(&session, &segments, &layout)?.with_some_filter(Some(filter.bind(layout.dtype())?));
    let rows = run_scan(scan)
        .await?
        .iter()
        .map(ArrayRef::len)
        .sum::<usize>();
    assert_eq!(rows, CHUNKS * CHUNK_ROWS);
    Ok(())
}

/// Runs only the pruning plans of `scan` over `rows`, returning the rows they kept.
async fn prune(scan: &Arc<PreparedScan>, rows: Range<u64>) -> VortexResult<Option<Mask>> {
    let io = scan.io();
    let kept = Arc::new(parking_lot::Mutex::new(None));
    let next = {
        let scan = Arc::clone(scan);
        let kept = Arc::clone(&kept);
        move |rows_kept: Option<Mask>| -> Box<dyn Planner> {
            *kept.lock() = rows_kept;
            let selection = scan.selection().clone();
            Box::new(ChunkPlanner::new(scan, 0..0, selection, None))
        }
    };
    let mut run = Run::new();
    run.admit(
        Box::new(PrunePlanner::new(
            Arc::clone(scan),
            rows.clone(),
            Box::new(next),
        )),
        WorkScope {
            file_ordinal: 0,
            rows,
        },
        io.session(),
    );
    loop {
        match run.advance()? {
            Progress::Batch(_) => vortex_bail!("pruning alone produced a batch"),
            Progress::Spawn(scope, planner) => {
                run.admit(planner, scope, io.session());
            }
            Progress::RootDone(_) if run.live_roots() > 0 => {}
            Progress::RootDone(_) | Progress::Idle => return Ok(kept.lock().take()),
            Progress::Waiting => std::future::poll_fn(|cx| run.poll_completion(cx)).await?,
        }
    }
}

/// A scan whose filter is `ints > bound`, a dynamic comparison, over `chunks` table chunks whose
/// segment reads are counted.
async fn dynamic_scan(
    chunks: usize,
    bound: &Arc<AtomicI32>,
) -> VortexResult<(Arc<PreparedScan>, Arc<Store>)> {
    let session = new_session().with_tokio();
    let (segments, layout) = source_chunks(&session, Strategy::ZonedTable, chunks).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(ScanCache::with_retained_bytes(0));
    let ints = get_item("ints", root());
    let filter = {
        let bound = Arc::clone(bound);
        dynamic(
            CompareOperator::Gt,
            move || Some(bound.load(Ordering::Relaxed).into()),
            ints.return_dtype(layout.dtype())?,
            true,
            ints,
        )
    };
    let scan = ScanBuilder::new(session, file)
        .with_some_filter(Some(filter.bind(layout.dtype())?))
        .prepare()?;
    Ok((Arc::new(scan), counted))
}

/// Pruning some of a scan's rows again, as an engine does once a dynamic filter has tightened,
/// prunes with the tightened value from the zone maps the first pruning read: it reads no segment,
/// even when nothing is retained.
#[tokio::test]
async fn pruning_again_reuses_the_first_reads() -> VortexResult<()> {
    // Both prunings cover more rows than one filtered chunk, so neither skips the dynamic plan.
    let bound = Arc::new(AtomicI32::new(-1));
    let (scan, counted) = dynamic_scan(200, &bound).await?;

    let all = prune(&scan, scan.rows().clone()).await?;
    let reads = counted.requests();
    assert!(reads > 0, "the first pruning reads the zone maps");
    assert_eq!(all.map(|kept| kept.true_count()), Some(200_000));

    bound.store(2_999, Ordering::Relaxed);
    let part = prune(&scan, 1_000..151_000).await?;
    assert_eq!(part.map(|kept| kept.true_count()), Some(148_000));
    assert_eq!(counted.requests(), reads);
    Ok(())
}

/// A scan of at most one filtered chunk skips the pruning plan of a dynamic conjunct and reads no
/// zone map: its chunk evaluates the conjunct next.
#[tokio::test]
async fn small_scans_skip_dynamic_pruning() -> VortexResult<()> {
    let bound = Arc::new(AtomicI32::new(2_999));
    let (scan, counted) = dynamic_scan(CHUNKS, &bound).await?;

    assert!(prune(&scan, scan.rows().clone()).await?.is_none());
    assert_eq!(counted.requests(), 0);
    Ok(())
}

/// Runs a scan of the `strings` column of `TABLE_CHUNKS` table chunks, filtered on `ints > bound`
/// with a dynamic comparison when there is a bound, over `counted`. Returns the rows it kept and
/// the segment requests it made.
async fn strings_scan(
    session: &VortexSession,
    counted: &Arc<Store>,
    layout: &PlanRef,
    file: ScanInput,
    filter: Option<&Expression>,
    skip_unselective_dynamic: bool,
) -> VortexResult<(Arc<PreparedScan>, usize, usize)> {
    let projection = get_item("strings", root()).bind(layout.dtype())?;
    let scan = Arc::new(
        ScanBuilder::new(session.clone(), file)
            .with_projection(projection)
            .with_some_filter(filter.map(|f| f.bind(layout.dtype())).transpose()?)
            .with_skip_unselective_dynamic(skip_unselective_dynamic)
            .prepare()?,
    );
    let before = counted.requests();
    let rows = run_rows(&scan, scan.rows().clone())
        .await?
        .iter()
        .map(|array| array.len())
        .sum();
    Ok((scan, rows, counted.requests() - before))
}

/// A dynamic conjunct that keeps every row on enough chunks is switched off: later scans neither
/// prune its zones nor read its column, so they read no more than an unfiltered scan. A new dynamic
/// value switches it back on. Without the opt-in it keeps being evaluated.
#[rstest]
#[case::opted_in(true)]
#[case::default(false)]
#[tokio::test]
async fn unselective_dynamic_conjuncts_switch_off_until_their_value_changes(
    #[case] skip: bool,
) -> VortexResult<()> {
    // Five filtered chunks per scan.
    const TABLE_CHUNKS: usize = 600;
    let session = new_session().with_tokio();
    let (segments, layout) = source_chunks(&session, Strategy::ZonedTable, TABLE_CHUNKS).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let file = || -> VortexResult<ScanInput> {
        let mut file = scan_input(&segments, &layout)?;
        file.cache = Some(ScanCache::with_retained_bytes(0));
        Ok(file)
    };
    let shared = file()?;

    let (_, all, unfiltered_reads) =
        strings_scan(&session, &counted, &layout, file()?, None, skip).await?;
    assert_eq!(all, TABLE_CHUNKS * CHUNK_ROWS);

    let bound = Arc::new(AtomicI32::new(-1));
    let ints = get_item("ints", root());
    let filter = {
        let bound = Arc::clone(&bound);
        dynamic(
            CompareOperator::Gt,
            move || Some(bound.load(Ordering::Relaxed).into()),
            ints.return_dtype(layout.dtype())?,
            true,
            ints,
        )
    };

    // The first scan evaluates the conjunct on every chunk, which keeps every row.
    let (scan, rows, first_reads) = strings_scan(
        &session,
        &counted,
        &layout,
        shared.clone(),
        Some(&filter),
        skip,
    )
    .await?;
    assert_eq!(rows, all);
    assert!(first_reads > unfiltered_reads);
    // Every scan records how selective the conjunct was; only an opted-in scan acts on it.
    let plans = scan.filter().expect("the scan has a filter");
    assert!(plans.is_unselective(0));

    let (_, rows, reads) = strings_scan(
        &session,
        &counted,
        &layout,
        shared.clone(),
        Some(&filter),
        skip,
    )
    .await?;
    assert_eq!(rows, all);
    // Filtered and unfiltered scans cut chunks differently, so a switched-off scan can read a few
    // segments fewer than an unfiltered one, but never the filtered column.
    if skip {
        assert!(reads <= unfiltered_reads, "{reads} > {unfiltered_reads}");
    } else {
        assert!(reads > unfiltered_reads);
    }

    // A tightened bound is a new dynamic value, so the conjunct is evaluated again. It now
    // rejects half the rows, so it stays switched on.
    bound.store(299_999, Ordering::Relaxed);
    let (scan, rows, _) =
        strings_scan(&session, &counted, &layout, shared, Some(&filter), skip).await?;
    assert_eq!(rows, all - 300_000);
    let plans = scan.filter().expect("the scan has a filter");
    assert!(!plans.is_unselective(0));
    Ok(())
}

/// A chunk prunes again with a dynamic conjunct whose value changed after its scan was pruned,
/// so the chunks' rows the new value excludes are never read. Without a change, the chunks
/// evaluate the conjunct over all their rows instead.
#[tokio::test]
async fn chunks_prune_again_when_a_dynamic_value_changes() -> VortexResult<()> {
    const TABLE_CHUNKS: usize = 200;
    const BOUND: i32 = 190_999;
    let count = |batches: &[Batch]| batches.iter().map(|batch| batch.array.len()).sum::<usize>();

    // The chunk planner is made before the bound tightens, as after a scan's pruning that kept
    // every row.
    let bound = Arc::new(AtomicI32::new(-1));
    let (scan, changed) = dynamic_scan(TABLE_CHUNKS, &bound).await?;
    let rows = scan.rows().clone();
    let chunks = ChunkPlanner::new(
        Arc::clone(&scan),
        rows.clone(),
        scan.selection().clone(),
        None,
    );
    bound.store(BOUND, Ordering::Relaxed);
    let pruned_again = run_planner(&scan, Box::new(chunks), rows).await?;

    // The chunk planner is made after the bound tightened.
    let (scan, unchanged) = dynamic_scan(TABLE_CHUNKS, &bound).await?;
    let rows = scan.rows().clone();
    let chunks = ChunkPlanner::new(
        Arc::clone(&scan),
        rows.clone(),
        scan.selection().clone(),
        None,
    );
    let evaluated = run_planner(&scan, Box::new(chunks), rows).await?;

    let kept = TABLE_CHUNKS * CHUNK_ROWS - (BOUND as usize + 1);
    assert_eq!(count(&pruned_again), kept);
    assert_eq!(count(&evaluated), kept);
    assert!(
        changed.requests() < unchanged.requests(),
        "{} >= {}",
        changed.requests(),
        unchanged.requests()
    );
    Ok(())
}

/// Scans of one file that share a cache share their filter plans, so the pruning plans run once:
/// the second scan with the same filter re-reads the data it needs but never the zone maps. Each
/// scan binds its own filter and projection, as each partition of an engine does.
#[tokio::test]
async fn shared_cache_prunes_zones_once() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::ZonedTable).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    // Without retained segments, so only the proved zones come from the cache.
    let cache = ScanCache::with_retained_bytes(0);
    file.cache = Some(cache.clone());
    let filter = || gt(get_item("ints", root()), lit(2_999i32)).bind(layout.dtype());
    let projection = || get_item("ints", root()).bind(layout.dtype());

    let mut reads = Vec::new();
    for _ in 0..2 {
        let before = counted.requests();
        let projection = projection()?;
        let scan = ScanBuilder::new(session.clone(), file.clone())
            .with_projection(projection.clone())
            .with_some_filter(Some(filter()?));
        let actual = collect_scan(projection.dtype().clone(), scan).await?;
        assert_eq!(actual.len(), 1_000);
        reads.push(counted.requests() - before);
    }
    let plans = cache.filter_plans(&filter()?, || {
        vortex_bail!("the first scan should have kept its filter plans")
    })?;
    assert_eq!(plans.pruning().count(), 1);
    // Each scan reads the one chunk pruning keeps; only the first reads the zone map.
    assert_eq!(reads, vec![2, 1]);
    Ok(())
}

/// Strict (`skip_unselective_dynamic = false`) and permissive (`skip_unselective_dynamic = true`)
/// scans sharing a `ScanCache` reuse one `FilterPlans`, while only the permissive scan acts on
/// its learned unselective state.
#[tokio::test]
async fn strict_and_permissive_scans_share_filter_plans() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::ZonedTable).await?;
    let cache = ScanCache::default();
    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(cache.clone());
    let ints = get_item("ints", root());
    let filter = dynamic(
        CompareOperator::Gt,
        || Some(0i32.into()),
        ints.return_dtype(layout.dtype())?,
        true,
        ints,
    )
    .bind(layout.dtype())?;

    // A permissive scan populates the cache and learns that the dynamic conjunct is unselective.
    let hint = Arc::new(
        ScanBuilder::new(session.clone(), file.clone())
            .with_some_filter(Some(filter.clone()))
            .with_skip_unselective_dynamic(true)
            .prepare()?,
    );
    for _ in 0..5 {
        drop(run_rows(&hint, hint.rows().clone()).await?);
    }
    assert!(hint.filter().expect("hint filter").is_unselective(0));

    // A strict scan shares the cached plans, yet still evaluates the dynamic conjunct.
    let strict = Arc::new(
        ScanBuilder::new(session.clone(), file.clone())
            .with_some_filter(Some(filter.clone()))
            .prepare()?,
    );
    assert!(std::ptr::eq(
        hint.filter().expect("hint filter"),
        strict.filter().expect("strict filter")
    ));
    let rows: usize = run_rows(&strict, strict.rows().clone())
        .await?
        .iter()
        .map(|array| array.len())
        .sum();
    assert_eq!(rows, CHUNK_ROWS * CHUNKS - 1);

    // Another permissive scan hits the same warm plan and sees the unselective state.
    let hint_again = ScanBuilder::new(session, file)
        .with_some_filter(Some(filter))
        .with_skip_unselective_dynamic(true)
        .prepare()?;
    assert!(hint_again.filter().expect("hint filter").is_unselective(0));
    Ok(())
}

/// Filters referencing `row_idx()` are excluded from metadata-only pruning so `PrunePlanner`
/// neither materializes `[0..file_rows)` nor attempts to execute unresolved `StatFn` nodes.
#[rstest]
#[case::row_idx_only(gt(row_idx(), lit(3_990u64)), 9)]
#[case::row_idx_or_zoned(
    or(
        gt(row_idx(), lit(3_995u64)),
        gt(get_item("ints", root()), lit(3_995i32))
    ),
    4
)]
#[tokio::test]
async fn row_idx_filters_bypass_metadata_only_pruning(
    #[case] filter: Expression,
    #[case] expected_rows: usize,
) -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::ZonedTable).await?;
    let scan = Arc::new(
        builder(&session, &segments, &layout)?
            .with_projection(get_item("ints", root()).bind(layout.dtype())?)
            .with_some_filter(Some(filter.bind(layout.dtype())?))
            .prepare()?,
    );
    assert_eq!(scan.filter().expect("filter plans").pruning().count(), 0);
    let rows: usize = run_rows(&scan, scan.rows().clone())
        .await?
        .iter()
        .map(|array| array.len())
        .sum();
    assert_eq!(rows, expected_rows);
    Ok(())
}

/// Builds a 16-row table `{a: i32, b: i32}` with 4 zones of 4 rows each:
/// - `a`: zones `[0..3], [4..7], [8..11], [12..15]` (optionally with null stats for `a_null_zone`)
/// - `b`: zones `[12..15], [8..11], [4..7], [0..3]` (reverse order)
fn zoned_two_column_input(
    with_zones: bool,
    a_null_zone: Option<i32>,
) -> VortexResult<(ScanInput, Arc<Store>)> {
    const ZONE_ROWS: i32 = 4;
    const ZONES: i32 = 4;
    const TOTAL_ROWS: u64 = 16;

    let store = Arc::new(Store::default());
    let i32_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let min_fn = Min.bind(NumericalAggregateOpts::skip_nans());
    let max_fn = Max.bind(NumericalAggregateOpts::skip_nans());

    let make_col = |zone_order: &[i32],
                    bounds: &[(Option<i32>, Option<i32>)]|
     -> VortexResult<PlanRef> {
        let chunks = zone_order
            .iter()
            .map(|&z| {
                let start = z * ZONE_ROWS;
                store.flat(&PrimitiveArray::from_iter(start..start + ZONE_ROWS).into_array())
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let data = ConcatPlan::try_new(i32_dtype.clone(), chunks)?.into_plan();
        if !with_zones {
            return Ok(data);
        }
        let mins = PrimitiveArray::from_option_iter(bounds.iter().map(|(lo, _)| *lo)).into_array();
        let maxs = PrimitiveArray::from_option_iter(bounds.iter().map(|(_, hi)| *hi)).into_array();
        let table = StructArray::from_fields(&[
            (min_fn.to_string().as_str(), mins),
            (max_fn.to_string().as_str(), maxs),
        ])?
        .into_array();
        let zones = store.flat(&table)?;
        Ok(ZonedPlan::new(
            data,
            zones,
            usize::try_from(ZONE_ROWS)?,
            vec![min_fn.clone(), max_fn.clone()].into(),
        )
        .into_plan())
    };

    let a_zones: Vec<i32> = (0..ZONES).collect();
    let b_zones: Vec<i32> = (0..ZONES).rev().collect();
    let a_bounds: Vec<_> = a_zones
        .iter()
        .map(|&z| {
            if a_null_zone == Some(z) {
                (None, None)
            } else {
                let lo = z * ZONE_ROWS;
                (Some(lo), Some(lo + ZONE_ROWS - 1))
            }
        })
        .collect();
    let b_bounds: Vec<_> = b_zones
        .iter()
        .map(|&z| {
            let lo = z * ZONE_ROWS;
            (Some(lo), Some(lo + ZONE_ROWS - 1))
        })
        .collect();

    let dtype = DType::Struct(
        StructFields::from_iter([("a", i32_dtype.clone()), ("b", i32_dtype.clone())]),
        Nullability::NonNullable,
    );
    let plan = struct_plan(
        TOTAL_ROWS,
        dtype,
        vec![
            make_col(&a_zones, &a_bounds)?,
            make_col(&b_zones, &b_bounds)?,
        ],
    );
    Ok((store.input(plan), store))
}

fn zoned_two_column_scan(
    filter: Option<Expression>,
    with_zones: bool,
    a_null_zone: Option<i32>,
) -> VortexResult<(Arc<PreparedScan>, Arc<Store>)> {
    let (input, store) = zoned_two_column_input(with_zones, a_null_zone)?;
    let dtype = input.dtype.clone();
    let mut builder = ScanBuilder::new(SESSION.clone(), input);
    if let Some(expr) = filter {
        builder = builder.with_some_filter(Some(expr.bind(&dtype)?));
    }
    Ok((Arc::new(builder.prepare()?), store))
}

#[tokio::test]
async fn prune_masks_cover_conjunction_disjunction_unknown_stats_and_subranges() -> VortexResult<()>
{
    let cases = [
        // `a > 3 AND b > 3`: `a` keeps zones 1..=3 (4..16), `b` keeps zones 0..=2 (0..12) -> 4..12.
        (
            and(
                gt(get_item("a", root()), lit(3i32)),
                gt(get_item("b", root()), lit(3i32)),
            ),
            None,
            0..16,
            Mask::from_iter((0..16).map(|row| (4..12).contains(&row))),
        ),
        // `a < 4 OR a > 11`: zones 1 and 2 excluded; zones 0 and 3 survive.
        (
            or(
                lt(get_item("a", root()), lit(4i32)),
                gt(get_item("a", root()), lit(11i32)),
            ),
            None,
            0..16,
            Mask::from_iter((0..16).map(|row| !(4..12).contains(&row))),
        ),
        // Zone 0 has null stats so `a > 11` conservatively keeps zone 0 and zone 3; subrange 2..14
        // clips both ends.
        (
            gt(get_item("a", root()), lit(11i32)),
            Some(0),
            2..14,
            Mask::from_iter((2..14).map(|row| !(4..12).contains(&row))),
        ),
    ];

    for (filter, a_null_zone, rows, expected) in cases {
        let (scan, _) = zoned_two_column_scan(Some(filter), true, a_null_zone)?;
        assert_eq!(prune(&scan, rows).await?, Some(expected));
    }
    Ok(())
}

/// A proof that spans several columns still prunes with the columns whose zone maps store the
/// statistic their part reads, when the zone map of another column does not.
#[tokio::test]
async fn proof_over_columns_prunes_when_one_zone_map_lacks_its_statistic() -> VortexResult<()> {
    const ZONE_ROWS: i32 = 4;
    let store = Arc::new(Store::default());
    let i32_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let min = Min.bind(NumericalAggregateOpts::skip_nans());
    let max = Max.bind(NumericalAggregateOpts::skip_nans());
    // A column holding `0..16` in zones of 4 rows, whose zone map stores `aggregate_fns`.
    let column = |aggregate_fns: Vec<AggregateFnRef>| -> VortexResult<PlanRef> {
        let data = store.flat(&PrimitiveArray::from_iter(0..4 * ZONE_ROWS).into_array())?;
        let fields = aggregate_fns
            .iter()
            .map(|aggregate_fn| {
                let first = if aggregate_fn == &min {
                    0
                } else {
                    ZONE_ROWS - 1
                };
                let states = (0..4).map(|zone| Some(zone * ZONE_ROWS + first));
                (
                    aggregate_fn.to_string(),
                    PrimitiveArray::from_option_iter(states).into_array(),
                )
            })
            .collect::<Vec<_>>();
        let zones = store.flat(&StructArray::from_fields(&fields)?.into_array())?;
        Ok(ZonedPlan::new(
            data,
            zones,
            usize::try_from(ZONE_ROWS)?,
            aggregate_fns.into(),
        )
        .into_plan())
    };
    let dtype = DType::Struct(
        StructFields::from_iter(["a", "b", "c"].map(|name| (name, i32_dtype.clone()))),
        Nullability::NonNullable,
    );
    // The zone map of `b` stores no max.
    let plan = struct_plan(
        16,
        dtype.clone(),
        vec![
            column(vec![min.clone(), max.clone()])?,
            column(vec![min.clone()])?,
            column(vec![min.clone(), max.clone()])?,
        ],
    );
    // The proof is `(max(a) <= 11 or max(b) <= -1) and (min(c) > 100 or max(c) < 100)`.
    let filter = or(
        and(
            gt(get_item("a", root()), lit(11i32)),
            gt(get_item("b", root()), lit(-1i32)),
        ),
        eq(get_item("c", root()), lit(100i32)),
    );
    let scan = Arc::new(
        ScanBuilder::new(SESSION.clone(), store.input(plan))
            .with_some_filter(Some(filter.bind(&dtype)?))
            .prepare()?,
    );

    // The max of `a` prunes its first three zones.
    assert_eq!(
        prune(&scan, 0..16).await?,
        Some(Mask::from_iter((0..16).map(|row| row >= 12)))
    );
    Ok(())
}

#[tokio::test]
async fn all_pruned_first_conjunct_short_circuits_second_conjunct_and_continuation()
-> VortexResult<()> {
    // Wrap the store so fetching column `b`'s zone map returns corrupt bytes: prefetch IO still
    // succeeds, but evaluating the second conjunct would fail to decode it.
    struct CorruptSecondZoneMap {
        inner: Arc<Store>,
        corrupt_segment: crate::source::SegmentId,
    }
    impl SegmentSource for CorruptSecondZoneMap {
        fn request(&self, id: crate::source::SegmentId) -> crate::source::SegmentFuture {
            if id == self.corrupt_segment {
                return Box::pin(futures::future::ready(Ok(
                    vortex_array::buffer::BufferHandle::new_host(vortex_buffer::ByteBuffer::from(
                        vec![0u8; 4],
                    )),
                )));
            }
            self.inner.request(id)
        }
    }

    let filter = and(
        gt(get_item("a", root()), lit(100i32)),
        gt(get_item("b", root()), lit(0i32)),
    );
    let (mut input, store) = zoned_two_column_input(true, None)?;
    // `zoned_two_column_input` appends `b`'s zone map as the last segment in `store`.
    let b_zone_seg = crate::source::SegmentId::try_from(store.len() - 1)?;
    let dtype = input.dtype.clone();
    input.segments = Arc::new(CorruptSecondZoneMap {
        inner: Arc::clone(&store),
        corrupt_segment: b_zone_seg,
    });
    let scan = Arc::new(
        ScanBuilder::new(SESSION.clone(), input)
            .with_some_filter(Some(filter.bind(&dtype)?))
            .prepare()?,
    );

    let called = Arc::new(AtomicBool::new(false));
    let next = {
        let scan = Arc::clone(&scan);
        let called = Arc::clone(&called);
        move |_mask: Option<Mask>| -> Box<dyn Planner> {
            called.store(true, Ordering::SeqCst);
            let selection = scan.selection().clone();
            Box::new(ChunkPlanner::new(scan, 0..0, selection, None))
        }
    };
    let io = scan.io();
    let mut run = Run::new();
    run.admit(
        Box::new(PrunePlanner::new(Arc::clone(&scan), 0..16, Box::new(next))),
        WorkScope {
            file_ordinal: 0,
            rows: 0..16,
        },
        io.session(),
    );
    loop {
        match run.advance()? {
            Progress::Batch(_) => vortex_bail!("pruning alone produced a batch"),
            Progress::Spawn(scope, planner) => {
                run.admit(planner, scope, io.session());
            }
            Progress::RootDone(_) if run.live_roots() > 0 => {}
            Progress::RootDone(_) | Progress::Idle => break,
            Progress::Waiting => std::future::poll_fn(|cx| run.poll_completion(cx)).await?,
        }
    }
    assert!(
        !called.load(Ordering::SeqCst),
        "continuation must not run when the first conjunct prunes every row"
    );
    Ok(())
}

#[test]
fn prune_planner_handles_unprunable_scans_and_prefetches_all_zone_maps() -> VortexResult<()> {
    // Unprunable scan continues immediately with `None` and issues zero IO.
    let (unprunable, store) =
        zoned_two_column_scan(Some(gt(get_item("a", root()), lit(5i32))), false, None)?;
    let kept = Arc::new(parking_lot::Mutex::new(Some(Mask::new_true(0))));
    let next = {
        let scan = Arc::clone(&unprunable);
        let kept = Arc::clone(&kept);
        Box::new(move |mask| {
            *kept.lock() = mask;
            let selection = scan.selection().clone();
            Box::new(ChunkPlanner::new(scan, 0..0, selection, None)) as Box<dyn Planner>
        })
    };
    let mut planner = PrunePlanner::new(Arc::clone(&unprunable), 0..16, next);
    assert_eq!(planner.state(), State::NeedsCompute);
    let PlannerOutput::Planner(scope, _) = planner.compute()? else {
        vortex_bail!("unprunable filter must continue immediately to next planner");
    };
    assert_eq!(scope.rows, 0..16);
    assert!(kept.lock().is_none());
    assert_eq!(store.requests(), 0);

    // Prunable conjunction publishes prefetch hints for both columns' zone maps on first compute.
    let filter = and(
        gt(get_item("a", root()), lit(3i32)),
        gt(get_item("b", root()), lit(3i32)),
    );
    let (prunable, _) = zoned_two_column_scan(Some(filter), true, None)?;
    let mut planner = PrunePlanner::new(
        prunable,
        0..16,
        Box::new(|_| unreachable!("not reached before IO")),
    );
    let PlannerOutput::NeedsIO(batch) = planner.compute()? else {
        vortex_bail!("expected prefetch hints for both columns' zone maps");
    };
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|req| req.intent == IoIntent::Prefetch));
    assert_ne!(batch[0].request, batch[1].request);
    assert_ne!(batch[0].target, batch[1].target);
    Ok(())
}

/// A table with a nullable struct `s` (containing `x: i64`, `f: f64`, and nested nullable struct
/// `b: { x: i64 }?`) and a sibling column `y`, with stored-value zone maps on each leaf column.
///
/// In zone 0, `s.f` stores `NaN` in rows hidden by `s` (odd rows), so its stored `nan_count > 0`
/// even though all visible values are finite; zone 1 has no `NaN`s.
fn nullable_struct_with_zones(store: &Store) -> VortexResult<PlanRef> {
    let zones = 2;
    let rows = (zones * CHUNK_ROWS) as u64;
    let col_dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let float_dtype = DType::Primitive(PType::F64, Nullability::NonNullable);

    let make_validity = || -> VortexResult<PlanRef> {
        let chunks = (0..zones)
            .map(|_| {
                store.flat(
                    &BoolArray::from_iter((0..CHUNK_ROWS).map(|row| row % 2 == 0)).into_array(),
                )
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(ConcatPlan::try_new(DType::Bool(Nullability::NonNullable), chunks)?.into_plan())
    };

    let zoned_col = || -> VortexResult<PlanRef> {
        let data = (0..zones)
            .map(|zone| {
                let first_row = i64::try_from(zone * CHUNK_ROWS)?;
                let values = Buffer::from_iter(first_row..first_row + i64::try_from(CHUNK_ROWS)?);
                store.flat(&values.into_array())
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let data = ConcatPlan::try_new(col_dtype.clone(), data)?.into_plan();

        let min = Min.bind(NumericalAggregateOpts::skip_nans());
        let max = Max.bind(NumericalAggregateOpts::skip_nans());
        let null_count = NullCount.bind(EmptyOptions);
        let table = StructArray::from_fields(&[
            (
                min.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some(0i64), Some(1000)]).into_array(),
            ),
            (
                max.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some(999i64), Some(1999)]).into_array(),
            ),
            (
                null_count.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some(0u64), Some(0)]).into_array(),
            ),
        ])?
        .into_array();

        Ok(ZonedPlan::new(
            data,
            store.flat(&table)?,
            CHUNK_ROWS,
            vec![min, max, null_count].into(),
        )
        .into_plan())
    };

    let zoned_float = || -> VortexResult<PlanRef> {
        let data = (0..zones)
            .map(|zone| {
                let first_row = zone * CHUNK_ROWS;
                let values = Buffer::from_iter((0..CHUNK_ROWS).map(|row| {
                    if zone == 0 && row % 2 != 0 {
                        f64::NAN
                    } else {
                        (first_row + row) as f64
                    }
                }));
                store.flat(&values.into_array())
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let data = ConcatPlan::try_new(float_dtype.clone(), data)?.into_plan();

        let min = Min.bind(NumericalAggregateOpts::skip_nans());
        let max = Max.bind(NumericalAggregateOpts::skip_nans());
        let nan_count = NanCount.bind(EmptyOptions);
        let table = StructArray::from_fields(&[
            (
                min.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some(0.0f64), Some(1000.0)]).into_array(),
            ),
            (
                max.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some(998.0f64), Some(1999.0)]).into_array(),
            ),
            (
                nan_count.to_string().as_str(),
                PrimitiveArray::from_option_iter([Some((CHUNK_ROWS / 2) as u64), Some(0)])
                    .into_array(),
            ),
        ])?
        .into_array();

        Ok(ZonedPlan::new(
            data,
            store.flat(&table)?,
            CHUNK_ROWS,
            vec![min, max, nan_count].into(),
        )
        .into_plan())
    };

    let inner_dtype = DType::Struct(
        StructFields::new(["x"].into(), vec![col_dtype.clone()]),
        Nullability::Nullable,
    );
    let inner_struct = struct_plan(
        rows,
        inner_dtype.clone(),
        vec![make_validity()?, zoned_col()?],
    );
    let float_col = zoned_float()?;
    let outer_dtype = DType::Struct(
        StructFields::new(
            ["x", "f", "b"].into(),
            vec![col_dtype.clone(), float_dtype, inner_dtype],
        ),
        Nullability::Nullable,
    );
    let outer_struct = struct_plan(
        rows,
        outer_dtype.clone(),
        vec![make_validity()?, zoned_col()?, float_col, inner_struct],
    );
    let sibling = zoned_col()?;
    let root_dtype = DType::Struct(
        StructFields::new(["s", "y"].into(), vec![outer_dtype, col_dtype]),
        Nullability::NonNullable,
    );

    Ok(struct_plan(rows, root_dtype, vec![outer_struct, sibling]))
}

#[rstest]
#[case::null_check(is_null(get_item("x", get_item("s", root()))), 0)]
#[case::multi_level_dropped(
    or(
        is_null(get_item("x", get_item("s", root()))),
        not_eq(get_item("x", get_item("s", root())), lit(5i64)),
    ),
    0
)]
#[case::float_not_eq_dropped(not_eq(get_item("f", get_item("s", root())), lit(5.0f64)), 0)]
#[case::bound(lt(get_item("x", get_item("s", root())), lit(10i64)), 1)]
#[case::nested_bound(lt(get_item("x", get_item("b", get_item("s", root()))), lit(10i64)), 1)]
#[case::float_is_nan(is_nan(get_item("f", get_item("s", root()))), 1)]
#[case::always_false(lit(false), 1)]
fn nullable_struct_pruning_plans(
    #[case] filter: Expression,
    #[case] pruning_plans: usize,
) -> VortexResult<()> {
    let store = Store::default();
    let root = nullable_struct_with_zones(&store)?;
    let plans = FilterPlans::new(filter.bind(root.dtype())?, &root, &new_session())?;

    assert_eq!(plans.pruning().count(), pruning_plans);
    Ok(())
}

/// An outer `NOT` above a multi-column proof must keep the nullable struct's branch exact:
/// weakening a sub-proof under `NOT` would make the outer proof more true and skip matching zones.
#[rstest]
#[case::monotone_and(false, true)]
#[case::outer_not(true, false)]
fn outer_not_prevents_weakening_nullable_struct_pruning_proof(
    #[case] negated: bool,
    #[case] expected_metadata_only: bool,
) -> VortexResult<()> {
    let store = Store::default();
    let table = nullable_struct_with_zones(&store)?;
    let session = new_session();
    let max_agg = Max.bind(NumericalAggregateOpts::skip_nans());

    let sx = get_item("x", get_item("s", root()));
    let y = get_item("y", root());
    let mut proof = and(
        lt_eq(stats::stat(sx, max_agg.clone()), lit(5i64)),
        lt_eq(stats::stat(y, max_agg), lit(5i64)),
    );
    if negated {
        proof = not(proof);
    }

    let plan = optimize_pruning(
        plan_row_idx_expression(proof.bind(table.dtype())?, table, &session)?,
        &session,
    )?;

    assert_eq!(filter::metadata_only(&plan)?, expected_metadata_only);
    Ok(())
}

/// End-to-end Scan V2 pruning beneath a nullable struct: a bound filter skips the unmatching zone
/// and returns only visible matching rows, while `is_null` ignores the stored null count.
#[tokio::test]
async fn nullable_struct_scan_prunes_bounds_and_preserves_parent_nulls() -> VortexResult<()> {
    let store = Arc::new(Store::default());
    let table = nullable_struct_with_zones(&store)?;
    let session = new_session().with_tokio();
    let projection = get_item("y", root()).bind(table.dtype())?;
    let sx = get_item("x", get_item("s", root()));

    // Bound filter prunes zone 1 (min = 1000 >= 10) and reads only zone 0 plus the zone map.
    let before = store.requests();
    let scan = builder(&session, &store, &table)?
        .with_projection(projection.clone())
        .with_some_filter(Some(lt(sx.clone(), lit(10i64)).bind(table.dtype())?));
    let actual = collect_scan(projection.dtype().clone(), scan).await?;
    assert_arrays_eq!(
        actual,
        buffer![0i64, 2, 4, 6, 8].into_array(),
        &mut session.create_execution_ctx()
    );
    assert_eq!(store.requests() - before, 4);

    // `is_null` must not trust stored `null_count = 0`; every odd row is null because `s` is null.
    let scan = builder(&session, &store, &table)?
        .with_projection(projection.clone())
        .with_some_filter(Some(is_null(sx).bind(table.dtype())?));
    let actual = collect_scan(projection.dtype().clone(), scan).await?;
    assert_eq!(actual.len(), CHUNK_ROWS);

    // Nested nullable struct `s.b.x < 10` also prunes zone 1 and reads only zone 0.
    let sbx = get_item("x", get_item("b", get_item("s", root())));
    let before = store.requests();
    let scan = builder(&session, &store, &table)?
        .with_projection(projection.clone())
        .with_some_filter(Some(lt(sbx, lit(10i64)).bind(table.dtype())?));
    let actual = collect_scan(projection.dtype().clone(), scan).await?;
    assert_arrays_eq!(
        actual,
        buffer![0i64, 2, 4, 6, 8].into_array(),
        &mut session.create_execution_ctx()
    );
    assert_eq!(store.requests() - before, 5);

    // Hidden `NaN`s in zone 0 keep `AllNonNan` false (conservative), while zone 1 (`nan_count = 0`)
    // is pruned by `is_nan(s.f)` and exact filtering returns no rows.
    let sf = get_item("f", get_item("s", root()));
    let before = store.requests();
    let scan = builder(&session, &store, &table)?
        .with_projection(projection.clone())
        .with_some_filter(Some(is_nan(sf).bind(table.dtype())?));
    let actual = collect_scan(projection.dtype().clone(), scan).await?;
    assert_eq!(actual.len(), 0);
    // Reads the zone map plus zone 0 (`s.validity`, `s.f`, `y`), skipping zone 1.
    assert_eq!(store.requests() - before, 4);
    Ok(())
}

/// Repeated static filter expressions reuse their evaluated results across scans sharing a
/// [`ScanCache`] with expression caching enabled without re-reading the filtered column, even
/// when bound separately.
#[tokio::test]
async fn shared_cache_reuses_evaluated_filter_expressions() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    // Disable retained segments so only the eval cache can avoid re-reading `ints`.
    file.cache = Some(ScanCache::with_retained_bytes(0).with_eval_cache_bytes(16 << 20));
    let filter = || gt(get_item("ints", root()), lit(2_999i32)).bind(layout.dtype());
    let projection = || get_item("strings", root()).bind(layout.dtype());

    let mut reads = Vec::new();
    for _ in 0..2 {
        let before = counted.requests();
        let proj = projection()?;
        let scan = ScanBuilder::new(session.clone(), file.clone())
            .with_projection(proj.clone())
            .with_some_filter(Some(filter()?));
        let actual = collect_scan(proj.dtype().clone(), scan).await?;
        assert_eq!(actual.len(), 1_000);
        reads.push(counted.requests() - before);
    }
    // Scan 1 reads the 4 `ints` chunks for the filter plus the 4 announced `strings` chunks.
    // Scan 2 reuses the cached filter evaluations, saving all 4 `ints` segment reads.
    assert_eq!(reads[0] - reads[1], CHUNKS);
    Ok(())
}

/// A cached computed projection serves subsequent full and sparse scans with zero segment reads,
/// while the default zero eval-cache budget re-reads every time.
#[tokio::test]
async fn shared_cache_reuses_computed_projection_for_full_and_sparse_scans() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let expr =
        || numeric(NumericOperator::Add, get_item("ints", root()), lit(10i32)).bind(layout.dtype());

    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(ScanCache::with_retained_bytes(0).with_eval_cache_bytes(16 << 20));

    let before = counted.requests();
    let proj = expr()?;
    let first = collect_scan(
        proj.dtype().clone(),
        ScanBuilder::new(session.clone(), file.clone()).with_projection(proj),
    )
    .await?;
    assert_eq!(counted.requests() - before, CHUNKS);
    assert_eq!(first.len(), CHUNKS * CHUNK_ROWS);

    // Second full scan reuses cached evaluations with zero reads.
    let before = counted.requests();
    let proj = expr()?;
    let second = collect_scan(
        proj.dtype().clone(),
        ScanBuilder::new(session.clone(), file.clone()).with_projection(proj),
    )
    .await?;
    assert_eq!(counted.requests() - before, 0);
    assert_arrays_eq!(second, first, &mut session.create_execution_ctx());

    // Sparse follow-up scan over the same cached expression also reads zero segments.
    let before = counted.requests();
    let proj = expr()?;
    let sparse = collect_scan(
        proj.dtype().clone(),
        ScanBuilder::new(session.clone(), file)
            .with_projection(proj)
            .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(vec![
                5u64, 1_500, 3_999,
            ]))?),
    )
    .await?;
    assert_eq!(counted.requests() - before, 0);
    assert_arrays_eq!(
        sparse,
        PrimitiveArray::from_iter([15i32, 1_510, 4_009]),
        &mut session.create_execution_ctx()
    );

    // Default zero eval-cache budget disables expression caching, so every scan reads again.
    let mut uncached = scan_input(&segments, &layout)?;
    uncached.cache = Some(ScanCache::with_retained_bytes(0));
    for _ in 0..2 {
        let before = counted.requests();
        let proj = expr()?;
        drop(
            collect_scan(
                proj.dtype().clone(),
                ScanBuilder::new(session.clone(), uncached.clone()).with_projection(proj),
            )
            .await?,
        );
        assert_eq!(counted.requests() - before, CHUNKS);
    }
    Ok(())
}

/// Expressions containing `row_idx()` depend on `row_offset` and are never cached across scans.
#[tokio::test]
async fn row_idx_expressions_are_not_cached_across_row_offsets() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(ScanCache::with_retained_bytes(0).with_eval_cache_bytes(16 << 20));
    let proj = numeric(NumericOperator::Add, row_idx(), lit(1u64)).bind(layout.dtype())?;

    // Use 128 rows (>= MIN_SUBRANGE_CACHE_ROWS) so the test genuinely exercises cache admission.
    for offset in [0u64, 10_000] {
        let actual = collect_scan(
            proj.dtype().clone(),
            ScanBuilder::new(session.clone(), file.clone())
                .with_projection(proj.clone())
                .with_row_offset(offset)
                .with_row_range(0..128),
        )
        .await?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter(offset + 1..offset + 129),
            &mut session.create_execution_ctx()
        );
    }
    Ok(())
}

/// A childless `SyntheticPlan` whose output depends on `compiler.row_offset()` must not be
/// assumed deterministic or cached across executions with different row offsets.
#[test]
fn synthetic_row_offset_leaf_is_not_cached() -> VortexResult<()> {
    use crate::execution::operators::OnceSource;
    use crate::execution::pipeline::Chain;
    use crate::execution::pipeline::Scan;
    use crate::execution::pipeline::Split;
    use crate::execution::pipeline::Turn;
    use crate::execution::pipeline::ValueCache;
    use crate::plan::EvalPlan;
    use crate::plan::pipeline::synthetic::SyntheticPlan;

    let session = new_session();
    let leaf = SyntheticPlan::new(
        DType::Primitive(PType::U64, Nullability::NonNullable),
        128,
        Vec::new(),
        |rows, _mask, compiler| {
            let offset = compiler.row_offset();
            let array =
                PrimitiveArray::from_iter(rows.start + offset..rows.end + offset).into_array();
            Ok(Some(Chain::new(OnceSource::new(array))))
        },
    )
    .into_plan();
    let expr = numeric(NumericOperator::Add, root(), lit(1u64)).bind(leaf.dtype())?;
    let plan = EvalPlan::try_new(expr, leaf)?.into_plan();
    let cache = ValueCache::with_eval_cache_bytes(16 << 20);

    for offset in [0u64, 10_000] {
        let mut scan = Scan::try_new(session.clone(), plan.clone(), vec![Split::all(0..128)])?
            .with_row_offset(offset)
            .with_value_cache(cache.clone());
        let mut outputs = Vec::new();
        loop {
            match scan.step()? {
                Turn::Output(_, arr) => outputs.push(arr),
                Turn::Done => break,
                Turn::Read(_) | Turn::Waiting => unreachable!("synthetic plan issues no reads"),
            }
        }
        assert_eq!(outputs.len(), 1);
        assert_arrays_eq!(
            outputs.pop().unwrap(),
            PrimitiveArray::from_iter(offset + 1..offset + 129),
            &mut session.create_execution_ctx()
        );
    }
    Ok(())
}

/// Expressions containing dynamic values are never cached across updates.
#[tokio::test]
async fn dynamic_expressions_are_not_cached_across_updates() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(ScanCache::with_retained_bytes(0).with_eval_cache_bytes(16 << 20));

    let bound = Arc::new(AtomicI32::new(3_995));
    let value = Arc::clone(&bound);
    let ints = get_item("ints", root());
    let pred = dynamic(
        CompareOperator::Gt,
        move || Some(value.load(Ordering::Relaxed).into()),
        ints.return_dtype(layout.dtype())?,
        true,
        ints,
    )
    .bind(layout.dtype())?;

    let first = collect_scan(
        layout.dtype().clone(),
        ScanBuilder::new(session.clone(), file.clone()).with_some_filter(Some(pred.clone())),
    )
    .await?;
    assert_eq!(first.len(), 4);

    bound.store(3_998, Ordering::Relaxed);
    let second = collect_scan(
        layout.dtype().clone(),
        ScanBuilder::new(session, file).with_some_filter(Some(pred)),
    )
    .await?;
    assert_eq!(second.len(), 1);
    Ok(())
}

/// A cold 1-row sparse scan must not cache tiny trimmed sub-ranges into the eval cache.
#[tokio::test]
async fn sparse_single_row_scan_does_not_pollute_eval_cache() -> VortexResult<()> {
    let session = new_session().with_tokio();
    let (segments, layout) = source(&session, Strategy::Table).await?;
    let counted = Arc::clone(&segments);
    let segments = Arc::clone(&counted);
    let mut file = scan_input(&segments, &layout)?;
    file.cache = Some(ScanCache::with_retained_bytes(0).with_eval_cache_bytes(16 << 20));
    let expr =
        || numeric(NumericOperator::Add, get_item("ints", root()), lit(10i32)).bind(layout.dtype());

    for _ in 0..2 {
        let before = counted.requests();
        let proj = expr()?;
        let actual = collect_scan(
            proj.dtype().clone(),
            ScanBuilder::new(session.clone(), file.clone())
                .with_projection(proj)
                .with_row_indices(StrictSortedBuffer::try_new(Buffer::from(vec![5u64]))?),
        )
        .await?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter([15i32]),
            &mut session.create_execution_ctx()
        );
        // Because the 1-row trimmed sub-range is not cached, the second cold sparse scan still
        // reads the chunk rather than serving a cached 1-row entry.
        assert_eq!(counted.requests() - before, 1);
    }
    Ok(())
}
