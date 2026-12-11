// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::BitAnd;
use std::sync::Arc;
use std::sync::OnceLock;

use hegel::TestCase;
use hegel::generators as gs;
use rstest::fixture;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::RESERVED_VALIDITY_FIELD_NAME;
use vortex_array::dtype::StructFields;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::mask;
use vortex_expr::not;
use vortex_expr::or;
use vortex_expr::pack;
use vortex_expr::root;
use vortex_functions::expr::is_null;
use vortex_functions::expr::select;
use vortex_functions::expr::select_exclude;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::registry::ReadContext;

use super::Partitioned;
use super::StructReader;
use crate::BoundaryMode;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::children::OwnedLayoutChildren;
use crate::expr_cache::WeakExprCache;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::flat::FlatLayout;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::list::writer::ListLayoutStrategy;
use crate::layouts::repartition::RepartitionStrategy;
use crate::layouts::repartition::RepartitionWriterOptions;
use crate::layouts::struct_::StructLayout;
use crate::layouts::table::TableStrategy;
use crate::layouts::zoned::writer::ZonedLayoutOptions;
use crate::layouts::zoned::writer::ZonedStrategy;
use crate::scan::split_by::SplitBy;
use crate::scan::split_by::register_boundaries;
use crate::segments::CountingSegmentSource;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::test::SESSION;
use crate::test::new_session;

#[fixture]
fn empty_struct() -> (Arc<dyn SegmentSource>, LayoutRef) {
    let ctx = ArrayContext::empty();

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ctx.into(),
                segments2,
                StructArray::try_new(
                    Vec::<FieldName>::new().into(),
                    vec![],
                    5,
                    Validity::NonNullable,
                )
                .vortex_expect("valid empty struct")
                .into_array()
                .to_array_stream()
                .sequenced(ptr),
                eof,
                &session,
            )
            .await
    })
    .vortex_expect("write empty struct layout");

    (segments, layout)
}

/// A leaf writer that chunks every `rows` rows.
fn chunked_every(rows: usize) -> Arc<dyn LayoutStrategy> {
    Arc::new(RepartitionStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: rows,
            block_size_target: None,
            canonicalize: false,
        },
    ))
}

/// A struct of 12,000 rows whose field `a` chunks every 1,000 rows and `b` every 3,000,
/// written in `pieces` pushes. With `chunked`, the struct is itself a chunk of a chunked layout
/// per push.
fn misaligned_struct_layout(
    pieces: usize,
    chunked: bool,
    nullable: bool,
) -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
    let ctx = ArrayContext::empty();
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let table = TableStrategy::new(chunked_every(2000), chunked_every(1000))
        .with_field_writer(FieldPath::from_name("b"), chunked_every(3000));
    let strategy: Arc<dyn LayoutStrategy> = if chunked {
        Arc::new(ChunkedLayoutStrategy::new(table))
    } else {
        Arc::new(table)
    };
    let rows = 12_000 / pieces;
    let chunks = (0..pieces)
        .map(|piece| {
            let start = i32::try_from(piece * rows)?;
            let end = start + i32::try_from(rows)?;
            Ok(StructArray::try_from_iter_with_validity(
                [
                    ("a", PrimitiveArray::from_iter(start..end).into_array()),
                    ("b", PrimitiveArray::from_iter(start..end).into_array()),
                ],
                if nullable {
                    Validity::Array(
                        BoolArray::from_iter((start..end).map(|row| row % 2 == 0)).into_array(),
                    )
                } else {
                    Validity::NonNullable
                },
            )?
            .into_array())
        })
        .collect::<VortexResult<Vec<ArrayRef>>>()?;
    let dtype = chunks[0].dtype().clone();
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ctx.into(),
                segments2,
                ChunkedArray::try_new(chunks, dtype)?
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                eof,
                &session,
            )
            .await
    })?;
    Ok((segments, layout))
}

/// A struct of 6,400 rows: field `a` is chunked every 150 rows, and field `l` is a list layout
/// with four elements per row, chunked every four elements. The list reader maps them to its
/// grid of 64 cells, one every 100 rows.
fn struct_with_list_layout() -> VortexResult<(Arc<dyn SegmentSource>, LayoutRef)> {
    let rows = 6_400u32;
    let mut ctx = SESSION.create_execution_ctx();
    let list = ListArray::try_new(
        PrimitiveArray::from_iter(0..rows * 4).into_array(),
        PrimitiveArray::from_iter((0..=rows).map(|row| row * 4)).into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let array = StructArray::try_from_iter([
        ("a", PrimitiveArray::from_iter(0..rows).into_array()),
        ("l", list),
    ])?
    .into_array();

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    )
    .with_field_writer(FieldPath::from_name("a"), chunked_every(150))
    .with_field_writer(
        FieldPath::from_name("l"),
        Arc::new(ListLayoutStrategy::default().with_elements(chunked_every(4))),
    );

    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments2,
                array.to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await
    })?;
    Ok((segments, layout))
}

#[test]
fn list_grid_boundaries_survive_sub_splitting() -> VortexResult<()> {
    let (segments, layout) = struct_with_list_layout()?;
    let grid = (0..=64).map(|cell| cell * 100).collect::<Vec<u64>>();

    let a_chunk_ends = (1..43).map(|chunk| chunk * 150).collect::<Vec<u64>>();
    let mut expected = grid.clone();
    expected.extend(&a_chunk_ends);
    expected.sort_unstable();
    expected.dedup();

    // Only the list has the grid boundaries, but they are pinned, not soft. The chunk ends of
    // `a` that are not on the grid are soft.
    let (boundaries, soft) = boundaries_and_soft(Arc::clone(&segments), &layout)?;
    assert_eq!(boundaries, expected);

    let off_grid = a_chunk_ends
        .into_iter()
        .filter(|row| row % 100 != 0)
        .collect::<Vec<u64>>();
    assert_eq!(soft, off_grid);

    // The scan merges the soft slivers away and keeps the grid.
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    let splits = SplitBy::default().splits(reader.as_ref(), &(0..6_400), &[FieldMask::All])?;
    assert_eq!(splits, grid);
    Ok(())
}

/// Registers `layout`'s boundaries over its rows, as a scan does.
fn boundaries_and_soft(
    segments: Arc<dyn SegmentSource>,
    layout: &LayoutRef,
) -> VortexResult<(Vec<u64>, Vec<u64>)> {
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    Ok(register_boundaries(
        reader.as_ref(),
        &(0..reader.row_count()),
        &[FieldMask::All],
        BoundaryMode::WithSoftMarks,
    )?
    .into_sorted_deduped_with_soft())
}

#[test]
fn boundaries_only_some_fields_have_are_soft() -> VortexResult<()> {
    let (segments, layout) = misaligned_struct_layout(1, false, false)?;
    let (boundaries, soft) = boundaries_and_soft(segments, &layout)?;
    // `a` chunks every 1,000 rows and `b` every 3,000, so only `b`'s are shared.
    assert_eq!(boundaries, (0..=12).map(|k| k * 1000).collect::<Vec<u64>>());
    assert_eq!(
        soft,
        (1..12)
            .filter(|k| k % 3 != 0)
            .map(|k| k * 1000)
            .collect::<Vec<u64>>()
    );
    Ok(())
}

#[test]
fn chunk_ends_above_the_struct_stay_hard() -> VortexResult<()> {
    // Two top-level chunks of 6,000 rows, each a struct whose `a` chunks every 1,000 rows and
    // `b` every 3,000: the top-level chunk end at 6,000 is every column's, so it stays hard.
    let (segments, layout) = misaligned_struct_layout(2, true, false)?;
    let (boundaries, soft) = boundaries_and_soft(segments, &layout)?;
    assert_eq!(boundaries, (0..=12).map(|k| k * 1000).collect::<Vec<u64>>());
    assert!(!soft.contains(&6000), "the chunk end is soft: {soft:?}");
    assert!(!soft.contains(&3000) && !soft.contains(&9000), "{soft:?}");
    assert!(soft.contains(&1000) && soft.contains(&7000), "{soft:?}");
    Ok(())
}

#[rstest]
#[case::non_nullable(false, vec![0, 3000, 6000, 9000, 12000])]
// Validity chunks every 2,000 rows, so only 6,000 is every child's boundary.
#[case::nullable(true, vec![0, 6000, 12000])]
fn scan_merges_soft_boundaries_including_validity_boundaries(
    #[case] nullable: bool,
    #[case] expected: Vec<u64>,
) -> VortexResult<()> {
    let (segments, layout) = misaligned_struct_layout(1, false, nullable)?;
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    assert_eq!(
        SplitBy::default().splits(reader.as_ref(), &(0..reader.row_count()), &[FieldMask::All],)?,
        expected,
    );
    Ok(())
}

fn split_test_chunks(lengths: &[u64]) -> LayoutRef {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let children = lengths
        .iter()
        .map(|&len| {
            FlatLayout::new(len, dtype.clone(), SegmentId::from(0), ReadContext::new([]))
                .into_layout()
        })
        .collect();
    ChunkedLayout::new(
        lengths.iter().sum(),
        dtype,
        OwnedLayoutChildren::layout_children(children),
    )
    .into_layout()
}

fn split_test_struct(fields: Vec<(&str, LayoutRef)>) -> LayoutRef {
    let dtype = DType::Struct(
        StructFields::from_iter(
            fields
                .iter()
                .map(|(name, layout)| (*name, layout.dtype().clone())),
        ),
        Nullability::NonNullable,
    );
    StructLayout::new(
        6,
        dtype,
        fields.into_iter().map(|(_, layout)| layout).collect(),
    )
    .into_layout()
}

const FINE_CHUNKS: &[u64] = &[2, 2, 2];
const COARSE_CHUNKS: &[u64] = &[4, 2];

#[rstest]
#[case::consecutive_duplicates(&[FINE_CHUNKS, FINE_CHUNKS, COARSE_CHUNKS], &[2])]
#[case::separated_duplicates(&[FINE_CHUNKS, COARSE_CHUNKS, FINE_CHUNKS], &[2])]
#[case::all_identical(&[FINE_CHUNKS, FINE_CHUNKS, FINE_CHUNKS], &[])]
fn split_collection_repeated_child_boundaries(
    #[case] chunk_lengths: &[&[u64]],
    #[case] expected_soft: &[u64],
    #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
) -> VortexResult<()> {
    let fields = ["a", "b", "c"]
        .into_iter()
        .zip(
            chunk_lengths
                .iter()
                .map(|lengths| split_test_chunks(lengths)),
        )
        .collect();
    let layout = split_test_struct(fields);
    let reader = layout.new_reader(
        "".into(),
        Arc::new(TestSegments::default()),
        &SESSION,
        &Default::default(),
    )?;
    let (boundaries, soft) =
        register_boundaries(reader.as_ref(), &(0..6), &[FieldMask::All], mode)?
            .into_sorted_deduped_with_soft();
    assert_eq!(boundaries, vec![0, 2, 4, 6]);
    assert_eq!(
        soft,
        if mode == BoundaryMode::WithSoftMarks {
            expected_soft
        } else {
            &[]
        }
    );
    Ok(())
}

#[rstest]
#[case::single_child(true, false)]
#[case::nested_first(false, true)]
#[case::nested_last(false, false)]
fn split_collection_preserves_inherited_soft_marks(
    #[case] single_child: bool,
    #[case] nested_first: bool,
    #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
    #[values(0..6, 0..0)] range: std::ops::Range<u64>,
) -> VortexResult<()> {
    let nested = split_test_struct(vec![
        ("fine", split_test_chunks(&[2, 2, 2])),
        ("coarse", split_test_chunks(&[6])),
    ]);
    let mut fields = vec![("nested", nested)];
    if !single_child {
        // Identical positions, but only the nested child's interior boundaries are soft.
        fields.push(("aligned", split_test_chunks(&[2, 2, 2])));
        if !nested_first {
            fields.reverse();
        }
    }
    let layout = split_test_struct(fields);
    let reader = layout.new_reader(
        "".into(),
        Arc::new(TestSegments::default()),
        &SESSION,
        &Default::default(),
    )?;
    let (boundaries, soft) = register_boundaries(reader.as_ref(), &range, &[FieldMask::All], mode)?
        .into_sorted_deduped_with_soft();
    assert_eq!(
        boundaries,
        if range.is_empty() {
            vec![0]
        } else {
            vec![0, 2, 4, 6]
        }
    );
    assert_eq!(
        soft,
        if !range.is_empty() && mode == BoundaryMode::WithSoftMarks {
            vec![2, 4]
        } else {
            vec![]
        }
    );
    Ok(())
}

#[rstest]
fn split_collection_empty_struct(
    #[values(BoundaryMode::PositionsOnly, BoundaryMode::WithSoftMarks)] mode: BoundaryMode,
) -> VortexResult<()> {
    let layout = split_test_struct(vec![]);
    let reader = layout.new_reader(
        "".into(),
        Arc::new(TestSegments::default()),
        &SESSION,
        &Default::default(),
    )?;
    let (boundaries, soft) =
        register_boundaries(reader.as_ref(), &(0..6), &[FieldMask::All], mode)?
            .into_sorted_deduped_with_soft();
    assert_eq!(boundaries, vec![0, 6]);
    assert!(soft.is_empty());
    Ok(())
}

#[fixture]
fn null_struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
    let ctx = ArrayContext::empty();

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ctx.into(),
                segments2,
                StructArray::try_from_iter_with_validity(
                    [
                        ("a", buffer![7, 2, 3].into_array()),
                        ("b", buffer![4, 5, 6].into_array()),
                        ("c", buffer![4, 5, 6].into_array()),
                    ],
                    Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
                )
                .vortex_expect("valid nullable struct")
                .into_array()
                .to_array_stream()
                .sequenced(ptr),
                eof,
                &session,
            )
            .await
    })
    .vortex_expect("write nullable struct layout");

    (segments, layout)
}

/// Writes `{id, s: {a, b, c}}`, where the struct `s` is null in row 0.
#[fixture]
fn table_with_null_struct_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let s = StructArray::try_from_iter_with_validity(
        [
            ("a", buffer![7, 2, 3].into_array()),
            ("b", buffer![4, 5, 6].into_array()),
            ("c", buffer![8, 9, 10].into_array()),
        ],
        Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
    )
    .vortex_expect("valid struct s");
    let table =
        StructArray::try_from_iter([("id", buffer![0, 1, 2].into_array()), ("s", s.into_array())])
            .vortex_expect("valid table struct");
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments2,
                table.into_array().to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await
    })
    .vortex_expect("write table layout");

    (segments, layout)
}

/// Projecting a nullable struct reads only the fields it keeps, plus the struct validity.
#[rstest]
#[case::select_one_field(select(["b"], root()), 2)]
#[case::whole_struct(root(), 4)]
fn test_nullable_struct_projection_request_count(
    #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    #[case] expr: Expression,
    #[case] expected_requests: usize,
) -> VortexResult<()> {
    let source = Arc::new(CountingSegmentSource::new(segments));
    let reader = layout.new_reader(
        "".into(),
        Arc::clone(&source) as _,
        &SESSION,
        &Default::default(),
    )?;
    let expr = expr.bind(reader.dtype())?;
    let project = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
    let result = block_on(move |_| project)?;

    assert_eq!(source.requests(), expected_requests);
    let mut ctx = SESSION.create_execution_ctx();
    let result = result.execute::<StructArray>(&mut ctx)?;
    assert_eq!(
        result.validity()?.execute_mask(3, &mut ctx)?,
        Mask::from_iter([false, true, true])
    );
    assert_arrays_eq!(
        result.unmasked_field_by_name("b")?,
        PrimitiveArray::from_iter([4i32, 5, 6]),
        &mut ctx
    );
    Ok(())
}

/// Projecting a pruned nullable struct column, with `select` or a masked `pack`, reads only
/// the fields it keeps, plus the struct validity.
#[rstest]
#[case::select(
    select(["b"], get_item("s", root())),
    PrimitiveArray::from_iter([4i32, 5, 6]).into_array(),
)]
// Reading `b` through the nullable `s` also nulls it where `s` is null.
#[case::masked_pack(
    mask(
        pack([("b", get_item("b", get_item("s", root())))], Nullability::NonNullable),
        is_not_null(get_item("s", root())),
    ),
    PrimitiveArray::from_option_iter([None, Some(5i32), Some(6)]).into_array(),
)]
fn test_pruned_nullable_struct_column_reads_only_kept_fields(
    #[from(table_with_null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    #[case] s_projection: Expression,
    #[case] expected_b: ArrayRef,
) -> VortexResult<()> {
    let source = Arc::new(CountingSegmentSource::new(segments));
    let reader = layout.new_reader(
        "".into(),
        Arc::clone(&source) as _,
        &SESSION,
        &Default::default(),
    )?;
    let expr = pack(
        [("id", get_item("id", root())), ("s", s_projection)],
        Nullability::NonNullable,
    )
    .bind(reader.dtype())?;
    let project = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
    let result = block_on(move |_| project)?;

    // `id`, `s.b` and the validity of `s`; `s.a` and `s.c` are never requested.
    assert_eq!(source.requests(), 3);
    let mut ctx = SESSION.create_execution_ctx();
    let result = result.execute::<StructArray>(&mut ctx)?;
    assert_arrays_eq!(
        result.unmasked_field_by_name("id")?,
        PrimitiveArray::from_iter([0i32, 1, 2]),
        &mut ctx
    );
    let s = result
        .unmasked_field_by_name("s")?
        .clone()
        .execute::<StructArray>(&mut ctx)?;
    assert_eq!(s.names().as_ref(), ["b"].map(FieldName::from));
    assert_eq!(
        s.validity()?.execute_mask(3, &mut ctx)?,
        Mask::from_iter([false, true, true])
    );
    assert_arrays_eq!(s.unmasked_field_by_name("b")?, expected_b, &mut ctx);
    Ok(())
}

#[rstest]
fn test_constant_mask_projection_preserves_declared_dtype(
    #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
) -> VortexResult<()> {
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    let expr = mask(lit(1i32), lit(true)).bind(reader.dtype())?;

    let future = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
    let result = block_on(|_| future)?;

    assert_eq!(result.dtype(), expr.dtype());
    let expected = PrimitiveArray::from_option_iter([Some(1i32); 3]);
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
fn test_constant_projection_evicts_from_partition_cache(
    #[from(null_struct_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
) -> VortexResult<()> {
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    let struct_reader = reader
        .as_any()
        .downcast_ref::<StructReader>()
        .vortex_expect("root reader is StructReader");

    let live = pack([("x", lit(1))], false.into()).bind(reader.dtype())?;
    drop(struct_reader.partition_expr(&live)?);

    for _ in 0..(WeakExprCache::<Arc<OnceLock<Partitioned>>>::EVICT_INTERVAL - 1) {
        let dead = pack([("x", lit(2))], false.into()).bind(reader.dtype())?;
        drop(struct_reader.partition_expr(&dead)?);
    }

    // The sweep evicted all earlier dead constant projections while keeping `live` and the
    // final triggering entry.
    assert_eq!(struct_reader.partitioned_expr_cache.len(), 2);
    assert!(
        struct_reader
            .partitioned_expr_cache
            .get_cloned(&live)
            .is_some()
    );
    Ok(())
}

#[rstest]
#[case(
    Validity::Array(BoolArray::from_iter([false, true, true]).into_array()),
    true
)]
#[case(Validity::NonNullable, false)]
fn test_validity_like_field_name(
    #[case] validity: Validity,
    #[case] nullable: bool,
) -> VortexResult<()> {
    let fields = [("__vortex_validity", buffer![10, 20, 30].into_array())];
    let array = StructArray::try_from_iter_with_validity(fields, validity)?;

    let ctx = ArrayContext::empty();
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| {
        let session = new_session().with_handle(handle);
        async move {
            let array = array.into_array().to_array_stream().sequenced(ptr);
            strategy
                .write_stream(ctx.into(), segments2, array, eof, &session)
                .await
        }
    })?;

    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    let expr = get_item("__vortex_validity", root()).bind(reader.dtype())?;
    let future = reader.projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?;
    let result = block_on(move |_| future)?;

    let mut ctx = SESSION.create_execution_ctx();
    let expected = if nullable {
        PrimitiveArray::from_option_iter([None, Some(20i32), Some(30)])
    } else {
        PrimitiveArray::from_iter([10i32, 20, 30])
    };
    assert_arrays_eq!(result, expected, &mut ctx);
    Ok(())
}

/// A reserved field name can resolve the integer field as a boolean validity mask or the
/// validity mask as the integer field, depending on partition order. Both failures mention bool.
#[test]
#[should_panic(expected = "bool")]
fn test_validity_partition_name_clash() {
    validity_partition_name_clash().unwrap();
}

fn validity_partition_name_clash() -> VortexResult<()> {
    let validity = Validity::Array(BoolArray::from_iter([false, true]).into_array());
    let array = StructArray::try_from_iter_with_validity(
        [(RESERVED_VALIDITY_FIELD_NAME, buffer![1i32, 2])],
        validity,
    )?;

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| {
        let session = new_session().with_handle(handle);
        async move {
            let stream = array.into_array().to_array_stream().sequenced(ptr);
            let flat = Arc::new(FlatLayoutStrategy::default());
            TableStrategy::new(Arc::clone(&flat) as _, flat)
                .write_stream(
                    ArrayContext::empty().into(),
                    segments2,
                    stream,
                    eof,
                    &session,
                )
                .await
        }
    })?;
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;

    let expr = col(RESERVED_VALIDITY_FIELD_NAME).bind(reader.dtype())?;
    let future = reader.projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?;
    let result = block_on(move |_| future)?;

    let expected = PrimitiveArray::from_option_iter([None, Some(2i32)]);
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[rstest]
fn test_empty_struct(
    #[from(empty_struct)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
) -> VortexResult<()> {
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    let expr =
        pack(Vec::<(String, Expression)>::new(), Nullability::Nullable).bind(reader.dtype())?;

    let project = reader.projection_evaluation(&(0..5), &expr, MaskFuture::new_true(5))?;
    let result = block_on(move |_| project)?;
    let expected = StructArray::try_new(
        Vec::<FieldName>::new().into(),
        vec![],
        5,
        Validity::AllValid,
    )?;
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// Regression test for https://github.com/vortex-data/vortex/issues/7808
///
/// A filter expression whose DType is incompatible with the scanned schema
/// (e.g. comparing a u8 column to an i32 literal) must return an error, not panic.
#[test]
fn test_struct_filter_dtype_mismatch_fails_binding() -> VortexResult<()> {
    let ctx = ArrayContext::empty();
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ctx.into(),
                segments2,
                StructArray::from_fields(
                    [
                        ("age", buffer![7u8, 2, 3].into_array()),
                        ("score", buffer![4u8, 5, 6].into_array()),
                    ]
                    .as_slice(),
                )?
                .into_array()
                .to_array_stream()
                .sequenced(ptr),
                eof,
                &session,
            )
            .await
    })?;

    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;

    // DType mismatch: "age" is u8 but literal is i32
    let filt = eq(col("age"), lit(67i32));

    let error = filt
        .bind(reader.dtype())
        .expect_err("the u8 column cannot be compared with an i32 literal");
    assert!(
        error
            .to_string()
            .contains("Comparison requires equal dtypes ignoring nullability")
    );
    Ok(())
}

/// Nine rows sorted by `(a, b)`; three zones of three; `c` copies `b` with nulls.
/// All three columns are zoned.
#[fixture]
fn sorted_zoned_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
    let ctx = ArrayContext::empty();
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let zoned = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            block_size: NonZeroUsize::new(3).vortex_expect("non-zero block size"),
            ..Default::default()
        },
    );
    let strategy = TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), Arc::new(zoned));
    let chunk = |a: [i32; 3], b: [i32; 3]| {
        StructArray::from_fields(
            [
                ("a", buffer![a[0], a[1], a[2]].into_array()),
                ("b", buffer![b[0], b[1], b[2]].into_array()),
                (
                    "c",
                    PrimitiveArray::from_option_iter([Some(b[0]), Some(b[1]), None]).into_array(),
                ),
            ]
            .as_slice(),
        )
        .vortex_expect("valid zoned chunk")
        .into_array()
    };
    let array_stream = ChunkedArray::from_iter([
        chunk([1, 1, 1], [1, 2, 3]),
        chunk([1, 2, 2], [4, 1, 2]),
        chunk([2, 2, 3], [3, 4, 1]),
    ])
    .into_array()
    .to_array_stream()
    .sequenced(ptr);
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(ctx.into(), segments2, array_stream, eof, &session)
            .await
    })
    .vortex_expect("write zoned layout");
    (segments, layout)
}

#[rstest]
#[case::lexicographic_bound(
    or(
        gt(col("a"), lit(1)),
        and(eq(col("a"), lit(1)), gt(col("b"), lit(4))),
    ),
    [false, true, true],
)]
#[case::nested_and_or(
    and(
        or(gt(col("a"), lit(1)), gt(col("b"), lit(4))),
        or(eq(col("a"), lit(1)), gt(col("b"), lit(2))),
    ),
    [false, true, true],
)]
#[case::single_field_compound(
    or(
        and(gt(col("a"), lit(1)), eq(col("a"), lit(3))),
        gt(col("b"), lit(4)),
    ),
    [false, false, true],
)]
#[case::unsupported_and_branch(
    and(gt(col("a"), lit(1)), gt(col("a"), col("b"))),
    [false, true, true],
)]
#[case::unsupported_or_branch(
    or(gt(col("a"), lit(2)), gt(col("a"), col("b"))),
    [true, true, true],
)]
#[case::multi_field_negation(
    not(or(
        gt(col("a"), lit(1)),
        and(eq(col("a"), lit(1)), gt(col("b"), lit(4))),
    )),
    [true, true, true],
)]
#[case::nullable_and(
    and(lt(col("a"), lit(2)), gt(col("c"), lit(3))),
    [false, true, false],
)]
#[case::nullable_or(
    or(gt(col("a"), lit(2)), gt(col("c"), lit(4))),
    [false, false, true],
)]
fn multi_field_predicates_prune(
    #[from(sorted_zoned_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    #[case] expr: Expression,
    #[case] expected_zones: [bool; 3],
    #[values(
        Mask::new_true(9),
        Mask::new_false(9),
        Mask::from_iter([true, false, true, false, true, false, true, false, true]),
    )]
    mask: Mask,
) -> VortexResult<()> {
    block_on(|handle| async {
        let session = new_session().with_handle(handle);
        let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
        let expr = expr.bind(reader.dtype())?;
        let result = reader
            .pruning_evaluation(&(0..layout.row_count()), &expr, mask.clone())?
            .await?;
        let expected = Mask::from_iter(expected_zones.into_iter().flat_map(|keep| [keep; 3]));
        assert_eq!(result, &mask & &expected);
        Ok(())
    })
}

fn draw_validity(tc: &TestCase, len: usize) -> Validity {
    match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => Validity::NonNullable,
        1 => Validity::AllValid,
        2 => Validity::AllInvalid,
        _ => Validity::Array(
            BoolArray::from_iter(tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len)))
                .into_array(),
        ),
    }
}

fn draw_i32_leaf(tc: &TestCase, len: usize) -> ArrayRef {
    let values = tc.draw(
        gs::vecs(gs::integers::<i32>().min_value(0).max_value(6))
            .min_size(len)
            .max_size(len),
    );
    let validity = draw_validity(tc, len);
    PrimitiveArray::new(Buffer::from(values), validity).into_array()
}

/// Draws a 3-level nested `StructArray` (`{a: {b: {c, d}, e}, f, g}`) with independent
/// nullability and validity masks at every level, and writes it via either a single-chunk flat
/// table, a multi-chunk `ChunkedLayout`, or a table with misaligned per-field chunking.
fn draw_struct_and_reader(tc: &TestCase) -> VortexResult<(ArrayRef, LayoutReaderRef)> {
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(18));

    let b = StructArray::try_from_iter_with_validity(
        [("c", draw_i32_leaf(tc, len)), ("d", draw_i32_leaf(tc, len))],
        draw_validity(tc, len),
    )?
    .into_array();
    let a = StructArray::try_from_iter_with_validity(
        [("b", b), ("e", draw_i32_leaf(tc, len))],
        draw_validity(tc, len),
    )?
    .into_array();
    let canonical = StructArray::try_from_iter_with_validity(
        [
            ("a", a),
            ("f", draw_i32_leaf(tc, len)),
            ("g", draw_i32_leaf(tc, len)),
        ],
        draw_validity(tc, len),
    )?
    .into_array();

    let (stream_array, strategy): (ArrayRef, Arc<dyn LayoutStrategy>) = match tc
        .draw(gs::integers::<u8>().max_value(2))
    {
        0 => (
            canonical.clone(),
            Arc::new(TableStrategy::new(
                Arc::new(FlatLayoutStrategy::default()),
                Arc::new(FlatLayoutStrategy::default()),
            )),
        ),
        1 if len >= 2 => {
            let mid = tc.draw(gs::integers::<usize>().min_value(1).max_value(len - 1));
            let chunks = if len >= 4 && mid + 1 < len && tc.draw(gs::booleans()) {
                let mid2 = tc.draw(
                    gs::integers::<usize>()
                        .min_value(mid + 1)
                        .max_value(len - 1),
                );
                vec![
                    canonical.slice(0..mid)?,
                    canonical.slice(mid..mid2)?,
                    canonical.slice(mid2..len)?,
                ]
            } else {
                vec![canonical.slice(0..mid)?, canonical.slice(mid..len)?]
            };
            let chunked = ChunkedArray::try_new(chunks, canonical.dtype().clone())?.into_array();
            (
                chunked,
                Arc::new(ChunkedLayoutStrategy::new(TableStrategy::new(
                    Arc::new(FlatLayoutStrategy::default()),
                    Arc::new(FlatLayoutStrategy::default()),
                ))),
            )
        }
        _ => {
            let c1 = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
            let c2 = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
            let c3 = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
            let table = TableStrategy::new(chunked_every(c1), chunked_every(c2))
                .with_field_writer(FieldPath::from_name("f"), chunked_every(c3));
            (canonical.clone(), Arc::new(table))
        }
    };

    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| async move {
        let session = new_session().with_handle(handle);
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                segments2,
                stream_array.to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await
    })?;
    let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
    Ok((canonical, reader))
}

fn draw_row_slice_and_mask(tc: &TestCase, len: usize) -> (std::ops::Range<usize>, Mask) {
    let range = if len > 1 && tc.draw(gs::booleans()) {
        let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
        let end = tc.draw(gs::integers::<usize>().min_value(start + 1).max_value(len));
        start..end
    } else {
        0..len
    };
    let slice_len = range.len();
    let row_mask = match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => Mask::new_true(slice_len),
        1 => Mask::new_false(slice_len),
        _ => Mask::from_iter(
            tc.draw(
                gs::vecs(gs::booleans())
                    .min_size(slice_len)
                    .max_size(slice_len),
            ),
        ),
    };
    (range, row_mask)
}

fn draw_leaf_expr(tc: &TestCase) -> Expression {
    match tc.draw(gs::integers::<u8>().max_value(4)) {
        0 => col("f"),
        1 => col("g"),
        2 => get_item("e", col("a")),
        3 => get_item("c", get_item("b", col("a"))),
        _ => get_item("d", get_item("b", col("a"))),
    }
}

fn draw_any_node_expr(tc: &TestCase) -> Expression {
    match tc.draw(gs::integers::<u8>().max_value(7)) {
        0 => root(),
        1 => col("a"),
        2 => get_item("b", col("a")),
        3 => col("f"),
        4 => col("g"),
        5 => get_item("e", col("a")),
        6 => get_item("c", get_item("b", col("a"))),
        _ => get_item("d", get_item("b", col("a"))),
    }
}

fn draw_filter_atom(tc: &TestCase) -> Expression {
    match tc.draw(gs::integers::<u8>().max_value(4)) {
        0 => {
            let lhs = draw_leaf_expr(tc);
            let rhs = lit(tc.draw(gs::integers::<i32>().min_value(0).max_value(6)));
            match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => eq(lhs, rhs),
                1 => gt(lhs, rhs),
                _ => lt(lhs, rhs),
            }
        }
        1 => {
            let lhs = draw_leaf_expr(tc);
            let rhs = draw_leaf_expr(tc);
            match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => eq(lhs, rhs),
                1 => gt(lhs, rhs),
                _ => lt(lhs, rhs),
            }
        }
        2 => is_null(draw_any_node_expr(tc)),
        3 => is_not_null(draw_any_node_expr(tc)),
        _ => not(is_null(draw_any_node_expr(tc))),
    }
}

fn draw_filter_expr(tc: &TestCase) -> Expression {
    draw_filter_expr_depth(tc, 2)
}

fn draw_filter_expr_depth(tc: &TestCase, depth: u8) -> Expression {
    if depth == 0 {
        return draw_filter_atom(tc);
    }
    match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => draw_filter_atom(tc),
        1 => and(
            draw_filter_expr_depth(tc, depth - 1),
            draw_filter_expr_depth(tc, depth - 1),
        ),
        2 => or(
            draw_filter_expr_depth(tc, depth - 1),
            draw_filter_expr_depth(tc, depth - 1),
        ),
        _ => not(draw_filter_expr_depth(tc, depth - 1)),
    }
}

fn draw_projection_expr(tc: &TestCase) -> Expression {
    match tc.draw(gs::integers::<u8>().max_value(10)) {
        0 => draw_any_node_expr(tc),
        1 => {
            let fields: Vec<FieldName> = match tc.draw(gs::integers::<u8>().max_value(3)) {
                0 => vec![],
                1 => vec!["f".into()],
                2 => vec!["g".into(), "a".into()],
                _ => vec!["a".into(), "f".into(), "g".into()],
            };
            select(FieldNames::from(fields), root())
        }
        2 => {
            let fields: Vec<FieldName> = match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => vec![],
                1 => vec!["c".into()],
                _ => vec!["d".into(), "c".into()],
            };
            select(FieldNames::from(fields), get_item("b", col("a")))
        }
        3 => match tc.draw(gs::integers::<u8>().max_value(2)) {
            0 => select_exclude(["g"], root()),
            1 => select_exclude(["e"], col("a")),
            _ => select_exclude(["c"], get_item("b", col("a"))),
        },
        4 => {
            let nullability = if tc.draw(gs::booleans()) {
                Nullability::Nullable
            } else {
                Nullability::NonNullable
            };
            pack(
                [
                    ("p0", draw_any_node_expr(tc)),
                    ("p1", draw_leaf_expr(tc)),
                    ("k", lit(1i32)),
                ],
                nullability,
            )
        }
        5 => {
            let nullability = if tc.draw(gs::booleans()) {
                Nullability::Nullable
            } else {
                Nullability::NonNullable
            };
            pack([("x", lit(1i32))], nullability)
        }
        6 => mask(
            pack(
                [("c", get_item("c", get_item("b", col("a"))))],
                Nullability::NonNullable,
            ),
            is_not_null(col("a")),
        ),
        7 => mask(lit(1i32), lit(tc.draw(gs::booleans()))),
        8 => is_null(draw_any_node_expr(tc)),
        9 => is_not_null(draw_any_node_expr(tc)),
        _ => draw_filter_expr(tc),
    }
}

/// Differential property test verifying `StructReader::projection_evaluation` against canonical
/// `StructArray` evaluation across 1-3 level nullable structs, single/multi-chunk and misaligned
/// field layouts, arbitrary row slices, row masks, and nested expressions.
#[hegel::test(test_cases = 100, print_blob = true)]
fn hegel_struct_projection_matches_canonical(tc: TestCase) {
    let (canonical, reader) = draw_struct_and_reader(&tc).vortex_expect("draw struct and reader");
    let (range, row_mask) = draw_row_slice_and_mask(&tc, canonical.len());
    let expr = draw_projection_expr(&tc)
        .bind(reader.dtype())
        .vortex_expect("bind projection expression");

    let row_range = range.start as u64..range.end as u64;
    let actual = block_on(|_| {
        reader
            .projection_evaluation(&row_range, &expr, MaskFuture::ready(row_mask.clone()))
            .vortex_expect("build projection future")
    })
    .vortex_expect("evaluate layout projection");

    assert_eq!(actual.dtype(), expr.dtype());

    let expected = canonical
        .slice(range)
        .vortex_expect("slice canonical struct")
        .filter(row_mask)
        .vortex_expect("filter canonical struct")
        .apply_bound(&expr)
        .vortex_expect("evaluate canonical projection");

    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(actual, expected, &mut ctx);
}

/// Differential property test verifying `StructReader::filter_evaluation` against canonical
/// `StructArray` boolean evaluation across 1-3 level nullable structs, single/multi-chunk and
/// misaligned field layouts, arbitrary row slices, input row masks, and compound predicates.
#[hegel::test(test_cases = 100, print_blob = true)]
fn hegel_struct_filter_matches_canonical(tc: TestCase) {
    let (canonical, reader) = draw_struct_and_reader(&tc).vortex_expect("draw struct and reader");
    let (range, row_mask) = draw_row_slice_and_mask(&tc, canonical.len());
    let expr = draw_filter_expr(&tc)
        .bind(reader.dtype())
        .vortex_expect("bind filter expression");

    let row_range = range.start as u64..range.end as u64;
    let actual = block_on(|_| {
        reader
            .filter_evaluation(&row_range, &expr, MaskFuture::ready(row_mask.clone()))
            .vortex_expect("build filter future")
    })
    .vortex_expect("evaluate layout filter");

    let mut ctx = SESSION.create_execution_ctx();
    let eval_mask = canonical
        .slice(range)
        .vortex_expect("slice canonical struct")
        .apply_bound(&expr)
        .vortex_expect("evaluate canonical filter")
        .fill_null(false)
        .vortex_expect("fill null filter results with false")
        .execute::<Mask>(&mut ctx)
        .vortex_expect("execute canonical filter mask");
    let expected = row_mask.bitand(&eval_mask);

    assert_eq!(actual, expected);
}

fn write_flat_table(array: ArrayRef) -> VortexResult<LayoutReaderRef> {
    let ctx = ArrayContext::empty();
    let segments = Arc::new(TestSegments::default());
    let (ptr, eof) = SequenceId::root().split();
    let strategy = TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(FlatLayoutStrategy::default()),
    );
    let segments2 = Arc::<TestSegments>::clone(&segments);
    let layout = block_on(|handle| {
        let session = new_session().with_handle(handle);
        async move {
            let stream = array.to_array_stream().sequenced(ptr);
            strategy
                .write_stream(ctx.into(), segments2, stream, eof, &session)
                .await
        }
    })?;
    layout.new_reader("".into(), segments, &SESSION, &Default::default())
}

#[test]
fn test_normalized_nullable_leaves_roundtrip() -> VortexResult<()> {
    // Rows 0 and 1 hold real values behind null structs. Rows 2 and 3 have a null in
    // just one leaf, so both leaves still need their own validity after normalization.
    let numbers = PrimitiveArray::from_option_iter([Some(10i32), Some(20), None, Some(40)]);
    let text = VarBinViewArray::from_iter_nullable_str([
        Some("hidden by root"),
        Some("hidden by s"),
        Some("visible string"),
        None,
    ]);
    let nested = StructArray::try_from_iter_with_validity(
        [("n", numbers.into_array()), ("text", text.into_array())],
        Validity::from_iter([false, false, true, true]),
    )?;
    let input = StructArray::try_from_iter_with_validity(
        [("s", nested.into_array())],
        Validity::from_iter([false, true, true, true]),
    )?
    .into_array();
    let reader = write_flat_table(input.clone())?;

    let numbers = PrimitiveArray::from_option_iter([None, None, None, Some(40i32)]);
    let text = VarBinViewArray::from_iter_nullable_str([None, None, Some("visible string"), None]);
    let mut ctx = SESSION.create_execution_ctx();
    for (expr, expected) in [
        (root(), input),
        (get_item("n", col("s")), numbers.into_array()),
        (get_item("text", col("s")), text.into_array()),
    ] {
        let expr = expr.bind(reader.dtype())?;
        let read = reader.projection_evaluation(&(0..4), &expr, MaskFuture::new_true(4))?;
        assert_arrays_eq!(block_on(move |_| read)?, expected, &mut ctx);
    }
    Ok(())
}

/// `$.a.b` is null at row 2 and `$.a.b.c` is null at row 3.
fn nested_validity_a(validity: [bool; 6]) -> VortexResult<StructArray> {
    let b = StructArray::try_from_iter_with_validity(
        [
            (
                "c",
                PrimitiveArray::from_option_iter([
                    Some(1i32),
                    Some(2),
                    Some(3),
                    None,
                    Some(5),
                    Some(6),
                ])
                .into_array(),
            ),
            ("d", buffer![10i32, 20, 30, 40, 50, 60].into_array()),
        ],
        Validity::Array(BoolArray::from_iter([true, true, false, true, true, true]).into_array()),
    )?;
    StructArray::try_from_iter_with_validity(
        [
            ("e", buffer![100i32, 101, 102, 103, 104, 105].into_array()),
            ("b", b.into_array()),
        ],
        Validity::Array(BoolArray::from_iter(validity).into_array()),
    )
}

/// A struct where each row is null at a different level of nesting:
///
/// | row | `$`              | `$.a` | `$.a.b` | `$.a.b.c` | `$.a.b.d` | `$.a.e` | `$.x` |
/// |-----|------------------|-------|---------|-----------|-----------|---------|-------|
/// | 0   | null if nullable |       |         | 1         | 10        | 100     | 0     |
/// | 1   |                  | null  |         | 2         | 20        | 101     | 1     |
/// | 2   |                  |       | null    | 3         | 30        | 102     | 2     |
/// | 3   |                  |       |         | null      | 40        | 103     | 3     |
/// | 4   |                  |       |         | 5         | 50        | 104     | 4     |
/// | 5   |                  |       |         | 6         | 60        | 105     | 5     |
fn nested_validity_array(root_nullable: bool) -> VortexResult<ArrayRef> {
    let a = nested_validity_a([true, false, true, true, true, true])?;
    let validity = if root_nullable {
        Validity::Array(BoolArray::from_iter([false, true, true, true, true, true]).into_array())
    } else {
        Validity::NonNullable
    };
    Ok(StructArray::try_from_iter_with_validity(
        [
            ("x", buffer![0i32, 1, 2, 3, 4, 5].into_array()),
            ("a", a.into_array()),
        ],
        validity,
    )?
    .into_array())
}

fn a_b() -> Expression {
    get_item("b", col("a"))
}

fn i32_opt<const N: usize>(values: [Option<i32>; N]) -> ArrayRef {
    PrimitiveArray::from_option_iter(values).into_array()
}

fn nested_b_single_field(name: &str, field: ArrayRef) -> ArrayRef {
    StructArray::try_from_iter_with_validity(
        [(name, field)],
        Validity::from_iter([false, false, false, true, true, true]),
    )
    .vortex_expect("valid nested struct")
    .into_array()
}

/// Deterministic nested-validity projection cases verified against hand-written expected outputs
/// (independent of canonical `apply_bound`), covering all 4 nesting depths on a nullable root plus
/// the distinct non-nullable-root schema/validity paths.
#[rstest]
#[case::leaf_nullable(
    true,
    get_item("c", a_b()),
    Mask::new_true(6),
    i32_opt([None, None, None, None, Some(5), Some(6)]),
)]
#[case::leaf_nullable_non_nullable_root(
    false,
    get_item("c", a_b()),
    Mask::new_true(6),
    i32_opt([Some(1), None, None, None, Some(5), Some(6)]),
)]
#[case::leaf_non_nullable(
    true,
    get_item("d", a_b()),
    Mask::new_true(6),
    i32_opt([None, None, None, Some(40), Some(50), Some(60)]),
)]
#[case::middle(
    true,
    get_item("e", col("a")),
    Mask::new_true(6),
    i32_opt([None, None, Some(102), Some(103), Some(104), Some(105)]),
)]
#[case::row_mask(
    true,
    get_item("c", a_b()),
    Mask::from_iter([true, false, true, false, true, true]),
    i32_opt([None, None, Some(5), Some(6)]),
)]
#[case::top_level_field_nullable_root(
    true,
    col("x"),
    Mask::new_true(6),
    i32_opt([None, Some(1), Some(2), Some(3), Some(4), Some(5)]),
)]
#[case::top_level_field_non_nullable_root(
    false,
    col("x"),
    Mask::new_true(6),
    PrimitiveArray::from_iter([0i32, 1, 2, 3, 4, 5]).into_array(),
)]
#[case::root_nullable(
    true,
    root(),
    Mask::new_true(6),
    nested_validity_array(true).vortex_expect("valid nested array"),
)]
#[case::root_non_nullable(
    false,
    root(),
    Mask::new_true(6),
    nested_validity_array(false).vortex_expect("valid nested array"),
)]
#[case::nested_struct_nullable_root(
    true,
    col("a"),
    Mask::new_true(6),
    nested_validity_a([false, false, true, true, true, true]).vortex_expect("valid a").into_array(),
)]
#[case::nested_struct_non_nullable_root(
    false,
    col("a"),
    Mask::new_true(6),
    nested_validity_a([true, false, true, true, true, true]).vortex_expect("valid a").into_array(),
)]
#[case::select_nullable_child(
    true,
    select(["c"], a_b()),
    Mask::new_true(6),
    nested_b_single_field("c", i32_opt([Some(1), Some(2), Some(3), None, Some(5), Some(6)])),
)]
#[case::select_non_nullable_child(
    true,
    select(["d"], a_b()),
    Mask::new_true(6),
    nested_b_single_field("d", buffer![10i32, 20, 30, 40, 50, 60].into_array()),
)]
#[case::empty_nested_selection(
    true,
    select(FieldNames::empty(), a_b()),
    Mask::new_true(6),
    StructArray::try_new(
        FieldNames::empty(),
        [],
        6,
        Validity::from_iter([false, false, false, true, true, true]),
    )
    .vortex_expect("valid empty struct")
    .into_array(),
)]
#[case::pack_across_levels(
    true,
    pack(
        [
            ("c", get_item("c", a_b())),
            ("e", get_item("e", col("a"))),
            ("x", col("x")),
        ],
        Nullability::NonNullable,
    ),
    Mask::new_true(6),
    StructArray::try_from_iter_with_validity(
        [
            ("c", i32_opt([None, None, None, None, Some(5), Some(6)])),
            ("e", i32_opt([None, None, Some(102), Some(103), Some(104), Some(105)])),
            ("x", i32_opt([None, Some(1), Some(2), Some(3), Some(4), Some(5)])),
        ],
        Validity::NonNullable,
    )
    .vortex_expect("valid packed struct")
    .into_array(),
)]
#[case::pack_renamed(
    false,
    pack([("p", col("x")), ("q", col("x"))], Nullability::NonNullable),
    Mask::from_iter([true, true, false, true, false, false]),
    StructArray::try_from_iter_with_validity(
        [
            ("p", buffer![0i32, 1, 3].into_array()),
            ("q", buffer![0i32, 1, 3].into_array()),
        ],
        Validity::NonNullable,
    )
    .vortex_expect("valid packed struct")
    .into_array(),
)]
#[case::is_null_nested(
    true,
    is_null(a_b()),
    Mask::new_true(6),
    BoolArray::from_iter([true, true, true, false, false, false]).into_array(),
)]
fn test_nested_validity_projection(
    #[case] root_nullable: bool,
    #[case] expr: Expression,
    #[case] row_mask: Mask,
    #[case] expected: ArrayRef,
) -> VortexResult<()> {
    let reader = write_flat_table(nested_validity_array(root_nullable)?)?;
    let bound = expr.bind(reader.dtype())?;
    let future = reader.projection_evaluation(&(0..6), &bound, MaskFuture::ready(row_mask))?;
    let result = block_on(move |_| future)?;

    assert_eq!(result.dtype(), bound.dtype());
    assert_arrays_eq!(result, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// Deterministic nested-validity filter cases verified against hand-written expected masks
/// (independent of canonical `apply_bound`), covering all 4 nesting depths on a nullable root plus
/// the distinct non-nullable-root filter paths.
#[rstest]
#[case::leaf_predicate(true, gt(get_item("c", a_b()), lit(0)), [false, false, false, false, true, true])]
#[case::leaf_is_not_null(true, is_not_null(get_item("c", a_b())), [false, false, false, false, true, true])]
#[case::leaf_is_null(true, is_null(get_item("c", a_b())), [true, true, true, true, false, false])]
#[case::leaf_is_null_non_nullable_root(false, is_null(get_item("c", a_b())), [false, true, true, true, false, false])]
#[case::inner_is_null(true, is_null(a_b()), [true, true, true, false, false, false])]
#[case::inner_is_not_null(true, is_not_null(a_b()), [false, false, false, true, true, true])]
#[case::outer_is_null(true, is_null(col("a")), [true, true, false, false, false, false])]
#[case::root_is_null(true, is_null(root()), [true, false, false, false, false, false])]
#[case::root_is_null_non_nullable_root(false, is_null(root()), [false, false, false, false, false, false])]
#[case::root_is_not_null(true, is_not_null(root()), [false, true, true, true, true, true])]
#[case::root_is_not_null_non_nullable_root(false, is_not_null(root()), [true, true, true, true, true, true])]
#[case::top_level_or_leaf(
    true,
    or(eq(col("x"), lit(0)), gt(get_item("c", a_b()), lit(5))),
    [false, false, false, false, false, true],
)]
#[case::top_level_or_leaf_non_nullable_root(
    false,
    or(eq(col("x"), lit(0)), gt(get_item("c", a_b()), lit(5))),
    [true, false, false, false, false, true],
)]
#[case::middle_or_leaf(
    true,
    or(gt(get_item("e", col("a")), lit(99)), gt(get_item("d", a_b()), lit(25))),
    [false, false, true, true, true, true],
)]
#[case::middle_and_inner_is_null(
    true,
    and(gt(get_item("e", col("a")), lit(99)), is_null(a_b())),
    [false, false, true, false, false, false],
)]
#[case::leaf_compared_to_top_level(
    true,
    gt(get_item("d", a_b()), col("x")),
    [false, false, false, true, true, true],
)]
fn test_nested_validity_filter(
    #[case] root_nullable: bool,
    #[case] expr: Expression,
    #[case] expected: [bool; 6],
) -> VortexResult<()> {
    let reader = write_flat_table(nested_validity_array(root_nullable)?)?;
    let bound = expr.bind(reader.dtype())?;
    let future = reader.filter_evaluation(&(0..6), &bound, MaskFuture::new_true(6))?;
    let result = block_on(move |_| future)?;

    assert_eq!(result, Mask::from_iter(expected));
    Ok(())
}
