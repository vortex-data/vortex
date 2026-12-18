// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::BooleanArray;
use arrow_array::Int32Array;
use arrow_array::RunArray;
use arrow_array::StringArray;
use arrow_array::types::Int32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::Slice;
use vortex_array::arrays::SliceArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;

use crate::ArrowEncodingExportFn;
use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::ArrowSessionExt;
use crate::ArrowTypeKind;
use crate::ExecuteArrowExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn export(array: ArrayRef, ends: DataType, values: DataType) -> VortexResult<ArrowArrayRef> {
    let ree = DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", ends, false)),
        Arc::new(Field::new("values", values, true)),
    );
    let mut ctx = SESSION.create_execution_ctx();
    array.execute_arrow(Some(&Field::new("", ree, true)), &mut ctx)
}

fn ends_i32(exported: &ArrowArrayRef) -> VortexResult<Vec<i32>> {
    let runs = exported
        .as_any()
        .downcast_ref::<RunArray<Int32Type>>()
        .ok_or_else(|| vortex_err!("expected RunArray<Int32Type>"))?;
    Ok(runs.run_ends().values().to_vec())
}

fn flat(exported: &ArrowArrayRef, to: &DataType) -> VortexResult<ArrowArrayRef> {
    Ok(arrow_cast::cast(exported.as_ref(), to)?)
}

fn export_boolean_rows(
    array: ArrayRef,
    _: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let values = array.execute_arrow_with_options(
        Some(&Field::new("values", DataType::Boolean, false)),
        options,
        ctx,
    )?;
    // Redundant run boundaries distinguish this exporter without changing logical values.
    let ends = Int32Array::from_iter_values(1..=i32::try_from(values.len())?);
    Ok(ArrowExport::Exported(Arc::new(
        RunArray::<Int32Type>::try_new(&ends, &values)?,
    )))
}

fn export_sliced_boolean_runs<const NULL_RUN: usize>(
    _: ArrayRef,
    _: &DataType,
    _: &ArrowExportOptions,
    _: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let runs = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![1, 4, 5, 8, 9]),
        &BooleanArray::from_iter(
            [false, true, false, false, true]
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i != NULL_RUN).then_some(value)),
        ),
    )?;
    Ok(ArrowExport::Exported(Arc::new(runs.slice(2, 4))))
}

#[rstest::rstest]
#[case::rows(export_boolean_rows, &[1, 2, 3, 4, 5, 7])]
#[case::sliced(export_sliced_boolean_runs::<5>, &[1, 3, 4, 5, 7])]
fn chunked_runs_use_registered_exporter(
    #[case] exporter: ArrowEncodingExportFn,
    #[case] expected_ends: &[i32],
) -> VortexResult<()> {
    let session = VortexSession::empty();
    session.arrow().register_encoding_exporter(
        ArrowTypeKind::run_end_encoded(),
        Slice.id(),
        exporter,
    );
    let sliced = SliceArray::new(
        BoolArray::from_iter([false, true, true, false, false, true]).into_array(),
        1..5,
    )
    .into_array();
    let chunked = ChunkedArray::try_new(
        [
            ConstantArray::new(false, 1).into_array(),
            sliced,
            ConstantArray::new(false, 2).into_array(),
        ],
        DType::Bool(NonNullable),
    )?
    .into_array();
    let data_type = super::ree_data_type(
        &DataType::Int32,
        &Field::new("values", DataType::Boolean, true),
    );
    let exported = chunked.execute_arrow(
        Some(&Field::new("", data_type, false)),
        &mut session.create_execution_ctx(),
    )?;
    assert_eq!(ends_i32(&exported)?, expected_ends);
    assert_eq!(exported.offset(), 0);
    assert_eq!(
        flat(&exported, &DataType::Boolean)?.as_ref(),
        &BooleanArray::from(vec![false, true, true, false, false, false, false]) as &dyn Array
    );
    Ok(())
}

#[rstest::rstest]
#[case::rows(export_boolean_rows, &[1, 2, 3, 4], 0, false)]
#[case::sliced(export_sliced_boolean_runs::<5>, &[1, 4, 5, 8, 9], 2, false)]
#[case::hidden_null(export_sliced_boolean_runs::<0>, &[1, 4, 5, 8, 9], 2, false)]
#[case::visible_null(export_sliced_boolean_runs::<1>, &[], 0, true)]
fn masked_validity_uses_registered_exporter(
    #[case] exporter: ArrowEncodingExportFn,
    #[case] expected_ends: &[i32],
    #[case] expected_offset: usize,
    #[case] expect_error: bool,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    session.arrow().register_encoding_exporter(
        ArrowTypeKind::run_end_encoded(),
        Slice.id(),
        exporter,
    );
    let mut ctx = session.create_execution_ctx();
    let validity = SliceArray::new(
        BoolArray::from_iter([false, true, true, false, false, true]).into_array(),
        1..5,
    )
    .into_array();
    let masked = MaskedArray::try_new(
        ConstantArray::new(7i32, 4).into_array(),
        Validity::Array(validity),
        &mut ctx,
    )?
    .into_array();
    let data_type = super::ree_data_type(
        &DataType::Int32,
        &Field::new("values", DataType::Int32, true),
    );
    let exported = masked.execute_arrow(Some(&Field::new("", data_type, true)), &mut ctx);
    if expect_error {
        assert!(
            exported
                .unwrap_err()
                .to_string()
                .contains("must not hold nulls")
        );
        return Ok(());
    }
    let exported = exported?;
    assert_eq!(ends_i32(&exported)?, expected_ends);
    assert_eq!(exported.offset(), expected_offset);
    assert_eq!(
        flat(&exported, &DataType::Int32)?.as_ref(),
        &Int32Array::from(vec![Some(7), Some(7), None, None]) as &dyn Array
    );
    Ok(())
}

#[test]
fn masked_constant_runs_and_slices() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validity = RunEnd::try_new(
        buffer![3u32, 7, 10].into_array(),
        BoolArray::from_iter([true, false, true]).into_array(),
        &mut ctx,
    )?;
    let masked = MaskedArray::try_new(
        ConstantArray::new("west", 10).into_array(),
        Validity::Array(validity.into_array()),
        &mut ctx,
    )?
    .into_array();
    let expected = StringArray::from(vec![
        Some("west"),
        Some("west"),
        Some("west"),
        None,
        None,
        None,
        None,
        Some("west"),
        Some("west"),
        Some("west"),
    ]);

    for (range, ends) in [
        (0..10, vec![3, 7, 10]),
        (2..8, vec![1, 5, 6]),
        (0..3, vec![3]),
        (4..6, vec![2]),
    ] {
        let exported = export(
            masked.slice(range.clone())?,
            DataType::Int32,
            DataType::Utf8,
        )?;
        assert_eq!(ends_i32(&exported)?, ends);
        let values = flat(&exported, &DataType::Utf8)?;
        assert_eq!(
            values.as_ref(),
            &expected.slice(range.start, range.len()) as &dyn Array
        );
    }

    for (validity, value) in [(Validity::AllValid, Some(42)), (Validity::AllInvalid, None)] {
        let array = MaskedArray::try_new(
            ConstantArray::new(42i32, 3).into_array(),
            validity,
            &mut ctx,
        )?
        .into_array();
        let exported = export(array, DataType::Int32, DataType::Int32)?;
        assert_eq!(ends_i32(&exported)?, vec![3]);
        let values = flat(&exported, &DataType::Int32)?;
        assert_eq!(
            values.as_ref(),
            &Int32Array::from(vec![value; 3]) as &dyn Array
        );
    }
    Ok(())
}

#[test]
fn chunked_runs_rebase() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::Primitive(PType::I32, Nullable);

    let empty = PrimitiveArray::from_option_iter(std::iter::empty::<Option<i32>>()).into_array();
    let masked_runs = MaskedArray::try_new(
        ConstantArray::new(10i32, 4).into_array(),
        Validity::Array(
            RunEnd::try_new(
                buffer![2u32, 4].into_array(),
                BoolArray::from_iter([true, false]).into_array(),
                &mut ctx,
            )?
            .into_array(),
        ),
        &mut ctx,
    )?
    .into_array();
    let one_row = PrimitiveArray::from_option_iter([Some(20i32)]).into_array();
    let nested = ChunkedArray::try_new(
        [
            ConstantArray::new(30i32, 3)
                .into_array()
                .cast(dtype.clone())?,
            PrimitiveArray::from_option_iter([Some(40i32), None]).into_array(),
        ],
        dtype.clone(),
    )?
    .into_array();
    let sliced_runs = RunEnd::try_new_offset_length(
        buffer![3u32, 5, 9, 12].into_array(),
        PrimitiveArray::from_option_iter([Some(1i32), Some(50), Some(10), Some(99)]).into_array(),
        3,
        4,
        &mut ctx,
    )?
    .into_array();
    let single_run_slice = masked_runs.slice(0..2)?;

    let chunked = ChunkedArray::try_new(
        [
            empty,
            masked_runs,
            one_row,
            nested,
            sliced_runs,
            single_run_slice,
        ],
        dtype,
    )?
    .into_array();

    let exported = export(chunked, DataType::Int32, DataType::Int32)?;
    // Per chunk (rebased): masked [2,4], one_row [5], nested constant [8] and flat [9,10],
    // sliced runs [12,14], single-run slice [16]. The last two chunks both meet at value 10,
    // but their runs must remain separate.
    assert_eq!(ends_i32(&exported)?, vec![2, 4, 5, 8, 9, 10, 12, 14, 16]);
    let values = flat(&exported, &DataType::Int32)?;
    let expected = Int32Array::from(vec![
        Some(10),
        Some(10),
        None,
        None,
        Some(20),
        Some(30),
        Some(30),
        Some(30),
        Some(40),
        None,
        Some(50),
        Some(50),
        Some(10),
        Some(10),
        Some(10),
        Some(10),
    ]);
    assert_eq!(values.as_ref(), &expected as &dyn Array);
    Ok(())
}

#[test]
fn canonical_chunks_merge_runs() -> VortexResult<()> {
    let chunked = ChunkedArray::try_new(
        [buffer![1i32, 1].into_array(), buffer![1i32, 2].into_array()],
        DType::from(PType::I32),
    )?
    .into_array();
    let exported = export(chunked, DataType::Int32, DataType::Int32)?;
    assert_eq!(ends_i32(&exported)?, vec![3, 4]);
    let values = flat(&exported, &DataType::Int32)?;
    assert_eq!(
        values.as_ref(),
        &Int32Array::from(vec![1, 1, 1, 2]) as &dyn Array
    );
    Ok(())
}

#[rstest::rstest]
#[case::accept(true)]
#[case::decline(false)]
fn nested_chunks_preserve_runs_and_custom_exporters(#[case] accept: bool) -> VortexResult<()> {
    #[derive(Debug, Default)]
    struct CustomExporter {
        accept: bool,
        calls: AtomicUsize,
    }

    impl SessionVar for CustomExporter {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    let dtype = DType::Bool(NonNullable);
    let canonical = ChunkedArray::try_new(
        [
            BoolArray::from_iter([true, true]).into_array(),
            BoolArray::from_iter([true]).into_array(),
        ],
        dtype.clone(),
    )?
    .into_array();
    let mut levels = vec![canonical];
    for _ in 0..128 {
        levels.push(
            ChunkedArray::try_new(
                [
                    levels.last().unwrap().clone(),
                    ConstantArray::new(false, 2).into_array(),
                ],
                dtype.clone(),
            )?
            .into_array(),
        );
    }
    let array = levels.last().unwrap();
    let exported = export(array.clone(), DataType::Int32, DataType::Boolean)?;
    assert_eq!(
        ends_i32(&exported)?,
        (3..=259).step_by(2).collect::<Vec<_>>()
    );
    let expected = BooleanArray::from_iter(
        std::iter::repeat_n(Some(true), 3).chain(std::iter::repeat_n(Some(false), 256)),
    );
    assert_eq!(
        flat(&exported, &DataType::Boolean)?.as_ref(),
        &expected as &dyn Array
    );

    let session = VortexSession::empty();
    session.register(CustomExporter {
        accept,
        calls: AtomicUsize::new(0),
    });
    session.arrow().register_encoding_exporter(
        ArrowTypeKind::run_end_encoded(),
        Chunked.id(),
        |array, data_type, options, ctx| {
            if array.len() == 3 {
                let exporter = ctx.session().get::<CustomExporter>();
                assert_eq!(exporter.calls.fetch_add(1, Ordering::Relaxed), 0);
                if exporter.accept {
                    return export_boolean_rows(array, data_type, options, ctx);
                }
            }
            Ok(ArrowExport::Unsupported(array))
        },
    );
    let exported = array.clone().execute_arrow(
        Some(&Field::new(
            "",
            super::ree_data_type(
                &DataType::Int32,
                &Field::new("values", DataType::Boolean, true),
            ),
            false,
        )),
        &mut session.create_execution_ctx(),
    )?;
    assert_eq!(
        ends_i32(&exported)?,
        [
            if accept { vec![1, 2] } else { vec![] },
            (3..=259).step_by(2).collect(),
        ]
        .concat()
    );
    assert_eq!(
        flat(&exported, &DataType::Boolean)?.as_ref(),
        &expected as &dyn Array
    );
    while levels.pop().is_some() {}
    Ok(())
}

#[cfg(target_pointer_width = "64")]
#[test]
fn chunked_large_u64_offset() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let big = u64::from(u32::MAX) + 1_000;
    let sliced = RunEnd::try_new_offset_length(
        buffer![big, big + 3, big + 10].into_array(),
        buffer![10i32, 20, 30].into_array(),
        usize::try_from(big - 2)?,
        6,
        &mut ctx,
    )?
    .into_array();
    let chunked = ChunkedArray::try_new(
        [sliced, ConstantArray::new(40i32, 4).into_array()],
        DType::from(PType::I32),
    )?
    .into_array();

    let exported = export(chunked, DataType::Int32, DataType::Int32)?;
    assert_eq!(ends_i32(&exported)?, vec![2, 5, 6, 10]);
    let values = flat(&exported, &DataType::Int32)?;
    assert_eq!(
        values.as_ref(),
        &Int32Array::from(vec![10, 10, 20, 20, 20, 30, 40, 40, 40, 40]) as &dyn Array
    );
    Ok(())
}

#[test]
fn chunked_total_overflows_ends_type() -> VortexResult<()> {
    let chunked = ChunkedArray::try_new(
        [
            ConstantArray::new(1i32, 20_000).into_array(),
            ConstantArray::new(1i32, 20_000).into_array(),
        ],
        DType::from(PType::I32),
    )?
    .into_array();
    assert!(export(chunked, DataType::Int16, DataType::Int32).is_err());
    Ok(())
}

#[test]
fn masked_bitmap_validity_exports_runs() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = MaskedArray::try_new(
        ConstantArray::new(7i32, 5).into_array(),
        Validity::Array(BoolArray::from_iter([true, true, false, false, true]).into_array()),
        &mut ctx,
    )?
    .into_array();
    let exported = export(array, DataType::Int32, DataType::Int32)?;
    assert_eq!(ends_i32(&exported)?, vec![2, 4, 5]);
    let runs = exported
        .as_any()
        .downcast_ref::<RunArray<Int32Type>>()
        .ok_or_else(|| vortex_err!("expected RunArray<Int32Type>"))?;
    assert_eq!(
        runs.values().as_ref(),
        &Int32Array::from(vec![Some(7), None, Some(7)]) as &dyn Array
    );
    Ok(())
}

#[test]
fn boolean_runs_preserve_nulls() -> VortexResult<()> {
    let values = [Some(true), Some(true), None, None, Some(false), Some(true)];
    let array = BoolArray::from_iter(values).into_array();
    let exported = export(array, DataType::Int32, DataType::Boolean)?;
    assert_eq!(
        flat(&exported, &DataType::Boolean)?.as_ref(),
        &BooleanArray::from(values.to_vec()) as &dyn Array
    );
    Ok(())
}
