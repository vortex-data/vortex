// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::RunArray;
use arrow_array::types::Int32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
#[cfg(feature = "_test-harness-hegel")]
use hegel::generators as gs;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::SliceArray;
use vortex_array::builders::builder_with_capacity_in;
#[cfg(feature = "_test-harness-hegel")]
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::MapDType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_temporal::datetime::Date;
use vortex_temporal::datetime::TimeUnit;

use crate::ArrowSessionExt;
use crate::ExecuteArrowExt;

fn field(values: Field, ends: DataType) -> Field {
    let nullable = values.is_nullable();
    Field::new(
        "column",
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", ends, false)),
            Arc::new(values),
        ),
        nullable,
    )
}

fn chunks(parts: Vec<ArrayRef>, dtype: &DType) -> VortexResult<ArrayRef> {
    Ok(ChunkedArray::try_new(parts, dtype.clone())?.into_array())
}

#[rstest]
#[case(Scalar::from(true))]
#[case(Scalar::from(i8::MIN))]
#[case(Scalar::from(i16::MIN))]
#[case(Scalar::from(i32::MIN))]
#[case(Scalar::from(i64::MIN))]
#[case(Scalar::from(u8::MAX))]
#[case(Scalar::from(u16::MAX))]
#[case(Scalar::from(u32::MAX))]
#[case(Scalar::from(u64::MAX))]
#[case(Scalar::from(-0.0f32))]
#[case(Scalar::from(f32::NAN))]
#[case(Scalar::from(f64::INFINITY))]
#[case(Scalar::utf8("", Nullable))]
#[case(Scalar::utf8("a long string stored outside its view", Nullable))]
#[case(Scalar::binary(vec![0, 255, 1], Nullable))]
#[case(Scalar::decimal((-12345i64).into(), DecimalDType::new(12, 3), Nullable))]
#[case(Scalar::extension::<Date>(TimeUnit::Days, Scalar::from(19333i32)))]
#[case(Scalar::list(DType::Primitive(PType::I32, Nullable), vec![Scalar::from(Some(1i32)), Scalar::from(None::<i32>), Scalar::from(Some(9i32))], Nullable))]
#[case(Scalar::fixed_size_list(DType::Primitive(PType::I32, Nullable), vec![Scalar::from(Some(1i32)), Scalar::from(None::<i32>)], Nullable))]
#[case(Scalar::struct_(DType::Struct(StructFields::new(["x"].into(), vec![DType::Primitive(PType::I32, Nullable)]), Nullable), [Scalar::from(Some(17i32))]))]
#[case(Scalar::map(DType::Map(MapDType::try_new(DType::Primitive(PType::I32, NonNullable), DType::Primitive(PType::I64, Nullable), false)?, Nullable), [(Scalar::from(13i32), Scalar::from(Some(-9i64)))]))]
#[case(Scalar::null(DType::Null))]
fn sliced_chunks_preserve_values_and_metadata(#[case] scalar: Scalar) -> VortexResult<()> {
    let session = VortexSession::empty();
    vortex_temporal::initialize(&session);
    let mut ctx = session.create_execution_ctx();
    let dtype = scalar.dtype().as_nullable();
    let scalar = scalar.cast(&dtype)?;
    let mut values = builder_with_capacity_in(&dtype, 3, ctx.allocator());
    values.append_scalar(&scalar)?;
    values.append_null();
    values.append_scalar(&scalar)?;
    let source = RunEnd::try_new(
        PrimitiveArray::from_iter([3u64, 7, 12]).into_array(),
        values.finish(),
        &mut ctx,
    )?
    .into_array();
    let input = chunks(
        vec![
            source.slice(1..5)?,
            chunks(vec![source.slice(5..5)?, source.slice(5..10)?], &dtype)?,
            source
                .slice(10..11)?
                .execute::<vortex_array::Canonical>(&mut ctx)?
                .into_array(),
        ],
        &dtype,
    )?;
    let mut expected = builder_with_capacity_in(&dtype, 10, ctx.allocator());
    for row in 1..11 {
        if (3..7).contains(&row) {
            expected.append_null();
        } else {
            expected.append_scalar(&scalar)?;
        }
    }
    let expected = expected.finish();
    let mut values_field = session.arrow().to_arrow_field("values", &dtype)?;
    values_field.metadata_mut().insert("test-key", "retained");
    for ends in [DataType::Int16, DataType::Int32, DataType::Int64] {
        let target = field(values_field.clone(), ends);
        let output = input.clone().execute_arrow(Some(&target), &mut ctx)?;
        output.to_data().validate_full()?;
        assert_eq!(output.data_type(), target.data_type());
        let imported = session.arrow().from_arrow_array(output, &target)?;
        vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case(DataType::Int16, i16::MAX as u64)]
#[case(DataType::Int32, i32::MAX as u64)]
#[case(DataType::Int64, i64::MAX as u64)]
fn index_capacity_is_checked_before_materializing(
    #[case] ends: DataType,
    #[case] max: u64,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let largest = usize::try_from(max).unwrap_or(usize::MAX - 1);
    for scalar in [Scalar::from(Some(3i32)), Scalar::from(None::<i32>)] {
        let dtype = scalar.dtype().clone();
        let target = field(Field::new("values", DataType::Int32, true), ends.clone());
        for len in [largest, largest + 1] {
            let input = chunks(
                vec![
                    ConstantArray::new(scalar.clone(), len - 1).into_array(),
                    PrimitiveArray::from_option_iter([(!scalar.is_null()).then_some(3i32)])
                        .into_array(),
                ],
                &dtype,
            )?;
            let output = input.execute_arrow(Some(&target), &mut ctx);
            if u64::try_from(len)? <= max {
                let output = output?;
                assert_eq!(output.len(), len);
                output.to_data().validate_full()?;
                let imported = session.arrow().from_arrow_array(output, &target)?;
                for row in [0, len / 2, len - 1] {
                    assert_eq!(imported.execute_scalar(row, &mut ctx)?, scalar);
                }
            } else {
                let error = output.unwrap_err().to_string();
                assert!(error.contains("exceeds run-end index capacity"), "{error}");
            }
        }
    }
    Ok(())
}

#[test]
fn deeply_nested_chunks_preserve_order() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let dtype = DType::Primitive(PType::I32, NonNullable);
    let mut input = ConstantArray::new(8i32, 2).into_array();
    let mut rows = vec![8i32; 2];
    for value in 0..128i32 {
        input = chunks(
            vec![input, ConstantArray::new(value, 1).into_array()],
            &dtype,
        )?;
        rows.push(value);
    }
    let target = field(
        Field::new("values", DataType::Int32, false),
        DataType::Int16,
    );
    let output = input.execute_arrow(Some(&target), &mut ctx)?;
    output.to_data().validate_full()?;
    let imported = session.arrow().from_arrow_array(output, &target)?;
    vortex_array::assert_arrays_eq!(imported, PrimitiveArray::from_iter(rows), &mut ctx);
    Ok(())
}

#[test]
fn chunk_boundaries_retain_runs() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let input = chunks(
        vec![
            ConstantArray::new(7i32, 100).into_array(),
            ConstantArray::new(7i32, 200).into_array(),
        ],
        &DType::Primitive(PType::I32, NonNullable),
    )?;
    let target = field(
        Field::new("values", DataType::Int32, false),
        DataType::Int32,
    );
    let result = input.execute_arrow(Some(&target), &mut ctx)?;
    let result = result
        .as_any()
        .downcast_ref::<RunArray<Int32Type>>()
        .unwrap();
    assert_eq!(result.run_ends().values(), &[100, 300]);
    assert_eq!(result.values().len(), 2);
    Ok(())
}

#[rstest]
#[case(false)]
#[case(true)]
fn nested_mixed_chunks_keep_order(
    #[case] dictionary: bool,
    #[values(0, 1, 2)] rotation: usize,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let dtype = DType::Primitive(PType::I32, Nullable);
    let values = PrimitiveArray::from_option_iter([Some(11i32), None, Some(-7)]).into_array();
    let fallback = if dictionary {
        DictArray::try_new(PrimitiveArray::from_iter([2u8, 0, 1]).into_array(), values)?
            .into_array()
    } else {
        PrimitiveArray::from_option_iter([Some(-7i32), Some(11), None]).into_array()
    };
    let first = RunEnd::try_new(
        PrimitiveArray::from_iter([2u16, 5]).into_array(),
        PrimitiveArray::from_option_iter([Some(3i32), None]).into_array(),
        &mut ctx,
    )?
    .into_array();
    let mut parts = vec![
        first,
        chunks(vec![SliceArray::new(fallback, 0..3).into_array()], &dtype)?,
        ConstantArray::new(Scalar::from(Some(19i32)), 2).into_array(),
    ];
    parts.rotate_left(rotation);
    let input = chunks(parts, &dtype)?;
    let target = field(Field::new("values", DataType::Int32, true), DataType::Int32);
    let output = input.execute_arrow(Some(&target), &mut ctx)?;
    let imported = session.arrow().from_arrow_array(output, &target)?;
    let mut rows = vec![
        vec![Some(3i32), Some(3), None, None, None],
        vec![Some(-7), Some(11), None],
        vec![Some(19), Some(19)],
    ];
    rows.rotate_left(rotation);
    let expected = PrimitiveArray::from_option_iter(rows.into_iter().flatten());
    vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
    Ok(())
}

#[test]
fn large_absolute_ends_are_rebased_before_narrowing() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let offset = usize::MAX - 12;
    let source = RunEnd::try_new_offset_length(
        PrimitiveArray::from_iter([offset + 3, offset + 7, offset + 12].map(|v| v as u64))
            .into_array(),
        PrimitiveArray::from_iter([3i32, 7, 11]).into_array(),
        offset,
        12,
        &mut ctx,
    )?
    .into_array();
    let input = chunks(
        vec![source.slice(1..7)?, source.slice(7..11)?],
        source.dtype(),
    )?;
    let target = field(
        Field::new("values", DataType::Int32, false),
        DataType::Int16,
    );
    let output = input.execute_arrow(Some(&target), &mut ctx)?;
    output.to_data().validate_full()?;
    let imported = session.arrow().from_arrow_array(output, &target)?;
    let expected = PrimitiveArray::from_iter([3i32, 3, 7, 7, 7, 7, 11, 11, 11, 11]);
    vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
    Ok(())
}

#[test]
fn nested_empty_chunks_and_conversion_errors() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let dtype = DType::Utf8(NonNullable);
    let empty = chunks(vec![], &dtype)?;
    let target = field(Field::new("values", DataType::Utf8, false), DataType::Int32);
    let output = chunks(vec![empty.clone(), chunks(vec![empty], &dtype)?], &dtype)?
        .execute_arrow(Some(&target), &mut ctx)?;
    assert_eq!(output.len(), 0);
    assert_eq!(output.data_type(), target.data_type());
    output.to_data().validate_full()?;

    let input = chunks(
        vec![
            ConstantArray::new("not an integer", 2).into_array(),
            ConstantArray::new("19", 3).into_array(),
        ],
        &dtype,
    )?;
    let invalid_target = field(
        Field::new("values", DataType::Int32, false),
        DataType::Int16,
    );
    assert!(
        input
            .execute_arrow(Some(&invalid_target), &mut ctx)
            .is_err()
    );
    Ok(())
}

#[rstest]
#[case(0)]
#[case(usize::MAX / 2)]
#[case(usize::MAX - 13)]
fn sliced_masked_constant_exports_runs(#[case] offset: usize) -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let validity = RunEnd::try_new_offset_length(
        PrimitiveArray::from_iter([3usize, 7, 13].map(|end| (offset + end) as u64)).into_array(),
        BoolArray::from_iter([true, false, true]).into_array(),
        offset,
        13,
        &mut ctx,
    )?;
    let input = MaskedArray::try_new(
        ConstantArray::new(42i32, 13).into_array(),
        Validity::Array(validity.into_array()),
        &mut ctx,
    )?
    .into_array()
    .slice(1..10)?;
    let target = field(Field::new("values", DataType::Int32, true), DataType::Int32);
    let output = input.execute_arrow(Some(&target), &mut ctx)?;
    output.to_data().validate_full()?;
    let runs = output
        .as_any()
        .downcast_ref::<RunArray<Int32Type>>()
        .unwrap();
    assert_eq!(runs.run_ends().values(), &[2, 6, 9]);
    let imported = session.arrow().from_arrow_array(output, &target)?;
    let expected = PrimitiveArray::from_option_iter([
        Some(42i32),
        Some(42),
        None,
        None,
        None,
        None,
        Some(42),
        Some(42),
        Some(42),
    ]);
    vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
    Ok(())
}

#[cfg(feature = "_test-harness-hegel")]
#[vortex_hegel::test(test_cases = 2048)]
fn masked_chunks_match_row_model(tc: hegel::TestCase) {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let lengths = tc.draw(gs::vecs(gs::integers::<u8>().min_value(1).max_value(16)).max_size(12));
    let flags = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(lengths.len())
            .max_size(lengths.len()),
    );
    let mut bits = Vec::new();
    let mut ends = Vec::new();
    for (&length, &valid) in lengths.iter().zip(&flags) {
        bits.extend(std::iter::repeat_n(valid, usize::from(length)));
        ends.push(bits.len() as u64);
    }
    let width = [PType::U8, PType::U16, PType::U32, PType::U64]
        [tc.draw(gs::integers::<usize>().max_value(3))];
    let validity = RunEnd::try_new(
        PrimitiveArray::from_iter(ends)
            .into_array()
            .cast(DType::Primitive(width, NonNullable))
            .unwrap(),
        BoolArray::from_iter(flags).into_array(),
        &mut ctx,
    )
    .unwrap()
    .into_array();
    let source = MaskedArray::try_new(
        ConstantArray::new("long string crossing physical chunk boundaries", bits.len())
            .into_array(),
        Validity::Array(validity),
        &mut ctx,
    )
    .unwrap()
    .into_array();
    let mut cuts = tc.draw(gs::vecs(gs::integers::<usize>().max_value(bits.len())).max_size(16));
    cuts.extend([0, bits.len()]);
    cuts.sort_unstable();
    let fallback = tc.draw(gs::integers::<usize>().max_value(cuts.len()));
    let parts = cuts
        .windows(2)
        .enumerate()
        .map(|(i, p)| {
            let part = if i == fallback {
                vortex_array::arrays::VarBinArray::from_iter(
                    bits[p[0]..p[1]]
                        .iter()
                        .map(|&b| b.then_some("long string crossing physical chunk boundaries")),
                    DType::Utf8(Nullable),
                )
                .into_array()
            } else {
                source.slice(p[0]..p[1]).unwrap()
            };
            chunks(vec![part], source.dtype()).unwrap()
        })
        .collect();
    let input = if tc.draw(gs::booleans()) {
        chunks(parts, source.dtype()).unwrap()
    } else {
        source
    };
    let end = tc.draw(gs::integers::<usize>().max_value(bits.len()));
    let start = tc.draw(gs::integers::<usize>().max_value(end));
    let target = field(
        Field::new(
            "values",
            DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8)),
            true,
        ),
        DataType::Int16,
    );
    let expected = vortex_array::arrays::VarBinArray::from_iter(
        bits[start..end]
            .iter()
            .map(|&b| b.then_some("long string crossing physical chunk boundaries")),
        DType::Utf8(Nullable),
    );
    for target in [target, Field::new("value", DataType::Utf8, true)] {
        let output = input
            .slice(start..end)
            .unwrap()
            .execute_arrow(Some(&target), &mut ctx)
            .unwrap();
        output.to_data().validate_full().unwrap();
        assert_eq!(output.data_type(), target.data_type());
        let imported = session.arrow().from_arrow_array(output, &target).unwrap();
        vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
    }
}

#[cfg(feature = "_test-harness-hegel")]
#[hegel::test(test_cases = 2048)]
fn sliced_mixed_runs_match_row_model(tc: hegel::TestCase) {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let lengths = tc.draw(
        gs::vecs(gs::integers::<u8>().min_value(1).max_value(16))
            .min_size(1)
            .max_size(12),
    );
    let values = tc.draw(
        gs::vecs(gs::integers::<i64>())
            .min_size(lengths.len())
            .max_size(lengths.len()),
    );
    let flags = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(lengths.len())
            .max_size(lengths.len()),
    );
    let values: Vec<_> = values
        .into_iter()
        .zip(flags)
        .map(|(v, valid)| valid.then_some(v))
        .collect();
    let mut rows = Vec::new();
    let mut ends = Vec::new();
    for (&len, &value) in lengths.iter().zip(&values) {
        rows.extend(std::iter::repeat_n(value, usize::from(len)));
        ends.push(rows.len() as u64);
    }
    let width = [PType::U8, PType::U16, PType::U32, PType::U64]
        [tc.draw(gs::integers::<usize>().max_value(3))];
    let mut ends = PrimitiveArray::from_iter(ends)
        .into_array()
        .cast(DType::Primitive(width, NonNullable))
        .unwrap();
    if tc.draw(gs::booleans()) {
        ends = DictArray::try_new(
            PrimitiveArray::from_iter(0..u32::try_from(ends.len()).unwrap()).into_array(),
            ends,
        )
        .unwrap()
        .into_array();
    }
    let source = RunEnd::try_new(
        ends,
        PrimitiveArray::from_option_iter(values).into_array(),
        &mut ctx,
    )
    .unwrap()
    .into_array();
    let flat = PrimitiveArray::from_option_iter(rows.iter().copied()).into_array();
    let mut cuts = tc.draw(gs::vecs(gs::integers::<usize>().max_value(rows.len())).max_size(16));
    cuts.extend([0, rows.len()]);
    cuts.sort_unstable();
    let fallback = tc.draw(gs::integers::<usize>().max_value(cuts.len()));
    let mut parts = Vec::new();
    for (i, p) in cuts.windows(2).enumerate() {
        let part = if i == fallback {
            flat.slice(p[0]..p[1]).unwrap()
        } else {
            source.slice(p[0]..p[1]).unwrap()
        };
        parts.push(chunks(vec![part], source.dtype()).unwrap());
    }
    let mut input = chunks(parts, source.dtype()).unwrap();
    for _ in 0..tc.draw(gs::integers::<usize>().max_value(8)) {
        input = chunks(vec![input], source.dtype()).unwrap();
    }
    let end = tc.draw(gs::integers::<usize>().max_value(rows.len()));
    let start = tc.draw(gs::integers::<usize>().max_value(end));
    let target = field(
        Field::new("values", DataType::Int64, true),
        [DataType::Int16, DataType::Int32, DataType::Int64]
            [tc.draw(gs::integers::<usize>().max_value(2))]
        .clone(),
    );
    let output = input
        .slice(start..end)
        .unwrap()
        .execute_arrow(Some(&target), &mut ctx)
        .unwrap();
    output.to_data().validate_full().unwrap();
    let imported = session.arrow().from_arrow_array(output, &target).unwrap();
    let expected = PrimitiveArray::from_option_iter(rows[start..end].iter().copied());
    vortex_array::assert_arrays_eq!(imported, expected, &mut ctx);
}
