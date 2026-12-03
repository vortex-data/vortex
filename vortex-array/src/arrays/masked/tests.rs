// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use half::f16;
use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::*;
use crate::Canonical;
use crate::EmptyMetadata;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::ListViewArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::RunEnd;
use crate::assert_arrays_eq;
use crate::builders::builder_with_capacity_in;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::MapDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::extension::tests::Opaque;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn draw_constant(tc: &TestCase) -> Scalar {
    let nullable = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let kind = tc.draw(gs::integers::<u8>().max_value(19));
    let scalar = match kind {
        0 => tc.draw(gs::integers::<i8>()).into(),
        1 => tc.draw(gs::integers::<i16>()).into(),
        2 => tc.draw(gs::integers::<i32>()).into(),
        3 => tc.draw(gs::integers::<i64>()).into(),
        4 => tc.draw(gs::integers::<u8>()).into(),
        5 => tc.draw(gs::integers::<u16>()).into(),
        6 => tc.draw(gs::integers::<u32>()).into(),
        7 => tc.draw(gs::integers::<u64>()).into(),
        8 => f16::from_bits(tc.draw(gs::integers::<u16>())).into(),
        9 => f32::from_bits(tc.draw(gs::integers::<u32>())).into(),
        10 => f64::from_bits(tc.draw(gs::integers::<u64>())).into(),
        11 => tc.draw(gs::booleans()).into(),
        12 => Scalar::utf8(tc.draw(gs::text().max_size(64)), nullable),
        13 => Scalar::binary(
            tc.draw(gs::vecs(gs::integers::<u8>()).max_size(64)),
            nullable,
        ),
        14 => Scalar::decimal(
            tc.draw(gs::integers::<i64>()).into(),
            DecimalDType::new(
                19,
                tc.draw(gs::integers::<i8>().min_value(-19).max_value(19)),
            ),
            nullable,
        ),
        15 | 16 => {
            let children: Vec<Scalar> = tc
                .draw(gs::vecs(gs::integers::<i32>()).max_size(8))
                .into_iter()
                .map(|v| Scalar::from(Some(v)))
                .chain([Scalar::from(None::<i32>)])
                .collect();
            let element = DType::Primitive(PType::I32, Nullability::Nullable);
            if kind == 15 {
                Scalar::list(element, children, nullable)
            } else {
                Scalar::fixed_size_list(element, children, nullable)
            }
        }
        17 => Scalar::try_new(
            DType::Struct(
                StructFields::new(
                    ["value"].into(),
                    vec![DType::Primitive(PType::I64, nullable)],
                ),
                nullable,
            ),
            Some(ScalarValue::Tuple(vec![
                Scalar::from(tc.draw(gs::integers::<i64>())).into_value(),
            ])),
        )
        .unwrap(),
        18 => Scalar::extension::<Opaque>(EmptyMetadata, tc.draw(gs::integers::<i64>()).into()),
        _ => Scalar::map(
            DType::Map(
                MapDType::try_new(
                    DType::Primitive(PType::I32, Nullability::NonNullable),
                    DType::Primitive(PType::I64, Nullability::Nullable),
                    false,
                )
                .unwrap(),
                nullable,
            ),
            [(
                Scalar::from(tc.draw(gs::integers::<i32>())),
                Scalar::from(Some(tc.draw(gs::integers::<i64>()))),
            )],
        ),
    };
    scalar
        .cast(&scalar.dtype().with_nullability(nullable))
        .unwrap()
}

#[hegel::test(test_cases = 2048)]
fn masked_constant_matches_row_model(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let scalar = draw_constant(&tc);
    let lengths = tc.draw(gs::vecs(gs::integers::<u8>().min_value(1).max_value(16)).max_size(12));
    let run_values = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(lengths.len())
            .max_size(lengths.len()),
    );
    let mut bits = Vec::new();
    let mut ends = Vec::new();
    for (&length, &valid) in lengths.iter().zip(&run_values) {
        bits.extend(std::iter::repeat_n(valid, usize::from(length)));
        ends.push(u64::try_from(bits.len()).unwrap());
    }
    let ends_type = [PType::U8, PType::U16, PType::U32, PType::U64]
        [tc.draw(gs::integers::<usize>().max_value(3))];
    let ends = PrimitiveArray::from_iter(ends)
        .into_array()
        .cast(DType::Primitive(ends_type, Nullability::NonNullable))
        .unwrap();
    let mut values = BoolArray::from_iter(run_values).into_array();
    if tc.draw(gs::booleans()) {
        values = RunEnd::encode(values, &mut ctx).unwrap().into_array();
    }
    let runs = RunEnd::try_new(ends, values, &mut ctx)
        .unwrap()
        .into_array();
    let end = tc.draw(gs::integers::<usize>().max_value(bits.len()));
    let start = tc.draw(gs::integers::<usize>().max_value(end));
    let inner_end = tc.draw(gs::integers::<usize>().max_value(end - start));
    let inner_start = tc.draw(gs::integers::<usize>().max_value(inner_end));
    let selected = &bits[start + inner_start..start + inner_end];
    let dtype = scalar.dtype().as_nullable();
    let mut expected = builder_with_capacity_in(&dtype, selected.len(), ctx.allocator());
    for &valid in selected {
        if valid {
            expected
                .append_scalar(&scalar.cast(&dtype).unwrap())
                .unwrap();
        } else {
            expected.append_null();
        }
    }
    let expected = expected.finish();
    for validity in [
        runs,
        BoolArray::from_iter(bits.iter().copied()).into_array(),
    ] {
        let input = MaskedArray::try_new(
            ConstantArray::new(scalar.clone(), end - start).into_array(),
            Validity::Array(validity.slice(start..end).unwrap()),
            &mut ctx,
        )
        .unwrap()
        .into_array()
        .slice(inner_start..inner_end)
        .unwrap();
        assert_arrays_eq!(input, expected, &mut ctx);
    }
}

#[hegel::test(test_cases = 2048)]
fn masked_nonconstant_matches_row_model(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let values = tc.draw(gs::vecs(gs::integers::<i64>()).max_size(192));
    let bits = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(values.len())
            .max_size(values.len()),
    );
    let end = tc.draw(gs::integers::<usize>().max_value(values.len()));
    let start = tc.draw(gs::integers::<usize>().max_value(end));
    let validity = RunEnd::encode(
        BoolArray::from_iter(bits.iter().copied()).into_array(),
        &mut ctx,
    )
    .unwrap();
    let input = MaskedArray::try_new(
        PrimitiveArray::from_iter(values.iter().copied()).into_array(),
        Validity::Array(validity.into_array()),
        &mut ctx,
    )
    .unwrap()
    .into_array()
    .slice(start..end)
    .unwrap();
    let expected = PrimitiveArray::from_option_iter(
        values[start..end]
            .iter()
            .zip(&bits[start..end])
            .map(|(&v, &valid)| valid.then_some(v)),
    );
    assert_arrays_eq!(input, expected, &mut ctx);
}

#[rstest]
#[case(0)]
#[case(usize::MAX / 2)]
#[case(usize::MAX - 13)]
fn test_sliced_masked_constant_preserves_runs(#[case] offset: usize) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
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
    let encoded = input.execute_until::<RunEnd>(&mut ctx)?;
    assert!(encoded.is::<RunEnd>());
    assert_arrays_eq!(
        encoded,
        PrimitiveArray::from_option_iter([
            Some(42i32),
            Some(42),
            None,
            None,
            None,
            None,
            Some(42),
            Some(42),
            Some(42),
        ]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_repeated_probe_preserves_masked_nulls() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = MaskedArray::try_new(
        PrimitiveArray::from_iter([1i32, 2, 3]).into_array(),
        Validity::from_iter([true, false, true]),
        &mut ctx,
    )?
    .into_array();
    let expected = [Some(1i32), None, Some(3)];
    let mut probe = array.repeated_probe();
    for index in [1, 2, 0, 1] {
        assert_eq!(
            probe.execute_scalar(index, &mut ctx)?,
            Scalar::from(expected[index])
        );
        assert_eq!(
            array.execute_scalar(index, &mut ctx)?,
            Scalar::from(expected[index])
        );
    }
    Ok(())
}

#[rstest]
#[case(Validity::AllValid, Nullability::Nullable)]
#[case(Validity::from_iter([true, false, true]), Nullability::Nullable)]
fn test_dtype_nullability(#[case] validity: Validity, #[case] expected: Nullability) {
    let mut ctx = SESSION.create_execution_ctx();
    let child = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
    let array = MaskedArray::try_new(child, validity, &mut ctx).unwrap();

    assert_eq!(array.dtype(), &DType::Primitive(PType::I32, expected));
}

#[test]
fn test_dtype_nullability_with_nullable_child() -> VortexResult<()> {
    let child =
        PrimitiveArray::new(vortex_buffer::buffer![1i32, 2, 3], Validity::AllValid).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let array = MaskedArray::try_new(child, Validity::from_iter([true, false, true]), &mut ctx)?;
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_empty_child_with_array_validity() -> VortexResult<()> {
    let child_validity =
        Validity::Array(BoolArray::new(BitBuffer::new_set(0), Validity::NonNullable).into_array());
    let child = PrimitiveArray::new(Buffer::<i32>::empty(), child_validity).into_array();
    let validity =
        Validity::Array(BoolArray::new(BitBuffer::new_set(0), Validity::NonNullable).into_array());

    let mut ctx = SESSION.create_execution_ctx();
    assert!(child.all_valid(&mut ctx)?);
    assert!(child.all_invalid(&mut ctx)?);

    let array = MaskedArray::try_new(child, validity, &mut ctx)?;

    assert!(array.is_empty());
    Ok(())
}

#[test]
fn test_masked_child_with_validity() -> VortexResult<()> {
    let child = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]).into_array();
    let array = MaskedArray::try_new(
        child,
        Validity::from_iter([true, false, true, false, true]),
        &mut SESSION.create_execution_ctx(),
    )?;
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None, Some(5)]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn test_masked_child_all_valid() {
    let mut ctx = SESSION.create_execution_ctx();
    let child = PrimitiveArray::from_iter([10i32, 20, 30]).into_array();
    let array = MaskedArray::try_new(child, Validity::AllValid, &mut ctx).unwrap();

    assert_eq!(array.len(), 3);
    assert_eq!(
        array
            .valid_count(&mut SESSION.create_execution_ctx())
            .unwrap(),
        3
    );
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_option_iter([10i32, 20, 30].map(Some)),
        &mut ctx
    );
}

#[rstest]
#[case(Validity::AllValid)]
#[case(Validity::from_iter([true, true, true]))]
#[case(Validity::from_iter([false, false, false]))]
#[case(Validity::from_iter([true, false, true, false]))]
fn test_masked_child_preserves_length(#[case] validity: Validity) {
    let mut ctx = SESSION.create_execution_ctx();
    let len = match &validity {
        Validity::Array(arr) => arr.len(),
        _ => 3,
    };

    #[expect(clippy::cast_possible_truncation)]
    let child = PrimitiveArray::from_iter(0..len as i32).into_array();
    let array = MaskedArray::try_new(child, validity.clone(), &mut ctx).unwrap();

    assert_eq!(array.len(), len);

    let mut ctx = SESSION.create_execution_ctx();
    assert!(
        array
            .validity()
            .vortex_expect("masked validity should be derivable")
            .mask_eq(&validity, array.len(), &mut ctx)
            .unwrap(),
    );
}

#[test]
fn masked_listview_execute_preserves_zctl_true() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Masking only intersects validity, so the zero-copy-to-list survives
    // execution.
    let elements = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
    let offsets = PrimitiveArray::from_iter([0i32, 2]).into_array();
    let sizes = PrimitiveArray::from_iter([2i32, 1]).into_array();
    let list_view = unsafe {
        ListViewArray::new_unchecked(elements, offsets, sizes, Validity::NonNullable)
            .with_zero_copy_to_list(true)
    };

    let masked = MaskedArray::try_new(
        list_view.into_array(),
        Validity::from_iter([true, false]),
        &mut ctx,
    )?;
    let canonical = masked
        .into_array()
        .execute::<Canonical>(&mut SESSION.create_execution_ctx())?;
    assert!(canonical.into_listview().is_zero_copy_to_list());
    Ok(())
}
