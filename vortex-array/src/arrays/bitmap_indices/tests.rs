// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BitBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::BitmapIndices;
use super::BitmapIndicesArrayExt;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::RunEnd;
use crate::arrays::slice::SliceKernel;
use crate::assert_arrays_eq;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::validity::Validity;

#[test]
fn slice_probe_and_compressed_bool_child() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    // Cross-word and cross-chunk positions with chunk-relative modulus 1024.
    let positions: Vec<u64> = (0u64..2500)
        .filter(|&i| i % 7 == 0 || i % 11 == 3)
        .collect();
    let array = BitmapIndices::from_positions(&positions, 0, 2500, PType::U16, 1024)?.into_array();
    let expected: Vec<u16> = positions
        .iter()
        .map(|&p| u16::try_from(p % 1024).unwrap())
        .collect();
    let expected_arr = PrimitiveArray::from_iter(expected).into_array();
    assert_arrays_eq!(array, expected_arr, &mut ctx);

    // Repeated probe across boundaries.
    let mut probe = array.repeated_probe();
    for idx in [0, 1, positions.len() / 2, positions.len() - 1, 7] {
        assert_eq!(
            probe.execute_scalar(idx, &mut ctx)?,
            expected_arr.execute_scalar(idx, &mut ctx)?
        );
    }

    // Mid-chunk slice preserves exact chunk-relative positions and BitmapIndices encoding.
    let slice_range = 17..positions.len() - 23;
    let sliced = <BitmapIndices as SliceKernel>::slice(
        array.as_::<BitmapIndices>(),
        slice_range.clone(),
        &mut ctx,
    )?
    .unwrap();
    assert!(sliced.is::<BitmapIndices>());
    assert_eq!(
        sliced.as_::<BitmapIndices>().start_pos(),
        positions[slice_range.start]
    );
    assert_arrays_eq!(sliced, expected_arr.slice(slice_range.clone())?, &mut ctx);
    assert_arrays_eq!(
        array.slice(slice_range.clone())?,
        expected_arr.slice(slice_range)?,
        &mut ctx
    );

    // Empty slice.
    let empty = array.slice(5..5)?;
    assert!(empty.is_empty());
    assert_arrays_eq!(empty, buffer![0u16; 0].into_array(), &mut ctx);

    // Non-canonical Bool child (RunEnd-encoded bitmap) composes cleanly.
    let runend_bool = RunEnd::try_new(
        buffer![4u64, 8, 12].into_array(),
        BoolArray::from_iter([false, true, false]).into_array(),
        &mut ctx,
    )?
    .into_array();
    let from_runend = BitmapIndices::try_new(
        runend_bool,
        DType::Primitive(PType::U32, Nullability::NonNullable),
        4,
        100,
        0,
    )?
    .into_array();
    assert_arrays_eq!(
        from_runend,
        buffer![104u32, 105, 106, 107].into_array(),
        &mut ctx
    );

    // Constant(true) Bool child.
    let all_true = ConstantArray::new(true, 5).into_array();
    let from_const = BitmapIndices::try_new(
        all_true,
        DType::Primitive(PType::U8, Nullability::NonNullable),
        5,
        10,
        0,
    )?
    .into_array();
    assert_arrays_eq!(
        from_const,
        buffer![10u8, 11, 12, 13, 14].into_array(),
        &mut ctx
    );

    Ok(())
}

#[test]
fn rejects_mismatched_true_count_and_non_power_of_two_modulus() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();

    // Non-power-of-two modulus works cleanly.
    let array = BitmapIndices::from_positions(&[0, 5, 12, 23], 0, 25, PType::U8, 10)?.into_array();
    assert_arrays_eq!(array, buffer![0u8, 5, 2, 3].into_array(), &mut ctx);

    // Corrupted declared len != bitmap true count fails on execution and probing.
    let bitmap =
        BoolArray::new(BitBuffer::from_indices(16, [2, 9]), Validity::NonNullable).into_array();
    let bad_under = BitmapIndices::try_new(
        bitmap.clone(),
        DType::Primitive(PType::U16, Nullability::NonNullable),
        1,
        0,
        0,
    )?
    .into_array();
    assert!(bad_under.execute::<PrimitiveArray>(&mut ctx).is_err());

    let bad_over = BitmapIndices::try_new(
        bitmap,
        DType::Primitive(PType::U16, Nullability::NonNullable),
        3,
        0,
        0,
    )?
    .into_array();
    assert!(bad_over.execute_scalar(0, &mut ctx).is_err());
    assert!(bad_over.execute::<PrimitiveArray>(&mut ctx).is_err());

    Ok(())
}
