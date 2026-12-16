// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::test_session;

#[test]
fn compare_sliced_boundary_bins_without_fallback() -> VortexResult<()> {
    use CompareOperator::Eq;
    use CompareOperator::Gt;
    use CompareOperator::Gte;
    use CompareOperator::Lt;
    use CompareOperator::Lte;
    use CompareOperator::NotEq;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let values = [0i32, 1, 2, 4, 5, 7, 127, 1023, 1024, 1025, 65_537];
    let input = PrimitiveArray::new(
        Buffer::from_iter(values.into_iter().cycle().take(19003).enumerate().map(
            |(i, v)| match i {
                8293 | 16383 | 16384 | 18996 => 524_289,
                _ => v,
            },
        )),
        Validity::from_iter((0..19003).map(|i| i % 9 != 0)),
    );
    let opts = ByteOptions::op_pha().with_block_size(8192);
    let expected = input.as_array().slice(8291..18997)?;
    for encoded in [
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        let sliced = Binned::slice(encoded.as_view(), 8291..18997)?.unwrap();
        for value in [
            -1i32, 0, 1, 4, 5, 6, 7, 1025, 65_537, 100_000, 524_289, 524_290,
        ] {
            let rhs = ConstantArray::new(Scalar::from(value), sliced.len()).into_array();
            for op in [Eq, NotEq, Lt, Lte, Gt, Gte] {
                let kernel_result =
                    Binned::compare(sliced.as_opt::<Binned>().unwrap(), &rhs, op, &mut ctx)?;
                if encoded.data().is_pow2_table() {
                    assert!(kernel_result.is_some());
                }
                let actual = match kernel_result {
                    Some(res) => res,
                    None => sliced.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?,
                };
                let want = expected.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
                assert_arrays_eq!(actual, want, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn compare_after_narrowing_to_the_output_type() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let opts = ByteOptions::op_pha().with_block_size(4);
    let empty = BufferHandle::new_host(ByteBuffer::empty());
    // The decoded u8 value is 0, even though the ordered bin starts at 256.
    let data = BinnedData::try_new(
        0,
        4,
        0,
        Arc::from([256u64]),
        Arc::from([0u8]),
        empty.clone(),
        empty,
    )?;
    let ids = PrimitiveArray::from_iter([0u8; 4]);
    let input = Binned::try_new(
        ids.dtype().clone(),
        ids.len(),
        data,
        Pivco::encode_with_options(ids.as_view(), opts, &mut ctx)?.into_array(),
        Validity::NonNullable,
    )?;
    let rhs = ConstantArray::new(Scalar::from(0u8), 4).into_array();
    let result = Binned::compare(input.as_view(), &rhs, CompareOperator::Eq, &mut ctx)?;
    assert!(result.is_none());
    let lhs = input.into_array();
    let actual = lhs.compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    let expected = ConstantArray::new(Scalar::from(true), 4).into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);

    // A signed Pow2 array constructed with the high bit set decodes to negative values.
    let values = PrimitiveArray::from_iter([128u8, 129, 254, 255]);
    let encoded = Binned::encode_pow2_with_options(values.as_view(), opts, &mut ctx)?;
    let signed = Binned::try_new(
        DType::Primitive(PType::I8, Nullability::NonNullable),
        values.len(),
        encoded.data().clone(),
        encoded.bin_ids().clone(),
        Validity::NonNullable,
    )?;
    let rhs = ConstantArray::new(Scalar::from(0i8), 4).into_array();
    let result = Binned::compare(signed.as_view(), &rhs, CompareOperator::Lt, &mut ctx)?;
    assert!(result.is_none());
    let lhs = signed.into_array();
    let actual = lhs.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[test]
fn overlapping_bins_fall_back_and_match_decoded_values() -> VortexResult<()> {
    use CompareOperator::Eq;
    use CompareOperator::Gt;
    use CompareOperator::Gte;
    use CompareOperator::Lt;
    use CompareOperator::Lte;
    use CompareOperator::NotEq;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    // lowers = [0, 3], ebits = [2, 0]: both bin 0 (residual 3) and bin 1 (residual 0) decode to 3.
    // 4-row block: one element per lane (lanes 0..3):
    // row 0: bin 0, residual 3 -> 3
    // row 1: bin 0, residual 2 -> 2
    // row 2: bin 1, residual 0 -> 3
    // row 3: bin 0, residual 0 -> 0
    let bin_ids = PrimitiveArray::new(Buffer::from_iter([0u8, 0, 1, 0]), Validity::NonNullable);
    let pivco_ids = Pivco::encode_with_options(
        bin_ids.as_view(),
        ByteOptions::op_pha().with_block_size(4),
        &mut ctx,
    )?
    .into_array();
    // Lane 0: 1 byte (0b11 = 3), Lane 1: 1 byte (0b10 = 2), Lane 2: 0 bytes, Lane 3: 1 byte (0b00 = 0).
    let offsets = BufferHandle::new_host(ByteBuffer::copy_from_aligned(
        [0u32, 1, 2, 2, 3]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        Alignment::of::<u32>(),
    ));
    let mut raw = vec![3u8, 2, 0];
    raw.resize(raw.len() + 16, 0);
    let data = BinnedData::try_new(
        0,
        4,
        0,
        Arc::from([0u64, 3]),
        Arc::from([2u8, 0]),
        offsets,
        BufferHandle::new_host(ByteBuffer::from(raw)),
    )?;
    let array = Binned::try_new(
        DType::Primitive(PType::U64, Nullability::NonNullable),
        4,
        data,
        pivco_ids,
        Validity::NonNullable,
    )?;
    let decoded = array
        .clone()
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)?;
    assert_arrays_eq!(
        decoded.clone().into_array(),
        PrimitiveArray::from_iter([3u64, 2, 3, 0]).into_array(),
        &mut ctx
    );

    // At target == 3, bin 0 can represent 3 so Eq must fall back rather than exclude row 0.
    let rhs3 = ConstantArray::new(Scalar::from(3u64), 4).into_array();
    assert!(Binned::compare(array.as_view(), &rhs3, Eq, &mut ctx)?.is_none());

    for target in 0..=5u64 {
        let rhs = ConstantArray::new(Scalar::from(target), 4).into_array();
        for op in [Eq, NotEq, Lt, Lte, Gt, Gte] {
            let actual = array
                .as_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected = decoded
                .as_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }
    Ok(())
}
