// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::bool::BoolArrayExt;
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
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use super::logical_range;
use crate::Binned;
use crate::BinnedArray;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::test_session;

#[test]
fn blocks_after_the_slice_have_no_hits() {
    assert_eq!(logical_range(8192..16384, 3, 100), 100..100);
}

#[test]
fn compare_sliced_boundary_bins_without_fallback() -> VortexResult<()> {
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
    for encoded in [
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        // Stop inside the first block, with two more blocks in the source array.
        check_slice(&input, &encoded, 3..103, Scalar::from(5i32), &mut ctx)?;
        for value in [
            -1i32, 0, 1, 4, 5, 6, 7, 1025, 65_537, 100_000, 524_289, 524_290,
        ] {
            check_slice(&input, &encoded, 8291..18997, Scalar::from(value), &mut ctx)?;
        }
    }
    Ok(())
}

fn check_slice(
    input: &PrimitiveArray,
    encoded: &BinnedArray,
    range: Range<usize>,
    target: Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    use CompareOperator::Eq;
    use CompareOperator::Gt;
    use CompareOperator::Gte;
    use CompareOperator::Lt;
    use CompareOperator::Lte;
    use CompareOperator::NotEq;

    let expected = input.as_array().slice(range.clone())?;
    let sliced = Binned::slice(encoded.as_view(), range)?.vortex_expect("Binned slice");
    let view = sliced.as_opt::<Binned>().vortex_expect("Binned slice");
    let rhs = ConstantArray::new(target, sliced.len()).into_array();
    for op in [Eq, NotEq, Lt, Lte, Gt, Gte] {
        let result = Binned::compare(view, &rhs, op, ctx)?;
        if encoded.data().is_pow2_table() {
            assert!(result.is_some());
        }
        let actual = match result {
            Some(res) => res,
            None => sliced.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?,
        };
        let want = expected.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, want, ctx);
    }
    Ok(())
}

#[vortex_hegel::test]
fn compare_integer_slices(tc: TestCase) {
    // Vary the number of hits in the threshold bin across the sparse/dense cutoff.
    let width = tc.draw(gs::integers::<u32>().min_value(2).max_value(63));
    let base = 1u64 << width;
    let max = base | (base - 1);
    let target = tc.draw(gs::integers::<u64>().min_value(base).max_value(max));
    let stride = tc.draw(gs::integers::<usize>().min_value(1).max_value(20));
    let values = [base - 1, base, target, max, u64::MAX];
    let input = PrimitiveArray::new(
        Buffer::from_iter((0usize..197).map(|i| {
            if i.is_multiple_of(stride) {
                values[i / stride % values.len()]
            } else {
                0
            }
        })),
        Validity::from_iter((0..197).map(|i| i % 11 != 0)),
    );
    let start = tc.draw(gs::integers::<usize>().max_value(input.len() - 1));
    let end = tc.draw(
        gs::integers::<usize>()
            .min_value(start + 1)
            .max_value(input.len()),
    );
    let opts = ByteOptions::op_pha().with_block_size(64);
    let mut ctx = test_session().create_execution_ctx();
    for encoded in [
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx),
        Binned::encode_with_options(input.as_view(), opts, &mut ctx),
    ] {
        let encoded = encoded.vortex_expect("encode integers");
        check_slice(&input, &encoded, start..end, Scalar::from(target), &mut ctx)
            .vortex_expect("compare integer slice");
    }
}

#[vortex_hegel::test]
fn compare_float_slices(tc: TestCase) {
    let pattern = tc.draw(gs::vecs(gs::integers::<i16>()).min_size(2).max_size(32));
    let input = PrimitiveArray::new(
        Buffer::from_iter(
            pattern
                .iter()
                .cycle()
                .take(131)
                .map(|&v| f64::from(v) / 8.0),
        ),
        Validity::from_iter((0..131).map(|i| i % 7 != 0)),
    );
    let value = f64::from(pattern[1]) / 8.0;
    let target = match tc.draw(gs::integers::<u8>().max_value(5)) {
        0 => -0.0,
        1 => f64::NAN,
        2 => f64::INFINITY,
        3 => value.next_up(),
        _ => value,
    };
    let start = tc.draw(gs::integers::<usize>().max_value(63));
    let end = tc.draw(
        gs::integers::<usize>()
            .min_value(start + 1)
            .max_value(input.len()),
    );
    let opts = ByteOptions::op_pha().with_block_size(64);
    let mut ctx = test_session().create_execution_ctx();
    let encoded =
        Binned::encode_with_options(input.as_view(), opts, &mut ctx).vortex_expect("encode floats");
    check_slice(&input, &encoded, start..end, Scalar::from(target), &mut ctx)
        .vortex_expect("compare float slice");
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

#[test]
fn compare_sliced_boundary_releases_block_bitmap() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let input = PrimitiveArray::from_iter((0..16_384_usize).map(|i| match i % 4 {
        0 => 0u32,
        1 => 4,
        2 => 16,
        _ => 64,
    }));
    let opts = ByteOptions::op_pha().with_block_size(16_384);
    let encoded = Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?;
    let rows = 5_003..5_019;
    let sliced = Binned::slice(encoded.as_view(), rows.clone())?.vortex_expect("Binned slice");
    let view = sliced.as_opt::<Binned>().vortex_expect("Binned slice");

    // 4 is a power-of-2 bin boundary, so Lt(4) takes the single-predicate path.
    let rhs = ConstantArray::new(Scalar::from(4u32), sliced.len()).into_array();
    let actual = Binned::compare(view, &rhs, CompareOperator::Lt, &mut ctx)?
        .vortex_expect("Binned compare pushes down");
    let expected = input.as_array().slice(rows)?.compare(
        rhs,
        CompareOperator::Lt,
        CompareMode::TOTAL_ORDER,
    )?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    let bool_array = actual.execute::<BoolArray>(&mut ctx)?;
    let bits = bool_array.to_bit_buffer();
    assert!(
        bits.inner().backing_capacity()
            <= (bits.offset() + bits.len()).div_ceil(8) + Alignment::DEFAULT_ALIGNMENT.as_usize()
    );
    Ok(())
}
