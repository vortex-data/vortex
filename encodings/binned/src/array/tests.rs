// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::test_session;

#[test]
fn slice_at_second_block_of_aligned_lane_offsets() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let block = crate::DEFAULT_BINNED_BLOCK_SIZE;
    let input = PrimitiveArray::from_iter(16..(3 * block) as u32);
    let encoded = Binned::encode_pow2_with_options(input.as_view(), ByteOptions::pha(), &mut ctx)?;
    let mut data = encoded.data().clone();
    data.raw_lane_offsets = data.raw_lane_offsets.ensure_aligned(Alignment::new(64))?;
    let aligned = Binned::try_new(
        input.dtype().clone(),
        input.len(),
        data,
        encoded.bin_ids().clone(),
        Validity::NonNullable,
    )?;
    let sliced = Binned::slice(aligned.as_view(), block + 1..2 * block + 5)?
        .vortex_expect("Binned slices directly");
    vortex_array::assert_arrays_eq!(sliced, input.slice(block + 1..2 * block + 5)?, &mut ctx);
    Ok(())
}

#[test]
fn check_residual_lane_lengths_and_padding() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    // One complete quad plus two tail rows. Lane zero needs three nibbles.
    let build = |lane_one: u32, bytes: usize| {
        let offsets: Vec<_> = [0, lane_one, 3, 4, 5]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut bits = vec![0x51, 0x06, 2, 3, 4];
        bits.resize(bytes, 0);
        let data = BinnedData::try_new_pow2(
            0,
            8,
            4,
            BufferHandle::new_host(ByteBuffer::from(offsets)),
            BufferHandle::new_host(ByteBuffer::from(bits)),
        )?;
        let ids = PrimitiveArray::from_iter([5u8; 6]);
        Binned::try_new(
            ids.dtype().clone(),
            6,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )
    };
    vortex_array::assert_arrays_eq!(
        build(2, 21)?.into_array(),
        PrimitiveArray::from_iter([17u8, 18, 19, 20, 21, 22]).into_array(),
        &mut ctx
    );
    let truncated = build(1, 21)?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
    assert!(truncated.to_string().contains("Truncated residual lane 0"));
    let unpadded = build(2, 20)?
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap_err();
    assert!(unpadded.to_string().contains("Missing residual padding"));
    Ok(())
}

#[test]
fn undefined_ids_fail_scalar_and_batch_reads() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    for pow2 in [false, true] {
        let data = if pow2 {
            BinnedData::try_new_pow2(
                0,
                crate::DEFAULT_BINNED_BLOCK_SIZE,
                0,
                BufferHandle::new_host(ByteBuffer::empty()),
                BufferHandle::new_host(ByteBuffer::empty()),
            )?
        } else {
            BinnedData::try_new(
                0,
                crate::DEFAULT_BINNED_BLOCK_SIZE,
                0,
                vec![42].into(),
                vec![0].into(),
                BufferHandle::new_host(ByteBuffer::empty()),
                BufferHandle::new_host(ByteBuffer::empty()),
            )?
        };
        let ids = PrimitiveArray::from_iter([0u8, if pow2 { 2 } else { 1 }]);
        let packed = Pivco::encode_with_options(ids.as_view(), ByteOptions::ph(), &mut ctx)?;
        for child in [ids.clone().into_array(), packed.into_array()] {
            let array = Binned::try_new(
                ids.dtype().clone(),
                2,
                data.clone(),
                child,
                Validity::NonNullable,
            )?
            .into_array();
            assert!(array.execute_scalar(0, &mut ctx).is_ok());
            assert!(array.execute_scalar(1, &mut ctx).is_err());
            assert!(array.execute::<PrimitiveArray>(&mut ctx).is_err());
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_table_and_buffers() {
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    assert!(BinnedData::try_new_pow2(0, 0, 0, empty(), empty()).is_err());
    assert!(BinnedData::try_new_pow2(8, 8, 0, empty(), empty()).is_err());
    assert!(BinnedData::try_new_pow2(0, 8, 64, empty(), empty()).is_err());
    if let Some(oversized) = (u32::MAX as usize).checked_add(1) {
        assert!(BinnedData::try_new_pow2(0, oversized, 0, empty(), empty()).is_err());
    }
    for (lowers, widths) in [
        (vec![], vec![]),
        (vec![0], vec![]),
        (vec![2, 1], vec![0, 0]),
        (vec![0], vec![65]),
    ] {
        assert!(
            BinnedData::try_new(0, 8, 0, lowers.into(), widths.into(), empty(), empty()).is_err()
        );
    }
    let data = BinnedData::try_new_pow2(0, 8, 2, empty(), empty()).unwrap();
    assert!(data.validate_buffers(1).is_err());
}

#[test]
fn read_explicit_and_implicit_bins() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    for (data, expected) in [
        (
            BinnedData::try_new_pow2(0, 8, 0, empty(), empty())?,
            [1u8, 0, 1],
        ),
        (
            BinnedData::try_new(
                0,
                8,
                0,
                vec![12, 33].into(),
                vec![0, 0].into(),
                empty(),
                empty(),
            )?,
            [33u8, 12, 33],
        ),
    ] {
        let ids = PrimitiveArray::from_iter([1u8, 0, 1]);
        let array = Binned::try_new(
            ids.dtype().clone(),
            3,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )?;
        vortex_array::assert_arrays_eq!(
            array.into_array(),
            PrimitiveArray::from_iter(expected).into_array(),
            &mut ctx
        );
    }
    Ok(())
}

#[test]
fn validate_residual_layout() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let build = |offsets: [u32; 5], bytes: usize| {
        let offsets: Vec<_> = offsets.into_iter().flat_map(u32::to_le_bytes).collect();
        let data = BinnedData::try_new_pow2(
            0,
            8,
            2,
            BufferHandle::new_host(ByteBuffer::from(offsets)),
            BufferHandle::new_host(ByteBuffer::from(vec![0u8; bytes])),
        )?;
        let ids = PrimitiveArray::from_iter([0u8; 8]);
        Binned::try_new(
            ids.dtype().clone(),
            8,
            data,
            ids.into_array(),
            Validity::NonNullable,
        )
    };
    let decode = |offsets, bytes, ctx: &mut _| {
        build(offsets, bytes)?
            .into_array()
            .execute::<PrimitiveArray>(ctx)
    };

    // One block, four lanes and 16 bytes of trailing padding.
    decode([0, 1, 2, 3, 4], 20, &mut ctx)?;
    // Residual bytes too short for the padding are rejected when the array is built.
    assert!(build([0, 0, 0, 0, 0], 15).is_err());
    // Offsets are checked as their block is decoded.
    assert!(decode([0, 2, 1, 3, 4], 20, &mut ctx).is_err());
    assert!(decode([0, 1, 2, 3, 5], 20, &mut ctx).is_err());
    Ok(())
}

#[test]
fn signed_bins_cross_zero_with_nulls() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let empty = || BufferHandle::new_host(ByteBuffer::empty());
    // Block size 2 splits the three rows over two blocks.
    let data = BinnedData::try_new(
        0,
        2,
        0,
        vec![127, 128].into(),
        vec![0, 0].into(),
        empty(),
        empty(),
    )?;
    let ids = PrimitiveArray::from_iter([0u8, 0, 1]);
    let array = Binned::try_new(
        DType::Primitive(PType::I8, Nullability::Nullable),
        3,
        data,
        ids.into_array(),
        Validity::from_iter([true, false, true]),
    )?
    .into_array();
    let expected = PrimitiveArray::from_option_iter([Some(-1i8), None, Some(0)]).into_array();
    vortex_array::assert_arrays_eq!(array.clone(), expected.clone(), &mut ctx);
    for index in 0..3 {
        assert_eq!(
            array.execute_scalar(index, &mut ctx)?,
            expected.execute_scalar(index, &mut ctx)?
        );
    }
    Ok(())
}
