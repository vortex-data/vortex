// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedData;
use crate::test_session;

#[test]
fn scalar_reads_across_physical_blocks() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let values: Vec<u64> = (0..8195).map(|i| i * 31 + 17).collect();
    let parts = binned::encode_u64_pow2(&values, 2048);
    let ids = PrimitiveArray::from_iter(parts.bin_ids);
    let packed = Pivco::encode_with_options(
        ids.as_view(),
        ByteOptions::pha().with_block_size(2048),
        &mut ctx,
    )?;
    let data = BinnedData::try_new_pow2(
        0,
        2048,
        parts.max_ebits,
        BufferHandle::new_host(ByteBuffer::from(parts.raw_lane_offsets)),
    )?;
    let bits = PrimitiveArray::from_iter(parts.raw_bits).into_array();
    let input = PrimitiveArray::from_iter(values);
    for child in [ids.into_array(), packed.into_array()] {
        let array = Binned::try_new(
            input.dtype().clone(),
            input.len(),
            data.clone(),
            child,
            bits.clone(),
            Validity::NonNullable,
        )?
        .into_array();
        vortex_array::assert_arrays_eq!(array.clone(), input.clone().into_array(), &mut ctx);
        for i in [0, 2047, 2048, 7001, 8194] {
            assert_eq!(
                array.execute_scalar(i, &mut ctx)?,
                input.as_array().execute_scalar(i, &mut ctx)?
            );
        }
    }
    Ok(())
}

#[test]
fn scalar_residuals_in_partial_quads() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    for len in 9..=11 {
        let input = PrimitiveArray::from_iter((0..len).map(|i| 1000u64 + i as u64 * 321));
        let array = Binned::encode_pow2(input.as_view(), &mut ctx)?;
        for i in 0..len {
            assert_eq!(
                array.as_array().execute_scalar(i, &mut ctx)?,
                input.as_array().execute_scalar(i, &mut ctx)?
            );
        }
    }
    Ok(())
}
