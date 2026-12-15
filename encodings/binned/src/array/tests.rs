// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::buffer::BufferHandle;
use vortex_buffer::ByteBuffer;

use super::BinnedData;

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
fn validate_residual_layout() {
    let validate = |offsets: [u32; 5], bytes: usize| {
        let offsets: Vec<_> = offsets.into_iter().flat_map(u32::to_le_bytes).collect();
        BinnedData::try_new_pow2(
            0,
            8,
            2,
            BufferHandle::new_host(ByteBuffer::from(offsets)),
            BufferHandle::new_host(ByteBuffer::from(vec![0u8; bytes])),
        )
        .unwrap()
        .validate_buffers(8)
    };

    // One block, four lanes and 16 bytes of trailing padding.
    assert!(validate([0, 1, 2, 3, 4], 20).is_ok());
    assert!(validate([0, 0, 0, 0, 0], 15).is_err());
    assert!(validate([0, 2, 1, 3, 4], 20).is_err());
    assert!(validate([0, 1, 2, 3, 5], 20).is_err());
}
