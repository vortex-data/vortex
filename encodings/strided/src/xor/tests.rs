// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::assert_arrays_eq;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::*;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

#[rstest]
#[case::empty(0, 4, 0)]
#[case::shorter_than_stride(5, 16, 0)]
#[case::exact_stride(64, 64, 0)]
#[case::stride_1(130, 1, 0)]
#[case::stride_3(200, 3, 0)]
#[case::stride_17_with_reset(300, 17, 5)]
#[case::stride_64_aligned(512, 64, 0)]
#[case::stride_64_aligned_reset(512, 64, 4)]
#[case::stride_65_unaligned(600, 65, 0)]
#[case::stride_127_unaligned_reset(900, 127, 3)]
#[case::stride_4151_genomics(4151 * 6 + 73, 4151, 0)]
fn roundtrip_bool_non_nullable(
    #[case] len: usize,
    #[case] stride: usize,
    #[case] reset_rows: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Mostly vertically correlated bits with occasional flips.
    let original = BoolArray::from_iter((0..len).map(|i| {
        let col_seed = !(i % stride).is_multiple_of(5);
        let flip = (i * 31 + 7) % 53 == 0;
        col_seed ^ flip
    }));

    let encoded = strided_xor_encode(&original, stride, reset_rows, &mut ctx)?;
    assert_eq!(encoded.len(), len);
    assert_eq!(encoded.stride(), stride);
    assert_eq!(encoded.reset_rows(), reset_rows);
    assert_arrays_eq!(
        encoded.clone().into_array(),
        original.clone().into_array(),
        &mut ctx
    );

    for idx in [
        0,
        1,
        stride.saturating_sub(1),
        stride,
        len.saturating_sub(1),
    ] {
        if idx < len {
            assert_eq!(
                encoded.execute_scalar(idx, &mut ctx)?,
                original.execute_scalar(idx, &mut ctx)?
            );
        }
    }
    Ok(())
}

#[rstest]
#[case::small_stride_no_reset(11, 0)]
#[case::small_stride_reset(11, 4)]
#[case::large_stride_no_reset(73, 0)]
#[case::large_stride_reset(73, 3)]
fn roundtrip_nullable_and_slices(
    #[case] stride: usize,
    #[case] reset_rows: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = stride * 10 + 19;
    let original = BoolArray::from_iter((0..len).map(|i| {
        if i % 9 == 0 {
            None
        } else {
            Some((i % stride).is_multiple_of(3) ^ (i / stride).is_multiple_of(4))
        }
    }));

    let encoded = strided_xor_encode(&original, stride, reset_rows, &mut ctx)?;
    assert_arrays_eq!(
        encoded.clone().into_array(),
        original.clone().into_array(),
        &mut ctx
    );

    for range in [
        0..0,
        0..stride,
        7..stride * 2 + 5,
        stride * 3..len,
        len - 5..len,
    ] {
        let sliced = encoded.slice(range.clone())?.optimize_ctx(&ctx)?;
        if !range.is_empty() {
            assert!(sliced.is::<StridedXor>());
        }
        let expected = original.slice(range.clone())?;
        assert_arrays_eq!(sliced.clone(), expected.clone(), &mut ctx);

        if !range.is_empty() {
            assert_eq!(
                sliced.execute_scalar(0, &mut ctx)?,
                expected.execute_scalar(0, &mut ctx)?
            );
            assert_eq!(
                sliced.execute_scalar(range.len() - 1, &mut ctx)?,
                expected.execute_scalar(range.len() - 1, &mut ctx)?
            );
        }
    }

    let nested = encoded.slice(13..len - 10)?.slice(20..60)?;
    assert_arrays_eq!(nested, original.slice(33..73)?, &mut ctx);
    Ok(())
}

#[test]
fn serde_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let stride = 71;
    let len = stride * 6 + 15;
    let original = BoolArray::from_iter((0..len).map(|i| {
        if i % 11 == 0 {
            None
        } else {
            Some((i % stride) % 4 != 0)
        }
    }));
    let encoded = strided_xor_encode(&original, stride, 2, &mut ctx)?
        .slice(23..len - 17)?
        .optimize_ctx(&ctx)?;

    let array_ctx = ArrayContext::empty();
    let serialized = encoded.serialize(&array_ctx, &SESSION, &SerializeOptions::default())?;
    let mut concat = ByteBufferMut::empty();
    for buf in serialized {
        concat.extend_from_slice(buf.as_ref());
    }
    let decoded = SerializedArray::try_from(concat.freeze())?.decode(
        encoded.dtype(),
        encoded.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &SESSION,
    )?;
    assert!(decoded.is::<StridedXor>());
    assert_arrays_eq!(decoded, original.slice(23..len - 17)?, &mut ctx);
    Ok(())
}
