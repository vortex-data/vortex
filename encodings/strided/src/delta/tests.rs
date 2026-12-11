// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(clippy::cast_possible_truncation)]

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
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
#[case::shorter_than_stride(3, 8, 0)]
#[case::exact_stride(8, 8, 0)]
#[case::stride_1(100, 1, 0)]
#[case::stride_2(101, 2, 0)]
#[case::stride_3(97, 3, 0)]
#[case::stride_7_with_reset(150, 7, 4)]
#[case::stride_16(256, 16, 0)]
#[case::stride_64_with_reset(400, 64, 3)]
#[case::stride_4151_genomics(4151 * 5 + 37, 4151, 0)]
fn roundtrip_i32_non_nullable(
    #[case] len: usize,
    #[case] stride: usize,
    #[case] reset_rows: u32,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values: Vec<i32> = (0..len)
        .map(|i| {
            let col = (i % stride) as i32;
            let row = (i / stride) as i32;
            col * 100 - 500 + (row % 5) - 2
        })
        .collect();
    let original = PrimitiveArray::new(Buffer::from_iter(values), Validity::NonNullable);
    let encoded = strided_delta_encode(&original, stride, reset_rows, &mut ctx)?;

    assert_eq!(encoded.len(), len);
    assert_eq!(encoded.stride(), stride);
    assert_eq!(encoded.reset_rows(), reset_rows);
    assert_arrays_eq!(
        encoded.clone().into_array(),
        original.clone().into_array(),
        &mut ctx
    );

    // Spot-check scalar_at across rows and columns.
    for idx in [
        0,
        1,
        stride.saturating_sub(1),
        stride,
        len.saturating_sub(1),
    ] {
        if idx < len {
            let got = encoded.execute_scalar(idx, &mut ctx)?;
            let expected = original.execute_scalar(idx, &mut ctx)?;
            assert_eq!(got, expected);
        }
    }
    Ok(())
}

#[test]
fn roundtrip_all_integer_ptypes_with_wrapping() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let stride = 5;

    let u8_arr = PrimitiveArray::from_iter([0u8, 255, 1, 254, 128, 250, 5, 255, 0, 127, 3, 252]);
    let enc_u8 = strided_delta_encode(&u8_arr, stride, 0, &mut ctx)?;
    assert_arrays_eq!(enc_u8.into_array(), u8_arr.into_array(), &mut ctx);

    let i8_arr = PrimitiveArray::from_iter([-128i8, 127, 0, -1, 1, 127, -128, -50, 50, -128, 10]);
    let enc_i8 = strided_delta_encode(&i8_arr, stride, 0, &mut ctx)?;
    assert_arrays_eq!(enc_i8.into_array(), i8_arr.into_array(), &mut ctx);

    let i16_arr = PrimitiveArray::from_iter([i16::MIN, i16::MAX, 0, 100, -100, i16::MAX, i16::MIN]);
    let enc_i16 = strided_delta_encode(&i16_arr, 3, 0, &mut ctx)?;
    assert_arrays_eq!(enc_i16.into_array(), i16_arr.into_array(), &mut ctx);

    let u16_arr = PrimitiveArray::from_iter([0u16, u16::MAX, 1, u16::MAX - 1, 10, 65530, 5]);
    let enc_u16 = strided_delta_encode(&u16_arr, 3, 0, &mut ctx)?;
    assert_arrays_eq!(enc_u16.into_array(), u16_arr.into_array(), &mut ctx);

    let u32_arr = PrimitiveArray::from_iter([0u32, u32::MAX, 42, 100, u32::MAX, 0, 43, 99]);
    let enc_u32 = strided_delta_encode(&u32_arr, 4, 0, &mut ctx)?;
    assert_arrays_eq!(enc_u32.into_array(), u32_arr.into_array(), &mut ctx);

    let i64_arr = PrimitiveArray::from_iter([i64::MIN, i64::MAX, -1, 0, i64::MAX, i64::MIN, 1]);
    let enc_i64 = strided_delta_encode(&i64_arr, 3, 0, &mut ctx)?;
    assert_arrays_eq!(enc_i64.into_array(), i64_arr.into_array(), &mut ctx);

    let u64_arr = PrimitiveArray::from_iter([0u64, u64::MAX, 7, u64::MAX, 0, 8, 100, 200]);
    let enc_u64 = strided_delta_encode(&u64_arr, 3, 2, &mut ctx)?;
    assert_arrays_eq!(enc_u64.into_array(), u64_arr.into_array(), &mut ctx);

    Ok(())
}

#[rstest]
#[case::no_reset(0)]
#[case::with_reset(4)]
fn roundtrip_nullable_and_slices(#[case] reset_rows: u32) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let stride = 11;
    let len = stride * 12 + 5;
    let original = PrimitiveArray::from_option_iter((0..len).map(|i| {
        if i % 7 == 0 || (i / stride == 0 && i % 3 == 0) {
            None
        } else {
            Some(((i % stride) as i32) * 20 + (i / stride) as i32)
        }
    }));

    let encoded = strided_delta_encode(&original, stride, reset_rows, &mut ctx)?;
    assert_arrays_eq!(
        encoded.clone().into_array(),
        original.clone().into_array(),
        &mut ctx
    );

    for range in [0..0, 0..stride, 5..40, 33..99, 50..len, len - 3..len] {
        let sliced = encoded.slice(range.clone())?.optimize_ctx(&ctx)?;
        if !range.is_empty() {
            assert!(sliced.is::<StridedDelta>());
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

    // Nested slice composes offsets properly.
    let nested = encoded.slice(15..120)?.slice(25..80)?;
    assert_arrays_eq!(nested, original.slice(40..95)?, &mut ctx);
    Ok(())
}

#[test]
fn serde_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let stride = 13;
    let original = PrimitiveArray::from_option_iter((0..100).map(|i| (i % 5 != 0).then_some(i)));
    let encoded = strided_delta_encode(&original, stride, 3, &mut ctx)?
        .slice(17..89)?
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
    assert!(decoded.is::<StridedDelta>());
    assert_arrays_eq!(decoded, original.slice(17..89)?, &mut ctx);
    Ok(())
}
