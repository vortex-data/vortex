// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::f32::consts::PI;
use std::sync::LazyLock;

use vortex_aggregates::is_constant::is_constant;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::patches::Patches;
use vortex_array::scalar::Scalar;
use vortex_array::test_harness::ExpectedOutcome;
use vortex_array::test_harness::assert_execution_paths;
use vortex_array::validity::Validity;
use vortex_array::vtable::VTable;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_fastlanes::BitPacked;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;
use vortex_session::VortexSession;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    vortex_aggregates::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_pivco::initialize(&session);
    session
});

#[test]
fn test_bf16_vxg3_and_vxb1_composition() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Simulate BF16 weight bits as u16: sign(1) | exp(8) | mant(7).
    // Most weights share 7 hot exponents; a few outliers need patches.
    let hot_exps = [120u8, 121, 122, 123, 124, 125, 126];
    let n = 1024usize;
    let weights: Vec<u16> = (0..n)
        .map(|i| {
            let sign = u16::from((i & 1) != 0) << 15;
            let mant = u16::try_from(i & 0x7F).unwrap();
            let exp = if i % 257 == 0 {
                200u16
            } else {
                u16::from(hot_exps[i % hot_exps.len()])
            };
            sign | (exp << 7) | mant
        })
        .collect();
    let baseline = PrimitiveArray::new(Buffer::from(weights.clone()), Validity::NonNullable);

    // Split with rotate_left = 1, widths = [8, 8]:
    // part[0] = exp (u8), part[1] = (mant << 1) | sign (u8).
    let split = BitSplit::split(&baseline, 1, [8, 8], &mut ctx)?;
    let exp_arr = split
        .first_part()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;
    let ms_arr = split.remaining_parts()[0]
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;

    // Verify exact bit-split layout for +0.0 (0x0000) and -0.0 (0x8000):
    let zeros = PrimitiveArray::new(buffer![0x0000u16, 0x8000u16], Validity::NonNullable);
    let zeros_split = BitSplit::split(&zeros, 1, [8, 8], &mut ctx)?;
    assert_arrays_eq!(
        zeros_split.first_part().clone(),
        buffer![0u8, 0u8].into_array(),
        &mut ctx
    );
    assert_arrays_eq!(
        zeros_split.remaining_parts()[0].clone(),
        buffer![0u8, 1u8].into_array(),
        &mut ctx
    );

    // Cold-disk mode (VXB1): Pivco(u8) for exponent part + raw Primitive(u8) for mant|sign.
    let exp_pivco =
        Pivco::encode_with_options(exp_arr.as_view(), ByteOptions::pha(), &mut ctx)?.into_array();
    let vxb1 = BitSplit::try_new(
        baseline.dtype().clone(),
        1,
        [8, 8],
        vec![exp_pivco, ms_arr.clone().into_array()],
    )?;
    assert_arrays_eq!(vxb1, baseline.clone(), &mut ctx);

    // GPU GEMV mode (VXG3): outer Patched + inner BitSplit(Dict(BitPacked(3b)), Primitive(u8))
    // with +0.0 sentinel (exp = 0, ms = 0) at patched positions.
    let mut palette = [0u8; 8];
    palette[..hot_exps.len()].copy_from_slice(&hot_exps);
    let esc_code = 7u8; // palette[7] == 0
    let mut codes = Vec::with_capacity(n);
    let mut ms_main = ms_arr.as_slice::<u8>().to_vec();
    let mut patch_indices = Vec::new();
    let mut patch_values = Vec::new();
    for (i, &e) in exp_arr.as_slice::<u8>().iter().enumerate() {
        if let Some(code) = hot_exps.iter().position(|&h| h == e) {
            codes.push(u8::try_from(code)?);
        } else {
            codes.push(esc_code);
            ms_main[i] = 0;
            patch_indices.push(u32::try_from(i)?);
            patch_values.push(weights[i]);
        }
    }
    let packed_codes = BitPacked::encode(
        &PrimitiveArray::new(Buffer::from(codes), Validity::NonNullable).into_array(),
        3,
        &mut ctx,
    )?
    .into_array();
    let exp_dict = DictArray::try_new(
        packed_codes,
        PrimitiveArray::new(Buffer::from(palette.to_vec()), Validity::NonNullable).into_array(),
    )?
    .into_array();
    let inner = BitSplit::try_new(
        baseline.dtype().clone(),
        1,
        [8, 8],
        vec![
            exp_dict,
            PrimitiveArray::new(Buffer::from(ms_main), Validity::NonNullable).into_array(),
        ],
    )?
    .into_array();
    let patches = Patches::new(
        n,
        0,
        PrimitiveArray::new(Buffer::from(patch_indices), Validity::NonNullable).into_array(),
        PrimitiveArray::new(Buffer::from(patch_values), Validity::NonNullable).into_array(),
        None,
        &mut ctx,
    )?;
    let vxg3 = Patched::from_array_and_patches(inner, &patches, &mut ctx)?;
    assert_arrays_eq!(vxg3, baseline, &mut ctx);
    Ok(())
}

#[test]
fn test_f16_and_f32_three_part_and_f64_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let f16_arr = PrimitiveArray::from_option_iter([
        Some(f16::from_f32(0.0)),
        Some(f16::from_f32(-0.0)),
        None,
        Some(f16::from_f32(65504.0)),
        Some(f16::from_f32(-1.25)),
    ]);
    let split_f16 = BitSplit::split_float_exponent(&f16_arr, &mut ctx)?;
    assert_arrays_eq!(split_f16, f16_arr, &mut ctx);

    // 3-part VXF1-style split on f32: [exp(8), top_mant(8), low_mant_sign(16)] with rot=1.
    let f32_arr = PrimitiveArray::from_option_iter([
        Some(0.0f32),
        Some(-0.0f32),
        None,
        Some(PI),
        Some(f32::MIN_POSITIVE),
        Some(f32::NEG_INFINITY),
    ]);
    let split_f32 = BitSplit::split(&f32_arr, 1, [8, 8, 16], &mut ctx)?;
    assert_eq!(split_f32.part_count(), 3);
    assert_arrays_eq!(split_f32, f32_arr, &mut ctx);

    let f64_arr = PrimitiveArray::from_iter([0.0f64, -0.0, 1e-300, 1e300, f64::INFINITY]);
    let split_f64 = BitSplit::split_float_exponent(&f64_arr, &mut ctx)?;
    assert_arrays_eq!(split_f64, f64_arr, &mut ctx);
    Ok(())
}

#[test]
fn test_rejects_part_values_exceeding_bit_width() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // F16 split [5, 11] stores part 0 in u8, so values >= 32 exceed the 5-bit width.
    let bad_first = buffer![32u8, 1u8].into_array();
    let ok_second = buffer![0u16, 0u16].into_array();
    let array = BitSplit::try_new(
        DType::Primitive(PType::F16, Nullability::NonNullable),
        1,
        [5, 11],
        vec![bad_first, ok_second],
    )?;

    let exec_err = array
        .clone()
        .into_array()
        .execute::<PrimitiveArray>(&mut ctx)
        .expect_err("part value >= 2^5 must fail execution");
    assert!(exec_err.to_string().contains("exceeding its 5-bit width"));

    let scalar_err = array
        .into_array()
        .execute_scalar(0, &mut ctx)
        .expect_err("part value >= 2^5 must fail scalar_at");
    assert!(scalar_err.to_string().contains("exceeds its 5-bit width"));

    // Undefined bits in a NULL slot of a remaining part are ignored and must NOT fail.
    let nullable_first = PrimitiveArray::from_option_iter([None, Some(15u8)]).into_array();
    let dirty_null_second = buffer![u16::MAX, 42u16].into_array();
    let nullable = BitSplit::try_new(
        DType::Primitive(PType::F16, Nullability::Nullable),
        1,
        [5, 11],
        vec![nullable_first, dirty_null_second],
    )?;
    let decoded = nullable.into_array().execute::<PrimitiveArray>(&mut ctx)?;
    assert!(decoded.is_invalid(0, &mut ctx)?);
    assert!(decoded.is_valid(1, &mut ctx)?);
    Ok(())
}

#[test]
fn test_is_constant_all_null_and_mixed() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // All-null array is constant even when remaining parts vary.
    let first = PrimitiveArray::from_option_iter([None::<u8>, None, None]).into_array();
    let second = buffer![1u8, 2, 3].into_array();
    let all_null = BitSplit::try_new(
        DType::Primitive(PType::U16, Nullability::Nullable),
        0,
        [8, 8],
        vec![first, second],
    )?;
    assert!(is_constant(&all_null.into_array(), &mut ctx)?);

    let constant = BitSplit::split_bytes(
        &PrimitiveArray::new(buffer![0x1234u16; 5], Validity::NonNullable),
        &mut ctx,
    )?;
    assert!(is_constant(&constant.into_array(), &mut ctx)?);

    let varying = BitSplit::split_bytes(
        &PrimitiveArray::new(buffer![0x1234u16, 0x1235], Validity::NonNullable),
        &mut ctx,
    )?;
    assert!(!is_constant(&varying.into_array(), &mut ctx)?);
    Ok(())
}

#[test]
fn test_constant_parts_reduce_rule_and_with_buffers() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // All constant parts fold directly into a ConstantArray via Layer 1 reduce.
    let hi =
        ConstantArray::new(Scalar::primitive(0x12u8, Nullability::NonNullable), 4).into_array();
    let lo =
        ConstantArray::new(Scalar::primitive(0x34u8, Nullability::NonNullable), 4).into_array();
    let split = BitSplit::try_new(
        DType::Primitive(PType::U16, Nullability::NonNullable),
        1,
        [8, 8],
        vec![hi, lo],
    )?;
    let reduced = split.clone().into_array().optimize_ctx(&SESSION)?;
    assert!(reduced.is::<Constant>());
    assert_arrays_eq!(
        reduced,
        buffer![0x1234u16.rotate_right(1); 4].into_array(),
        &mut ctx
    );

    // Null constant first_part folds to null ConstantArray regardless of remaining parts.
    let null_hi = ConstantArray::new(
        Scalar::null(DType::Primitive(PType::U8, Nullability::Nullable)),
        3,
    )
    .into_array();
    let varying_lo = buffer![1u8, 2, 3].into_array();
    let null_split = BitSplit::try_new(
        DType::Primitive(PType::U16, Nullability::Nullable),
        0,
        [8, 8],
        vec![null_hi, varying_lo],
    )?
    .into_array()
    .optimize_ctx(&SESSION)?;
    assert!(null_split.is::<Constant>());
    assert!(null_split.as_::<Constant>().scalar().is_null());

    // Invalid out-of-range constant part defers error to execution rather than failing optimize.
    let bad_const = BitSplit::try_new(
        DType::Primitive(PType::U16, Nullability::NonNullable),
        0,
        [4, 12],
        vec![
            ConstantArray::new(Scalar::primitive(0xFFu8, Nullability::NonNullable), 2).into_array(),
            ConstantArray::new(Scalar::primitive(0u16, Nullability::NonNullable), 2).into_array(),
        ],
    )?
    .into_array();
    let opt_bad = bad_const.optimize_ctx(&SESSION)?;
    assert!(opt_bad.is::<BitSplit>());
    assert!(opt_bad.execute::<PrimitiveArray>(&mut ctx).is_err());

    // Zero-buffer contract: with_buffers(&[]) succeeds; extra buffer fails.
    assert!(BitSplit.with_buffers(split.as_view(), &[]).is_ok());
    let extra = [BufferHandle::new_host(ByteBuffer::from(vec![0u8]))];
    assert!(BitSplit.with_buffers(split.as_view(), &extra).is_err());
    Ok(())
}

#[test]
fn test_execution_paths_valid_and_invalid() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let baseline = PrimitiveArray::from_option_iter([Some(0.0f32), None, Some(-1.5), Some(PI)]);
    let split = BitSplit::split_float_exponent(&baseline, &mut ctx)?;
    let inputs = vec![
        split.first_part().clone(),
        split.remaining_parts()[0].clone(),
    ];
    let dtype = baseline.dtype().clone();
    assert_execution_paths(
        &inputs,
        |parts| {
            BitSplit::try_new(dtype.clone(), 1, [8, 24], parts.to_vec()).map(IntoArray::into_array)
        },
        ExpectedOutcome::Array(baseline.into_array()),
        &mut ctx,
    );

    // Every row has part 0 = 32 >= 2^5, so batch, row, and constant paths must all error.
    let bad_inputs = vec![
        buffer![32u8, 33u8, 255u8].into_array(),
        buffer![0u16, 1u16, 2u16].into_array(),
    ];
    assert_execution_paths(
        &bad_inputs,
        |parts| {
            BitSplit::try_new(
                DType::Primitive(PType::F16, Nullability::NonNullable),
                1,
                [5, 11],
                parts.to_vec(),
            )
            .map(IntoArray::into_array)
        },
        ExpectedOutcome::Error,
        &mut ctx,
    );
    Ok(())
}
