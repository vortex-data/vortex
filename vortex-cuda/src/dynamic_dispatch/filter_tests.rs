// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Root filters fused with primitive-output CUDA decode plans.

use rstest::rstest;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::FilterArray;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::assert_arrays_eq;
use vortex::encodings::alp::ALPArrayExt;
use vortex::encodings::alp::ALPRDArrayExt;
use vortex::encodings::alp::Exponents;
use vortex::encodings::alp::RDEncoder;
use vortex::encodings::alp::RDEncoderExt;
use vortex::encodings::alp::alp_encode;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::Delta;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::mask::Mask;
use vortex::session::VortexSession;

use super::DispatchPlan;
use crate::CanonicalCudaExt;
use crate::CudaDispatchMode;
use crate::CudaSession;
use crate::cuda_session;
use crate::hybrid_dispatch::try_gpu_dispatch;

async fn assert_fused_filter(
    child: ArrayRef,
    mask: Mask,
    expected: PrimitiveArray,
) -> VortexResult<()> {
    let compressed = !child.is::<Primitive>();
    let filter = FilterArray::try_new(child, mask)?.into_array();
    if compressed {
        assert!(matches!(
            DispatchPlan::new(&filter, CudaDispatchMode::Auto)?,
            DispatchPlan::Fused(_)
        ));
    }

    let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?
        .with_dispatch_mode(CudaDispatchMode::DynDispatchOnly);
    assert!(matches!(
        DispatchPlan::new(&filter, ctx.dispatch_mode())?,
        DispatchPlan::Fused(_)
    ));
    let actual = try_gpu_dispatch(&filter, &mut ctx)
        .await?
        .into_host(ctx.execution_ctx())
        .await?
        .into_array();
    assert_arrays_eq!(actual, expected, ctx.execution_ctx());
    Ok(())
}

#[rstest]
#[case::bounded(1024 * 1024 + 37, false)]
#[case::hierarchical_delta(1025 * 1024 + 37, true)]
#[crate::test]
async fn test_filter_order_across_tiles(#[case] len: u32, #[case] delta: bool) -> VortexResult<()> {
    // Straddle the 1,025-tile count/scan cutoff, skipping individual tiles and whole ranges.
    let keep = |row: u32| match (row / 1024) % 8 {
        0 | 4 | 5 => false,
        1 => true,
        _ => row % 5 < 2,
    };
    let input = PrimitiveArray::from_iter(0..len);
    let child = if delta {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        Delta::try_from_primitive_array(&input, &mut ctx)?.into_array()
    } else {
        input.into_array()
    };
    let mask = Mask::from_iter((0..len).map(keep));
    let expected = PrimitiveArray::from_iter((0..len).filter(|&row| keep(row)));
    assert_fused_filter(child, mask, expected).await
}

#[crate::test]
async fn test_filter_sliced_bitpacked_with_offset_mask() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let range = 1041..3502;
    let mut values: Vec<_> = (0..4096u32).map(|i| i % 31).collect();
    values[range.start + 1023] = 1000;
    values[range.start + 1024] = 2000;
    let input = PrimitiveArray::from_iter(values.iter().copied());
    let packed = BitPacked::encode(&input.into_array(), 5, &mut ctx)?;
    assert!(packed.patches().is_some());
    let child = packed.slice(range.clone())?;

    // Bit 5 selects row 0, so the patch at row 1023 survives but its neighbor does not.
    let mask = Mask::from_iter((0..child.len() + 10).map(|i| i % 3 == 2));
    let mask = mask.slice(5..5 + child.len());
    let expected = PrimitiveArray::from_iter(values[range].iter().step_by(3).copied());
    assert_fused_filter(child, mask, expected).await
}

#[crate::test]
async fn test_filter_alp_patches() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    // Zero exponents force every fractional value into the scalar op's patches.
    let mut values: Vec<_> = (0..2050u16).map(f32::from).collect();
    values[31] = 31.25;
    values[32] = 32.5;
    values[1023] = 1023.75;
    values[1024] = -4.5;
    values[2049] = 0.125;
    let selected = [30, 31, 33, 1022, 1024, 1025, 2049];
    let expected = PrimitiveArray::from_iter(selected.map(|i| values[i]));
    let input = PrimitiveArray::from_iter(values);
    let alp = alp_encode(input.as_view(), Some(Exponents { e: 0, f: 0 }), &mut ctx)?;
    assert!(alp.patches().is_some());
    let mask = Mask::from_indices(alp.len(), selected);
    assert_fused_filter(alp.into_array(), mask, expected).await
}

#[crate::test]
async fn test_filter_alp_rd_across_streams() -> VortexResult<()> {
    let sample = [0.1f64, 0.2, 0.3];
    let values: Vec<_> = (0..3500)
        .map(|i| match i {
            1023 | 1024 | 2048 => 3e100,
            _ => sample[i % 3],
        })
        .collect();
    let selected = [3, 1023, 1025, 2047, 2048, 3499];
    let expected = PrimitiveArray::from_iter(selected.map(|i| values[i]));
    let input = PrimitiveArray::from_iter(values);
    let encoded = RDEncoder::new(&sample).encode(input.as_view());
    assert!(encoded.left_parts_patches().is_some());
    let mask = Mask::from_indices(input.len(), selected);
    let filter = encoded.into_array().filter(mask)?;
    let DispatchPlan::Fused(plan) = DispatchPlan::new(&filter, CudaDispatchMode::Auto)? else {
        vortex_bail!("expected a fused ALP-RD filter");
    };

    let mut owner = CudaSession::create_execution_ctx(&cuda_session())?;
    let mut launch = owner.fork()?;
    let plan = plan.materialize(&mut owner).await?;
    let actual = plan
        .execute(filter.len(), &mut launch)?
        .into_host(launch.execution_ctx())
        .await?
        .into_array();
    assert_arrays_eq!(actual, expected, launch.execution_ctx());
    Ok(())
}

#[crate::test]
async fn test_filter_mixed_width_dict() -> VortexResult<()> {
    let codes = PrimitiveArray::from_iter([3u8, 1, 0, 2, 1, 3, 0, 2]);
    let values = PrimitiveArray::from_iter([80_000u32, 2000, u32::MAX, 42]);
    let dict = DictArray::try_new(codes.into_array(), values.into_array())?;
    let mask = Mask::from_indices(dict.len(), [0, 2, 3, 4, 7]);
    let expected = PrimitiveArray::from_iter([42u32, 80_000, u32::MAX, 2000, u32::MAX]);
    assert_fused_filter(dict.into_array(), mask, expected).await
}
