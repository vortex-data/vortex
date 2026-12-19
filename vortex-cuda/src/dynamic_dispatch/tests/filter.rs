// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Root filters fused with primitive-output CUDA decode plans.

use vortex::array::arrays::Primitive;
use vortex::encodings::fastlanes::Delta;
use vortex::mask::Mask;

use super::*;
use crate::executor::CudaArrayExt;
use crate::executor::execute_validity_cuda;

/// Checks the fused result and verifies that `Auto` also fuses compressed inputs.
async fn assert_fused_filter(
    child: ArrayRef,
    mask: Mask,
    expected: PrimitiveArray,
) -> VortexResult<()> {
    let filter = child.filter(mask)?;
    if !child.is::<Primitive>() {
        assert!(matches!(
            DispatchPlan::new(&filter, CudaDispatchMode::Auto)?,
            DispatchPlan::Fused(_)
        ));
    }

    let actual = decode_fused(&filter).await?;
    assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// Both prefix strategies must preserve row order across empty tiles and a partial final tile.
#[rstest]
#[case::bounded(1024, false)]
#[case::hierarchical_delta(1026, true)]
#[crate::test]
async fn test_filter_order_across_tiles(
    #[case] full_tiles: u32,
    #[case] delta: bool,
) -> VortexResult<()> {
    // Straddle the 1,025-tile cutoff. An even number of full tiles leaves the last
    // block with a partial first warp and no prefix entry for the second.
    const TILE_ROWS: u32 = 1024;
    let len = full_tiles * TILE_ROWS + 37;
    let keep = |row: u32| match (row / TILE_ROWS) % 8 {
        3..=5 => false,
        1 => true,
        _ => row % 5 < 2,
    };
    let input = PrimitiveArray::from_iter(0..len);
    let child = if delta {
        Delta::try_from_primitive_array(&input, &mut SESSION.create_execution_ctx())?.into_array()
    } else {
        input.into_array()
    };
    let mask = Mask::from_iter((0..len).map(keep));
    let expected = PrimitiveArray::from_iter((0..len).filter(|&row| keep(row)));
    assert_fused_filter(child, mask, expected).await
}

/// One resident block must resume after an empty range without reusing stale word ranks.
#[crate::test]
async fn test_filter_grid_stride() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?;
    let rows = 0..8197u32;
    let keep = |row: u32| !(2048..4096).contains(&row) && row.is_multiple_of(3);
    let mask = Mask::from_iter(rows.clone().map(keep));
    let expected = PrimitiveArray::from_iter(rows.clone().filter(|&row| keep(row)));
    let filter = PrimitiveArray::from_iter(rows).into_array().filter(mask)?;
    let plan = dispatch_plan(&filter, &mut ctx).await?;
    let (function, _) = dispatch_kernel(
        &ctx,
        PType::U32,
        &plan.dispatch_plan,
        filter.len(),
        plan.shared_mem_bytes,
    )?;
    let actual = run_dynamic_dispatch_plan_with_grid(
        &ctx,
        &function,
        filter.len(),
        &plan.dispatch_plan,
        plan.shared_mem_bytes,
        1,
    )?;
    assert_arrays_eq!(
        PrimitiveArray::from_iter(actual),
        expected,
        ctx.execution_ctx()
    );
    Ok(())
}

/// Forced dispatch must compact validity and values in the same order, even without decoding.
#[rstest]
#[case::primitive(false)]
#[case::for_bitpacked(true)]
#[crate::test]
async fn test_nullable_fused_filter(#[case] compressed: bool) -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?
        .with_dispatch_mode(CudaDispatchMode::DynDispatchOnly);
    let values = (0..2048u32).map(|i| (i % 7 != 0).then_some(i % 64));
    let prim = PrimitiveArray::from_option_iter(values.clone());
    let mask = Mask::from_iter((0..prim.len()).map(|i| i % 2 == 0));
    let child = if compressed {
        let bp = BitPacked::encode(&prim.into_array(), 6, ctx.execution_ctx())?;
        FoR::try_new(bp.into_array(), 0u32.into())?.into_array()
    } else {
        prim.into_array()
    };
    let filter = child.filter(mask)?;
    let gpu = try_gpu_dispatch(&filter, &mut ctx)
        .await?
        .into_host(ctx.execution_ctx())
        .await?
        .into_array();
    let expected = PrimitiveArray::from_option_iter(values.step_by(2));
    assert_arrays_eq!(gpu, expected, ctx.execution_ctx());
    Ok(())
}

/// A non-nullable cast must reject only the nulls that survive filter pushdown.
#[crate::test]
async fn test_filter_stays_before_non_nullable_cast() -> VortexResult<()> {
    let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?;
    // Keep both buffers on the device so CPU fallback cannot mask a dispatch error.
    let validity = Validity::from_iter([false, true, true, true]);
    let values = PrimitiveArray::from_buffer_handle(
        ctx.copy_to_device(&[0u8, 1, 2, 3])?,
        PType::U8,
        execute_validity_cuda(validity, 4, &mut ctx).await?,
    );
    let cast = values
        .into_array()
        .cast(DType::Primitive(PType::I16, Nullability::NonNullable))?;

    let keep_null = cast.filter(Mask::from_indices(cast.len(), [0, 2]))?;
    let err = keep_null.execute_cuda(&mut ctx).await.unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("invalid values to non-nullable type"),
        "{message}"
    );

    let drop_null = cast.filter(Mask::from_indices(cast.len(), [1, 3]))?;
    let gpu = drop_null.execute_cuda(&mut ctx).await?;
    let actual = gpu.into_host(ctx.execution_ctx()).await?.into_array();
    assert_arrays_eq!(actual, buffer![1i16, 3].into_array(), ctx.execution_ctx());
    Ok(())
}

/// The input slice and mask have independent offsets when selecting BitPacked patches.
#[crate::test]
async fn test_filter_sliced_bitpacked_with_offset_mask() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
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

/// ALP exceptions must overwrite the selected rows at their compacted positions.
#[crate::test]
async fn test_filter_alp_patches() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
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

/// A second stream must see the uploaded mask, tile counts and ALP-RD patches before decoding.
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

/// Filtering the output must not compact the `u32` dictionary before the `u8` codes index it.
#[crate::test]
async fn test_filter_mixed_width_dict() -> VortexResult<()> {
    let codes = PrimitiveArray::from_iter([3u8, 1, 0, 2, 1, 3, 0, 2]);
    let values = PrimitiveArray::from_iter([80_000u32, 2000, u32::MAX, 42]);
    let dict = DictArray::try_new(codes.into_array(), values.into_array())?;
    let mask = Mask::from_indices(dict.len(), [0, 2, 3, 4, 7]);
    let expected = PrimitiveArray::from_iter([42u32, 80_000, u32::MAX, 2000, u32::MAX]);
    assert_fused_filter(dict.into_array(), mask, expected).await
}
