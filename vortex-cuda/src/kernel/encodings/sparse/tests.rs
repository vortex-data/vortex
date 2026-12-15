// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::LazyLock;

use rstest::rstest;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::assert_arrays_eq;
use vortex::buffer::Buffer;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::Nullability;
use vortex::dtype::half::f16;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::sparse::Sparse;
use vortex::error::VortexResult;
use vortex::scalar::Scalar;
use vortex::session::VortexSession;
use vortex_array::VortexSessionExecute;

use super::*;
use crate::CanonicalCudaExt;
use crate::executor::CudaArrayExt;
use crate::session::CudaSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

static DEFAULT_SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::default);

async fn decode_on_gpu(array: ArrayRef) -> VortexResult<ArrayRef> {
    let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    Ok(SparseExecutor
        .execute(array, &mut cuda_ctx)
        .await?
        .into_host(cuda_ctx.execution_ctx())
        .await?
        .into_array())
}

fn patches(with_nulls: bool) -> (ArrayRef, ArrayRef) {
    let indices: Buffer<u16> = (0..5000u16).step_by(3).collect();
    let values = PrimitiveArray::from_option_iter(
        indices
            .iter()
            .map(|&row| (!with_nulls || row % 21 != 0).then_some(i32::from(row) - 800)),
    );
    (indices.into_array(), values.into_array())
}

#[rstest]
#[case::valid_fill_valid_patches(Some(5), false)]
#[case::valid_fill_null_patches(Some(5), true)]
#[case::null_fill_valid_patches(None, false)]
#[case::null_fill_null_patches(None, true)]
#[case::zero_fill(Some(0), true)]
#[crate::test]
async fn test_cuda_sparse_matches_cpu(
    #[case] fill: Option<i32>,
    #[case] with_nulls: bool,
) -> VortexResult<()> {
    let (indices, values) = patches(with_nulls);
    let fill = match fill {
        Some(fill) => Scalar::primitive(fill, Nullability::Nullable),
        None => Scalar::null_native::<i32>(),
    };
    let mut ctx = SESSION.create_execution_ctx();
    let sparse = Sparse::try_new(indices, values, 5000, fill, &mut ctx)?.into_array();

    let gpu_result = decode_on_gpu(sparse.clone()).await?;
    assert_arrays_eq!(
        gpu_result,
        sparse.execute::<PrimitiveArray>(&mut ctx)?,
        &mut ctx
    );
    Ok(())
}

/// All-null patches over a valid fill must still clear their rows.
#[crate::test]
async fn test_cuda_sparse_all_null_patches() -> VortexResult<()> {
    let indices = Buffer::from(vec![1u8]).into_array();
    let values = PrimitiveArray::new(Buffer::from(vec![0i32]), Validity::AllInvalid).into_array();
    let fill = Scalar::primitive(5i32, Nullability::Nullable);
    let mut ctx = SESSION.create_execution_ctx();
    let sparse = Sparse::try_new(indices, values, 3, fill, &mut ctx)?.into_array();

    let gpu_result = decode_on_gpu(sparse).await?;
    assert_arrays_eq!(
        gpu_result,
        PrimitiveArray::from_option_iter([Some(5i32), None, Some(5)]),
        &mut ctx
    );
    Ok(())
}

#[crate::test]
async fn test_cuda_sparse_non_nullable_f64() -> VortexResult<()> {
    let indices = Buffer::from(vec![0u8, 9, 200]).into_array();
    let values = Buffer::from(vec![1.5f64, -2.25, f64::MAX]).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let sparse =
        Sparse::try_new(indices, values, 256, Scalar::from(0.5f64), &mut ctx)?.into_array();

    let gpu_result = decode_on_gpu(sparse.clone()).await?;
    assert_arrays_eq!(
        gpu_result,
        sparse.execute::<PrimitiveArray>(&mut ctx)?,
        &mut ctx
    );
    Ok(())
}

#[crate::test]
async fn test_cuda_sparse_constant_f16_patches() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let value = f16::from_f32(-3.25);
    let sparse = Sparse::try_new(
        Buffer::from(vec![1u8, 3]).into_array(),
        ConstantArray::new(value, 2).into_array(),
        4,
        Scalar::from(f16::ZERO),
        &mut ctx,
    )?;

    let result = decode_on_gpu(sparse.into_array()).await?;
    assert_arrays_eq!(
        result,
        PrimitiveArray::from_iter([f16::ZERO, value, f16::ZERO, value]),
        &mut ctx
    );
    Ok(())
}

#[crate::test]
async fn test_cuda_sparse_dict_f16_patches() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let indices = Buffer::from(vec![2u16, 40, 41, 900]).into_array();
    let values = DictArray::try_new(
        Buffer::from(vec![1u8, 0, 1, 1]).into_array(),
        Buffer::from(vec![f16::from_f32(-0.5), f16::from_f32(3.25)]).into_array(),
        &mut ctx,
    )?
    .into_array();
    let sparse = Sparse::try_new(
        indices,
        values,
        1000,
        Scalar::from(f16::from_f32(1.0)),
        &mut ctx,
    )?
    .into_array();

    let gpu_result = decode_on_gpu(sparse.clone()).await?;
    assert_arrays_eq!(
        gpu_result,
        sparse.execute::<PrimitiveArray>(&mut ctx)?,
        &mut ctx
    );
    Ok(())
}

#[rstest]
#[case::head(0..100)]
#[case::middle(1234..3456)]
#[case::tail(4990..5000)]
#[crate::test]
async fn test_cuda_sparse_sliced(#[case] range: Range<usize>) -> VortexResult<()> {
    let (indices, values) = patches(true);
    let mut ctx = SESSION.create_execution_ctx();
    let sparse = Sparse::try_new(
        indices,
        values,
        5000,
        Scalar::null_native::<i32>(),
        &mut ctx,
    )?
    .into_array();
    let expected = sparse
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .into_array()
        .slice(range.clone())?;

    // A lazy slice must still decode on the GPU.
    let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let decoded = sparse.slice(range)?.execute_cuda(&mut cuda_ctx).await?;
    assert!(
        decoded
            .clone()
            .into_primitive()
            .buffer_handle()
            .is_on_device(),
        "the slice decoded on the CPU"
    );
    let gpu_result = decoded
        .into_host(cuda_ctx.execution_ctx())
        .await?
        .into_array();
    assert_arrays_eq!(gpu_result, expected, &mut ctx);
    Ok(())
}

#[crate::test]
async fn test_cuda_sparse_sliced_patches() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let indices = Buffer::from(vec![0u8, 3, 5, 6, 8, 10]).into_array();
    let values =
        PrimitiveArray::from_option_iter([None, Some(11i32), None, Some(22), None, Some(33)]);
    let patches = Patches::new(12, 0, indices, values.into_array(), None, &mut ctx)?;

    // Slicing the patches directly gives both the indices and the validity bitmap an offset.
    let sliced = patches
        .slice(2..8, &mut ctx)?
        .ok_or_else(|| vortex_err!("expected patches in the slice"))?;
    assert_eq!(sliced.offset(), 2);
    let Validity::Array(validity) = sliced.values().validity()? else {
        vortex_bail!("expected a sliced patch validity bitmap");
    };
    let validity = validity.execute::<BoolArray>(&mut ctx)?;
    assert_eq!(validity.into_bit_buffer().offset(), 1);

    let fill = Scalar::primitive(5i32, Nullability::Nullable);
    let sparse = Sparse::try_new_from_patches(sliced, fill)?;
    let result = decode_on_gpu(sparse.into_array()).await?;
    let expected =
        PrimitiveArray::from_option_iter([Some(5i32), Some(11), Some(5), None, Some(22), Some(5)]);
    assert_arrays_eq!(result, expected, &mut ctx);
    Ok(())
}

#[crate::test]
async fn test_cuda_sparse_slice_with_device_indices() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut cuda = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let positions = PrimitiveArray::from_iter([10u32, 13, 14, 15, 32]);
    let packed = BitPacked::encode(&positions.into_array(), 6, &mut ctx)?;
    let indices = BitPacked::try_new(
        cuda.ensure_on_device(packed.packed().clone())?,
        PType::U32,
        Validity::NonNullable,
        None,
        6,
        packed.len(),
        0,
    )?;
    let values = PrimitiveArray::from_option_iter([Some(1i32), Some(11), None, Some(22), Some(33)]);
    let patches = Patches::new(
        32,
        10,
        indices.into_array(),
        values.into_array(),
        None,
        &mut ctx,
    )?;
    let sparse =
        Sparse::try_new_from_patches(patches, Scalar::primitive(5i32, Nullability::Nullable))?
            .into_array();
    let mask = sparse.validity()?.to_array(sparse.len());

    let expected = PrimitiveArray::from_option_iter([Some(11i32), None, Some(22)]);
    let result = sparse.slice(3..6)?.execute_cuda(&mut cuda).await?;
    let result = result.into_host(cuda.execution_ctx()).await?.into_array();
    assert_arrays_eq!(result, expected, &mut ctx);

    let result = mask.slice(3..6)?.execute_cuda(&mut cuda).await?;
    // The range gets its own device bitmap, not a view starting three bits into the full mask.
    let parts = result.clone().into_bool().into_data().into_parts(3);
    assert!(parts.bits.is_on_device());
    assert_eq!(parts.meta.offset(), 0);
    let result = result.into_host(cuda.execution_ctx()).await?.into_array();
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);

    let result = sparse.slice(10..22)?.execute_cuda(&mut cuda).await?;
    let result = result.into_host(cuda.execution_ctx()).await?.into_array();
    assert_arrays_eq!(
        result,
        PrimitiveArray::from_option_iter([Some(5i32); 12]),
        &mut ctx
    );
    Ok(())
}

/// Mostly-null floats and mostly-one integers compress as sparse and decode on the GPU.
#[rstest]
#[case::mostly_null_floats(PrimitiveArray::from_option_iter(
    (0..16_384u32).map(|row| (row % 20 == 0).then(|| f64::from(row).sqrt())),
).into_array())]
#[case::mostly_one_integer(PrimitiveArray::from_iter(
    (0..16_384u32).map(|row| if row % 50 == 0 { row * 7 } else { 42 }),
).into_array())]
#[crate::test]
async fn test_cuda_preset_writes_sparse(#[case] array: ArrayRef) -> VortexResult<()> {
    let compressed = BtrBlocksCompressorBuilder::from_session(&DEFAULT_SESSION)
        .only_cuda_compatible()
        .build()
        .compress(&array, &mut DEFAULT_SESSION.create_execution_ctx())?;
    assert!(
        compressed.is::<Sparse>(),
        "expected sparse, got {}",
        compressed.encoding_id()
    );

    let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
    let decoded = compressed.execute_cuda(&mut cuda_ctx).await?;
    assert!(
        decoded
            .clone()
            .into_primitive()
            .buffer_handle()
            .is_on_device(),
        "the preset's sparse array decoded on the CPU"
    );
    let gpu_result = decoded
        .into_host(cuda_ctx.execution_ctx())
        .await?
        .into_array();
    assert_arrays_eq!(gpu_result, array, &mut SESSION.create_execution_ctx());
    Ok(())
}
