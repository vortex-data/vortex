// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::LazyLock;

use rstest::rstest;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::assert_arrays_eq;
use vortex::buffer::Buffer;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::Nullability;
use vortex::dtype::half::f16;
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

/// A session with the default encodings and editions, which the compressor needs to pick schemes.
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

/// 5000 rows with a patch on every third row, so neighbouring patches share validity words, and
/// a null patch on every seventh patch.
fn patches(with_nulls: bool) -> (ArrayRef, ArrayRef) {
    let indices: Buffer<u16> = (0..5000u16).step_by(3).collect();
    let values = PrimitiveArray::from_option_iter(
        indices
            .iter()
            .map(|&row| (!with_nulls || row % 21 != 0).then_some(i32::from(row) - 800)),
    );
    (indices.into_array(), values.into_array())
}

/// Every combination of fill and patch validity, which decides how the output validity is built.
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

/// All-null patches over a valid fill carry no patch bitmap, but must still clear their rows.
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
async fn test_cuda_sparse_dict_f16_patches() -> VortexResult<()> {
    let indices = Buffer::from(vec![2u16, 40, 41, 900]).into_array();
    let values = DictArray::try_new(
        Buffer::from(vec![1u8, 0, 1, 1]).into_array(),
        Buffer::from(vec![f16::from_f32(-0.5), f16::from_f32(3.25)]).into_array(),
    )?
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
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

/// Slices keep the original patch indices with an offset, which the kernel subtracts.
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

    // The lazy slice of a scan must reach this kernel and still decode on the GPU.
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

/// Columns the default compressor stores as sparse: mostly null floats, and integers that are
/// mostly one value. The CUDA preset must now pick sparse too, and the GPU must decode it.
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
