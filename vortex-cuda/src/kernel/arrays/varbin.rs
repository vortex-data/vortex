// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::VarBin;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_integer_ptype;
use vortex::dtype::NativePType;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;

/// Build canonical string views on the device, retaining the original values heap.
#[derive(Debug)]
pub(crate) struct VarBinExecutor;

#[async_trait]
impl CudaExecute for VarBinExecutor {
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array = array
            .try_downcast::<VarBin>()
            .map_err(|_| vortex_err!("Expected VarBinArray"))?;
        let rows = array.len();
        let parts = array.into_data_parts();
        let offsets = parts.offsets.execute_cuda(ctx).await?.into_primitive();
        vortex_ensure!(offsets.len() == rows + 1, "VarBin offset count mismatch");
        vortex_ensure!(
            parts.bytes.len() <= i32::MAX as usize,
            "VarBin heap exceeds i32 view limit"
        );
        let offsets_buffer = ctx.ensure_on_device(offsets.buffer_handle().clone())?;
        let bytes = ctx.ensure_on_device(parts.bytes)?;
        let bytes_view = bytes.cuda_view::<u8>()?;
        let mut views = ctx.device_alloc::<i128>(rows)?;
        let mut status = ctx.take_checked_output_flag()?;
        let count = u64::try_from(rows)?;
        let extent = u64::try_from(bytes.len())?;
        match_each_integer_ptype!(offsets.ptype(), |O| {
            let offsets_view = offsets_buffer.cuda_view::<O>()?;
            let kernel =
                ctx.load_function_with_suffixes("selection_varbin", &[&O::PTYPE.to_string()])?;
            ctx.launch_kernel_config(
                &kernel,
                LaunchConfig {
                    grid_dim: (u32::try_from((rows + 1).div_ceil(128))?, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                rows,
                |args| {
                    args.arg(&offsets_view)
                        .arg(&bytes_view)
                        .arg(&mut views)
                        .arg(&mut status)
                        .arg(&count)
                        .arg(&extent);
                },
            )?;
            Ok::<_, vortex::error::VortexError>(())
        })?;
        ctx.put_checked_output_flag(status, "VarBin offsets out of bounds");
        ctx.validate_checked_output().await?;
        Ok(Canonical::VarBinView(VarBinViewArray::new_handle(
            BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(views))),
            Arc::from([bytes]),
            parts.dtype,
            parts.validity,
        )))
    }
}

#[cfg(test)]
mod tests {
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::VarBinArray;
    use vortex::array::validity::Validity;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;

    use super::*;
    use crate::CudaSession;

    #[crate::test]
    async fn invalid_device_offsets_fail_before_view_launch() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?
            .with_require_gpu_decode(true);
        for offsets in [[-1i64, 1, 3], [0, 2, 1], [0, 1, 4]] {
            let offsets = ctx.copy_to_device(&offsets)?;
            let offsets =
                PrimitiveArray::from_buffer_handle(offsets, PType::I64, Validity::NonNullable)
                    .into_array();
            let bytes = ctx.copy_to_device(&[b'a'; 3])?;
            // SAFETY: Deliberately malformed metadata is passed only to the checked decoder,
            // which must reject it before a kernel can access the values heap.
            let array = unsafe {
                VarBinArray::new_unchecked_from_handle(
                    offsets,
                    bytes,
                    DType::Utf8(Nullability::NonNullable),
                    Validity::NonNullable,
                )
            };
            let error = array
                .into_array()
                .execute_cuda(&mut ctx)
                .await
                .expect_err("invalid VarBin offsets must fail");
            assert!(error.to_string().contains("offset"), "{error}");
        }
        Ok(())
    }
}
