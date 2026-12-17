// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::OnceLock;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use parking_lot::Mutex;
use parking_lot::MutexGuard;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::BitBuffer;
use vortex::buffer::ByteBuffer;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::mask::Mask;
use vortex_cuda_driver::PushKernelArg;

use super::row_launch_config;
use crate::CudaAllocation;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::CudaSession;

pub(crate) fn device<
    T: vortex_cuda_driver::DeviceRepr + std::fmt::Debug + Send + Sync + 'static,
>(
    allocation: CudaAllocation<T>,
) -> BufferHandle {
    BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(allocation)))
}

pub(crate) async fn readback(
    buffer: &BufferHandle,
    ctx: &CudaExecutionCtx,
) -> VortexResult<ByteBuffer> {
    if let Some(host) = buffer.as_host_opt() {
        return Ok(host.clone());
    }
    if buffer.is_empty() {
        return Ok(ByteBuffer::empty());
    }
    let view = buffer.cuda_view::<u8>()?;
    let host = ctx.cuda_session().pinned_buffer_pool().get(buffer.len())?;
    host.read_bytes(&view, ctx.stream(), buffer.alignment())
        .await
}

pub(crate) struct Selection {
    pub(crate) ranks: BufferHandle,
    pub(crate) indices: BufferHandle,
    pub(crate) len: usize,
    pub(crate) count: usize,
    context: Arc<vortex_cuda_driver::CudaContext>,
    readers: Mutex<()>,
}

impl Selection {
    /// Full tracking needs a reader chain across projected fields; the minimal protocol
    /// retains independent readers. Keep submission serialized for the full-protocol escape
    /// hatch so its single reader event cannot lose a concurrently submitted field.
    pub(crate) fn begin_use(&self, _ctx: &CudaExecutionCtx) -> VortexResult<MutexGuard<'_, ()>> {
        let readers = self.readers.lock();
        Ok(readers)
    }
}

type SelectionFuture = Shared<BoxFuture<'static, Result<Arc<Selection>, Arc<VortexError>>>>;
struct State {
    context: Arc<vortex_cuda_driver::CudaContext>,
    bitmap: Option<BufferHandle>,
    future: OnceLock<SelectionFuture>,
}

// A partial mask is Arc-backed. Every projected field receives that same mask from MaskFuture.
// Its backend state lives only for this split and never captures the mask (which would cycle).
pub(crate) async fn get(mask: &Mask, ctx: &mut CudaExecutionCtx) -> VortexResult<Arc<Selection>> {
    let Mask::Values(values) = mask else {
        return Err(vortex_err!("device selection requires a partial mask"));
    };
    let state = values.execution_state(|| State {
        context: Arc::clone(ctx.stream().context()),
        bitmap: None,
        future: OnceLock::new(),
    });
    vortex_ensure!(
        &state.context == ctx.stream().context(),
        "selection CUDA context changed"
    );
    let session = ctx.execution_ctx().session().clone();
    let bits = values.bit_buffer().clone();
    let count = mask.true_count();
    let future = state
        .future
        .get_or_init(|| {
            let bitmap = state.bitmap.clone();
            async move {
                let mut ctx =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                build(bits, bitmap, count, &mut ctx).await.map(Arc::new)
            }
            .map_err(Arc::new)
            .boxed()
            .shared()
        })
        .clone();
    let selection = future.await.map_err(VortexError::from)?;
    vortex_ensure!(
        &selection.context == ctx.stream().context(),
        "selection CUDA context changed"
    );
    Ok(selection)
}

/// Publish only the final packed truth bitmap, then retain its device owner on the exact mask.
pub(crate) async fn host_mask(
    bitmap: BufferHandle,
    len: usize,
    ctx: &CudaExecutionCtx,
) -> VortexResult<Mask> {
    let bytes = readback(&bitmap, ctx).await?;
    let mask = Mask::from_buffer(BitBuffer::new(bytes, len));
    if let Mask::Values(values) = &mask {
        values.execution_state(|| State {
            context: Arc::clone(ctx.stream().context()),
            bitmap: Some(bitmap),
            future: OnceLock::new(),
        });
    }
    Ok(mask)
}

async fn build(
    bits: BitBuffer,
    bitmap: Option<BufferHandle>,
    expected: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Selection> {
    let (offset, len, bytes) = bits.into_inner();
    let bit_end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_err!("selection bitmap extent overflow"))?;
    let bitmap = match bitmap {
        Some(bitmap) => bitmap,
        None => {
            ctx.ensure_on_device(BufferHandle::new_host(bytes.slice(0..bit_end.div_ceil(8))))?
        }
    };
    let view = bitmap.cuda_view::<u8>()?;
    vortex_ensure!(
        bitmap.len() >= bit_end.div_ceil(8),
        "selection bitmap extent mismatch"
    );
    let bit_offset = u64::try_from(offset)?;
    let rows = u64::try_from(len)?;
    let scan_len = len
        .checked_add(1)
        .ok_or_else(|| vortex_err!("selection scan extent overflow"))?;
    let mut flags = ctx.device_alloc::<i64>(scan_len)?;
    let kernel = ctx.load_function_with_suffixes("selection", &["flags"])?;
    ctx.launch_kernel_config(&kernel, row_launch_config(scan_len)?, scan_len, |args| {
        args.arg(&view).arg(&mut flags).arg(&rows).arg(&bit_offset);
    })?;
    let mut ranks = flags;
    crate::onpair_offsets::exclusive_sum_i64_in_place(&mut ranks, ctx)?;
    let total = device(
        ctx.stream()
            .clone_dtod::<i64, _>(&ranks.slice(len..len + 1))?,
    );
    let count = readback(&total, ctx).await?;
    let count = i64::from_le_bytes(
        count
            .as_ref()
            .try_into()
            .map_err(|_| vortex_err!("selection count size"))?,
    );
    let count = usize::try_from(count)?;
    vortex_ensure!(
        count <= len && count == expected,
        "checked selection count mismatch"
    );
    // No dependent allocation or write uses an unchecked device count.
    let mut indices = ctx.device_alloc::<u64>(count)?;
    let mut status = ctx.take_checked_output_flag()?;
    let selected = u64::try_from(count)?;
    let kernel = ctx.load_function_with_suffixes("selection", &["indices"])?;
    ctx.launch_kernel_config(&kernel, row_launch_config(len)?, count, |args| {
        args.arg(&view)
            .arg(&mut ranks)
            .arg(&mut indices)
            .arg(&mut status)
            .arg(&rows)
            .arg(&bit_offset)
            .arg(&selected);
    })?;
    ctx.put_checked_output_flag(status, "selection rank outside checked survivor count");
    ctx.validate_selection().await?;
    Ok(Selection {
        ranks: device(ranks),
        indices: device(indices),
        len,
        count,
        context: Arc::clone(ctx.stream().context()),
        readers: Mutex::new(()),
    })
}

/// Gather fixed-width values, including decimal carriers and BinaryViews, by shared device indices.
pub(crate) async fn gather(
    input: BufferHandle,
    width: usize,
    mask: &Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let selection = get(mask, ctx).await?;
    let input = ctx.ensure_on_device(input)?;
    vortex_ensure!(
        input.len()
            == selection
                .len
                .checked_mul(width)
                .ok_or_else(|| vortex_err!("selection extent overflow"))?,
        "selection input extent"
    );
    let input_view = input.cuda_view::<u8>()?;
    let indices = selection.indices.cuda_view::<u64>()?;
    let mut output = ctx.device_alloc::<u8>(
        selection
            .count
            .checked_mul(width)
            .ok_or_else(|| vortex_err!("selection output extent overflow"))?,
    )?;
    let rows = u64::try_from(selection.count)?;
    let width = u64::try_from(width)?;
    let kernel = ctx.load_function_with_suffixes("selection", &["gather"])?;
    let _readers = selection.begin_use(ctx)?;
    ctx.launch_kernel_config(
        &kernel,
        row_launch_config(selection.count)?,
        selection.count,
        |args| {
            args.arg(&input_view)
                .arg(&indices)
                .arg(&mut output)
                .arg(&rows)
                .arg(&width);
        },
    )?;
    Ok(device(output))
}
