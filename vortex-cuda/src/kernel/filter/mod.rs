// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Filters canonical arrays on the GPU without changing the order of the selected rows.
//!
//! The array adapters apply the same mask to values and validity. For variable-width
//! strings and binary values, only the fixed-size view descriptors need to move.

mod decimal;
mod primitive;
mod varbinview;

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::Filter;
use vortex::array::arrays::NullArray;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_decimal_value_type;
use vortex::array::match_each_native_simd_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::mask::Mask;

use crate::CanonicalCudaExt;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::encoded_filter::selection;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::filter::FilterElement;
use crate::filter::FilterPlan;
use crate::kernel::filter::decimal::filter_decimal;
use crate::kernel::filter::primitive::filter_primitive;
use crate::kernel::filter::varbinview::filter_varbinview;

/// CUDA executor for stable filtering of fixed-width values and view descriptors.
#[derive(Debug)]
pub struct FilterExecutor;

#[async_trait]
impl CudaExecute for FilterExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let filter_array = array
            .try_downcast::<Filter>()
            .map_err(|_| vortex_err!("Expected FilterArray"))?;

        let child = filter_array.child().clone();
        let mask = filter_array.data().filter_mask().clone();

        match mask {
            Mask::AllTrue(_) => return child.execute_cuda(ctx).await,
            Mask::AllFalse(_) => return Ok(Canonical::empty(child.dtype())),
            Mask::Values(_) => {}
        }

        let canonical = child.execute_cuda(ctx).await?;
        filter_canonical(canonical, mask, ctx).await
    }
}

// Do not construct/optimize a FilterArray over device buffers: the Bool reduce rule reads
// its bits synchronously, including when it is reached through a canonical array's validity.
pub(crate) fn filter_canonical(
    canonical: Canonical,
    mask: Mask,
    ctx: &mut CudaExecutionCtx,
) -> BoxFuture<'_, VortexResult<Canonical>> {
    async move {
        vortex_ensure_eq!(canonical.len(), mask.len());
        if mask.all_true() {
            return Ok(canonical);
        }
        if mask.all_false() {
            return Ok(Canonical::empty(canonical.dtype()));
        }
        match canonical {
            Canonical::Primitive(prim) => {
                match_each_native_simd_ptype!(prim.ptype(), |T| {
                    filter_primitive::<T>(prim, mask, ctx).await
                })
            }
            Canonical::Decimal(decimal) => {
                match_each_decimal_value_type!(decimal.values_type(), |D| {
                    filter_decimal::<D>(decimal, mask, ctx).await
                })
            }
            Canonical::VarBinView(varbinview) => filter_varbinview(varbinview, mask, ctx).await,
            Canonical::Extension(ext) => {
                let storage = ext.storage_array().clone().execute_cuda(ctx).await?;
                let storage = filter_canonical(storage, mask, ctx).await?;
                Ok(Canonical::Extension(ExtensionArray::try_new(
                    ext.ext_dtype().clone(),
                    storage.into_array(),
                )?))
            }
            Canonical::Bool(bits) => Ok(Canonical::Bool(
                crate::encoded_filter::select_bool(bits, &mask, ctx).await?,
            )),
            Canonical::Null(_) => Ok(Canonical::Null(NullArray::new(mask.true_count()))),
            c => vortex_bail!("CUDA filter kernel is not implemented for {}", c.dtype()),
        }
    }
    .boxed()
}

async fn filter_validity(
    validity: Validity,
    mask: &Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Validity> {
    if ctx.require_gpu_decode() {
        return crate::encoded_filter::select_validity(validity, mask.len(), mask, ctx).await;
    }
    let Validity::Array(bits) = validity else {
        return Ok(validity);
    };
    // into_host uses the device buffer's tracked read guard and completion event. Only
    // validity is read back; the values and string heaps remain on the device.
    let host = bits
        .execute_cuda(ctx)
        .await?
        .into_host(ctx.execution_ctx())
        .await?
        .into_array();
    Ok(Validity::Array(
        host.filter(mask.clone())?
            .execute::<Canonical>(ctx.execution_ctx())?
            .into_array(),
    ))
}

/// Copies the selected fixed-width records into an exactly sized device buffer.
///
/// The mask already carries its selected-row count, so sizing the output needs no device
/// readback. Pass the original bit offset so sliced masks need not be realigned or unpacked.
async fn filter_fixed_width<T: FilterElement + Debug + Send + Sync>(
    input: BufferHandle,
    mask: Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    if ctx.require_gpu_decode() && ctx.cuda_session().integration_options().encoded_filters {
        return selection::gather(input, size_of::<T>(), &mask, ctx).await;
    }
    let d_input = ctx.ensure_on_device(input)?;
    vortex_ensure!(
        d_input.is_ptr_aligned(Alignment::of::<T>()),
        "Filter input is not aligned for its payload type"
    );

    let output_len = mask.true_count();
    let (offset, len, flags) = mask.into_bit_buffer().into_inner();

    let d_flags = ctx.copy_to_device(flags.as_slice())?;

    let plan = FilterPlan::new::<T>(len)?;
    let mut scratch = plan.allocate(ctx)?;
    let mut d_output = ctx.device_alloc::<T>(output_len)?;
    // SAFETY: `output_len` is the popcount of this exact mask slice. All buffers are
    // distinct and resident on the executor's device; enqueue tracks their stream accesses.
    unsafe {
        plan.enqueue(
            ctx,
            d_input.cuda_view()?,
            d_flags.cuda_view()?,
            offset,
            &mut d_output,
            &mut scratch,
        )?;
    }
    Ok(BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(
        d_output,
    )?)))
}
