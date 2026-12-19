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
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::Filter;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_decimal_value_type;
use vortex::array::match_each_native_ptype;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::mask::Mask;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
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

        match child.execute_cuda(ctx).await? {
            Canonical::Primitive(prim) => match_each_native_ptype!(prim.ptype(), |T| {
                filter_primitive::<T>(prim, mask, ctx)
            }),
            Canonical::Decimal(decimal) => {
                match_each_decimal_value_type!(decimal.values_type(), |D| {
                    filter_decimal::<D>(decimal, mask, ctx)
                })
            }
            Canonical::VarBinView(views) => filter_varbinview(views, mask, ctx),
            other => vortex_bail!(
                "CUDA filter kernel is not implemented for {}",
                other.dtype()
            ),
        }
    }
}

/// Copies the selected fixed-width records into an exactly sized device buffer.
///
/// The mask already carries its selected-row count, so sizing the output needs no device
/// readback. Upload only the bytes covering the mask slice and keep its bit offset within
/// the first byte.
fn filter_fixed_width<T: FilterElement + Debug + Send + Sync>(
    input: BufferHandle,
    mask: Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let d_input = ctx.ensure_on_device(input)?;
    vortex_ensure!(
        d_input.is_ptr_aligned(Alignment::of::<T>()),
        "Filter input is not aligned for its payload type"
    );

    let output_len = mask.true_count();
    let (offset, len, flags) = mask.into_bit_buffer().shrink_offset().into_inner();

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
