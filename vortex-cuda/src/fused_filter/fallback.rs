// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Full-decode fallback for payloads without a compact carrier producer.

use vortex::dtype::DType;

use super::*;

pub(super) struct FullDecoder {
    source: ArrayRef,
    stride: Option<usize>,
}

impl FullDecoder {
    pub(super) async fn prepare(
        source: &ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        // Decline unsupported gather shapes before trying to decode their children.
        // Once preparation starts, every CUDA or allocator error belongs to this scan.
        let mut dtype = source.dtype();
        while let DType::Extension(ext) = dtype {
            dtype = ext.storage_dtype();
        }
        if !matches!(
            dtype,
            DType::Primitive(..)
                | DType::Decimal(..)
                | DType::Bool(_)
                | DType::Utf8(_)
                | DType::Binary(_)
        ) {
            return Ok(None);
        }
        let mut canonical = source.clone().execute_cuda(ctx).await?;
        while let Canonical::Extension(ext) = canonical {
            canonical = ext.storage_array().clone().execute_cuda(ctx).await?;
        }
        let stride = match canonical {
            Canonical::VarBinView(values) => {
                let rows = values.len();
                let VarBinViewDataParts {
                    views,
                    buffers,
                    validity,
                    ..
                } = values.into_data_parts();
                let device_views = ctx.ensure_on_device(views)?;
                let mut maximum = ctx.device_alloc::<u32>(1)?;
                ctx.stream()
                    .memset_zeros(&mut maximum)
                    .map_err(|e| vortex_err!("fused fallback maximum: {e}"))?;
                let view = device_views.cuda_view::<u8>()?;
                let (bitmap, bit_offset, all_invalid) =
                    validity_bitmap(validity.clone(), rows, ctx).await?;
                let bitmap = bitmap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
                let null = 0u64;
                let rows_arg = rows as u64;
                let buffer_count = u32::try_from(buffers.len())?;

                let kernel = ctx.load_function_with_suffixes("narrow", &["fused_string_max"])?;
                ctx.launch_kernel_config(&kernel, config(rows), rows, |a| {
                    a.arg(&view).arg(&rows_arg).arg(&mut maximum);
                    if let Some(bitmap) = &bitmap {
                        a.arg(bitmap);
                    } else {
                        a.arg(&null);
                    }
                    a.arg(&bit_offset).arg(&all_invalid);
                })?;
                // Cold metadata measurement. Each batch retains this immutable bound.
                let maximum = ctx
                    .cuda_session()
                    .pinned_buffer_pool()
                    .get(4)?
                    .read_u32(&maximum, ctx.stream())
                    .await? as usize;
                let mut status = ctx.take_checked_output_flag()?;
                let kernel =
                    ctx.load_function_with_suffixes("narrow", &["fused_validate_views"])?;
                for i in 0..buffers.len().max(1) {
                    let bytes = buffers.get(i).map_or(0, |b| b.len()) as u64;
                    let index_arg = u32::try_from(i)?;
                    ctx.launch_kernel_config(&kernel, config(rows), rows, |a| {
                        a.arg(&view)
                            .arg(&rows_arg)
                            .arg(&index_arg)
                            .arg(&bytes)
                            .arg(&buffer_count)
                            .arg(&mut status);
                        if let Some(bitmap) = &bitmap {
                            a.arg(bitmap);
                        } else {
                            a.arg(&null);
                        }
                        a.arg(&bit_offset).arg(&all_invalid);
                    })?;
                }

                ctx.put_checked_output_flag(
                    status,
                    "fused full decoder produced an invalid string view",
                );
                ctx.validate_selection().await?;
                Some(maximum)
            }
            Canonical::Primitive(_) | Canonical::Decimal(_) | Canonical::Bool(_) => None,
            _ => return Ok(None),
        };
        Ok(Some(Self {
            source: source.clone(),
            stride,
        }))
    }
    pub(super) fn string_stride(&self) -> Option<usize> {
        self.stride
    }
    pub(super) async fn run(
        &self,
        _status: &mut CudaAllocation<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        self.source.clone().execute_cuda(ctx).await
    }
}
