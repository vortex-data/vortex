// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode dictionary values once; compact codes before the Arrow offsets/chars gather.

use vortex::array::arrays::DictArray;

use super::*;
use crate::VarBinExportLayout;
use crate::arrow::small_dict::HostDictionary;
use crate::arrow::small_dict::host_dictionary;
use crate::kernel::execute_dict_validity;

fn dictionary(source: &ArrayRef) -> VortexResult<Option<(ArrayRef, ArrayRef)>> {
    if let Some(dict) = source.as_opt::<Dict>() {
        return Ok(Some((dict.codes().clone(), dict.values().clone())));
    }
    if let Some(slice) = source.as_opt::<Slice>()
        && let Some((codes, values)) = dictionary(slice.child())?
    {
        return Ok(Some((codes.slice(slice.slice_range().clone())?, values)));
    }
    Ok(None)
}

pub(super) struct StringRoute {
    codes: Carrier,
    values: Option<fallback::FullDecoder>,
    fixed_values: Option<Arc<HostDictionary>>,
    decoded_values: Option<Canonical>,
    pub(super) validity: Validity,
    pub(super) answer: Option<BoolArray>,
    rows: usize,
}
impl StringRoute {
    pub(super) async fn prepare(
        source: &ArrayRef,
        equality: bool,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        let Some((codes_array, values_array)) = dictionary(source)? else {
            return Ok(None);
        };
        if !matches!(
            source.dtype(),
            vortex::dtype::DType::Utf8(_) | vortex::dtype::DType::Binary(_)
        ) {
            return Ok(None);
        }
        // A direct code producer is required for the compacted dictionary route.
        // Primitive codes are also independent loads and need no full-width output.
        if !compact_root(&codes_array) && !primitive_or_packed(&codes_array) {
            return Ok(None);
        }
        let Some(mut codes) = Carrier::prepare(
            &codes_array,
            "",
            if equality {
                FullBuffer::Scratch
            } else {
                FullBuffer::None
            },
            ctx,
        )
        .await?
        else {
            return Ok(None);
        };
        codes.direct = true;
        let fixed_values = if !equality
            && ctx.cuda_session().integration_options().engine_types
            && ctx.cuda_session().varbin_export_layout() == VarBinExportLayout::VarBin
        {
            host_dictionary(values_array.clone(), ctx)
                .await?
                .filter(|dictionary| {
                    dictionary.width.is_some_and(|width| {
                        source
                            .len()
                            .checked_mul(width)
                            .is_some_and(|bytes| bytes <= i32::MAX as usize)
                    })
                })
        } else {
            None
        };
        let values = if fixed_values.is_none() {
            let Some(decoder) = fallback::FullDecoder::prepare(&values_array, ctx).await? else {
                return Ok(None);
            };
            Some(decoder)
        } else {
            None
        };
        let validity = execute_dict_validity(codes_array, values_array, ctx).await?;
        ctx.validate_selection().await?;
        let validity = freeze_validity(validity, ctx).await?;
        Ok(Some(Self {
            codes,
            values,
            fixed_values,
            decoded_values: None,
            validity,
            answer: None,
            rows: source.len(),
        }))
    }
    pub(super) async fn begin(
        &mut self,
        status: &mut CudaAllocation<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()> {
        // Release last batch's values before the program reuses its scratch, and copy out
        // so no output array keeps a reference into that scratch.
        self.decoded_values = None;
        self.decoded_values = Some(if let Some(dictionary) = &self.fixed_values {
            // Forward preparation to this batch's export, even when its cache is full.
            ctx.fused_binary_dictionaries.push(Arc::clone(dictionary));
            Canonical::VarBinView(dictionary.values.clone())
        } else {
            let decoded = self
                .values
                .as_mut()
                .ok_or_else(|| vortex_err!("missing string dictionary decoder"))?
                .run(status, ctx)
                .await?;
            copy_canonical(decoded, ctx).await?
        });
        self.answer = None;
        Ok(())
    }
    pub(super) async fn equality(
        &mut self,
        equality: &FusedEquality,
        mask: &mut CudaAllocation<u32>,
        status: &mut CudaAllocation<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()> {
        let stream = ctx.stream().clone();
        let (out, guard) = self
            .codes
            .full
            .device_ptr_mut(&stream)
            .map_err(vortex::error::VortexError::external)?;
        let result = self
            .codes
            .program
            .run(ctx, [out, 0, 0, 0, 0, 3], status)
            .await;
        finish_access(vec![guard], result)?;
        let codes = self.codes.full.slice(..);
        let values = self
            .decoded_values
            .as_ref()
            .ok_or_else(|| vortex_err!("dictionary values not decoded"))?
            .clone()
            .into_varbinview();
        let answer = equality_answer(
            DictionaryCodes {
                buffer: codes,
                width: u32::try_from(self.codes.target.byte_width())?,
                rows: self.rows,
                validity: self.validity.clone(),
            },
            values,
            equality,
            status,
            ctx,
        )
        .await?;
        let len = answer.len();
        let BoolDataParts { bits, .. } = answer.clone().into_data().into_parts(len);
        let bits = bits.cuda_view::<u32>()?;
        // Zeroed padding is retained in each answer; copy all strip words, not only logical bytes.
        ctx.stream()
            .memcpy_dtod(&bits, mask)
            .map_err(|e| vortex_err!("equality mask copy: {e}"))?;
        self.answer = Some(answer);
        Ok(())
    }
    pub(super) async fn output(
        &mut self,
        selection: &OutputSelection<'_>,
        status: &mut CudaAllocation<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let count = selection.count;
        let device_count = selection.offsets.slice(selection.offsets.len() - 1..);
        if let Some(answer) = &self.answer {
            return Ok(if selection.compact {
                gather_canonical(
                    Canonical::Bool(answer.clone()),
                    count,
                    selection.indices,
                    &device_count,
                    None,
                    status,
                    ctx,
                )
                .await?
                .into_array()
            } else {
                copy_canonical(Canonical::Bool(answer.clone()), ctx)
                    .await?
                    .into_array()
            });
        }
        let mut output = ctx.device_alloc::<u8>(
            count
                .checked_mul(self.codes.target.byte_width())
                .ok_or_else(|| vortex_err!("dictionary code extent overflow"))?,
        )?;
        self.codes
            .write_output(selection, &mut output, status, ctx)
            .await?;
        let validity = if selection.compact {
            gather_validity(
                self.codes.validity.clone(),
                self.rows,
                count,
                selection.indices,
                &device_count,
                ctx,
            )
            .await?
        } else {
            self.codes.validity.clone()
        };
        let codes = PrimitiveArray::from_buffer_handle(device(output), self.codes.target, validity)
            .into_array();
        let values = self
            .decoded_values
            .as_ref()
            .ok_or_else(|| vortex_err!("dictionary values not decoded"))?
            .clone()
            .into_array();
        // Prepared fixed dictionaries use one Arrow kernel for characters and j * width
        // offsets. It consumes these survivor codes without lengths, scan or validation
        // passes. Variable-width dictionaries retain the device values and scanned offsets.
        Ok(DictArray::try_new(codes, values)?.into_array())
    }
}

struct DictionaryCodes<'a> {
    buffer: CudaView<'a, u8>,
    width: u32,
    rows: usize,
    validity: Validity,
}

async fn equality_answer(
    codes: DictionaryCodes<'_>,
    values: VarBinViewArray,
    equality: &FusedEquality,
    status: &mut CudaAllocation<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BoolArray> {
    let DictionaryCodes {
        buffer,
        width,
        rows,
        validity,
    } = codes;
    let values_len = values.len();
    let values_len_arg = values_len as u64;
    let mut constant_bytes = Vec::new();
    let mut constant_offsets = vec![0u64];
    for value in &equality.values {
        constant_bytes.extend_from_slice(value);
        constant_offsets.push(constant_bytes.len() as u64);
    }
    // Both inputs are consumed on this stream. Pinned ownership and the destination
    // guards cover DMA, so neither upload needs a host completion round trip.
    let constants = upload_constants(&constant_bytes, ctx)?;
    let constants = constants.as_view();
    let offsets = upload_constants(&constant_offsets, ctx)?;
    let offsets = offsets.as_view();
    let mut keep = ctx.device_alloc::<u8>(values_len)?;
    ctx.stream()
        .memset_zeros(&mut keep)
        .map_err(|e| vortex_err!("equality keep: {e}"))?;
    let values_validity = values.validity()?;
    let VarBinViewDataParts { views, buffers, .. } = values.into_data_parts();
    let views = ctx.ensure_on_device(views)?;
    let views = views.cuda_view::<u8>()?;
    let (bitmap, bit_offset, all_invalid) =
        validity_bitmap(values_validity, values_len, ctx).await?;
    let bitmap = bitmap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
    let null = 0u64;
    let constant_count = equality.values.len() as u64;
    for h in 0..buffers.len().max(1) {
        let heap = match buffers.get(h) {
            Some(b) => Some(ctx.ensure_on_device(b.clone())?),
            None => None,
        };
        let heap_view = heap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
        let heap_bytes = heap.as_ref().map_or(0, |b| b.len()) as u64;
        let heap_index = u32::try_from(h)?;
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_dict_equals"])?;
        ctx.launch_kernel_config(&kernel, config(values_len), values_len, |a| {
            a.arg(&views);
            if let Some(heap) = &heap_view {
                a.arg(heap);
            } else {
                a.arg(&null);
            }
            a.arg(&heap_bytes)
                .arg(&heap_index)
                .arg(&values_len_arg)
                .arg(&constants)
                .arg(&offsets)
                .arg(&constant_count)
                .arg(&mut keep)
                .arg(&mut *status);
            if let Some(bits) = &bitmap {
                a.arg(bits);
            } else {
                a.arg(&null);
            }
            a.arg(&bit_offset).arg(&all_invalid);
        })?;
    }
    let mut answer = ctx.device_alloc::<u32>(rows.div_ceil(1024).max(1) * 32)?;
    ctx.stream()
        .memset_zeros(&mut answer)
        .map_err(|e| vortex_err!("equality answer: {e}"))?;
    let (bitmap, bit_offset, all_invalid) = validity_bitmap(validity.clone(), rows, ctx).await?;
    let bitmap = bitmap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
    let rows_arg = rows as u64;
    let kernel = ctx.load_function_with_suffixes("narrow", &["fused_dict_mask"])?;
    ctx.launch_kernel_config(&kernel, config(rows), rows, |a| {
        a.arg(&buffer)
            .arg(&width)
            .arg(&keep)
            .arg(&values_len_arg)
            .arg(&rows_arg)
            .arg(&mut answer)
            .arg(&mut *status);
        if let Some(bits) = &bitmap {
            a.arg(bits);
        } else {
            a.arg(&null);
        }
        a.arg(&bit_offset).arg(&all_invalid);
    })?;
    Ok(BoolArray::new_handle(device(answer), 0, rows, validity))
}

fn upload_constants<
    T: vortex_cuda_driver::DeviceRepr + vortex_cuda_driver::ValidAsZeroBits + Send + Sync + 'static,
>(
    values: &[T],
    ctx: &CudaExecutionCtx,
) -> VortexResult<CudaAllocation<T>> {
    ctx.clone_htod_pooled(values)
}

/// Structural declines still deliver each requested equality in its BOOL8 slot.
pub(super) async fn substitute(
    source: ArrayRef,
    request: &FusedFilterRequest,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    if request.equalities.is_empty() {
        return Ok(source);
    }
    let table = source.as_::<Struct>();
    let mut fields = table.iter_unmasked_fields().cloned().collect::<Vec<_>>();
    let mut status = ctx.take_checked_output_flag()?;
    for equality in &request.equalities {
        let slot = table
            .names()
            .iter()
            .position(|n| n.as_ref() == equality.name.as_str())
            .ok_or_else(|| vortex_err!("missing equality field"))?;
        let (codes_array, values_array) = dictionary(&fields[slot])?
            .ok_or_else(|| vortex_err!("equality requires dictionary strings"))?;
        let validity =
            execute_dict_validity(codes_array.clone(), values_array.clone(), ctx).await?;
        ctx.validate_selection().await?;
        let validity = freeze_validity(validity, ctx).await?;
        let codes = codes_array.execute_cuda(ctx).await?.into_primitive();
        let values = values_array.execute_cuda(ctx).await?.into_varbinview();
        let width = u32::try_from(codes.ptype().byte_width())?;
        let codes = ctx.ensure_on_device(codes.into_data_parts().buffer)?;
        fields[slot] = equality_answer(
            DictionaryCodes {
                buffer: codes.cuda_view::<u8>()?,
                width,
                rows: source.len(),
                validity,
            },
            values,
            equality,
            &mut status,
            ctx,
        )
        .await?
        .into_array();
    }
    ctx.put_checked_output_flag(status, "dictionary equality index or view out of bounds");
    Ok(StructArray::try_new(
        table.names().clone(),
        fields,
        source.len(),
        table.as_ref().validity()?,
    )?
    .into_array())
}
