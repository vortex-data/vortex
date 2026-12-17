// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::decimal::DecimalDataParts;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::arrays::varbinview::VarBinViewDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_decimal_value_type;
use vortex::array::match_each_integer_ptype;
use vortex::array::match_each_native_simd_ptype;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::NativeDecimalType;
use vortex::dtype::NativePType;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::executor::execute_validity_cuda;

pub(crate) async fn execute_dict_validity(
    codes: ArrayRef,
    values: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Validity> {
    let codes_validity = codes.validity()?;
    let values_validity = values.validity()?;
    if matches!(values_validity, Validity::NonNullable | Validity::AllValid) {
        // All-valid nullable values still make the dictionary nullable.
        return execute_validity_cuda(
            codes_validity.union_nullability(values.dtype().nullability()),
            codes.len(),
            ctx,
        )
        .await;
    }
    if matches!(values_validity, Validity::AllInvalid)
        || matches!(codes_validity, Validity::AllInvalid)
    {
        return Ok(Validity::AllInvalid);
    }
    let rows = codes.len();
    if rows == 0 {
        return Ok(Validity::AllValid);
    }
    let values_len = values.len() as u64;
    let codes = codes.execute_cuda(ctx).await?.into_primitive();
    let width = u32::try_from(codes.ptype().byte_width())?;
    let codes = ctx.ensure_on_device(codes.into_data_parts().buffer)?;
    let codes = codes.cuda_view::<u8>()?;
    let (code_bits, code_offset, code_invalid) =
        dict_validity_bitmap(codes_validity, rows, ctx).await?;
    let (value_bits, value_offset, value_invalid) =
        dict_validity_bitmap(values_validity, values.len(), ctx).await?;
    let code_bits = code_bits
        .as_ref()
        .map(|b| b.cuda_view::<u8>())
        .transpose()?;
    let value_bits = value_bits
        .as_ref()
        .map(|b| b.cuda_view::<u8>())
        .transpose()?;
    let mut mask = ctx.device_alloc::<u32>(rows.div_ceil(32))?;
    let mut status = ctx.take_checked_output_flag()?;
    let rows_arg = rows as u64;
    let null = 0u64;
    let kernel = ctx.load_function_with_suffixes("narrow", &["fused_dict_validity"])?;
    let config = LaunchConfig {
        grid_dim: (u32::try_from(rows.div_ceil(256).min(4096))?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    ctx.launch_kernel_config(&kernel, config, rows, |a| {
        a.arg(&codes).arg(&width).arg(&values_len).arg(&rows_arg);
        if let Some(bits) = &code_bits {
            a.arg(bits);
        } else {
            a.arg(&null);
        }
        a.arg(&code_offset).arg(&code_invalid);
        if let Some(bits) = &value_bits {
            a.arg(bits);
        } else {
            a.arg(&null);
        }
        a.arg(&value_offset)
            .arg(&value_invalid)
            .arg(&mut mask)
            .arg(&mut status);
    })?;
    ctx.put_checked_output_flag(status, "dictionary validity code out of bounds");
    Ok(Validity::Array(
        BoolArray::new_handle(
            BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(mask)?)),
            0,
            rows,
            Validity::NonNullable,
        )
        .into_array(),
    ))
}

async fn dict_validity_bitmap(
    validity: Validity,
    rows: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(Option<BufferHandle>, u64, bool)> {
    match execute_validity_cuda(validity, rows, ctx).await? {
        Validity::Array(bits) => {
            let bits = bits.execute_cuda(ctx).await?.into_bool();
            let BoolDataParts { bits, meta } = bits.into_data().into_parts(rows);
            Ok((
                Some(ctx.ensure_on_device(bits)?),
                meta.offset() as u64,
                false,
            ))
        }
        validity => Ok((None, 0, matches!(validity, Validity::AllInvalid))),
    }
}

/// CUDA executor for dictionary-encoded arrays.
#[derive(Debug)]
pub(crate) struct DictExecutor;

#[async_trait]
impl CudaExecute for DictExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let dict_array = array
            .try_downcast::<Dict>()
            .ok()
            .vortex_expect("Array is not a Dict array");

        let values_dtype = dict_array.values().dtype().clone();
        match &values_dtype {
            // Nullable dictionary values expose their logical validity as a lazy `Dict<bool>`.
            DType::Bool(..) => execute_dict_bool(dict_array, ctx).await,
            DType::Decimal(..) => execute_dict_decimal(dict_array, ctx).await,
            DType::Primitive(..) => execute_dict_prim(dict_array, ctx).await,
            DType::Utf8(..) | DType::Binary(..) => execute_dict_varbinview(dict_array, ctx).await,
            dt => vortex_bail!("unsupported decompress for DType={dt}"),
        }
    }
}

#[expect(clippy::cognitive_complexity)]
async fn execute_dict_prim(dict: DictArray, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
    let values = dict.values().clone();
    let codes = dict.codes().clone();

    // Execute both children to get them as primitives on the device
    let values_canonical = values.execute_cuda(ctx).await?;
    let codes_canonical = codes.execute_cuda(ctx).await?;

    let values_prim = values_canonical.into_primitive();
    let codes_prim = codes_canonical.into_primitive();

    let values_ptype = values_prim.ptype();
    let codes_ptype = codes_prim.ptype();

    // Dispatch based on both value type and code type
    match_each_native_simd_ptype!(values_ptype, |V| {
        match_each_integer_ptype!(codes_ptype, |I| {
            execute_dict_prim_typed::<V, I>(values_prim, codes_prim, ctx).await
        })
    })
}

/// Gather bit-packed boolean values through dictionary codes.
///
/// This path is especially important for dictionary validity. When dictionary values are
/// nullable, `Dict::validity()` represents `take(values_validity, codes)` lazily as a `Dict<bool>`.
/// Materializing that validity on the GPU therefore requires a boolean dictionary gather even
/// when the user-visible array contains strings or another non-boolean type.
async fn execute_dict_bool(dict: DictArray, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
    let values = dict.values().clone().execute_cuda(ctx).await?.into_bool();
    let codes = dict
        .codes()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let codes_ptype = codes.ptype();

    match_each_integer_ptype!(codes_ptype, |I| {
        execute_dict_bool_typed::<I>(values, codes, ctx).await
    })
}

async fn execute_dict_bool_typed<I: DeviceRepr + NativePType>(
    values: BoolArray,
    codes: PrimitiveArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    vortex_ensure!(!codes.is_empty(), "cannot CUDA-decode an empty dictionary");
    let codes_len = codes.len();

    let values_len = values.len();
    let values_validity = values.validity()?;
    let BoolDataParts {
        bits: values_buffer,
        meta: values_meta,
    } = values.into_data().into_parts(values_len);
    let output_validity = values_validity.take(&codes.clone().into_array())?;
    let PrimitiveDataParts {
        buffer: codes_buffer,
        ..
    } = codes.into_data_parts();

    let values_device = ctx.ensure_on_device(values_buffer)?;
    let codes_device = ctx.ensure_on_device(codes_buffer)?;

    // Each CUDA thread owns complete output bytes, avoiding races between threads writing
    // different bits in the same byte. The kernel handles the final partial byte explicitly.
    let output_bytes = codes_len.div_ceil(8);
    let mut output_slice = ctx.stream().device_alloc_bitmap(output_bytes)?;

    let values_view = values_device.cuda_view::<u8>()?;
    let codes_view = codes_device.cuda_view::<I>()?;
    let codes_len_u64 = codes_len as u64;
    let values_len_u64 = values_len as u64;
    let values_offset_u64 = values_meta.offset() as u64;

    let codes_ptype = I::PTYPE.to_string();
    let kernel_function = ctx.load_function_with_suffixes("dict", &["bool", &codes_ptype])?;
    ctx.launch_kernel(&kernel_function, output_bytes, |args| {
        args.arg(&codes_view)
            .arg(&codes_len_u64)
            .arg(&values_view)
            .arg(&values_len_u64)
            .arg(&values_offset_u64)
            .arg(&mut output_slice);
    })?;

    let output_device = CudaDeviceBuffer::new_with_zeroed_tail(output_slice, output_bytes)?;
    Ok(Canonical::Bool(BoolArray::new_handle(
        BufferHandle::new_device(Arc::new(output_device)).slice(0..output_bytes),
        0,
        codes_len,
        output_validity,
    )))
}

async fn execute_dict_prim_typed<V: DeviceRepr + NativePType, I: DeviceRepr + NativePType>(
    values: PrimitiveArray,
    codes: PrimitiveArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    assert!(!codes.is_empty());
    let codes_len = codes.len();
    let values_len_u64 = values.len() as u64;

    let PrimitiveDataParts {
        ptype: value_ptype,
        buffer: values_buffer,
        validity: values_validity,
        ..
    } = values.into_data_parts();
    let output_validity = values_validity.take(&codes.clone().into_array())?;
    let PrimitiveDataParts {
        buffer: codes_buffer,
        ..
    } = codes.into_data_parts();

    // Get device buffers for values and codes
    let values_device = ctx.ensure_on_device(values_buffer)?;
    let codes_device = ctx.ensure_on_device(codes_buffer)?;

    // Allocate output buffer on device
    let mut output_slice = ctx.device_alloc::<V>(codes_len)?;

    // Get views for kernel launch
    let values_view = values_device.cuda_view::<V>()?;
    let codes_view = codes_device.cuda_view::<I>()?;

    let codes_len_u64 = codes_len as u64;

    let kernel_function = ctx.load_function("dict", &[value_ptype, I::PTYPE])?;
    ctx.launch_kernel(&kernel_function, codes_len, |args| {
        args.arg(&codes_view)
            .arg(&codes_len_u64)
            .arg(&values_view)
            .arg(&values_len_u64)
            .arg(&mut output_slice);
    })?;

    let output_device = CudaDeviceBuffer::new(output_slice)?;
    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        BufferHandle::new_device(Arc::new(output_device)),
        value_ptype,
        output_validity,
    )))
}

/// Execute dict array decompression for decimal types (i128/i256).
///
/// These types don't have a `PType` so we need to handle them separately.
#[expect(clippy::cognitive_complexity)]
async fn execute_dict_decimal(
    dict: DictArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let dtype = dict.dtype().clone();
    let values = dict.values().clone();
    let codes = dict.codes().clone();

    // Execute codes to get them as primitives on the device
    let codes_prim = codes.execute_cuda(ctx).await?.into_primitive();
    let codes_ptype = codes_prim.ptype();

    // For decimal values, execute recursively to handle any nested encodings
    let values_decimal = values.execute_cuda(ctx).await?.into_decimal();
    let decimal_type = values_decimal.values_type();

    match_each_decimal_value_type!(decimal_type, |V| {
        match_each_integer_ptype!(codes_ptype, |C| {
            execute_dict_decimal_typed::<V, C>(values_decimal, codes_prim, dtype, ctx).await
        })
    })
}

/// Type-parameterized decimal dict execution for a specific code type.
async fn execute_dict_decimal_typed<
    V: DeviceRepr + NativeDecimalType,
    C: DeviceRepr + NativePType,
>(
    values: DecimalArray,
    codes: PrimitiveArray,
    output_dtype: DType,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    assert!(!codes.is_empty());
    let codes_len = codes.len();
    let codes_len_u64 = codes_len as u64;
    let values_len_u64 = values.len() as u64;

    let DecimalDataParts {
        values: values_buffer,
        validity: values_validity,
        ..
    } = values.into_data_parts();
    let output_validity = values_validity.take(&codes.clone().into_array())?;

    let PrimitiveDataParts {
        buffer: codes_buffer,
        ..
    } = codes.into_data_parts();

    // Copy buffers to device if needed
    let values_device = ctx.ensure_on_device(values_buffer)?;
    let codes_device = ctx.ensure_on_device(codes_buffer)?;

    // Allocate output buffer on device (codes_len * value_byte_width bytes)
    let mut output_slice = ctx.device_alloc::<V>(codes_len)?;

    // Get views for kernel launch
    let values_view = values_device.cuda_view::<V>()?;
    let codes_view = codes_device.cuda_view::<C>()?;

    // Load kernel function using string suffixes
    let cuda_function = ctx.load_function_with_suffixes(
        "dict",
        &[&V::DECIMAL_TYPE.to_string(), &C::PTYPE.to_string()],
    )?;

    ctx.launch_kernel(&cuda_function, codes_len, |args| {
        args.arg(&codes_view)
            .arg(&codes_len_u64)
            .arg(&values_view)
            .arg(&values_len_u64)
            .arg(&mut output_slice);
    })?;

    let output_device = CudaDeviceBuffer::new(output_slice)?;
    Ok(Canonical::Decimal(
        DecimalArray::try_new_handle_from_trusted_values(
            BufferHandle::new_device(Arc::new(output_device)),
            V::DECIMAL_TYPE,
            output_dtype.into_decimal_opt().vortex_expect("is decimal"),
            output_validity,
        )?,
    ))
}

/// Dictionary array decompression for string (UTF-8/Binary) values.
///
/// Reinterprets the dictionary's `BinaryView` buffer as `i128` values and gathers
/// them by code index. Both inlined (≤ 12 bytes) and outlined (> 12 bytes) views
/// are supported. For outlined views, the output shares the values' data buffers.
async fn execute_dict_varbinview(
    dict: DictArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let dtype = dict.dtype().clone();
    let values = dict.values().clone();
    let codes = dict.codes().clone();

    let codes_prim = codes.execute_cuda(ctx).await?.into_primitive();
    let codes_ptype = codes_prim.ptype();
    let codes_len = codes_prim.len();
    let values_vbv = values.execute_cuda(ctx).await?.into_varbinview();
    let values_len_u64 = values_vbv.len() as u64;

    let VarBinViewDataParts {
        views: values_views_handle,
        buffers: values_data_buffers,
        validity: values_validity,
        ..
    } = values_vbv.into_data_parts();
    let output_validity = values_validity.take(&codes_prim.clone().into_array())?;

    let PrimitiveDataParts {
        buffer: codes_buffer,
        ..
    } = codes_prim.into_data_parts();

    // Move buffers to device if needed.
    let values_device = ctx.ensure_on_device(values_views_handle)?;
    let codes_device = ctx.ensure_on_device(codes_buffer)?;

    // Allocate output: one i128 per code.
    let mut output_slice = ctx.device_alloc::<i128>(codes_len)?;

    // Dispatch by code type, reusing the existing dict_i128_<code_type> kernel.
    // BinaryView is repr(C, align(16)) and 16 bytes — identical layout to i128.
    match_each_integer_ptype!(codes_ptype, |C| {
        let values_view = values_device.cuda_view::<i128>()?;
        let codes_view = codes_device.cuda_view::<C>()?;

        let codes_ptype_str = C::PTYPE.to_string();
        let cuda_function = ctx.load_function_with_suffixes("dict", &["i128", &codes_ptype_str])?;

        let codes_len_u64 = codes_len as u64;

        ctx.launch_kernel(&cuda_function, codes_len, |args| {
            args.arg(&codes_view);
            args.arg(&codes_len_u64);
            args.arg(&values_view);
            args.arg(&values_len_u64);
            args.arg(&mut output_slice);
        })?;
    });

    let output_device = CudaDeviceBuffer::new(output_slice)?;

    // Output views gathered by the kernel share the values' data buffers.
    // Outlined views reference into these buffers via buffer_index + offset,
    // and inlined views are self-contained within the 16-byte view.
    Ok(Canonical::VarBinView(unsafe {
        VarBinViewArray::new_handle_unchecked(
            BufferHandle::new_device(Arc::new(output_device)),
            values_data_buffers,
            dtype,
            output_validity,
        )
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex::array::ExecutionCtx;
    use vortex::array::IntoArray;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::dtype::DecimalDType;
    use vortex::dtype::i256;
    use vortex::error::VortexExpect;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::arrow::DeviceArrayExt;
    use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
    use crate::device_buffer::test_support::cuda_address;
    use crate::device_buffer::test_support::cuda_backing_allocation;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Copy a CUDA primitive array result to host memory.
    fn cuda_primitive_to_host(prim: PrimitiveArray) -> VortexResult<PrimitiveArray> {
        Ok(PrimitiveArray::from_byte_buffer(
            prim.buffer_handle().try_to_host_sync()?,
            prim.ptype(),
            prim.validity()?,
        ))
    }

    #[crate::test]
    async fn test_cuda_dict_bool_gathers_packed_validity_bits() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Slicing leaves a non-zero input bit offset; thirteen codes exercise a partial output byte.
        let values = BoolArray::from_iter([
            false, true, false, true, false, true, true, false, true, false,
        ])
        .into_array()
        .slice(3..8)?;
        let codes = PrimitiveArray::new(
            Buffer::from(vec![0u8, 1, 2, 3, 4, 3, 2, 1, 0, 4, 1, 3, 0]),
            NonNullable,
        );
        let len = codes.len();
        let expected = DictArray::try_new(codes.clone().into_array(), values.clone())?.into_array();

        let codes_handle = cuda_ctx.ensure_on_device(codes.buffer_handle().clone())?;
        let device_codes =
            PrimitiveArray::from_buffer_handle(codes_handle, codes.ptype(), codes.validity()?);
        let dict = DictArray::try_new(device_codes.into_array(), values)?.into_array();

        let actual = DictExecutor.execute(dict, &mut cuda_ctx).await?;
        let bits = actual.clone().into_bool().into_data().into_parts(len).bits;
        let logical_bytes = len.div_ceil(8);
        let padded_bytes = logical_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
        assert_eq!(bits.len(), logical_bytes);

        assert!(bits.has_zeroed_tail_padding(logical_bytes, padded_bytes)?);
        let backing = cuda_backing_allocation(&bits)?;
        assert_eq!(backing.len(), padded_bytes);
        let bytes = backing.try_to_host()?.await?;
        assert!(bytes[logical_bytes..].iter().all(|byte| *byte == 0));

        let bits_ptr = cuda_address(&bits)?;
        let mut exported = actual
            .clone()
            .into_array()
            .export_device_array(&mut cuda_ctx)
            .await?;
        // SAFETY: The live bool export has a host-resident buffer table with values at index 1.
        let exported_bits_ptr = unsafe { *exported.array.buffers.add(1) } as u64;
        let release = exported
            .array
            .release
            .vortex_expect("missing Arrow release callback");
        // SAFETY: This is the sole release of the successfully exported array.
        unsafe { release(&raw mut exported.array) };
        assert_eq!(exported_bits_ptr, bits_ptr);

        let actual = actual
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_u32_values_u8_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values: [100, 200, 300, 400]
        let values = PrimitiveArray::new(Buffer::from(vec![100u32, 200, 300, 400]), NonNullable);

        // Codes: indices into the values array
        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();

        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_u64_values_u16_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values: large u64 values
        let values = PrimitiveArray::new(
            Buffer::from(vec![1000000u64, 2000000, 3000000, 4000000, 5000000]),
            NonNullable,
        );

        // Codes: indices into the values array (using u16)
        let codes: Vec<u16> = vec![4, 3, 2, 1, 0, 0, 1, 2, 3, 4];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();

        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_i32_values_u32_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values: signed integers including negatives
        let values = PrimitiveArray::new(Buffer::from(vec![-100i32, 0, 100, 200]), NonNullable);

        // Codes using u32
        let codes: Vec<u32> = vec![0, 1, 2, 3, 3, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();
        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_large_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary with 256 values
        let values: Vec<u32> = (0..256).map(|i| i * 1000).collect();
        let values_array = PrimitiveArray::new(Buffer::from(values), NonNullable);

        let codes: Vec<u16> = (0..2050).map(|i| (i % 256) as u16).collect();
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values_array.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();

        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_values_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values with nulls: [100, null, 300, 400]
        let values =
            PrimitiveArray::from_option_iter(vec![Some(100u32), None, Some(300), Some(400)]);

        // Codes: indices into the values array (code 1 points to null)
        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();

        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_codes_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values: [100, 200, 300, 400]
        let values = PrimitiveArray::new(Buffer::from(vec![100u32, 200, 300, 400]), NonNullable);

        // Codes with nulls: [0, null, 2, null, 0, 1]
        let codes = PrimitiveArray::from_option_iter(vec![
            Some(0u8),
            None,
            Some(2),
            None,
            Some(0),
            Some(1),
        ]);

        let dict_array = DictArray::try_new(codes.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();
        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_both_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values with nulls: [100, null, 300, 400]
        let values =
            PrimitiveArray::from_option_iter(vec![Some(100u32), None, Some(300), Some(400)]);

        // Codes with nulls: [0, null, 1, 2, null, 3]
        // Position 0: code=0 -> value=100 (valid)
        // Position 1: code=null -> output=null
        // Position 2: code=1 -> value=null -> output=null
        // Position 3: code=2 -> value=300 (valid)
        // Position 4: code=null -> output=null
        // Position 5: code=3 -> value=400 (valid)
        let codes = PrimitiveArray::from_option_iter(vec![
            Some(0u8),
            None,
            Some(1),
            Some(2),
            None,
            Some(3),
        ]);

        let dict_array = DictArray::try_new(codes.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();
        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_i64_values_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Dictionary values with nulls (i64)
        let values = PrimitiveArray::from_option_iter(vec![
            Some(-1000i64),
            None,
            Some(2000),
            None,
            Some(4000),
        ]);

        // Codes with nulls (u16)
        let codes = PrimitiveArray::from_option_iter(vec![
            Some(0u16),
            Some(1),
            None,
            Some(2),
            Some(3),
            None,
            Some(4),
            Some(0),
        ]);

        let dict_array = DictArray::try_new(codes.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();
        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_all_valid_matches_baseline() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Non-nullable values
        let values = PrimitiveArray::new(Buffer::from(vec![10u32, 20, 30, 40, 50]), NonNullable);

        // Non-nullable codes
        let codes = PrimitiveArray::new(
            Buffer::from(vec![0u8, 1, 2, 3, 4, 4, 3, 2, 1, 0]),
            NonNullable,
        );

        let dict_array = DictArray::try_new(codes.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        // Execute on CUDA
        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_primitive();
        let cuda_result = cuda_primitive_to_host(cuda_result)?;

        // Compare CUDA result with the encoded dict array
        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    /// Helper to copy CUDA decimal array result to host memory.
    fn cuda_decimal_to_host(decimal: DecimalArray) -> VortexResult<DecimalArray> {
        Ok(DecimalArray::new_handle(
            BufferHandle::new_host(decimal.buffer_handle().try_to_host_sync()?),
            decimal.values_type(),
            decimal.decimal_dtype(),
            decimal.validity()?,
            &mut SESSION.create_execution_ctx(),
        ))
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i8_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 2 uses i8 backing type
        let decimal_dtype = DecimalDType::new(2, 1);
        let values = DecimalArray::from_iter([10i8, 20, 30, 40], decimal_dtype);

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i16_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 4 uses i16 backing type
        let decimal_dtype = DecimalDType::new(4, 2);
        let values = DecimalArray::from_iter([1000i16, 2000, 3000, 4000], decimal_dtype);

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i32_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 9 uses i32 backing type
        let decimal_dtype = DecimalDType::new(9, 4);
        let values = DecimalArray::from_iter([100000i32, 200000, 300000, 400000], decimal_dtype);

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i64_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 18 uses i64 backing type
        let decimal_dtype = DecimalDType::new(18, 6);
        let values = DecimalArray::from_iter(
            [1000000000i64, 2000000000, 3000000000, 4000000000],
            decimal_dtype,
        );

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i128_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 38 uses i128 backing type
        let decimal_dtype = DecimalDType::new(38, 10);
        let values = DecimalArray::from_iter(
            [
                10000000000000000000i128,
                20000000000000000000,
                30000000000000000000,
                40000000000000000000,
            ],
            decimal_dtype,
        );

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    /// Helper to copy a CUDA VarBinViewArray result to host memory.
    async fn cuda_varbinview_to_host(
        vbv: VarBinViewArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<VarBinViewArray> {
        Ok(Canonical::VarBinView(vbv)
            .into_host(ctx)
            .await?
            .into_varbinview())
    }

    #[crate::test]
    async fn test_cuda_dict_string_values_u8_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let values = VarBinViewArray::from_iter_str(["cat", "dog", "bird", "fish"]);
        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_values_u16_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let values = VarBinViewArray::from_iter_str(["alpha", "beta", "gamma", "delta", "epsilon"]);
        let codes: Vec<u16> = vec![4, 3, 2, 1, 0, 0, 1, 2, 3, 4];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_max_inlined_12_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Exactly 12 bytes — the maximum inlined BinaryView size
        let values =
            VarBinViewArray::from_iter_str(["abcdefghijkl", "123456789012", "xxxxyyyyzzzz"]);
        let codes: Vec<u8> = vec![0, 1, 2, 2, 1, 0, 0, 2];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_outlined_views() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // 13+ bytes — outlined BinaryViews that reference data buffers
        let values = VarBinViewArray::from_iter_str([
            "short",
            "this_is_a_longer_string_that_is_outlined",
            "another_outlined_string_value",
        ]);
        let codes: Vec<u8> = vec![0, 1, 2, 1, 0, 2, 1];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_empty_strings() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let values = VarBinViewArray::from_iter_str(["", "a", ""]);
        let codes: Vec<u8> = vec![0, 1, 2, 0, 1, 2];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_values_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let values = VarBinViewArray::from_iter_nullable_str([Some("hello"), None, Some("world")]);

        let codes: Vec<u8> = vec![0, 1, 2, 0, 1, 2];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_outlined_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Mix of inlined, outlined, and null dictionary values
        let values = VarBinViewArray::from_iter_nullable_str([
            Some("short"),
            None,
            Some("a_very_long_outlined_string_value_here"),
            Some("another_long_outlined_string"),
        ]);

        // Codes referencing all value indices including the null
        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 2, 1, 3];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_varbinview();
        let cuda_result = cuda_varbinview_to_host(cuda_result, cuda_ctx.execution_ctx()).await?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_i256_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Precision 76 uses i256 backing type
        let decimal_dtype = DecimalDType::new(76, 20);
        let values = DecimalArray::from_iter(
            [
                i256::from_i128(10000000000000000000i128),
                i256::from_i128(20000000000000000000i128),
                i256::from_i128(30000000000000000000i128),
                i256::from_i128(40000000000000000000i128),
            ],
            decimal_dtype,
        );

        let codes: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3, 2, 2, 1, 0];
        let codes_array = PrimitiveArray::new(Buffer::from(codes), NonNullable);

        let dict_array = DictArray::try_new(codes_array.into_array(), values.into_array())
            .vortex_expect("failed to create Dict array");

        let cuda_result = DictExecutor
            .execute(dict_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_decimal();
        let cuda_result = cuda_decimal_to_host(cuda_result)?;

        assert_arrays_eq!(cuda_result.into_array(), dict_array, &mut ctx);
        Ok(())
    }

    /// Codes under null positions may hold any value. Returns those codes together with the same
    /// codes with `sane` in every null position, whose CPU decode is the expected GPU result.
    fn garbage_under_nulls<T: NativePType>(
        codes: Vec<T>,
        valid: &[bool],
        sane: T,
    ) -> (PrimitiveArray, PrimitiveArray) {
        let validity: Validity = valid.iter().copied().collect();
        let sane_codes: Vec<T> = codes
            .iter()
            .zip(valid)
            .map(|(&code, &valid)| if valid { code } else { sane })
            .collect();
        (
            PrimitiveArray::new(Buffer::from(codes), validity.clone()),
            PrimitiveArray::new(Buffer::from(sane_codes), validity),
        )
    }

    async fn gpu_dict_to_host(
        dict: DictArray,
        cuda_ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let canonical = DictExecutor.execute(dict.into_array(), cuda_ctx).await?;
        Ok(canonical
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array())
    }

    async fn assert_gpu_matches(
        codes: PrimitiveArray,
        sane: PrimitiveArray,
        values: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");
        let dict = DictArray::try_new(codes.into_array(), values.clone())?;
        let expected = DictArray::try_new(sane.into_array(), values)?;
        let actual = gpu_dict_to_host(dict, &mut cuda_ctx).await?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_out_of_range_codes_under_nulls() -> VortexResult<()> {
        let values =
            VarBinViewArray::from_iter_str(["a", "bb", "a string longer than twelve bytes"]);
        // `u32::MAX` points 64 GiB past the views, so an unchecked gather faults.
        let (codes, sane) = garbage_under_nulls(
            vec![0u32, 200, 2, u32::MAX, 1],
            &[true, false, true, false, true],
            0,
        );
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_primitive_far_out_of_range_codes_under_nulls() -> VortexResult<()> {
        // These codes point gigabytes past the dictionary, so an unchecked gather faults.
        let values = PrimitiveArray::new(Buffer::from(vec![10i64, 20, 30]), NonNullable);
        let (codes, sane) = garbage_under_nulls(
            vec![0u32, u32::MAX, 2, 0x8000_0000, 1],
            &[true, false, true, false, true],
            0,
        );
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_decimal_out_of_range_codes_under_nulls() -> VortexResult<()> {
        let values = DecimalArray::from_iter([1i128, 2, 3], DecimalDType::new(38, 0));
        let (codes, sane) = garbage_under_nulls(vec![1u32, u32::MAX, 2], &[true, false, true], 0);
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_bool_out_of_range_codes_under_nulls() -> VortexResult<()> {
        let values = BoolArray::from_iter([true, false, true]);
        let (codes, sane) = garbage_under_nulls(
            vec![2u64, u64::MAX, 0, 1_000_000, 1, 9, 2, 0, 1],
            &[true, false, true, false, true, false, true, true, true],
            0,
        );
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    /// The shape the `compress_gpu` fuzzer found: a one-value dictionary whose null code is
    /// 3,960,089,894. An unchecked gather reads about 4 GB past the dictionary and fails with
    /// `CUDA_ERROR_ILLEGAL_ADDRESS`.
    #[crate::test]
    async fn test_cuda_dict_fuzz_garbage_null_code() -> VortexResult<()> {
        let values = PrimitiveArray::new(Buffer::from(vec![0u8]), NonNullable);
        let (codes, sane) = garbage_under_nulls(vec![0u32, 3_960_089_894], &[true, false], 0);
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_all_null_codes() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_str(["x", "a string longer than twelve bytes"]);
        let (codes, sane) =
            garbage_under_nulls(vec![5_000u16, 7, u16::MAX], &[false, false, false], 0);
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_string_codes_sliced_across_block_boundaries() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_str(
            (0..50).map(|i| format!("value-{i}-{}", "x".repeat(i % 20))),
        );
        let len = 3_000u16;
        let valid: Vec<bool> = (0..len).map(|i| i % 11 != 0).collect();
        let raw: Vec<u16> = (0..len)
            .map(|i| {
                if valid[usize::from(i)] {
                    (i * 7) % 50
                } else {
                    60_000
                }
            })
            .collect();
        let (codes, sane) = garbage_under_nulls(raw, &valid, 0);
        for range in [0..1023, 1023..1025, 1000..2049, 2047..2048, 1024..3000] {
            let mut ctx = SESSION.create_execution_ctx();
            let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
                .vortex_expect("failed to create execution context");
            let sliced = codes.clone().into_array().slice(range.clone())?;
            let sliced_sane = sane.clone().into_array().slice(range.clone())?;
            let dict = DictArray::try_new(sliced, values.clone().into_array())?;
            let expected = DictArray::try_new(sliced_sane, values.clone().into_array())?;
            let actual = gpu_dict_to_host(dict, &mut cuda_ctx).await?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_u16_codes_full_range() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_str((0..65_536u32).map(|i| format!("v{i:05}")));
        let codes = PrimitiveArray::new(
            Buffer::from(vec![0u16, u16::MAX, 32_768, 1, u16::MAX - 1]),
            NonNullable,
        );
        assert_gpu_matches(codes.clone(), codes, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_string_u32_codes_beyond_u16() -> VortexResult<()> {
        let values =
            VarBinViewArray::from_iter_str((0..70_000u32).map(|i| format!("dictionary-entry-{i}")));
        let codes = PrimitiveArray::new(
            Buffer::from(vec![0u32, 69_999, 65_536, 12_345]),
            NonNullable,
        );
        assert_gpu_matches(codes.clone(), codes, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_string_inline_boundary_and_long_values() -> VortexResult<()> {
        let long = "z".repeat(4_097);
        let values =
            VarBinViewArray::from_iter_str(["", "twelve-bytes", "thirteen-byte", long.as_str()]);
        let codes = PrimitiveArray::new(Buffer::from(vec![3u8, 0, 1, 2, 3, 2, 1, 0]), NonNullable);
        assert_gpu_matches(codes.clone(), codes, values.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_dict_binary_non_utf8_values() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_nullable_bin([
            Some(vec![0xffu8, 0xfe, 0x00]),
            Some(vec![0x80]),
            Some(vec![]),
            None,
            Some(vec![0xc3; 20]),
        ]);
        let (codes, sane) = garbage_under_nulls(
            vec![0u8, 1, 2, 3, 4, 77, 4, 0],
            &[true, true, true, true, true, false, true, true],
            0,
        );
        assert_gpu_matches(codes, sane, values.into_array()).await
    }

    /// Moves the codes' buffer to the device, as a file scan leaves it.
    async fn codes_on_device(
        codes: PrimitiveArray,
        cuda_ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<PrimitiveArray> {
        let handle = cuda_ctx.ensure_on_device(codes.buffer_handle().clone())?;
        Ok(PrimitiveArray::from_buffer_handle(
            handle,
            codes.ptype(),
            codes.validity()?,
        ))
    }

    /// Decodes with device-resident codes, as a file scan leaves them, and copies the result back
    /// to the host.
    async fn assert_gpu_matches_with_device_codes(
        codes: PrimitiveArray,
        sane: PrimitiveArray,
        values: ArrayRef,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");
        let device_codes = codes_on_device(codes, &mut cuda_ctx).await?;
        let dict = DictArray::try_new(device_codes.into_array(), values.clone())?;
        let expected = DictArray::try_new(sane.into_array(), values)?;
        let actual = gpu_dict_to_host(dict, &mut cuda_ctx).await?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_dict_string_nullable_values_and_codes_device_codes() -> VortexResult<()> {
        let values = VarBinViewArray::from_iter_nullable_str([Some("x"), None, Some("zz")]);
        let (codes, sane) = garbage_under_nulls(
            vec![0u16, 9_999, 2, 1, u16::MAX, 0],
            &[true, false, true, true, false, true],
            0,
        );
        assert_gpu_matches_with_device_codes(codes, sane, values.into_array()).await
    }
}
