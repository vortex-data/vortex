// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_native_ptype;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::NativePType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArray;
use vortex::encodings::runend::RunEndArrayExt;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::scalar::Scalar;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;

/// CUDA executor for run-end encoded arrays.
#[derive(Debug)]
pub(crate) struct RunEndExecutor;

impl RunEndExecutor {
    fn try_specialize(array: ArrayRef) -> Option<RunEndArray> {
        array.try_downcast::<RunEnd>().ok()
    }
}

#[async_trait]
impl CudaExecute for RunEndExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array =
            Self::try_specialize(array).ok_or_else(|| vortex_err!("Expected RunEndArray"))?;

        if matches!(array.dtype(), DType::Bool(Nullability::NonNullable)) {
            return decode_runend_bool(array, ctx).await;
        }
        if !array.dtype().is_primitive() {
            vortex_bail!("RunEndExecutor only supports primitive or non-nullable bool types")
        }

        let offset = array.offset();
        let output_len = array.len();
        let ends = array.ends().clone();
        let values = array.values().clone();

        let values_ptype = PType::try_from(values.dtype())?;
        let ends_ptype = PType::try_from(ends.dtype())?;

        if output_len == 0 {
            let nullability = values.dtype().nullability();
            return Ok(Canonical::Primitive(match_each_native_ptype!(
                values_ptype,
                |V| { PrimitiveArray::empty::<V>(nullability) }
            )));
        }

        if values.validity()?.definitely_all_null() {
            return ConstantArray::new(Scalar::null(values.dtype().clone()), output_len)
                .into_array()
                .execute::<Canonical>(ctx.execution_ctx());
        }

        let ends = ends.execute_cuda(ctx).await?.into_primitive();
        let values = values.execute_cuda(ctx).await?.into_primitive();

        match_each_native_ptype!(values_ptype, |V| {
            match_each_unsigned_integer_ptype!(ends_ptype, |E| {
                decode_runend_typed::<V, E>(ends, values, offset, output_len, ctx).await
            })
        })
    }
}

/// Decode the non-nullable boolean RunEnd arrays used as fused numeric validity.
async fn decode_runend_bool(
    array: RunEndArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let output_len = array.len();
    if output_len == 0 {
        return Ok(Canonical::empty(array.dtype()));
    }
    let ends = array
        .ends()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let values = array.values().clone().execute_cuda(ctx).await?.into_bool();
    let num_runs = ends.len();
    vortex_ensure!(num_runs > 0, "run-end array must have at least one run");
    let ends_ptype = ends.ptype();
    let values_len = values.len();
    let BoolDataParts { bits, meta } = values.into_data().into_parts(values_len);
    let ends_device = ctx.ensure_on_device(ends.into_data_parts().buffer)?;
    let values_device = ctx.ensure_on_device(bits)?;
    let output_bytes = output_len.div_ceil(8);
    let mut output = ctx.stream().device_alloc_bitmap(output_bytes)?;
    let values_view = values_device.cuda_view::<u8>()?;
    let num_runs_u64 = num_runs as u64;
    let values_bit_offset = meta.offset() as u64;
    let offset_u64 = array.offset() as u64;
    let output_len_u64 = output_len as u64;
    let ends_suffix = ends_ptype.to_string();
    let function = ctx.load_function_with_suffixes("runend", &["bool", &ends_suffix])?;
    match_each_unsigned_integer_ptype!(ends_ptype, |E| {
        let ends_view = ends_device.cuda_view::<E>()?;
        ctx.launch_kernel(&function, output_bytes, |args| {
            args.arg(&ends_view)
                .arg(&num_runs_u64)
                .arg(&values_view)
                .arg(&values_bit_offset)
                .arg(&offset_u64)
                .arg(&output_len_u64)
                .arg(&mut output);
        })?;
    });
    let bits = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new_with_zeroed_tail(
        output,
        output_bytes,
    )?))
    .slice(0..output_bytes);
    Ok(Canonical::Bool(BoolArray::new_handle(
        bits,
        0,
        output_len,
        Validity::NonNullable,
    )))
}

async fn decode_runend_typed<V: DeviceRepr + NativePType, E: DeviceRepr + NativePType>(
    ends: PrimitiveArray,
    values: PrimitiveArray,
    offset: usize,
    output_len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let num_runs = ends.len();
    vortex_ensure!(num_runs > 0, "run-end array must have at least one run");
    vortex_ensure!(
        output_len > 0,
        "run-end output length must be greater than zero"
    );

    let PrimitiveDataParts {
        ptype: value_ptype,
        buffer: values_buffer,
        validity: values_validity,
        ..
    } = values.into_data_parts();

    let PrimitiveDataParts {
        buffer: ends_buffer,
        ..
    } = ends.into_data_parts();

    // Set up device buffers.
    let ends_device = ctx.ensure_on_device(ends_buffer)?;
    let values_device = ctx.ensure_on_device(values_buffer)?;

    let mut output_slice = ctx.device_alloc::<V>(output_len)?;

    let ends_view = ends_device.cuda_view::<E>()?;
    let values_view = values_device.cuda_view::<V>()?;

    // Load kernel function
    let cuda_function = ctx.load_function("runend", &[value_ptype, E::PTYPE])?;

    let num_runs_u64 = num_runs as u64;
    let offset_u64 = offset as u64;
    let output_len_u64 = output_len as u64;
    ctx.launch_kernel(&cuda_function, output_len, |args| {
        args.arg(&ends_view)
            .arg(&num_runs_u64)
            .arg(&values_view)
            .arg(&offset_u64)
            .arg(&output_len_u64)
            .arg(&mut output_slice);
    })?;

    let output_validity = match values_validity {
        Validity::NonNullable => Validity::NonNullable,
        Validity::AllValid => Validity::AllValid,
        Validity::AllInvalid => {
            unreachable!("AllInvalid should be handled by RunEndExecutor::execute")
        }
        Validity::Array(validity) => {
            // Expand the per-run validity bitmap through the same run mapping as the values.
            let validity_bools = validity.execute_cuda(ctx).await?.into_bool();
            let validity_len = validity_bools.len();
            let BoolDataParts {
                bits: validity_bits,
                meta: validity_meta,
            } = validity_bools.into_data().into_parts(validity_len);
            let validity_device = ctx.ensure_on_device(validity_bits)?;
            let validity_view = validity_device.cuda_view::<u8>()?;

            // Each thread owns a whole output byte, so threads never race on bits in one byte.
            let output_bytes = output_len.div_ceil(8);
            let mut validity_out = ctx.stream().device_alloc_bitmap(output_bytes)?;
            let validity_offset_u64 = validity_meta.offset() as u64;

            let ends_ptype = E::PTYPE.to_string();
            let validity_function =
                ctx.load_function_with_suffixes("runend", &["bool", &ends_ptype])?;
            ctx.launch_kernel(&validity_function, output_bytes, |args| {
                args.arg(&ends_view)
                    .arg(&num_runs_u64)
                    .arg(&validity_view)
                    .arg(&validity_offset_u64)
                    .arg(&offset_u64)
                    .arg(&output_len_u64)
                    .arg(&mut validity_out);
            })?;

            let validity_buffer = BufferHandle::new_device(Arc::new(
                CudaDeviceBuffer::new_with_zeroed_tail(validity_out, output_bytes)?,
            ))
            .slice(0..output_bytes);
            Validity::Array(
                BoolArray::new_handle(validity_buffer, 0, output_len, Validity::NonNullable)
                    .into_array(),
            )
        }
    };

    let output_device = CudaDeviceBuffer::new(output_slice)?;
    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        BufferHandle::new_device(Arc::new(output_device)),
        value_ptype,
        output_validity,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::buffer::Buffer;
    use vortex::encodings::runend::RunEnd;
    use vortex::encodings::runend::RunEndArray;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::session::VortexSession;
    use vortex_array::ExecutionCtx;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::arrow::DeviceArrayExt;
    use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
    use crate::device_buffer::test_support::cuda_address;
    use crate::device_buffer::test_support::cuda_backing_allocation;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn make_runend_array<V, E>(ends: Vec<E>, values: Vec<V>, ctx: &mut ExecutionCtx) -> RunEndArray
    where
        V: NativePType,
        E: NativePType,
    {
        let ends_array =
            PrimitiveArray::new(Buffer::from(ends), Validity::NonNullable).into_array();
        let values_array =
            PrimitiveArray::new(Buffer::from(values), Validity::NonNullable).into_array();
        RunEnd::new(ends_array, values_array, ctx)
    }

    type RunEndBuilder = fn(&mut ExecutionCtx) -> RunEndArray;

    #[rstest]
    #[case::u32_ends_u8_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![3u32, 6, 10], vec![10u8, 20, 30], ctx))]
    #[case::u32_ends_u32_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![2u32, 5, 10], vec![1u32, 2, 3], ctx))]
    #[case::u32_ends_f64_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![2u32, 5, 8], vec![1.5f64, 2.5, 3.5], ctx))]
    #[case::u8_ends_i32_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![2u8, 5, 10], vec![1i32, 2, 3], ctx))]
    #[case::u32_ends_i32_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![2u32, 5, 10], vec![1i32, 2, 3], ctx))]
    #[case::u64_ends_i32_values(|ctx: &mut ExecutionCtx| make_runend_array(vec![2u64, 5, 10], vec![1i32, 2, 3], ctx))]
    #[crate::test]
    async fn test_cuda_runend_types(#[case] build: RunEndBuilder) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let runend_array = build(cuda_ctx.execution_ctx());
        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_runend_large_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let num_runs = 41;
        let run_length = 50;
        let total_len = num_runs * run_length;

        let ends: Vec<u64> = (1..=num_runs).map(|i| (i * run_length) as u64).collect();
        let values: Vec<i32> = (0..num_runs).map(|i| i32::try_from(i).unwrap()).collect();

        let runend_array = make_runend_array(ends, values, cuda_ctx.execution_ctx());
        assert_eq!(runend_array.len(), total_len);

        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_runend_single_run() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let runend_array = make_runend_array(vec![100u32], vec![42i32], cuda_ctx.execution_ctx());

        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_runend_many_small_runs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Create an array where each run has length 1.
        let num_elements = 2050;
        let ends: Vec<u32> = (1..=num_elements).collect();
        let values: Vec<i32> = (0..num_elements as i32).collect();

        let runend_array = make_runend_array(ends, values, cuda_ctx.execution_ctx());

        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_runend_nullable_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Build a RunEnd array whose values have Validity::Array (some nulls).
        let ends_array =
            PrimitiveArray::new(Buffer::from(vec![3u32, 6, 10]), Validity::NonNullable)
                .into_array();
        let validity =
            Validity::Array(BoolArray::from_iter([true, false, true].into_iter()).into_array());
        let values_array =
            PrimitiveArray::new(Buffer::from(vec![10i32, 0, 30]), validity).into_array();
        let runend_array = RunEnd::new(ends_array, values_array, cuda_ctx.execution_ctx());

        // The GPU expands the per-run validity bitmap through the run mapping.
        // Call the executor directly: `execute_cuda` would silently fall back to CPU for a
        // host-resident array, hiding a GPU failure.
        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }

    /// Validity expansion packs bits a byte at a time, so exercise a run layout whose runs
    /// straddle output byte boundaries.
    #[crate::test]
    async fn test_cuda_runend_nullable_values_across_byte_boundaries() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let num_runs = 301;
        let ends: Vec<u32> = (1..=num_runs).map(|run| run * 3).collect();
        let values: Vec<i32> = (0..num_runs as i32).collect();
        let validity = Validity::Array(
            BoolArray::from_iter((0..num_runs).map(|run| run % 3 != 0)).into_array(),
        );

        let ends_array =
            PrimitiveArray::new(Buffer::from(ends), Validity::NonNullable).into_array();
        let values_array = PrimitiveArray::new(Buffer::from(values), validity).into_array();
        let runend_array = RunEnd::new(ends_array, values_array, cuda_ctx.execution_ctx());

        // Call the executor directly: `execute_cuda` would silently fall back to CPU for a
        // host-resident array, hiding a GPU failure.
        let gpu_result = RunEndExecutor
            .execute(runend_array.clone().into_array(), &mut cuda_ctx)
            .await?;
        let Validity::Array(validity) = gpu_result.clone().into_primitive().validity()? else {
            vortex_bail!("expected expanded validity bitmap");
        };
        let bits = &validity.buffer_handles()[0];
        let logical_bytes = runend_array.len().div_ceil(8);
        let padded_bytes = logical_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
        assert_eq!(bits.len(), logical_bytes);

        assert!(bits.has_zeroed_tail_padding(logical_bytes, padded_bytes)?);
        let backing = cuda_backing_allocation(bits)?;
        assert_eq!(backing.len(), padded_bytes);
        let bytes = backing.try_to_host()?.await?;
        assert!(bytes[logical_bytes..].iter().all(|byte| *byte == 0));

        let bits_ptr = cuda_address(bits)?;
        let mut exported = gpu_result
            .clone()
            .into_array()
            .export_device_array(&mut cuda_ctx)
            .await?;
        // SAFETY: The live primitive export has a host-resident buffer table with validity at index 0.
        let exported_bits_ptr = unsafe { *exported.array.buffers } as u64;
        let release = exported
            .array
            .release
            .vortex_expect("missing Arrow release callback");
        // SAFETY: This is the sole release of the successfully exported array.
        unsafe { release(&raw mut exported.array) };
        assert_eq!(exported_bits_ptr, bits_ptr);

        let gpu_result = gpu_result
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(runend_array, gpu_result, &mut ctx);

        Ok(())
    }
}
