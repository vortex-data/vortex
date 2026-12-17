// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::Constant;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::varbinview::BinaryView;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_decimal_value_type;
use vortex::array::match_each_native_simd_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::NativeDecimalType;
use vortex::dtype::NativePType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaDeviceBuffer;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;

/// Materializes a constant scalar by filling one device buffer.
#[derive(Debug)]
pub(crate) struct ConstantExecutor;

impl ConstantExecutor {
    fn try_specialize(array: ArrayRef) -> Option<ConstantArray> {
        array.try_downcast::<Constant>().ok()
    }
}

#[async_trait]
impl CudaExecute for ConstantExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array =
            Self::try_specialize(array).ok_or_else(|| vortex_err!("Expected ConstantArray"))?;

        let scalar = array.scalar();
        match scalar.dtype() {
            DType::Utf8(_) => {
                let bytes = scalar.as_utf8().value().map(|s| s.inner());
                materialize_constant_bytes(&array, bytes, ctx).await
            }
            DType::Binary(_) => {
                materialize_constant_bytes(&array, scalar.as_binary().value(), ctx).await
            }
            _ if scalar.is_null() => {
                vortex_bail!(
                    "CUDA constant array does not support null values of {}",
                    scalar.dtype()
                );
            }
            DType::Primitive(ptype, nullability) => {
                let validity: Validity = nullability.into();
                match_each_native_simd_ptype!(*ptype, |P| {
                    materialize_constant_primitive::<P>(array, validity, ctx).await
                })
            }
            DType::Decimal(decimal_dtype, nullability) => {
                let decimal_dtype = *decimal_dtype;
                let validity: Validity = nullability.into();
                let values_type = decimal_dtype.canonical_values_type();
                match_each_decimal_value_type!(values_type, |D| {
                    materialize_constant_decimal::<D>(array, decimal_dtype, validity, ctx).await
                })
            }
            dt => vortex_bail!("unsupported CUDA constant dtype: {:?}", dt),
        }
    }
}

async fn materialize_constant_bytes(
    array: &ConstantArray,
    bytes: Option<&ByteBuffer>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    if array.is_empty() {
        return Ok(Canonical::empty(array.dtype()));
    }
    let validity = if bytes.is_some() {
        array.dtype().nullability().into()
    } else {
        Validity::AllInvalid
    };
    let bytes = bytes.cloned().unwrap_or_default();
    u32::try_from(bytes.len())?;
    let view = BinaryView::make_view(&bytes, 0, 0);
    let buffers = if view.is_inlined() {
        Arc::from([])
    } else {
        Arc::from([ctx.ensure_on_device(BufferHandle::new_host(bytes))?])
    };

    let mut views = ctx.device_alloc::<i128>(array.len())?;
    let fill = ctx.load_function_with_suffixes("constant_numeric", &["i128"])?;
    let bits = view.as_u128();
    let len = u64::try_from(array.len())?;
    ctx.launch_kernel(&fill, array.len(), |args| {
        args.arg(&mut views).arg(&bits).arg(&len);
    })?;
    Ok(Canonical::VarBinView(VarBinViewArray::new_handle(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(views))),
        buffers,
        array.dtype().clone(),
        validity,
    )))
}

async fn materialize_constant_primitive<P>(
    array: ConstantArray,
    validity: Validity,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical>
where
    P: NativePType + DeviceRepr + Send + Sync + 'static,
{
    let array_len = array.len();
    if array_len == 0 {
        return Ok(Canonical::Primitive(PrimitiveArray::empty::<P>(
            validity.nullability(),
        )));
    }

    // Extract the scalar value
    let value: P = array
        .scalar()
        .as_primitive()
        .typed_value::<P>()
        .ok_or_else(|| vortex_err!("Expected non-null primitive scalar value"))?;

    // Allocate output buffer on device
    let mut output_buffer = ctx.device_alloc::<P>(array_len)?;
    let array_len_u64 = array_len as u64;

    // Load kernel function
    let kernel_ptypes = [P::PTYPE];
    let cuda_function = ctx.load_function("constant_numeric", &kernel_ptypes)?;

    ctx.launch_kernel(&cuda_function, array_len, |args| {
        args.arg(&mut output_buffer);
        args.arg(&value);
        args.arg(&array_len_u64);
    })?;

    // Wrap the CudaSlice in a CudaDeviceBuffer and then BufferHandle
    let device_buffer = CudaDeviceBuffer::new(output_buffer)?;
    let buffer_handle = BufferHandle::new_device(Arc::new(device_buffer));

    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        buffer_handle,
        P::PTYPE,
        validity,
    )))
}

async fn materialize_constant_decimal<D>(
    array: ConstantArray,
    decimal_dtype: DecimalDType,
    validity: Validity,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical>
where
    D: NativeDecimalType + DeviceRepr + Send + Sync + 'static,
{
    use vortex::buffer::Buffer;

    let array_len = array.len();
    if array_len == 0 {
        return Ok(Canonical::Decimal(DecimalArray::new(
            Buffer::<D>::empty(),
            decimal_dtype,
            validity,
            ctx.execution_ctx(),
        )));
    }

    // Extract the decimal scalar value
    let decimal_scalar = array.scalar().as_decimal();
    let decimal_value = decimal_scalar
        .decimal_value()
        .ok_or_else(|| vortex_err!("Expected non-null decimal scalar value"))?;

    // Cast the decimal value to the native type
    let value: D = decimal_value
        .cast::<D>()
        .ok_or_else(|| vortex_err!("Failed to cast decimal value to native type"))?;

    // Allocate output buffer on device
    let mut output_buffer = ctx.device_alloc::<D>(array_len)?;
    let array_len_u64 = array_len as u64;

    // Load kernel function
    let cuda_function =
        ctx.load_function_with_suffixes("constant_numeric", &[&D::DECIMAL_TYPE.to_string()])?;

    ctx.launch_kernel(&cuda_function, array_len, |args| {
        args.arg(&mut output_buffer);
        args.arg(&value);
        args.arg(&array_len_u64);
    })?;

    // Wrap the CudaSlice in a CudaDeviceBuffer and then BufferHandle
    let device_buffer = CudaDeviceBuffer::new(output_buffer)?;
    let buffer_handle = BufferHandle::new_device(Arc::new(device_buffer));

    Ok(Canonical::Decimal(
        DecimalArray::try_new_handle_from_trusted_values(
            buffer_handle,
            D::DECIMAL_TYPE,
            decimal_dtype,
            validity,
        )?,
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::assert_arrays_eq;
    use vortex::dtype::NativePType;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::scalar::Scalar;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn make_constant_array<T: NativePType + Into<Scalar>>(value: T, len: usize) -> ConstantArray {
        ConstantArray::new(value, len)
    }

    #[rstest]
    #[case::u8(
        make_constant_array(42u8, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(42u8, 2050))
    )]
    #[case::u16(
        make_constant_array(1234u16, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(1234u16, 2050))
    )]
    #[case::u32(
        make_constant_array(100000u32, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(100000u32, 2050))
    )]
    #[case::u64(
        make_constant_array(1000000u64, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(1000000u64, 2050))
    )]
    #[case::i8(make_constant_array(-42i8, 2050), PrimitiveArray::from_iter(std::iter::repeat_n(-42i8, 2050)))]
    #[case::i16(make_constant_array(-1234i16, 2050), PrimitiveArray::from_iter(std::iter::repeat_n(-1234i16, 2050)))]
    #[case::i32(make_constant_array(-100000i32, 2050), PrimitiveArray::from_iter(std::iter::repeat_n(-100000i32, 2050)))]
    #[case::i64(make_constant_array(-1000000i64, 2050), PrimitiveArray::from_iter(std::iter::repeat_n(-1000000i64, 2050)))]
    #[case::f32(
        make_constant_array(1.23f32, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(1.23f32, 2050))
    )]
    #[case::f64(
        make_constant_array(4.56789f64, 2050),
        PrimitiveArray::from_iter(std::iter::repeat_n(4.56789f64, 2050))
    )]
    #[crate::test]
    async fn test_cuda_constant_materialization(
        #[case] constant_array: ConstantArray,
        #[case] expected: PrimitiveArray,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let gpu_result = ConstantExecutor
            .execute(constant_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU materialization failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(gpu_result, expected, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_constant_bytes() -> VortexResult<()> {
        use vortex::dtype::Nullability::NonNullable;
        use vortex::dtype::Nullability::Nullable;
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        for (scalar, rows, heaps) in [
            (Scalar::utf8("R", NonNullable), 2050, 0),
            (Scalar::utf8("a longer UTF-8 value é", Nullable), 31, 1),
            (
                Scalar::binary(ByteBuffer::from(vec![0xff; 13]), NonNullable),
                5,
                1,
            ),
            (Scalar::null(DType::Utf8(Nullable)), 7, 0),
            (Scalar::utf8("", Nullable), 11, 0),
            (Scalar::utf8("no rows to allocate", NonNullable), 0, 0),
        ] {
            let constant = ConstantArray::new(scalar, rows);
            let result = ConstantExecutor
                .execute(constant.clone().into_array(), &mut ctx)
                .await?;
            if rows != 0 {
                let Canonical::VarBinView(views) = &result else {
                    panic!("expected binary views")
                };
                assert!(views.views_handle().is_on_device());
                assert_eq!(views.data_buffers().len(), heaps);
                assert!(views.data_buffers().iter().all(BufferHandle::is_on_device));
            }
            let host = result.into_host(ctx.execution_ctx()).await?.into_array();
            assert_arrays_eq!(constant, host, ctx.execution_ctx());
        }
        Ok(())
    }

    #[crate::test]
    async fn test_cuda_constant_empty_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let constant_array = ConstantArray::new(42i32, 0);
        let gpu_result = ConstantExecutor
            .execute(constant_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU materialization failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(constant_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_cuda_constant_small_array() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Test with array smaller than one block (< 2048 elements)
        let constant_array = ConstantArray::new(99i32, 100);
        let gpu_result = ConstantExecutor
            .execute(constant_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU materialization failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(constant_array, gpu_result, &mut ctx);

        Ok(())
    }
}
