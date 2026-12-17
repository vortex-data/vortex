// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_integer_ptype;
use vortex::array::match_each_native_simd_ptype;
use vortex::dtype::NativePType;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArray;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fastlanes::FoRReferences;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::PushKernelArg;
use vortex_error::vortex_bail;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::device_buffer::with_cuda_view_mut;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::kernel::encodings::bitpacked::decode_bitpacked;

/// CUDA decoder for frame-of-reference.
#[derive(Debug)]
pub(crate) struct FoRExecutor;

impl FoRExecutor {
    fn try_specialize(array: ArrayRef) -> Option<FoRArray> {
        array.try_downcast::<FoR>().ok()
    }
}

#[async_trait]
impl CudaExecute for FoRExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let array = Self::try_specialize(array).ok_or_else(|| vortex_err!("Expected FoRArray"))?;

        // Per-chunk references have no CUDA kernel yet, so decode them on the CPU.
        // TODO(mk): implement CUDA FoR decoding for blocked references.
        let FoRReferences::Global(reference) = array.references() else {
            vortex_bail!("CUDA FoR decoding requires a global reference")
        };
        let reference = reference.clone();

        // Fuse FOR + BP => FFOR
        if let Some(bitpacked) = array.encoded().as_opt::<BitPacked>()
            && bitpacked.bit_widths().is_global()
        {
            match_each_integer_ptype!(bitpacked.ptype(bitpacked.dtype()), |P| {
                let reference: P = (&reference).try_into()?;
                return decode_bitpacked(bitpacked.into_owned(), reference, None, ctx).await;
            })
        }

        // Fuse FOR + SLICE + BP => SLICE + FFOR
        if let Some(slice_array) = array.encoded().as_opt::<Slice>()
            && let Some(bitpacked) = slice_array.child().as_opt::<BitPacked>()
            && bitpacked.bit_widths().is_global()
        {
            let slice_range = slice_array.slice_range().clone();
            let unpacked = match_each_integer_ptype!(bitpacked.ptype(bitpacked.dtype()), |P| {
                let reference: P = (&reference).try_into()?;
                decode_bitpacked(bitpacked.into_owned(), reference, None, ctx).await?
            });

            return unpacked
                .into_primitive()
                .into_array()
                .slice(slice_range)?
                .execute::<Canonical>(ctx.execution_ctx());
        }

        match_each_native_simd_ptype!(array.ptype(), |P| { decode_for::<P>(array, ctx).await })
    }
}

#[instrument(skip_all)]
async fn decode_for<P>(array: FoRArray, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical>
where
    P: NativePType + DeviceRepr + Send + Sync + 'static,
{
    let array_len = array.encoded().len();
    vortex_ensure!(array_len > 0, "FoR encoded array must not be empty");

    let FoRReferences::Global(reference) = array.references() else {
        vortex_bail!("CUDA FoR decoding requires a global reference")
    };
    let reference: P = reference
        .as_primitive()
        .as_::<P>()
        .vortex_expect("Cannot have a null reference");

    // Execute child and copy to device
    let canonical = array.encoded().clone().execute_cuda(ctx).await?;
    let primitive = canonical.into_primitive();
    let PrimitiveDataParts {
        buffer, validity, ..
    } = primitive.into_data_parts();

    let mut device_buffer = ctx.ensure_on_device(buffer)?;
    let array_len_u64 = array_len as u64;

    let cuda_function = ctx.load_function("for", &[P::PTYPE])?;
    let (next, launch) = with_cuda_view_mut::<P, _>(device_buffer, |view| {
        ctx.launch_kernel(&cuda_function, array_len, |args| {
            args.arg(view).arg(&reference).arg(&array_len_u64);
        })
    })?;
    device_buffer = next;
    if let Some(launch) = launch {
        launch?;
        return Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
            device_buffer,
            P::PTYPE,
            validity,
        )));
    }

    // Preserve aliased inputs by using the out-of-place kernel only when unique mutable access is
    // unavailable.
    let input_view = device_buffer.cuda_view::<P>()?;
    let mut output = ctx.device_alloc::<P>(array_len)?;
    let ptype_suffix = P::PTYPE.to_string();
    let cuda_function =
        ctx.load_function_with_suffixes("for", &["in", "out", ptype_suffix.as_str()])?;
    ctx.launch_kernel(&cuda_function, array_len, |args| {
        args.arg(&input_view)
            .arg(&mut output)
            .arg(&reference)
            .arg(&array_len_u64);
    })?;

    let output = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output)?));
    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        output,
        P::PTYPE,
        validity,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::dtype::NativePType;
    use vortex::dtype::PType;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::BitPackedArrayExt;
    use vortex::encodings::fastlanes::FoR;
    use vortex::encodings::fastlanes::FoRArray;
    use vortex::error::VortexExpect;
    use vortex::scalar::Scalar;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    struct DecodeGate(AtomicBool);

    unsafe extern "C" fn wait_decode_gate(opaque: *mut std::ffi::c_void) {
        // SAFETY: this callback consumes the single Arc transferred at installation.
        let gate = unsafe { Arc::from_raw(opaque.cast::<DecodeGate>()) };
        while !gate.0.load(Ordering::Acquire) {
            thread::yield_now();
        }
    }

    #[crate::test]
    async fn device_read_slice_decode_survives_cross_stream_drop_and_allocator_churn()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let producer = crate::stream::VortexCudaStream::new(
            ctx.stream()
                .context()
                .new_stream()
                .map_err(|e| vortex_err!("producer stream: {e}"))?,
            None,
        );
        let keepalive: Arc<dyn Send + Sync> = Arc::new(());
        // SAFETY: the callback initializes exactly the allocation's 1024 bytes,
        // uses only its supplied producer stream, and checks its completion.
        let mut handles = unsafe {
            producer.read_device_buffers(vec![(1024, keepalive)], |pointers| {
                let submitted = vortex_cuda_driver::memory::memset_d8_async(
                    pointers[0],
                    7,
                    1024,
                    producer.cu_stream(),
                )
                .map_err(|e| vortex_err!("initialize serialized bytes: {e}"));
                let drained = producer
                    .synchronize()
                    .map_err(|e| vortex_err!("upload drain: {e}"));
                // Drain unconditionally, then report a submission failure first.
                match submitted {
                    Err(error) => Err(error),
                    Ok(()) => drained,
                }
            })
        }?;
        let original = handles
            .pop()
            .ok_or_else(|| vortex_err!("missing device allocation"))?;
        let slice = original.slice(16..1008);
        let alias = slice.clone(); // Force the decoder's out-of-place path.
        let encoded = PrimitiveArray::from_buffer_handle(slice, PType::U8, NonNullable);
        let array = FoR::try_new(encoded.into_array(), 10u8.into())?;
        drop(original);
        drop(handles);
        // Load code before gating so first-use module initialization cannot hide
        // a synchronization in the lifetime exercise.
        ctx.load_function_with_suffixes("for", &["in", "out", "u8"])?;
        let gate = Arc::new(DecodeGate(AtomicBool::new(false)));
        let (release, wait) = mpsc::channel();
        let signal = Arc::clone(&gate);
        let releaser = thread::spawn(move || {
            // Also release after a failed assertion/error, so the subprocess can unwind.
            let _ = wait.recv_timeout(Duration::from_secs(5));
            signal.0.store(true, Ordering::Release);
        });
        let opaque = Arc::into_raw(Arc::clone(&gate)).cast_mut().cast();
        // SAFETY: the callback owns the transferred Arc, never calls CUDA, and
        // an independent host thread releases it on success or test failure.
        let installed = unsafe {
            vortex_cuda_driver::stream::launch_host_function(
                ctx.stream().cu_stream(),
                wait_decode_gate,
                opaque,
            )
        };
        if let Err(error) = installed {
            // SAFETY: installation failed, so no callback will consume this Arc.
            drop(unsafe { Arc::from_raw(opaque.cast::<DecodeGate>()) });
            return Err(vortex_err!("decode gate: {error}"));
        }
        let decoded = FoRExecutor.execute(array.into_array(), &mut ctx).await?;
        drop(alias);
        // The encoded input now has no external handles. Same-sized allocations
        // written on the producer stream must wait for the gated decoder before
        // reusing its input. Enqueue churn without waiting for that dependency.
        let mut churn = Vec::new();
        for _ in 0..32 {
            let mut buffer = producer.device_alloc::<u8>(1024)?;
            producer
                .memset_zeros(&mut buffer)
                .map_err(|e| vortex_err!("churn memset: {e}"))?;
            churn.push(buffer);
        }
        assert!(!gate.0.load(Ordering::Acquire));
        release
            .send(())
            .map_err(|e| vortex_err!("release decoder: {e}"))?;
        releaser
            .join()
            .map_err(|_| vortex_err!("gate releaser panicked"))?;
        producer
            .synchronize()
            .map_err(|e| vortex_err!("churn drain: {e}"))?;
        let actual = decoded.into_host(ctx.execution_ctx()).await?.into_array();
        let expected = PrimitiveArray::new(Buffer::from(vec![17u8; 992]), NonNullable).into_array();
        assert_arrays_eq!(
            actual,
            expected,
            &mut VortexSession::empty().create_execution_ctx()
        );
        drop(churn);
        Ok(())
    }

    fn make_for_array<T: NativePType + Into<Scalar>>(input_data: Vec<T>, reference: T) -> FoRArray {
        FoR::try_new(
            PrimitiveArray::new(Buffer::from(input_data), NonNullable).into_array(),
            reference.into(),
        )
        .unwrap()
    }

    #[rstest]
    #[case::u8(make_for_array((0..2050).map(|i| (i % 246) as u8).collect(), 10u8))]
    #[case::u16(make_for_array((0..2050).map(|i| (i % 2050) as u16).collect(), 1000u16))]
    #[case::u32(make_for_array((0..2050).map(|i| (i % 2050) as u32).collect(), 100000u32))]
    #[case::u64(make_for_array((0..2050).map(|i| (i % 2050) as u64).collect(), 1000000u64))]
    #[crate::test]
    async fn test_cuda_for_decompression(#[case] for_array: FoRArray) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let gpu_result = FoRExecutor
            .execute(for_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(for_array, gpu_result, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_signed_ffor() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let values = (0i8..8i8)
            .cycle()
            .take(1024)
            .collect::<Buffer<_>>()
            .into_array();
        let packed = BitPacked::encode(&values, 3, &mut ctx)
            .unwrap()
            .into_array();
        let for_array = FoR::try_new(packed, (-8i8).into()).unwrap();

        let gpu_result = FoRExecutor
            .execute(for_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await
            .vortex_expect("copying to host failed")
            .into_array();

        assert_arrays_eq!(for_array, gpu_result, &mut ctx);
    }

    /// Patched positions must pick up the frame of reference, exactly like unpacked ones.
    ///
    /// The bit-packed exceptions are stored reference-relative, so a decoder that writes them
    /// straight into the output leaves every patched value short by the reference. A plain
    /// bit-packed array cannot catch that: its reference is zero.
    #[rstest]
    #[case::u32(100_000u32)]
    #[case::u64(1_000_000u64)]
    #[crate::test]
    async fn test_ffor_patched_values_include_reference<T>(#[case] reference: T) -> VortexResult<()>
    where
        T: NativePType + Into<Scalar> + From<u32>,
    {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        // Values that fit in 8 bits, with a handful that do not and so become patches.
        let mut values = (0..2048u32)
            .map(|i| <T as From<u32>>::from(i % 200))
            .collect::<Vec<_>>();
        for index in [7, 1023, 1024, 2047] {
            values[index] = <T as From<u32>>::from(1u32 << 17);
        }

        let values = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        let packed = BitPacked::encode(&values, 8, &mut ctx)?;
        assert!(
            packed.patches().is_some(),
            "test setup expects the exceptions to be stored as patches"
        );
        let for_array = FoR::try_new(packed.into_array(), reference.into())?;

        let gpu_result = FoRExecutor
            .execute(for_array.clone().into_array(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(for_array, gpu_result, &mut ctx);

        Ok(())
    }
}
