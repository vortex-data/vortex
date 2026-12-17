// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Device construction of standard Arrow `i32` offsets.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_integer_ptype;
use vortex::buffer::Buffer;
use vortex::dtype::NativePType;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::executor::CudaExecutionCtx;
use crate::prefix_scan::exclusive_sum_i32;

pub(crate) struct I32Offsets {
    pub(crate) buffer: BufferHandle,
    pub(crate) total: usize,
}

/// One array's string/binary values exceed the Arrow `i32` offset range (in export or FSST
/// decode). The device stream re-exports such a batch as smaller row slices (see
/// `is_i32_offset_overflow`). List overflows are not marked: slicing keeps absolute list offsets,
/// so fewer rows need not fit.
#[derive(Debug)]
struct I32OffsetOverflow(&'static str);

impl fmt::Display for I32OffsetOverflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for I32OffsetOverflow {}

/// An export error whose cause is the Arrow `i32` offset range, so fewer rows can succeed.
pub(crate) fn i32_offset_overflow(message: &'static str) -> VortexError {
    VortexError::external(I32OffsetOverflow(message))
}

/// Whether `error` (through any context or sharing wrappers) is an `i32_offset_overflow`.
pub(crate) fn is_i32_offset_overflow(error: &VortexError) -> bool {
    let mut cause: Option<&(dyn Error + 'static)> = Some(error);
    while let Some(current) = cause {
        if current.is::<I32OffsetOverflow>() {
            return true;
        }
        cause = current.source();
    }
    false
}

/// Build Arrow-compatible offsets from a canonical integer length array.
///
/// Length conversion, prefix sum, and overflow validation stay on the active CUDA stream. Only the
/// final offset and status word are copied to the host because callers need the total to size their
/// output allocation.
pub(crate) async fn i32_offsets_from_lengths(
    lengths: PrimitiveArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<I32Offsets> {
    let len = lengths.len();
    let ptype = lengths.ptype();
    let PrimitiveDataParts { buffer, .. } = lengths.into_data_parts();
    let lengths = ctx.ensure_on_device(buffer)?;

    match_each_integer_ptype!(ptype, |L| {
        i32_offsets_from_lengths_typed::<L>(&lengths, len, ctx).await
    })
}

async fn i32_offsets_from_lengths_typed<L>(
    lengths: &BufferHandle,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<I32Offsets>
where
    L: NativePType + DeviceRepr + Send + Sync + 'static,
{
    let scan_len = len
        .checked_add(1)
        .ok_or_else(|| vortex_err!("Arrow offset count overflow"))?;
    // Read back both words together: [validation status, final offset].
    let mut offset_summary = ctx.device_alloc::<u32>(2)?;
    ctx.stream()
        .memset_zeros(&mut offset_summary)
        .map_err(|err| vortex_err!("Failed to zero Arrow offset status buffer: {err}"))?;
    let lengths_view = lengths.cuda_view::<L>()?;
    let mut scan_input = ctx.device_alloc::<i32>(scan_len)?;
    let ptype = L::PTYPE.to_string();
    let scan_kernel =
        ctx.load_function_with_suffixes("arrow_offsets", &["from", "lengths", &ptype])?;
    let len_u64 = u64::try_from(len)?;

    ctx.launch_kernel(&scan_kernel, scan_len, |args| {
        args.arg(&lengths_view)
            .arg(&mut scan_input)
            .arg(&mut offset_summary)
            .arg(&len_u64);
    })?;

    let offsets = exclusive_sum_i32(&scan_input, ctx)?;
    let [status, total] = read_offset_summary(&offsets, offset_summary, ctx).await?;
    match status {
        0 => {}
        1 => vortex_bail!("cannot build Arrow offsets from a negative length"),
        2 => {
            return Err(i32_offset_overflow(
                "length sum exceeds Arrow i32 offset range",
            ));
        }
        status => vortex_bail!("unexpected Arrow offset status {status}"),
    }

    Ok(I32Offsets {
        buffer: BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(offsets)?)),
        total: usize::try_from(total)?,
    })
}

/// Check every scanned offset for overflow and read back `[status, final_offset]` together.
/// The first word already holds the scan input's status; the total is usable only on success.
pub(super) async fn read_offset_summary(
    offsets: &CudaSlice<i32>,
    mut summary: CudaSlice<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<[u32; 2]> {
    vortex_ensure_eq!(summary.len(), 2);
    vortex_ensure!(!offsets.is_empty(), "missing final Arrow offset");
    let scan_len = u64::try_from(offsets.len())?;
    let kernel = ctx.load_function_with_suffixes("arrow_offsets", &["validate"])?;
    ctx.launch_kernel(&kernel, offsets.len(), |args| {
        args.arg(offsets).arg(&mut summary).arg(&scan_len);
    })?;

    let summary = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(summary)?));
    let summary = Buffer::<u32>::from_byte_buffer(summary.try_to_host()?.await?);
    Ok([summary[0], summary[1]])
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;

    use super::i32_offsets_from_lengths;
    use crate::CudaSession;

    /// Checks that negative lengths and overflowing intermediate offsets are rejected.
    ///
    /// Checking only the final offset would miss the overflow case: the last sum wraps back
    /// to 7, even though an earlier offset wrapped to -2.
    #[rstest]
    #[case::negative_length([1, -1, 2], "cannot build Arrow offsets from a negative length")]
    #[case::intermediate_overflow(
        [i32::MAX, i32::MAX, 9],
        "length sum exceeds Arrow i32 offset range"
    )]
    #[crate::test]
    async fn test_i32_offsets_from_lengths_rejects_invalid_lengths(
        #[case] lengths: [i32; 3],
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let err = i32_offsets_from_lengths(PrimitiveArray::from_iter(lengths), &mut ctx)
            .await
            .err()
            .vortex_expect("invalid lengths must not produce an allocation size");
        assert!(err.to_string().contains(expected_error), "{err}");
        Ok(())
    }
}
