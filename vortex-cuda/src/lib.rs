// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA support for Vortex arrays.

use tracing::info;
use vortex_cuda_driver::CudaContext;

mod allocation_error;
pub mod arrow;
mod completion;
mod encoded_filter;
pub mod fused_filter;
mod memory_pool;
#[cfg(target_os = "linux")]
mod mmap_read_at;
mod resident_array;
mod resident_read_at;
pub use allocation_error::DeviceAllocationFailure;
pub use memory_pool::CudaMemoryPool;
pub use pooled_read_at::DevicePlacingReadAt;
pub use resident_read_at::ResidentRange;
pub use session::IntegrationOptions;
pub use vortex_cuda_driver::CudaSlice as CudaAllocation;
pub use vortex_cuda_driver::DevicePtr;
pub use vortex_cuda_driver::DevicePtrMut;
mod canonical;
mod device_buffer;
mod device_read_at;
pub mod dynamic_dispatch;
pub mod executor;
mod file;
mod filter;
pub mod hybrid_dispatch;
mod kernel;
pub mod layout;
mod onpair_offsets;
mod pinned;
mod pooled_read_at;
mod prefix_scan;
mod session;
mod stream;
mod stream_pool;

pub use arrow::ArrowDeviceArrayWithSchema;
pub use arrow::DeviceArrayExt;
pub use arrow::DeviceArrayStreamExt;
pub use arrow::ExportDeviceArray;
pub use canonical::CanonicalCudaExt;
pub use device_buffer::CudaBufferExt;
pub use device_buffer::CudaDeviceBuffer;
pub use device_buffer::CudaReadGuard;
pub use device_buffer::CudaReadGuards;
pub use device_read_at::CopyDeviceReadAt;
pub use executor::CudaDispatchMode;
pub use executor::CudaExecutionCtx;
pub use executor::CudaKernelEvents;
pub use file::CudaOpenOptions;
pub use file::CudaOpenOptionsExt;
use kernel::ALPExecutor;
use kernel::ALPRDExecutor;
use kernel::BitPackedExecutor;
use kernel::ConstantExecutor;
use kernel::DateTimePartsExecutor;
use kernel::DecimalBytePartsExecutor;
pub use kernel::DefaultLaunchStrategy;
use kernel::DeltaExecutor;
use kernel::DictExecutor;
use kernel::FSSTExecutor;
use kernel::FilterExecutor;
use kernel::FoRExecutor;
pub use kernel::LaunchStrategy;
use kernel::ListExecutor;
use kernel::MaskedExecutor;
use kernel::OnPairExecutor;
use kernel::RunEndExecutor;
use kernel::SharedExecutor;
pub use kernel::TracingLaunchStrategy;
use kernel::VarBinExecutor;
use kernel::WidenExecutor;
use kernel::ZigZagExecutor;
use kernel::ZstdBuffersExecutor;
use kernel::ZstdExecutor;
pub use kernel::ZstdKernelPrep;
pub use kernel::zstd_kernel_prepare;
pub use pinned::PinnedByteBufferPool;
pub use pinned::PinnedPoolStats;
pub use pinned::PooledPinnedBuffer;
pub use pooled_read_at::PooledByteBufferReadAt;
pub use pooled_read_at::PooledFileReadAt;
pub use pooled_read_at::PooledFileReadAtOptions;
pub use pooled_read_at::PooledObjectStoreReadAt;
pub use pooled_read_at::release_file_mappings;
pub use session::CudaSession;
pub use session::CudaSessionExt;
pub use session::DictionaryExport;
pub use session::VarBinExportLayout;
pub use stream::VortexCudaStream;
pub use stream_pool::VortexCudaStreamPool;
use vortex::array::ArrayVTable;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Filter;
use vortex::array::arrays::List;
use vortex::array::arrays::Masked;
use vortex::array::arrays::Slice;
use vortex::array::arrays::VarBin;
use vortex::array::arrays::Widen;
use vortex::encodings::alp::ALP;
use vortex::encodings::alp::ALPRD;
use vortex::encodings::datetime_parts::DateTimeParts;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fsst::FSST;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::sequence::Sequence;
use vortex::encodings::zigzag::ZigZag;
use vortex::encodings::zstd::Zstd;
use vortex::encodings::zstd::ZstdBuffers;
use vortex::layout::arrays::shared::Shared;
#[cfg(test)]
use vortex_cuda_macros::test;
pub use vortex_nvcomp as nvcomp;
use vortex_onpair::OnPair;

use crate::kernel::SequenceExecutor;
use crate::kernel::SliceExecutor;

/// Checks if a CUDA driver and at least one CUDA device are available.
pub fn cuda_available() -> bool {
    CudaContext::device_count().is_ok_and(|count| count > 0)
}

/// Registers CUDA kernels.
pub fn initialize_cuda(session: &CudaSession) {
    info!("Registering CUDA kernels");
    session.register_kernel(ALP.id(), &ALPExecutor);
    session.register_kernel(ALPRD.id(), &ALPRDExecutor);
    session.register_kernel(BitPacked.id(), &BitPackedExecutor);
    session.register_kernel(Constant.id(), &ConstantExecutor);
    session.register_kernel(DateTimeParts.id(), &DateTimePartsExecutor);
    session.register_kernel(DecimalByteParts.id(), &DecimalBytePartsExecutor);
    session.register_kernel(Dict.id(), &DictExecutor);
    session.register_kernel(List.id(), &ListExecutor);
    session.register_kernel(Masked.id(), &MaskedExecutor);
    session.register_kernel(Shared.id(), &SharedExecutor);
    session.register_kernel(Delta.id(), &DeltaExecutor);
    session.register_kernel(FoR.id(), &FoRExecutor);
    session.register_kernel(FSST.id(), &FSSTExecutor);
    session.register_kernel(OnPair.id(), &OnPairExecutor);
    session.register_kernel(RunEnd.id(), &RunEndExecutor);
    session.register_kernel(Sequence.id(), &SequenceExecutor);
    session.register_kernel(VarBin.id(), &VarBinExecutor);
    session.register_kernel(Widen.id(), &WidenExecutor);
    session.register_kernel(ZigZag.id(), &ZigZagExecutor);
    session.register_kernel(Zstd.id(), &ZstdExecutor);
    session.register_kernel(ZstdBuffers.id(), &ZstdBuffersExecutor);

    // Operation kernels
    session.register_kernel(Filter.id(), &FilterExecutor);
    session.register_kernel(Slice.id(), &SliceExecutor);
}

/// Builds a fresh [`VortexSession`](vortex::session::VortexSession) with a default
/// [`CudaSession`] for CUDA tests and benchmarks. Array session variables are initialized
/// with their defaults on first use.
///
/// The session registers the default file encodings, so the optimizer has their parent-reduce
/// rules.
///
/// Each call returns an independent session with its own kernel registry and stream pool.
/// Live default sessions share a CUDA context and its device memory pool. Tests requiring isolated
/// context-level state must use [`CudaContext::new_non_primary`] with [`CudaSession::with_context`].
///
/// # Panics
///
/// Panics if CUDA device 0 cannot be initialized (the same contract as [`CudaSession::default`]).
#[cfg(any(test, feature = "_test-harness"))]
pub fn cuda_session() -> vortex::session::VortexSession {
    let session = vortex::session::VortexSession::empty().with::<CudaSession>();
    vortex::file::register_default_encodings(&session);
    session
}

/// Stable packed-mask filtering for CUDA benchmark fixtures.
#[cfg(feature = "_test-harness")]
#[doc(hidden)]
pub mod filter_test_harness {
    pub use crate::filter::FilterElement;
    pub use crate::filter::FilterPlan;
    pub use crate::filter::FilterScratch;
}

/// Standalone offset primitives for CUDA test and benchmark fixtures.
#[cfg(feature = "_test-harness")]
#[doc(hidden)]
pub mod offsets_test_harness {
    use vortex::array::buffer::BufferHandle;
    use vortex::error::VortexResult;
    use vortex::error::vortex_ensure;
    use vortex_cuda_driver::CudaSlice;

    use crate::CudaExecutionCtx;
    pub use crate::prefix_scan::exclusive_sum_i32;

    /// Return the decoded byte offset of each 128-token batch, followed by the total byte count.
    ///
    /// The fixture supplies the full nonempty code buffer at its native width (one or two bytes).
    /// Initialize `status[0]` to zero for a fresh scan, or pass a prior status to preserve it.
    /// Valid codes leave it unchanged. An invalid code contributes no bytes and raises the status
    /// to at least one.
    pub fn onpair_batch_offsets(
        codes: &BufferHandle,
        code_width: u32,
        lens: &BufferHandle,
        status: &mut CudaSlice<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<CudaSlice<u64>> {
        let width = code_width as usize;
        let byte_len = codes.len();
        vortex_ensure!(
            width != 0 && byte_len.is_multiple_of(width),
            "code buffer does not match code width"
        );
        let num_tokens = byte_len / width;
        crate::onpair_offsets::onpair_batch_offsets(
            codes,
            code_width,
            lens,
            u32::try_from(lens.len())?,
            num_tokens,
            status,
            ctx,
        )
    }
}
