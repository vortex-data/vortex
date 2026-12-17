// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![deny(missing_docs)]

//! Native CUDA FFI helpers for cuDF interop.
//!
//! This crate keeps CUDA out of `vortex-ffi` and exports borrowed `vx_array` handles as the
//! `ArrowSchema + ArrowDeviceArray` pair that callers pass to cuDF's Arrow Device import APIs.

use std::ffi::c_void;
use std::os::raw::c_int;
use std::ptr;
use std::sync::Arc;

use arrow_schema::ffi::FFI_ArrowSchema;
use vortex::array::ArrayRef;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::stream::SendableArrayStream;
use vortex::dtype::DecimalType;
use vortex::dtype::FieldName;
use vortex::dtype::FieldNames;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::expr::root;
use vortex::expr::select;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VortexFile;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::scan::split_by::SplitBy;
use vortex::session::SessionExt;
use vortex::session::VortexSession;
use vortex::utils::aliases::hash_set::HashSet;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaOpenOptionsExt;
use vortex_cuda::CudaSession;
use vortex_cuda::DeviceAllocationFailure;
use vortex_cuda::DictionaryExport;
use vortex_cuda::PooledFileReadAtOptions;
use vortex_cuda::VarBinExportLayout;
use vortex_cuda::arrow::ArrowDeviceArray;
use vortex_cuda::arrow::ArrowDeviceArrayStream;
use vortex_cuda::arrow::DeviceArrayExt;
use vortex_cuda::layout::cuda_write_strategy;
use vortex_cuda::layout::register_cuda_layout;
use vortex_cuda_driver::sys;
use vortex_ffi::ffi_runtime;
use vortex_ffi::try_or;
use vortex_ffi::vx_array;
use vortex_ffi::vx_array_ref;
use vortex_ffi::vx_array_sink;
use vortex_ffi::vx_array_sink_open_file_with_strategy;
use vortex_ffi::vx_data_source;
use vortex_ffi::vx_data_source_from_file;
use vortex_ffi::vx_data_source_from_resident_file;
use vortex_ffi::vx_dtype;
use vortex_ffi::vx_error;
use vortex_ffi::vx_file_metadata;
use vortex_ffi::vx_file_metadata_footer;
use vortex_ffi::vx_host_read_assembly_limits;
use vortex_ffi::vx_host_read_source;
use vortex_ffi::vx_host_read_source_reader;
use vortex_ffi::vx_host_read_source_reader_scheduled;
use vortex_ffi::vx_partition;
use vortex_ffi::vx_partition_free;
use vortex_ffi::vx_partition_into_array_stream;
use vortex_ffi::vx_session;
use vortex_ffi::vx_session_new_with;
use vortex_ffi::vx_session_ref;
use vortex_ffi::vx_view;

mod device_batches;

pub use device_batches::vx_cuda_device_batches;
pub use device_batches::vx_cuda_device_batches_free;
pub use device_batches::vx_cuda_device_batches_next;
pub use device_batches::vx_cuda_scan_path_device_batches;

mod device_read;

const VX_CUDA_OK: c_int = 0;
const VX_CUDA_ERR: c_int = 1;

/// Bypass the operating system page cache for pooled data-plane reads.
/// Footer, zone-map and list-offset reads remain buffered. Supported only on Linux.
pub const VX_CUDA_SCAN_FLAG_DIRECT_IO: u32 = 1u32 << 0;

/// Decode dictionaries into plain Arrow values. This is the default for all scan entry points
/// except `vx_cuda_partition_scan_arrow_device_stream`, which inherits the session policy.
pub const VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE: u32 = 1u32 << 1;
/// Preserve Arrow dictionaries. Cannot be combined with `VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE`.
/// Every batch must share the first batch's dictionary shape; otherwise `get_next` fails with
/// "Arrow schema changed", including when a dictionary chunk is followed by a plain chunk.
pub const VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE: u32 = 1u32 << 2;
/// Export strings and binary values with Arrow offsets and a contiguous data buffer.
pub const VX_CUDA_SCAN_FLAG_VARBIN: u32 = 1u32 << 3;
/// Export strings and binary values with Arrow views. Cannot be combined with
/// `VX_CUDA_SCAN_FLAG_VARBIN`.
pub const VX_CUDA_SCAN_FLAG_VARBIN_VIEW: u32 = 1u32 << 4;

/// Reject CPU decompression substituted for failed or unavailable GPU decoders.
/// Does not prohibit CPU predicates, canonical/empty handling, metadata or Arrow representation
/// work. Disabled by default.
pub const VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE: u32 = 1u32 << 8;

const VX_CUDA_SCAN_KNOWN_FLAGS: u32 = VX_CUDA_SCAN_FLAG_DIRECT_IO
    | VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE
    | VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE
    | VX_CUDA_SCAN_FLAG_VARBIN
    | VX_CUDA_SCAN_FLAG_VARBIN_VIEW
    | VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE;

/// Options for scanning a CUDA-compatible Vortex file.
///
/// Zero-initialize this struct to use buffered file I/O, layout-derived batch splitting,
/// decoded dictionaries, and the session's string/binary export layout (VarBin by default).
/// Conflicting export flags are rejected.
#[repr(C)]
#[derive(Default)]
pub struct vx_cuda_scan_options {
    /// A bitwise combination of `VX_CUDA_SCAN_FLAG_*` values. Unknown bits are rejected.
    pub flags: u32,
    /// Rows per batch, except for a possibly smaller final batch. Zero preserves layout boundaries.
    /// Nonzero counts ignore layout boundaries and may require unsupported CUDA `Chunked`
    /// concatenation. Either way, with dictionary decode and a projection without list, map,
    /// union or variant columns, a batch whose string/binary values exceed the Arrow `i32`
    /// offset range is exported as several smaller row slices; a single value above that range
    /// and other projections or dictionary policies return the overflow error.
    pub batch_rows: usize,
}

/// Release Vortex's cached file mappings that no open scan uses.
///
/// Scans keep their files mapped so later scans of the same file reuse filled page tables.
/// On Linux, both `posix_fadvise(POSIX_FADV_DONTNEED)` and `/proc/sys/vm/drop_caches`
/// skip pages mapped into a process, although memory pressure can still reclaim them.
/// Call this before using either to evict file pages, for example before a cold-cache
/// measurement. Mappings still used by open streams stay mapped until those streams
/// are released.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn vx_cuda_release_file_mappings() {
    vortex_cuda::release_file_mappings();
}

fn invalid_argument(
    message: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
}

/// Require CUDA state the caller already created (no lazy device-0 initialization) and register
/// the CUDA-flat layout.
fn existing_cuda_session(session: &VortexSession) -> VortexResult<&VortexSession> {
    vortex_ensure!(
        session.get_opt::<CudaSession>().is_some(),
        External: invalid_argument("Vortex session has no CUDA state; create it with vx_cuda_session_new_on_device"));
    register_cuda_layout(session);
    Ok(session)
}

fn session_with_cuda(session: &VortexSession) -> &VortexSession {
    session.get::<CudaSession>();
    register_cuda_layout(session);
    session
}

/// Create a CUDA Vortex session.
///
/// Returns an owned handle with reusable CUDA state, or null and an optional `vx_error` on failure.
///
/// # Safety
///
/// If `error_out` is non-null, it must be valid for writing one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_new(
    error_out: *mut *mut vx_error,
) -> *mut vx_session {
    // SAFETY: The forwarded output pointer has the same requirements.
    unsafe { vx_cuda_session_new_on_device(0, error_out) }
}

/// Create a reusable CUDA Vortex session on the selected device.
/// Negative and unavailable ordinals return null and an optional error. Restores the calling
/// thread's current CUDA context on success and failure.
///
/// # Safety
/// If `error_out` is non-null, it must be valid for writing one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_new_on_device(
    device_id: i32,
    error_out: *mut *mut vx_error,
) -> *mut vx_session {
    try_or(error_out, ptr::null_mut(), || {
        vortex_ensure!(device_id >= 0, External: invalid_argument("CUDA device ID must be nonnegative"));
        let cuda_session = CudaSession::try_new(device_id as usize)?;
        Ok(vx_session_new_with(|session| {
            let session = session.with_some(cuda_session);
            register_cuda_layout(&session);
            session
        }))
    })
}

/// Borrow the session's effective CUDA memory pool as a `CUmemoryPool` / `cudaMemPool_t`.
///
/// A private or host-supplied pool takes precedence over the context pool. Null means
/// Vortex is using the device allocator fallback. Errors also return null and set `error_out`;
/// a successful call clears `error_out`.
///
/// # Safety
///
/// `session` must be a live borrowed `vortex-ffi` handle. Keep it alive until all host allocations
/// from the pool have been freed and their GPU work, including asynchronous frees, has completed.
/// The returned pool is borrowed and must not be destroyed by the caller. Non-null `error_out`
/// must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_mem_pool(
    session: *const vx_session,
    error_out: *mut *mut vx_error,
) -> *mut c_void {
    try_or(error_out, ptr::null_mut(), || {
        // SAFETY: The caller supplies a live borrowed session handle.
        let session = unsafe { vx_session_ref(session) }?;
        Ok(session.get::<CudaSession>().mem_pool().cast())
    })
}

/// Disable direct engine carriers, selective dictionary preservation and small-dictionary export.
pub const VX_CUDA_INTEGRATION_DISABLE_ENGINE_TYPES: u32 = 1u32 << 0;
/// Use a private CUDA pool with release threshold u64::MAX instead of an engine pool.
pub const VX_CUDA_INTEGRATION_DISABLE_ENGINE_MEMORY: u32 = 1u32 << 1;
/// Rebuild resident trees and scan expressions rather than preparing them once.
pub const VX_CUDA_INTEGRATION_DISABLE_PREPARED_SCANS: u32 = 1u32 << 2;

/// Reject scan filters and selections on resident sources except selecting all rows or
/// excluding an empty index list. Projections and row ranges remain available.
pub const VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS: u32 = 1u32 << 3;
/// Enable the independent resident fused path (off in zero-initialized options).
pub const VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER: u32 = 1u32 << 4;

/// Disable fused decline memo within the opt-in fused path.
pub const VX_CUDA_INTEGRATION_DISABLE_FUSED_DECLINE_MEMO: u32 = 1u32 << 5;

/// Disable fused membership within the opt-in fused path.
pub const VX_CUDA_INTEGRATION_DISABLE_FUSED_MEMBERSHIP: u32 = 1u32 << 6;

/// Disable fused strings within the opt-in fused path.
pub const VX_CUDA_INTEGRATION_DISABLE_FUSED_STRINGS: u32 = 1u32 << 7;

/// Integration mechanisms. Zero enables the default mechanisms; fused filtering is opt-in.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct vx_cuda_integration_options {
    /// Combination of VX_CUDA_INTEGRATION_DISABLE_* and VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER.
    pub disabled: u32,
}

impl vx_cuda_integration_options {
    fn parse(self) -> VortexResult<vortex_cuda::IntegrationOptions> {
        vortex_ensure!(self.disabled & !255 == 0, External: invalid_argument("unknown CUDA integration option"));
        Ok(vortex_cuda::IntegrationOptions {
            engine_types: self.disabled & VX_CUDA_INTEGRATION_DISABLE_ENGINE_TYPES == 0,
            engine_memory: self.disabled & VX_CUDA_INTEGRATION_DISABLE_ENGINE_MEMORY == 0,
            prepared_scans: self.disabled & VX_CUDA_INTEGRATION_DISABLE_PREPARED_SCANS == 0,
            encoded_filters: self.disabled & VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS == 0,
            fused_filter: self.disabled & VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER != 0,
            fused_strings: self.disabled & VX_CUDA_INTEGRATION_DISABLE_FUSED_STRINGS == 0,
            fused_membership: self.disabled & VX_CUDA_INTEGRATION_DISABLE_FUSED_MEMBERSHIP == 0,
            fused_decline_memo: self.disabled & VX_CUDA_INTEGRATION_DISABLE_FUSED_DECLINE_MEMO == 0,
        })
    }
}

/// Return an independent session with the selected integration mechanisms. The input and
/// existing scans are unchanged. No environment variables are read.
///
/// # Safety
/// session must be live; non-null error_out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_with_integration_options(
    session: *const vx_session,
    options: vx_cuda_integration_options,
    error_out: *mut *mut vx_error,
) -> *mut vx_session {
    try_or(error_out, ptr::null_mut(), || {
        let options = options.parse()?;
        let session = unsafe { vx_session_ref(session) }?;
        existing_cuda_session(session)?;
        let cuda = (*session.get::<CudaSession>())
            .clone()
            .with_integration_options(options)?;
        Ok(vx_session_new_with(|session| {
            let session =
                session
                    .with_some(cuda)
                    .with_some(vortex::layout::ScanPreparationOptions {
                        enabled: options.prepared_scans,
                    });
            register_cuda_layout(&session);
            session
        }))
    })
}

/// Host CUDA pool and optional allocation/accounting callbacks. All callbacks must be thread-safe.
/// `allocate` returns a non-null charge token and writes the device pointer, or null on failure.
/// On failure its last output identifies this failure; zero means registration failed.
/// Nonzero failure tokens are owned by the Rust error, including through the C++ exception.
/// The allocation must come from `pool` on `stream`; Rust enqueues cuMemFreeAsync before releasing
/// its charge. `release` runs exactly once, including errors. No callback may unwind.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_cuda_memory_pool {
    /// Borrowed cudaMemPool_t / CUmemoryPool, on the selected session's device.
    pub pool: *mut c_void,
    /// Owned callback context; must keep the pool alive until release.
    pub ctx: *mut c_void,
    /// Optional host allocator; paired with release_charge and release_failure.
    pub allocate: Option<
        unsafe extern "C" fn(*mut c_void, usize, *mut c_void, *mut u64, *mut u64) -> *mut c_void,
    >,
    /// Release a successful allocation's charge token, after its CUDA free is enqueued.
    pub release_charge: Option<unsafe extern "C" fn(*mut c_void)>,
    /// Release a nonzero failure token when its last error owner is dropped. Paired with allocate.
    pub release_failure: Option<unsafe extern "C" fn(*mut c_void, u64)>,
    /// Release ctx after all streams, allocations and owned errors are gone. Required.
    pub release: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[derive(Debug)]
struct HostMemoryPool(Arc<HostMemoryPoolOwner>);
#[derive(Debug)]
struct HostMemoryPoolOwner(vx_cuda_memory_pool);
impl std::fmt::Debug for vx_cuda_memory_pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("vx_cuda_memory_pool")
    }
}
// SAFETY: The FFI contract requires thread-safe callbacks and a device-valid retained pool.
unsafe impl Send for HostMemoryPoolOwner {}
unsafe impl Sync for HostMemoryPoolOwner {}
impl Drop for HostMemoryPoolOwner {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            unsafe { release(self.0.ctx) };
        }
    }
}

#[derive(Debug)]
struct HostPoolFailure {
    pool: Arc<HostMemoryPoolOwner>,
    token: u64,
    bytes: usize,
}
impl std::fmt::Display for HostPoolFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "host CUDA pool allocation failed ({} bytes) [vortex_pool_failure={}]",
            self.bytes, self.token,
        )?;
        if self.token == 0 {
            f.write_str(" (failure-token registration failed)")?;
        }
        Ok(())
    }
}
impl std::error::Error for HostPoolFailure {}
impl Drop for HostPoolFailure {
    fn drop(&mut self) {
        if self.token != 0
            && let Some(release) = self.pool.0.release_failure
        {
            unsafe { release(self.pool.0.ctx, self.token) };
        }
    }
}
struct HostPoolCharge {
    token: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
}
// SAFETY: The host promises tokens can be released on any thread.
unsafe impl Send for HostPoolCharge {}
unsafe impl Sync for HostPoolCharge {}
impl Drop for HostPoolCharge {
    fn drop(&mut self) {
        unsafe { (self.release)(self.token) };
    }
}
// SAFETY: The owning FFI context retains the pool, and inputs are checked at construction.
unsafe impl vortex_cuda::CudaMemoryPool for HostMemoryPool {
    fn handle(&self) -> sys::CUmemoryPool {
        self.0.0.pool.cast()
    }
    unsafe fn allocate(
        &self,
        bytes: usize,
        stream: sys::CUstream,
    ) -> VortexResult<(u64, Option<Box<dyn std::any::Any + Send + Sync>>)> {
        if let Some(allocate) = self.0.0.allocate {
            let mut ptr = 0;
            let mut failure = 0;
            let token = unsafe {
                allocate(
                    self.0.0.ctx,
                    bytes,
                    stream.cast(),
                    &raw mut ptr,
                    &raw mut failure,
                )
            };
            if token.is_null() {
                return Err(
                    vortex_err!(External: DeviceAllocationFailure::new(HostPoolFailure {
                        pool: Arc::clone(&self.0),
                        token: failure,
                        bytes,
                    })),
                );
            }
            let release = self
                .0
                .0
                .release_charge
                .ok_or_else(|| vortex_err!("missing charge release"))?;
            Ok((ptr, Some(Box::new(HostPoolCharge { token, release }))))
        } else {
            let ptr =
                unsafe { vortex_cuda_driver::mem_pool::alloc_async(self.handle(), bytes, stream) }
                    .map_err(|e| {
                        vortex_err!(External: DeviceAllocationFailure::new(e))
                            .with_context("host CUDA pool allocation")
                    })?;
            Ok((ptr, None))
        }
    }
}

/// Clone CUDA configuration into a new session using the host's memory pool. The original
/// session and existing scans are unchanged. Takes ownership of pool.ctx on success AND failure.
///
/// # Safety
/// session/pool/error_out must be valid. Pool callbacks must meet vx_cuda_memory_pool's contract.
/// The pool must be on the session device and outlive all queued operations; Rust owns no pool handle.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_with_memory_pool(
    session: *const vx_session,
    pool: vx_cuda_memory_pool,
    error_out: *mut *mut vx_error,
) -> *mut vx_session {
    let owner = Arc::new(HostMemoryPool(Arc::new(HostMemoryPoolOwner(pool))));
    try_or(error_out, ptr::null_mut(), || {
        vortex_ensure!(
            !pool.pool.is_null() && pool.release.is_some(),
            "host CUDA pool needs a handle and release callback"
        );
        vortex_ensure!(
            pool.allocate.is_some() == pool.release_charge.is_some()
                && pool.allocate.is_some() == pool.release_failure.is_some(),
            "host CUDA pool allocation callbacks must be paired"
        );
        let session = unsafe { vx_session_ref(session) }?;
        existing_cuda_session(session)?;
        let cuda = (*session.get::<CudaSession>())
            .clone()
            .with_memory_pool(owner);
        let prepared = session
            .get::<vortex::layout::ScanPreparationOptions>()
            .enabled;
        Ok(vx_session_new_with(|session| {
            let session = session
                .with_some(cuda)
                .with_some(vortex::layout::ScanPreparationOptions { enabled: prepared });
            register_cuda_layout(&session);
            session
        }))
    })
}

fn validate_identity(
    device_id: i32,
    session_device: usize,
    session_context: sys::CUcontext,
    current_context: Option<sys::CUcontext>,
    stream_context: sys::CUcontext,
) -> VortexResult<()> {
    vortex_ensure!(
        device_id >= 0 && device_id as usize == session_device,
        External: invalid_argument("CUDA device ID does not match the selected session"));
    vortex_ensure!(
        current_context == Some(session_context),
        External: invalid_argument("current CUDA context does not match the selected session"));
    vortex_ensure!(
        stream_context == session_context,
        External: invalid_argument("CUDA stream context does not match the selected session"));
    Ok(())
}

/// Validate an explicit borrowed stream against an existing CUDA session and current context.
/// Returns 0 on success or 1 and an optional error on mismatch. Does not initialize CUDA state,
/// bind a context, or take ownership of the stream. Null, legacy and per-thread default streams
/// are rejected. Equal device ordinals with different contexts are also rejected.
///
/// # Safety
/// `session` must be null or a live borrowed session handle. A non-default `stream` must be a live
/// CUDA stream for this call. Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_session_validate_stream(
    session: *const vx_session,
    device_id: i32,
    stream: *mut c_void,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(device_id >= 0, External: invalid_argument("CUDA device ID must be nonnegative"));
        vortex_ensure!(!session.is_null(), External: invalid_argument("null CUDA Vortex session"));
        // SAFETY: The caller supplies a live borrowed handle, or null for validation.
        let session = unsafe { vx_session_ref(session) }?;
        let cuda_session = session.get_opt::<CudaSession>().ok_or_else(
            || vortex_err!(External: invalid_argument("Vortex session has no CUDA state")),
        )?;
        // CUDA reserves pointer values 0, 1 and 2 for default stream variants.
        vortex_ensure!(
            stream as usize > 2,
            External: invalid_argument("Vortex CUDA requires an explicit non-default CUDA stream"));
        let context = cuda_session.context();
        let current = vortex_cuda_driver::device::current_context().map_err(
            |err| vortex_err!(External: invalid_argument(format!("cannot inspect current CUDA context: {err}"))),
        )?;
        // Reject the current context before querying a foreign stream or doing GPU work.
        validate_identity(
            device_id,
            context.ordinal(),
            context.cu_ctx(),
            current,
            context.cu_ctx(),
        )?;
        let mut stream_context = ptr::null_mut();
        // SAFETY: The caller retains this live explicit stream; only its context is inspected.
        unsafe { sys::cuStreamGetCtx(stream.cast(), &raw mut stream_context) }
            .result()
            .map_err(
                |err| vortex_err!(External: invalid_argument(format!("cannot inspect CUDA stream context: {err}"))),
            )?;
        validate_identity(
            device_id,
            context.ordinal(),
            context.cu_ctx(),
            current,
            stream_context,
        )?;
        Ok(VX_CUDA_OK)
    })
}

/// Open a Vortex file sink configured to produce CUDA-readable files.
///
/// Push host arrays and close/abort with `vx_array_sink_*`. Only on-disk encodings and layouts
/// change; writing does not move arrays to the GPU.
///
/// # Safety
///
/// `session`, `path`, and `dtype` follow `vx_array_sink_open_file`'s requirements.
/// Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_array_sink_open_file(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    error_out: *mut *mut vx_error,
) -> *mut vx_array_sink {
    // SAFETY: The forwarded pointers satisfy the same requirements as this wrapper.
    unsafe { vx_cuda_array_sink_open_file_block_rows(session, path, dtype, 0, error_out) }
}

/// Open a CUDA-readable Vortex file sink with a fixed row block size.
///
/// Zero `block_rows` selects the GPU default of 8,388,608 rows. Blocks are not byte-size coalesced
/// and have no outer layout dictionaries, but retain per-block dictionary compression.
/// Write sizing is independent of scan `batch_rows`; see `vx_cuda_scan_options`.
///
/// # Safety
///
/// Same requirements as `vx_cuda_array_sink_open_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_array_sink_open_file_block_rows(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    block_rows: usize,
    error_out: *mut *mut vx_error,
) -> *mut vx_array_sink {
    try_or(error_out, ptr::null_mut(), || {
        // SAFETY: The caller supplies a live borrowed session handle.
        let vortex_session = session_with_cuda(unsafe { vx_session_ref(session) }?);
        // SAFETY: All borrowed inputs satisfy the underlying sink's requirements.
        unsafe {
            vx_array_sink_open_file_with_strategy(
                session,
                path,
                dtype,
                cuda_write_strategy(vortex_session, block_rows),
            )
        }
    })
}

/// Open a CUDA-flat writer with an explicit write-time compression profile.
/// uncompressed=true selects recursively canonical leaves; false uses the existing compressor.
/// Ownership and zero block_rows semantics match vx_cuda_array_sink_open_file_block_rows.
///
/// # Safety
/// Same live session/path/dtype/error requirements as vx_cuda_array_sink_open_file_block_rows.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_array_sink_open_file_uncompressed(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    block_rows: usize,
    uncompressed: bool,
    error_out: *mut *mut vx_error,
) -> *mut vx_array_sink {
    if !uncompressed {
        return unsafe {
            vx_cuda_array_sink_open_file_block_rows(session, path, dtype, block_rows, error_out)
        };
    }
    try_or(error_out, ptr::null_mut(), || {
        let vortex_session = session_with_cuda(unsafe { vx_session_ref(session) }?);
        unsafe {
            vx_array_sink_open_file_with_strategy(
                session,
                path,
                dtype,
                vortex_cuda::layout::cuda_write_strategy_with_profile(
                    vortex_session,
                    block_rows,
                    vortex_cuda::layout::CudaCompressionProfile::None,
                ),
            )
        }
    })
}

/// Scan a local CUDA-readable file with buffered I/O into an Arrow C Device stream.
/// Dictionaries export as plain values. Returns `0` on success, `1` on error.
/// Errors leave `out_stream` unchanged.
/// Release the stream and batches via Arrow callbacks; free errors with `vx_error_free`.
///
/// # Safety
///
/// `session` must be a live borrowed `vortex-ffi` handle; `path` must contain readable UTF-8
/// for this call. `out_stream` and non-null `error_out` must point to writable output storage.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_scan_path_arrow_device_stream(
    session: *const vx_session,
    path: vx_view,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The forwarded pointers satisfy this wrapper's requirements; null options is valid.
    unsafe {
        vx_cuda_scan_path_arrow_device_stream_with_options(
            session,
            path,
            ptr::null(),
            out_stream,
            error_out,
        )
    }
}

/// Like `vx_cuda_scan_path_arrow_device_stream`, with `batch_rows` as in `vx_cuda_scan_options`.
///
/// # Safety
///
/// Same requirements as `vx_cuda_scan_path_arrow_device_stream`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_scan_path_arrow_device_stream_batch_rows(
    session: *const vx_session,
    path: vx_view,
    batch_rows: usize,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    let options = vx_cuda_scan_options {
        batch_rows,
        ..Default::default()
    };
    // SAFETY: The caller supplies valid pointers; the local options remain live during the call.
    unsafe {
        vx_cuda_scan_path_arrow_device_stream_with_options(
            session,
            path,
            &raw const options,
            out_stream,
            error_out,
        )
    }
}

/// Like `vx_cuda_scan_path_arrow_device_stream`, with explicit scan options.
///
/// Null or zero-initialized `options` selects buffered I/O, layout-derived batch splitting,
/// decoded dictionaries, and the session's string/binary export layout.
///
/// # Safety
///
/// Same requirements as `vx_cuda_scan_path_arrow_device_stream`; non-null `options` must
/// point to a valid `vx_cuda_scan_options`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_scan_path_arrow_device_stream_with_options(
    session: *const vx_session,
    path: vx_view,
    options: *const vx_cuda_scan_options,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The caller supplies valid borrowed inputs and writable outputs.
    unsafe {
        vx_cuda_scan_path_arrow_device_stream_projected(
            session,
            path,
            options,
            ptr::null(),
            0,
            out_stream,
            error_out,
        )
    }
}

/// Scan a local Vortex file with ordered top-level column projection.
///
/// Otherwise follows `vx_cuda_scan_path_arrow_device_stream_with_options`.
/// Names are literal, case-sensitive, and unique; nonempty projections require a struct file.
/// Zero `ncolumns` ignores `columns` and selects all. Unknown names fail.
/// Skips unselected column I/O where the layout allows. Errors leave `out_stream` unchanged.
///
/// # Safety
///
/// Same requirements as `vx_cuda_scan_path_arrow_device_stream_with_options`.
/// For nonzero `ncolumns`, `columns` must reference that many valid, aligned `vx_view` values.
/// Name bytes must be readable UTF-8 for this call; null is allowed only for zero length.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_scan_path_arrow_device_stream_projected(
    session: *const vx_session,
    path: vx_view,
    options: *const vx_cuda_scan_options,
    columns: *const vx_view,
    ncolumns: usize,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(!out_stream.is_null(), "null ArrowDeviceArrayStream output");

        // SAFETY: The caller keeps options, column views and their bytes, path bytes, and the
        // borrowed session handle valid for this call.
        let (options, columns, path, session) = unsafe {
            (
                scan_options(options)?,
                scan_columns(columns, ncolumns)?,
                path.as_str()?,
                vx_session_ref(session)?,
            )
        };
        let session = session_with_cuda(session);
        let ctx = scan_export_ctx(session, &options)?;
        let array_stream = open_cuda_scan(session, path, options, columns)?;
        let device_stream = ArrowDeviceArrayStream::new(array_stream, ctx, ffi_runtime());

        // SAFETY: The output is non-null and the caller guarantees writable storage.
        unsafe { ptr::write(out_stream, device_stream) };
        Ok(VX_CUDA_OK)
    })
}

fn open_cuda_scan(
    session: &VortexSession,
    path: &str,
    options: CudaScanOptions,
    columns: FieldNames,
) -> VortexResult<SendableArrayStream> {
    let file = ffi_runtime().block_on(
        session
            .open_options()
            .with_cuda()
            .with_read_at_options(options.read_at_options)
            .open_path(path),
    )?;
    Ok(projected_scan(&file, columns, options.batch_rows)?
        .into_array_stream()?
        .boxed())
}

/// Register the CUDA-flat layout and its draft edition on an existing session.
///
/// Needs no GPU and never initializes CUDA, so CPU-only sessions can read CUDA-flat files.
/// Repeated calls are no-ops. Returns 0, or 1 and an optional error for a null session.
///
/// # Safety
/// `session` must be null or a live borrowed session handle. Non-null `error_out` must be
/// writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_register_layout(
    session: *const vx_session,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        // SAFETY: The caller keeps the borrowed session handle valid for this call.
        let session = unsafe { vx_session_ref(session) }?;
        register_cuda_layout(session);
        Ok(VX_CUDA_OK)
    })
}

/// Open one local file with device-placed data reads as a reusable single-file data source.
///
/// Footer, zone-map and list-offset segments are read on the host (pruning and bounded list reads
/// inspect them on the CPU); all other segments are staged through the session's pinned pool to
/// the device, as for `vx_cuda_scan_path_arrow_device_stream_projected`.
/// Scans of the returned source accept projection and row-range requests; filters and
/// non-trivial selections are rejected because CPU predicate and selection evaluation cannot read
/// device-resident blocks. Encodings and expressions without a CUDA kernel (for example a
/// dictionary of structs, or the validity merge for a nullable struct nested in a nullable
/// struct) fail at export, since device-resident blocks have no CPU decode fallback. The scan
/// chooses output batching: request natural layout boundaries
/// with `vx_data_source_scan_with_output_policy` (policy 1), or the default sub-splitting with
/// `vx_data_source_scan`. Export each partition with
/// `vx_cuda_partition_scan_arrow_device_stream_with_options`, whose options set export policy
/// only. `options` here may only set `VX_CUDA_SCAN_FLAG_DIRECT_IO` (other flags and nonzero
/// `batch_rows` are rejected, since export settings belong to each partition export); null uses
/// buffered reads.
/// The source keeps device-placed segments uncached on the host, and retains the open file for
/// `vx_data_source_layout_splits`. Returns null and an optional error on failure.
///
/// # Safety
/// `session` must be a live CUDA session handle whose context is current. `options` must be
/// null or readable for this call. Path bytes must be readable UTF-8 for this call. Non-null
/// `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_path(
    session: *const vx_session,
    path: vx_view,
    options: *const vx_cuda_scan_options,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(error_out, ptr::null(), || {
        // SAFETY: The caller keeps options, path bytes and the session handle valid for this call.
        let (options, path, session) =
            unsafe { (options.as_ref(), path.as_str()?, vx_session_ref(session)?) };
        if let Some(options) = options {
            vortex_ensure!(
                options.flags & !VX_CUDA_SCAN_FLAG_DIRECT_IO == 0 && options.batch_rows == 0,
                External: invalid_argument("only VX_CUDA_SCAN_FLAG_DIRECT_IO applies when opening a CUDA data source"));
        }
        let session = existing_cuda_session(session)?;
        // SAFETY: Validated above; null selects buffered reads.
        let read_at_options =
            unsafe { scan_options(options.map_or(ptr::null(), ptr::from_ref)) }?.read_at_options;
        let file_size = std::fs::metadata(path)?.len();
        let file = ffi_runtime().block_on(
            session
                .open_options()
                .with_cuda()
                .with_read_at_options(read_at_options)
                .open_path(path),
        )?;
        vx_data_source_from_file(file, Some(file_size), session, true)
    })
}

/// Open one immutable local file for direct GPU reads from a read-only mmap.
///
/// Requires Linux and CUDA pageable-memory access; unsupported devices return an error without
/// falling back to staged reads. Metadata routing, projection restrictions and return ownership
/// match `vx_cuda_data_source_new_path`. No direct-I/O or export options apply. Keep the file
/// unchanged until the source and all derived arrays/batches are released. Final mapping release
/// synchronizes the CUDA context. The mapping uses the OS page cache, without pinned staging or
/// explicit H2D copies for data segments.
///
/// # Safety
/// `session` must be a live CUDA session with its context current. Path bytes must be readable
/// UTF-8 for this call. Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_mmap_path(
    session: *const vx_session,
    path: vx_view,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(error_out, ptr::null(), || {
        // SAFETY: The caller keeps path bytes and the session valid for this call.
        let (path, session) = unsafe { (path.as_str()?, vx_session_ref(session)?) };
        let session = existing_cuda_session(session)?;
        let file_size = std::fs::metadata(path)?.len();
        let file =
            ffi_runtime().block_on(session.open_options().with_cuda().open_mmap_path(path))?;
        vx_data_source_from_file(file, Some(file_size), session, true)
    })
}

/// One immutable external range of encoded file bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_cuda_resident_range {
    /// Byte offset in the file.
    pub offset: u64,
    /// Byte length of the range.
    pub length: u64,
    /// External device or pinned-host pointer.
    pub ptr: *const c_void,
    /// 0 for device memory, 1 for pinned host memory.
    pub location: i32,
    /// CUDA device ordinal; must match the session.
    pub device_ordinal: i32,
}

/// Inclusive decoded-domain predicate (DATE = days, DECIMAL = unscaled integer).
#[repr(C)]
pub struct vx_cuda_decode_range {
    /// Field name of the predicate column.
    pub name: vx_view,
    /// Inclusive lower bound.
    pub lo: i64,
    /// Inclusive upper bound.
    pub hi: i64,
}
/// Physical key type of a full-row-count carrier. SQL metadata remains with the caller.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_camel_case_types)]
pub enum vx_cuda_key_type {
    /// i8 keys.
    VX_CUDA_KEY_I8 = 0,
    /// i16 keys.
    VX_CUDA_KEY_I16 = 1,
    /// i32 keys.
    VX_CUDA_KEY_I32 = 2,
    /// i64 keys.
    VX_CUDA_KEY_I64 = 3,
    /// u8 keys.
    VX_CUDA_KEY_U8 = 4,
    /// u16 keys.
    VX_CUDA_KEY_U16 = 5,
    /// u32 keys.
    VX_CUDA_KEY_U32 = 6,
    /// u64 keys.
    VX_CUDA_KEY_U64 = 7,
}
/// Probe on the supplied stream only, without synchronization. Return 0 = applied,
/// 1 = declined (AND identity), negative = error. Words use bit row%32 of word row/32;
/// bits past rows must be zero. Callback/context must outlive the stream through EOF/release.
#[allow(non_camel_case_types)]
pub type vx_cuda_membership_probe = Option<
    unsafe extern "C" fn(
        ctx: *mut c_void,
        keys: *const c_void,
        key_type: vx_cuda_key_type,
        rows: i64,
        prior_mask_words: *const u32,
        stream: *mut c_void,
        out_mask_words: *mut u32,
    ) -> c_int,
>;
/// One stream-local dynamic join filter. Addresses are never part of plan identity.
#[repr(C)]
pub struct vx_cuda_membership_source {
    /// Probed exported column.
    pub name: vx_view,
    /// Caller-owned context, retained until EOF/release.
    pub ctx: *mut c_void,
    /// Non-null callback.
    pub probe: vx_cuda_membership_probe,
    /// Ascending expected keep-rate kind rank.
    pub selectivity_rank: u8,
    /// Build-side keys; zero means unknown.
    pub num_keys: u64,
    /// Process-unique immutable filter or filter-set version, stable across range calls.
    /// Zero means unknown and disables predicate history. Never reuse for changed contents.
    pub generation: u64,
}
/// Byte-exact string equality source; constants and name are copied by the constructor.
#[repr(C)]
pub struct vx_cuda_equality_source {
    /// Dictionary string field.
    pub name: vx_view,
    /// OR-set of UTF8 constants.
    pub values: *const vx_view,
    /// Number of constants.
    pub value_count: usize,
}
/// # Safety
/// The caller owns callback/context until the resulting stream reaches EOF or is released.
unsafe fn copy_membership_source(
    m: &vx_cuda_membership_source,
) -> VortexResult<vortex_cuda::fused_filter::FusedMembership> {
    let probe = m
        .probe
        .ok_or_else(|| vortex_err!("null membership callback"))?;
    let context = m.ctx as usize;
    Ok(vortex_cuda::fused_filter::FusedMembership {
        name: unsafe { m.name.as_str()? }.to_owned(),
        selectivity_rank: m.selectivity_rank,
        num_keys: m.num_keys,
        generation: (m.generation != 0).then_some(m.generation),
        probe: Arc::new(move |keys, ptype, rows, prior, stream, out| {
            let key_type = match ptype {
                PType::I8 => vx_cuda_key_type::VX_CUDA_KEY_I8,
                PType::I16 => vx_cuda_key_type::VX_CUDA_KEY_I16,
                PType::I32 => vx_cuda_key_type::VX_CUDA_KEY_I32,
                PType::I64 => vx_cuda_key_type::VX_CUDA_KEY_I64,
                PType::U8 => vx_cuda_key_type::VX_CUDA_KEY_U8,
                PType::U16 => vx_cuda_key_type::VX_CUDA_KEY_U16,
                PType::U32 => vx_cuda_key_type::VX_CUDA_KEY_U32,
                PType::U64 => vx_cuda_key_type::VX_CUDA_KEY_U64,
                _ => return Err(vortex_err!("membership keys must be integer carriers")),
            };
            // SAFETY: The FFI caller retains its callback/context until this
            // stream is consumed or released; all buffers remain tracked here.
            let status = unsafe {
                probe(
                    context as *mut c_void,
                    keys as *const c_void,
                    key_type,
                    i64::try_from(rows)?,
                    prior as *const u32,
                    stream as *mut c_void,
                    out as *mut u32,
                )
            };
            match status {
                0 => Ok(true),
                1 => Ok(false),
                _ => Err(vortex_err!("membership callback failed: {status}")),
            }
        }),
    })
}

/// The export constructor copies these bounds.
#[repr(C)]
pub struct vx_cuda_fused_filter_options {
    /// Range predicates, `range_count` entries.
    pub ranges: *const vx_cuda_decode_range,
    /// Number of entries in `ranges`.
    pub range_count: usize,
    /// Membership sources, already ranked and capped by the engine.
    pub membership: *const vx_cuda_membership_source,
    /// Number of membership sources.
    pub membership_count: usize,
    /// Dictionary string equality sources.
    pub equalities: *const vx_cuda_equality_source,
    /// Number of equality sources.
    pub equality_count: usize,
    /// The ranges are the scan's whole row filter.
    pub whole_filter: bool,
    /// Survivor fraction above which compaction is declined.
    pub max_selectivity: f64,
    /// The same, when any projected field needs the full-decode route.
    pub full_route_max_selectivity: f64,
    /// Fields needed only on batches that do not compact under whole-filter coverage.
    pub filter_only_fields: *const vx_view,
    /// Number of entries in `filter_only_fields`. Nonzero requires the paired batch API.
    pub filter_only_count: usize,
}
/// Aggregate over the whole stream, meaningful after EOF.
#[repr(C)]
#[derive(Default)]
pub struct vx_cuda_fused_filter_outcome {
    /// Rows scanned.
    pub input_rows: u64,
    /// Measured mask survivors; plain structural/memo decodes report returned rows.
    pub survivors: u64,
    /// Batches produced.
    pub batches: u64,
    /// Batches returned compacted.
    pub compacted_batches: u64,
    /// Sum of filter-only fields omitted, counted per compacted whole-filter batch.
    pub filter_only_columns: u64,
    /// Every batch compacted under whole-filter coverage.
    pub row_filtered: bool,
    /// Some batch declined compaction on selectivity.
    pub selection_unprofitable: bool,
    /// All equality answers were ANDed into every returned compacted batch.
    pub predicates_enforced: bool,
}
/// Read the outcome of a live stream produced by this library, after consuming it through EOF.
/// # Safety
/// `stream` must be null or a live Vortex stream with its original private data.
/// The caller must have exclusive access to the stream state across all copies
/// for this call. No callback, including `get_last_error`, may run concurrently.
/// Non-null outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_stream_fused_filter_outcome(
    stream: *const ArrowDeviceArrayStream,
    out: *mut vx_cuda_fused_filter_outcome,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(
            !stream.is_null() && !out.is_null(),
            "null fused stream/outcome"
        );
        // SAFETY: The caller guarantees exclusive access to the live Vortex stream state.
        let outcome = unsafe { (*stream).fused_filter_outcome() };
        unsafe {
            ptr::write(
                out,
                vx_cuda_fused_filter_outcome {
                    input_rows: outcome.input_rows,
                    survivors: outcome.survivors,
                    batches: outcome.batches,
                    compacted_batches: outcome.compacted_batches,
                    filter_only_columns: outcome.filter_only_columns,
                    row_filtered: outcome.row_filtered(),
                    selection_unprofitable: outcome.selection_unprofitable,
                    predicates_enforced: outcome.predicates_enforced,
                },
            );
        }
        Ok(VX_CUDA_OK)
    })
}

/// Consume a batch and its matching schema, including conditional field omission.
/// A released array marks EOF. Release each returned schema and array independently.
/// # Safety
/// The caller must exclusively own a live Vortex stream with its original private data
/// for this call. Both outputs must be writable and empty. Non-null `error_out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_stream_next_fused_batch(
    stream: *mut ArrowDeviceArrayStream,
    out_array: *mut ArrowDeviceArray,
    out_schema: *mut FFI_ArrowSchema,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(
            !stream.is_null() && !out_array.is_null() && !out_schema.is_null(),
            "null fused batch stream/output"
        );
        // SAFETY: The caller exclusively retains the stream and provides empty output storage.
        let batch = unsafe { (*stream).next_fused_batch() }?;
        unsafe {
            ptr::write(out_array, batch.array);
            ptr::write(out_schema, batch.schema);
        }
        Ok(VX_CUDA_OK)
    })
}

struct ResidentRelease {
    ctx: usize,
    release: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl ResidentRelease {
    fn new(ctx: *mut c_void, release: Option<unsafe extern "C" fn(*mut c_void)>) -> Self {
        Self {
            ctx: ctx as usize,
            release,
        }
    }
}

impl Drop for ResidentRelease {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: The caller transfers this context and callback exactly once.
            unsafe { release(self.ctx as *mut c_void) };
        }
    }
}

/// Open one file with an externally owned resident data plane and ordinary host metadata reads.
///
/// Device reads borrow the ranges without copying. Pinned-host reads issue one async H2D
/// without staging. A data-plane miss fails with its file offset, never falling back to disk.
/// Scans accept projections, row ranges, filters and selections by default. With
/// `VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS`, filters are rejected and only
/// selecting all rows or excluding an empty index list is allowed.
/// Ownership of `ctx` transfers on entry, including failure; `release(ctx)` runs exactly once
/// when the source and last derived handle are dropped, after CUDA consumers finish.
///
/// # Safety
/// `session` must be a live CUDA session with its context current. Path bytes and `n` aligned
/// range descriptors must be readable for this call (ranges may be null only when n is zero).
/// Each pointer must name immutable storage of at least length bytes on the indicated device
/// or CUDA page-locked host memory, valid until release. The callback must be thread-safe and
/// must not unwind, and must be non-null. Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_resident(
    session: *const vx_session,
    path: vx_view,
    ranges: *const vx_cuda_resident_range,
    n: usize,
    ctx: *mut c_void,
    release: Option<unsafe extern "C" fn(*mut c_void)>,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    let owner = Arc::new(ResidentRelease::new(ctx, release));
    try_or(error_out, ptr::null(), || {
        vortex_ensure!(release.is_some(), External: invalid_argument("resident source requires a release callback"));
        vortex_ensure!(n <= isize::MAX as usize / size_of::<vx_cuda_resident_range>(),
            External: invalid_argument("resident range count is too large"));
        vortex_ensure!(n == 0 || (!ranges.is_null() && ranges.is_aligned()),
            External: invalid_argument("null or unaligned resident ranges"));
        let ranges = if n == 0 {
            &[][..]
        } else {
            // SAFETY: Descriptor checks above; caller supplies n readable descriptors.
            unsafe { std::slice::from_raw_parts(ranges, n) }
        };
        let ranges = ranges
            .iter()
            .map(|r| vortex_cuda::ResidentRange {
                offset: r.offset,
                length: r.length,
                ptr: r.ptr as usize,
                location: r.location,
                device_ordinal: r.device_ordinal,
            })
            .collect();
        // SAFETY: Caller keeps the session and path live for this call.
        let (path, session) = unsafe { (path.as_str()?, vx_session_ref(session)?) };
        let session = existing_cuda_session(session)?;
        let size = std::fs::metadata(path)?.len();
        // SAFETY: Forward the caller's storage and lifetime contract.
        let file = ffi_runtime().block_on(unsafe {
            session
                .open_options()
                .with_cuda()
                .open_resident(path, ranges, owner)
        })?;
        let encoded_filters = file
            .session()
            .get::<CudaSession>()
            .integration_options()
            .encoded_filters;
        vx_data_source_from_resident_file(file, Some(size), session, encoded_filters)
    })
}

/// Open resident data ranges with metadata from a retained host reader of the same generation.
/// No pathname is reopened. Ownership and limits of `source` and `assembly_limits` follow
/// `vx_cuda_data_source_new_read_source`; both source and resident ownership transfer on entry.
///
/// Device reads borrow the ranges without copying. Pinned-host reads issue one async H2D
/// without staging. A data-plane miss fails with its file offset, never falling back to disk.
/// Scans accept projections, row ranges, filters and selections by default. With
/// `VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS`, filters are rejected and only
/// selecting all rows or excluding an empty index list is allowed.
/// Ownership of `ctx` transfers on entry, including failure; `release(ctx)` runs exactly once
/// when the source and last derived handle are dropped, after CUDA consumers finish.
///
/// # Safety
/// `session` must be a live CUDA session with its context current. `source`, `assembly_limits` and `n` aligned
/// range descriptors must be readable for this call (ranges may be null only when n is zero).
/// Each pointer must name immutable storage of at least length bytes on the indicated device
/// or CUDA page-locked host memory, valid until release. The callback must be thread-safe and
/// must not unwind, and must be non-null. Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_resident_read_source(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    ranges: *const vx_cuda_resident_range,
    n: usize,
    ctx: *mut c_void,
    release: Option<unsafe extern "C" fn(*mut c_void)>,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    let owner = Arc::new(ResidentRelease::new(ctx, release));
    try_or(error_out, ptr::null(), || {
        // Adopt host ownership before validation, including invalid session/range failures.
        // SAFETY: The caller supplies a readable descriptor and optional assembly limits.
        let (reader, size) =
            unsafe { vx_host_read_source_reader(session, source, assembly_limits) }?;
        vortex_ensure!(release.is_some(), External: invalid_argument("resident source requires a release callback"));
        vortex_ensure!(n <= isize::MAX as usize / size_of::<vx_cuda_resident_range>(),
            External: invalid_argument("resident range count is too large"));
        vortex_ensure!(n == 0 || (!ranges.is_null() && ranges.is_aligned()),
            External: invalid_argument("null or unaligned resident ranges"));
        let ranges = if n == 0 {
            &[][..]
        } else {
            // SAFETY: Descriptor checks above; caller supplies n readable descriptors.
            unsafe { std::slice::from_raw_parts(ranges, n) }
        };
        let ranges = ranges
            .iter()
            .map(|r| vortex_cuda::ResidentRange {
                offset: r.offset,
                length: r.length,
                ptr: r.ptr as usize,
                location: r.location,
                device_ordinal: r.device_ordinal,
            })
            .collect();
        // SAFETY: The caller keeps the session live for this call.
        let session = existing_cuda_session(unsafe { vx_session_ref(session) }?)?;
        // SAFETY: Forward the caller's storage and lifetime contract.
        let file = ffi_runtime().block_on(unsafe {
            session
                .open_options()
                .with_cuda()
                .open_resident_read(reader, ranges, owner)
        })?;
        let encoded_filters = file
            .session()
            .get::<CudaSession>()
            .integration_options()
            .encoded_filters;
        vx_data_source_from_resident_file(file, Some(size), session, encoded_filters)
    })
}

/// Open one file through caller-supplied host read callbacks with device-placed data reads.
///
/// Footer, zone-map and list-offset segments are read through the callbacks and kept on the host;
/// all other segments are read through the same callbacks, so the caller's I/O stack and cache supply the
/// bytes, then staged through the session's pinned pool to the device. Ownership transfer and
/// validation follow `vx_data_source_new_read_source`; non-NULL `assembly_limits` selects
/// `vx_data_source_new_read_source_with_assembly` semantics for reads above `max_read_bytes`.
/// Scans of the result accept and reject the same requests as `vx_cuda_data_source_new_path`
/// (projections and row ranges; no filters or selections), and batching and export are chosen the
/// same way.
///
/// # Safety
/// `session` must be a live CUDA session handle whose context is current. `source` and
/// `assembly_limits` must be readable or NULL; callbacks must obey the descriptor contract.
/// Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_read_source(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(error_out, ptr::null(), || {
        // Adopt the descriptor first so every later failure (including a null or non-CUDA
        // session) releases it exactly once, as the host openers do.
        // SAFETY: The caller supplies a readable descriptor and limits, and a null or live
        // session handle, for this call.
        let (reader, size) =
            unsafe { vx_host_read_source_reader(session, source, assembly_limits) }?;
        // SAFETY: Checked non-null by the reader helper; the caller keeps it live for this call.
        let session = existing_cuda_session(unsafe { vx_session_ref(session) }?)?;
        let file = ffi_runtime().block_on(
            session
                .open_options()
                .with_file_size(size)
                .with_cuda()
                .open_read(reader),
        )?;
        vx_data_source_from_file(file, Some(size), session, true)
    })
}

/// Open a device source using detached metadata from the same immutable file generation.
/// No footer is read. Control and data segments use the supplied reader without a tail stash.
/// Ownership of `source` transfers at entry, including on metadata/session validation failure.
/// NULL assembly limits disable assembly; serialized-only metadata must first be reparsed.
///
/// # Safety
/// `session` must be a live CUDA session with its context current. `metadata` must be live or
/// NULL; the caller must verify that it describes the reader's generation. Descriptor/limits
/// pointers must be readable or NULL and callbacks must obey the host-reader contract.
/// Non-null `error_out` must be writable for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_read_source_with_metadata(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    // SAFETY: Forward the caller's ownership, metadata and session contracts unchanged.
    unsafe {
        vx_cuda_data_source_new_read_source_scheduled(
            session,
            source,
            assembly_limits,
            metadata,
            0,
            error_out,
        )
    }
}

/// Metadata-backed device opener with independent logical width.
/// Zero keeps the original width; overrides require batched assembly and accept 1..63.
/// Descriptor ownership transfers before scheduling options are validated.
///
/// # Safety
/// Follows [`vx_cuda_data_source_new_read_source_with_metadata`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_read_source_scheduled(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    concurrency: u32,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(error_out, ptr::null(), || {
        // SAFETY: The caller supplies readable descriptor/limits and live or NULL handles.
        let (reader, size) = unsafe {
            vx_host_read_source_reader_scheduled(session, source, assembly_limits, concurrency)
        }?;
        vortex_ensure!(!metadata.is_null(), External: invalid_argument("missing file metadata"));
        // SAFETY: The reader helper checked the session; metadata is non-null and live.
        let session = existing_cuda_session(unsafe { vx_session_ref(session) }?)?;
        // SAFETY: The caller keeps this checked non-null metadata handle live for the call.
        let footer = unsafe { vx_file_metadata_footer(metadata) }?;
        let file = ffi_runtime().block_on(
            session
                .open_options()
                .with_file_size(size)
                .with_footer(footer)
                .with_cuda()
                .open_read(reader),
        )?;
        vx_data_source_from_file(file, Some(size), session, true)
    })
}

/// Copy ordered, literal field names, rejecting invalid views and duplicates. Zero selects all.
///
/// # Safety
///
/// Inputs passing null/alignment/size checks must reference `ncolumns` live views at `columns`,
/// with `len` readable bytes at each non-null name pointer.
unsafe fn scan_columns(columns: *const vx_view, ncolumns: usize) -> VortexResult<FieldNames> {
    if ncolumns == 0 {
        return Ok(FieldNames::default());
    }
    vortex_ensure!(
        !columns.is_null(),
        "null CUDA scan columns with nonzero count"
    );
    vortex_ensure!(columns.is_aligned(), "unaligned CUDA scan columns pointer");
    vortex_ensure!(
        ncolumns <= isize::MAX as usize / size_of::<vx_view>(),
        "CUDA scan column count is too large"
    );
    // SAFETY: Null, alignment, and size were checked; the caller guarantees readable views.
    let columns = unsafe { std::slice::from_raw_parts(columns, ncolumns) };
    let mut names = Vec::<FieldName>::with_capacity(ncolumns);
    let mut seen = HashSet::<&str>::with_capacity(ncolumns);
    for (index, column) in columns.iter().enumerate() {
        vortex_ensure!(
            column.len <= isize::MAX as usize,
            "CUDA scan column {index} name is too long"
        );
        // SAFETY: The caller guarantees readable name bytes. as_str checks null and UTF-8.
        let name = unsafe { column.as_str() }
            .map_err(|error| error.with_context(format!("invalid CUDA scan column {index}")))?;
        vortex_ensure!(seen.insert(name), "duplicate CUDA scan column: {name:?}");
        names.push(FieldName::from(name));
    }
    Ok(names.into())
}

fn projected_scan(
    file: &VortexFile,
    columns: FieldNames,
    batch_rows: usize,
) -> VortexResult<ScanBuilder<ArrayRef>> {
    let mut scan = file.scan()?;
    if !columns.is_empty() {
        let projection = select(columns, root()).bind(file.dtype())?.optimize()?;
        scan = scan.with_projection(projection);
    }
    let split_by = if batch_rows == 0 {
        SplitBy::Layout
    } else {
        SplitBy::RowCount(batch_rows)
    };
    Ok(scan.with_split_by(split_by))
}

struct CudaScanOptions {
    read_at_options: PooledFileReadAtOptions,
    direct_io: bool,
    batch_rows: usize,
    dictionary_export: DictionaryExport,
    varbin_export_layout: Option<VarBinExportLayout>,
    require_gpu_decode: bool,
}

/// Select export policies for one scan without mutating the shared session.
fn scan_export_ctx(
    session: &VortexSession,
    options: &CudaScanOptions,
) -> VortexResult<CudaExecutionCtx> {
    let ctx = CudaSession::create_execution_ctx(session)?
        .with_require_gpu_decode(options.require_gpu_decode)
        .with_dictionary_export(options.dictionary_export);
    Ok(match options.varbin_export_layout {
        Some(layout) => ctx.with_varbin_export_layout(layout),
        None => ctx,
    })
}

/// Parse scan settings; null selects defaults and unknown flags are rejected.
///
/// # Safety
///
/// Non-null `options` must point to an initialized, aligned `vx_cuda_scan_options`.
unsafe fn scan_options(options: *const vx_cuda_scan_options) -> VortexResult<CudaScanOptions> {
    let defaults = vx_cuda_scan_options::default();
    // SAFETY: The caller guarantees that a non-null options pointer is valid for this call.
    let options = unsafe { options.as_ref() }.unwrap_or(&defaults);
    vortex_ensure!(
        options.flags & !VX_CUDA_SCAN_KNOWN_FLAGS == 0,
        "unsupported CUDA scan option flags: {:#x}",
        options.flags & !VX_CUDA_SCAN_KNOWN_FLAGS
    );
    vortex_ensure!(
        options.flags
            & (VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE | VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE)
            != VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE | VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE,
        "conflicting CUDA dictionary export flags"
    );
    vortex_ensure!(
        options.flags & (VX_CUDA_SCAN_FLAG_VARBIN | VX_CUDA_SCAN_FLAG_VARBIN_VIEW)
            != VX_CUDA_SCAN_FLAG_VARBIN | VX_CUDA_SCAN_FLAG_VARBIN_VIEW,
        "conflicting CUDA VarBin export flags"
    );
    let read_at_options = PooledFileReadAtOptions::default();
    let read_at_options = if options.flags & VX_CUDA_SCAN_FLAG_DIRECT_IO == 0 {
        read_at_options
    } else {
        #[cfg(target_os = "linux")]
        {
            read_at_options.with_direct_io()
        }
        #[cfg(not(target_os = "linux"))]
        {
            return Err(vortex::error::vortex_err!(
                "direct CUDA file I/O is only supported on Linux"
            ));
        }
    };

    Ok(CudaScanOptions {
        require_gpu_decode: options.flags & VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE != 0,
        read_at_options,
        direct_io: options.flags & VX_CUDA_SCAN_FLAG_DIRECT_IO != 0,
        batch_rows: options.batch_rows,
        dictionary_export: if options.flags & VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE == 0 {
            DictionaryExport::Decode
        } else {
            DictionaryExport::Preserve
        },
        varbin_export_layout: if options.flags & VX_CUDA_SCAN_FLAG_VARBIN != 0 {
            Some(VarBinExportLayout::VarBin)
        } else if options.flags & VX_CUDA_SCAN_FLAG_VARBIN_VIEW != 0 {
            Some(VarBinExportLayout::VarBinView)
        } else {
            None
        },
    })
}

/// # Safety
/// Non-null `options` must point to an initialized, aligned `vx_cuda_scan_options`.
unsafe fn partition_scan_options(
    options: *const vx_cuda_scan_options,
) -> VortexResult<CudaScanOptions> {
    // SAFETY: The caller guarantees that non-null options remain initialized and readable.
    let options = unsafe { scan_options(options) }?;
    vortex_ensure!(
        !options.direct_io && options.batch_rows == 0,
        "CUDA partition scans do not support DIRECT_IO or batch_rows options"
    );
    Ok(options)
}

/// Export a borrowed Vortex array for cuDF's Arrow Device import path.
///
/// Returns `0` with independently owned `out_schema` and `out_array`. Pass them to cuDF, then
/// release both via their Arrow callbacks after import. Returns `1` on error, writing a `vx_error`
/// if `error_out` is non-null; free it with `vx_error_free`.
///
/// `out_array` is exported on `ARROW_DEVICE_CUDA`; struct arrays become table-shaped schemas,
/// non-struct arrays a single column field.
///
/// Export is stream-ordered; `out_array->sync_event` is valid until `out_array` is released.
///
/// # Safety
///
/// `session` and `array` must be valid borrowed handles created by `vortex-ffi`. `out_schema`
/// and `out_array` must be valid writable pointers. If `error_out` is non-null, it must be valid
/// for writing one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_array_export_arrow_device(
    session: *const vx_session,
    array: *const vx_array,
    out_schema: *mut FFI_ArrowSchema,
    out_array: *mut ArrowDeviceArray,
    error_out: *mut *mut vx_error,
) -> c_int {
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(!out_schema.is_null(), "null ArrowSchema output");
        vortex_ensure!(!out_array.is_null(), "null ArrowDeviceArray output");

        // SAFETY: The caller supplies a live borrowed session handle.
        let session = session_with_cuda(unsafe { vx_session_ref(session) }?);
        // SAFETY: The caller supplies a live borrowed array handle.
        let array = unsafe { vx_array_ref(array) }?.clone();
        let mut ctx = CudaSession::create_execution_ctx(session)?;
        let exported =
            futures::executor::block_on(array.export_device_array_with_schema(&mut ctx))?;

        // SAFETY: Both outputs are non-null and the caller guarantees writable storage.
        unsafe {
            ptr::write(out_schema, exported.schema);
            ptr::write(out_array, exported.array);
        }
        Ok(VX_CUDA_OK)
    })
}

/// Scan a Vortex partition as an Arrow C Device stream.
///
/// Consumes `partition`, even on error. Return codes and output ownership follow
/// `vx_cuda_scan_path_arrow_device_stream`.
/// Export policies are inherited from the session (dictionaries are preserved by default).
/// Null options in the `_with_options` entry point decode dictionaries; to retain the session's
/// default dictionary policy with options, pass `DICTIONARY_PRESERVE` explicitly.
/// Preserved dictionaries require every batch to share the first batch's dictionary shape;
/// otherwise `get_next` fails with "Arrow schema changed", including mixed dictionary/plain chunks.
///
/// # Safety
///
/// `session` must be null or a live borrowed handle created by `vortex-ffi`. `partition` must be null
/// or an owned partition handle created by `vortex-ffi`. `out_stream` must be null or a valid writable
/// pointer; null session/partition/output pointers return an error. If
/// `error_out` is non-null, it must be valid for writing one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream(
    session: *const vx_session,
    partition: *mut vx_partition,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The caller guarantees the borrowed inputs and writable outputs described above.
    unsafe {
        partition_scan_with_options(
            session,
            partition,
            ptr::null(),
            out_stream,
            error_out,
            |session, _| {
                let ctx = CudaSession::create_execution_ctx(session_with_cuda(session))?;
                Ok(move |stream| ArrowDeviceArrayStream::new(stream, ctx, ffi_runtime()))
            },
        )
    }
}

/// Scan a Vortex partition with explicit Arrow Device export policies.
///
/// Consumes `partition`, even on error. Null or zero-initialized `options` decodes dictionaries
/// and inherits the session's string/binary layout. `DIRECT_IO` and nonzero `batch_rows` are
/// rejected: partition I/O and splitting were configured when the partition was created.
/// With `DICTIONARY_PRESERVE`, every batch must share the first batch's dictionary shape;
/// otherwise `get_next` fails with "Arrow schema changed", including mixed dictionary/plain chunks.
/// Returns `0` on success or `1` on error; errors leave `out_stream` unchanged.
/// Release the stream and batches via Arrow callbacks and free errors with `vx_error_free`.
///
/// # Safety
///
/// `session` must be null or a live borrowed handle created by `vortex-ffi`. `partition` must be null
/// or an owned partition handle created by `vortex-ffi`. `out_stream` must be null or a valid
/// writable pointer; null session/partition/output pointers return an error. Non-null `options` must
/// point to an initialized, aligned `vx_cuda_scan_options` for this call. Non-null `error_out`
/// must be valid for writing one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream_with_options(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The caller guarantees the borrowed inputs and writable outputs described above.
    unsafe {
        partition_scan_with_options(
            session,
            partition,
            options,
            out_stream,
            error_out,
            |session, options| {
                let ctx = scan_export_ctx(session_with_cuda(session), options)?;
                Ok(move |stream| ArrowDeviceArrayStream::new(stream, ctx, ffi_runtime()))
            },
        )
    }
}

/// Physical carrier for one top-level decimal field. Borrowed only for the export call.
#[repr(C)]
pub struct vx_cuda_decimal_export_field {
    /// Exact UTF-8 field name.
    pub name: vx_view,
    /// Signed storage width, 32 or 64. Narrowing checks every valid value.
    pub bit_width: u32,
}

/// Like the options entry point, with named top-level checked decimal carriers.
/// The Arrow schema uses precision at most 9/18; callers restore SQL metadata.
///
/// # Safety
/// The options entry point's pointer requirements apply. `fields` describes `count` live
/// descriptors (null only with zero count), borrowed only for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream_with_decimal_fields(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    fields: *const vx_cuda_decimal_export_field,
    count: usize,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The caller guarantees borrowed inputs and writable outputs.
    unsafe {
        partition_scan_with_options(
            session,
            partition,
            options,
            out_stream,
            error_out,
            |session, options| {
                vortex_ensure!(
                    count <= 4096 && (count == 0 || !fields.is_null()),
                    "invalid decimal export fields"
                );
                let fields = if count == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(fields, count)
                };
                let mut seen: HashSet<String> = HashSet::default();
                let names = fields
                    .iter()
                    .map(|field| {
                        let name = field.name.as_str()?.to_owned();
                        vortex_ensure!(seen.insert(name.clone()), "duplicate decimal export field");
                        let target = match field.bit_width {
                            32 => DecimalType::I32,
                            64 => DecimalType::I64,
                            _ => return Err(vortex_err!("decimal export width must be 32 or 64")),
                        };
                        Ok((name, target))
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                let ctx = scan_export_ctx(session_with_cuda(session), options)?
                    .with_decimal_export_fields(names);
                Ok(move |stream| ArrowDeviceArrayStream::new(stream, ctx, ffi_runtime()))
            },
        )
    }
}

/// Physical carrier for an integer or DATE field. Borrowed only during stream construction.
#[repr(C)]
pub struct vx_cuda_integer_export_field {
    /// Top-level projected field name.
    pub name: vx_view,
    /// Output width: 8, 16, 32 or 64 bits.
    pub bit_width: u32,
    /// Whether the physical carrier is signed.
    pub is_signed: bool,
}

/// Export checked decimal carriers and preserve only named eligible string dictionaries.
/// The Arrow schema uses precision at most 9/18; callers restore SQL metadata.
///
/// # Safety
/// The options entry point's pointer requirements apply. `fields` describes `count` live
/// descriptors (null only with zero count), borrowed only for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream_with_fields(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    fields: *const vx_cuda_decimal_export_field,
    count: usize,
    dictionary_fields: *const vx_view,
    dictionary_count: usize,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: Forward the same borrowed descriptors and consuming partition contract.
    unsafe {
        vx_cuda_partition_scan_arrow_device_stream_with_carriers(
            session,
            partition,
            options,
            fields,
            count,
            dictionary_fields,
            dictionary_count,
            ptr::null(),
            0,
            out_stream,
            error_out,
        )
    }
}

/// Export checked integer/DATE and decimal carriers, preserving named eligible string dictionaries.
/// Callers restore logical SQL metadata. Unsupported integer producers fail explicitly.
///
/// # Safety
/// The options entry point's pointer requirements apply. All descriptor arrays are readable for
/// their counts (null only with zero count) and borrowed only during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream_with_carriers(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    fields: *const vx_cuda_decimal_export_field,
    count: usize,
    dictionary_fields: *const vx_view,
    dictionary_count: usize,
    integer_fields: *const vx_cuda_integer_export_field,
    integer_count: usize,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: Preserve the consuming partition and borrowed descriptor contracts.
    unsafe {
        vx_cuda_partition_scan_arrow_device_stream_with_fused_filter(
            session,
            partition,
            options,
            fields,
            count,
            dictionary_fields,
            dictionary_count,
            integer_fields,
            integer_count,
            ptr::null(),
            out_stream,
            error_out,
        )
    }
}

/// Fused ranges and thresholds are copied before returning. The partition is consumed even on error.
/// # Safety
/// Follows the carriers entry point; non-null fused options and ranges must be readable for their counts.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_partition_scan_arrow_device_stream_with_fused_filter(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    fields: *const vx_cuda_decimal_export_field,
    count: usize,
    dictionary_fields: *const vx_view,
    dictionary_count: usize,
    integer_fields: *const vx_cuda_integer_export_field,
    integer_count: usize,
    fused: *const vx_cuda_fused_filter_options,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
) -> c_int {
    // SAFETY: The caller guarantees borrowed inputs and writable outputs.
    unsafe {
        partition_scan_with_options(
            session,
            partition,
            options,
            out_stream,
            error_out,
            |session, options| {
                vortex_ensure!(
                    count <= 4096 && (count == 0 || !fields.is_null()),
                    "invalid decimal export fields"
                );
                let fields = if count == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(fields, count)
                };
                let mut seen: HashSet<String> = HashSet::default();
                let names = fields
                    .iter()
                    .map(|field| {
                        let name = field.name.as_str()?.to_owned();
                        vortex_ensure!(seen.insert(name.clone()), "duplicate decimal export field");
                        let target = match field.bit_width {
                            32 => DecimalType::I32,
                            64 => DecimalType::I64,
                            _ => return Err(vortex_err!("decimal export width must be 32 or 64")),
                        };
                        Ok((name, target))
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                vortex_ensure!(
                    dictionary_count <= 4096
                        && (dictionary_count == 0 || !dictionary_fields.is_null()),
                    "invalid dictionary export fields"
                );
                let dictionary_fields = if dictionary_count == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(dictionary_fields, dictionary_count)
                };
                let dictionary_names = dictionary_fields
                    .iter()
                    .map(|field| Ok(field.as_str()?.to_owned()))
                    .collect::<VortexResult<Vec<String>>>()?;
                vortex_ensure!(
                    integer_count <= 4096 && (integer_count == 0 || !integer_fields.is_null()),
                    "invalid integer export fields"
                );
                let integer_fields = if integer_count == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(integer_fields, integer_count)
                };
                let mut integer_seen: HashSet<String> = HashSet::default();
                let integer_names = integer_fields
                    .iter()
                    .map(|field| {
                        let name = field.name.as_str()?.to_owned();
                        vortex_ensure!(
                            integer_seen.insert(name.clone()) && !seen.contains(&name),
                            "duplicate integer/decimal export field"
                        );
                        let target = match (field.bit_width, field.is_signed) {
                            (8, true) => PType::I8,
                            (16, true) => PType::I16,
                            (32, true) => PType::I32,
                            (64, true) => PType::I64,
                            (8, false) => PType::U8,
                            (16, false) => PType::U16,
                            (32, false) => PType::U32,
                            (64, false) => PType::U64,
                            _ => {
                                return Err(vortex_err!("integer export width must be 8/16/32/64"));
                            }
                        };
                        Ok((name, target))
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                let mut ctx = scan_export_ctx(session_with_cuda(session), options)?
                    .with_integer_export_fields(integer_names)
                    .with_decimal_export_fields(names)
                    .with_dictionary_export_fields(dictionary_names);
                if let Some(fused) = fused.as_ref() {
                    vortex_ensure!(
                        fused.range_count <= 8
                            && fused.membership_count <= 8
                            && fused.equality_count <= 8,
                        "too many fused sources"
                    );
                    vortex_ensure!(
                        fused.range_count == 0 || !fused.ranges.is_null(),
                        "null fused range array"
                    );
                    vortex_ensure!(
                        fused.membership_count == 0 || !fused.membership.is_null(),
                        "null fused membership array"
                    );
                    vortex_ensure!(
                        fused.equality_count == 0 || !fused.equalities.is_null(),
                        "null fused equality array"
                    );
                    let ranges = if fused.range_count == 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(fused.ranges, fused.range_count)
                    }
                    .iter()
                    .map(|r| {
                        Ok(vortex_cuda::fused_filter::FusedRange {
                            name: r.name.as_str()?.to_owned(),
                            lo: r.lo,
                            hi: r.hi,
                        })
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                    let membership = if fused.membership_count == 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(fused.membership, fused.membership_count)
                    }
                    .iter()
                    .map(|m| copy_membership_source(m))
                    .collect::<VortexResult<Vec<_>>>()?;
                    let equalities = if fused.equality_count == 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(fused.equalities, fused.equality_count)
                    }
                    .iter()
                    .map(|e| {
                        vortex_ensure!(
                            e.value_count > 0 && !e.values.is_null(),
                            "empty/null equality constants"
                        );
                        Ok(vortex_cuda::fused_filter::FusedEquality {
                            name: e.name.as_str()?.to_owned(),
                            values: std::slice::from_raw_parts(e.values, e.value_count)
                                .iter()
                                .map(|v| Ok(v.as_str()?.as_bytes().to_vec()))
                                .collect::<VortexResult<Vec<_>>>()?,
                        })
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                    vortex_ensure!(
                        fused.filter_only_count <= fused.range_count
                            && (fused.filter_only_count == 0
                                || !fused.filter_only_fields.is_null()),
                        "invalid filter-only fields"
                    );
                    let filter_only_fields = if fused.filter_only_count == 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(
                            fused.filter_only_fields,
                            fused.filter_only_count,
                        )
                    }
                    .iter()
                    .map(|n| Ok(n.as_str()?.to_owned()))
                    .collect::<VortexResult<Vec<_>>>()?;
                    ctx = ctx.with_fused_filter(vortex_cuda::fused_filter::FusedFilterRequest {
                        ranges,
                        equalities,
                        membership,
                        projected_fields: None,
                        filter_only_fields,
                        whole_filter: fused.whole_filter,
                        max_selectivity: fused.max_selectivity,
                        full_route_max_selectivity: fused.full_route_max_selectivity,
                    })?;
                }
                Ok(move |stream| ArrowDeviceArrayStream::new(stream, ctx, ffi_runtime()))
            },
        )
    }
}

struct OwnedPartition(*mut vx_partition);

impl OwnedPartition {
    fn into_raw(mut self) -> *mut vx_partition {
        std::mem::replace(&mut self.0, ptr::null_mut())
    }
}

impl Drop for OwnedPartition {
    fn drop(&mut self) {
        // SAFETY: This guard owns the FFI handle until handoff; the destructor accepts null.
        unsafe { vx_partition_free(self.0) };
    }
}

/// Share validation and ownership handling with GPU-free failure tests.
///
/// # Safety
/// The pointer requirements are those of `vx_cuda_partition_scan_arrow_device_stream_with_options`.
unsafe fn partition_scan_with_options<Export>(
    session: *const vx_session,
    partition: *mut vx_partition,
    options: *const vx_cuda_scan_options,
    out_stream: *mut ArrowDeviceArrayStream,
    error_out: *mut *mut vx_error,
    prepare_export: impl FnOnce(&VortexSession, &CudaScanOptions) -> VortexResult<Export>,
) -> c_int
where
    Export: FnOnce(SendableArrayStream) -> ArrowDeviceArrayStream,
{
    try_or(error_out, VX_CUDA_ERR, || {
        vortex_ensure!(!partition.is_null(), "null vx_partition");
        // Drop through vortex-ffi on validation errors without executing the partition;
        // on success the stream helper takes ownership.
        let partition = OwnedPartition(partition);
        vortex_ensure!(!out_stream.is_null(), "null ArrowDeviceArrayStream output");
        // SAFETY: The caller keeps the borrowed options and session live for this call.
        let (options, session) =
            unsafe { (partition_scan_options(options)?, vx_session_ref(session)?) };
        let export = prepare_export(session, &options)?;
        // SAFETY: The helper consumes the live partition handle exactly once.
        let array_stream = unsafe { vx_partition_into_array_stream(partition.into_raw()) }?;
        let device_stream = export(array_stream);
        // SAFETY: The output is non-null and the caller guarantees writable storage.
        unsafe { ptr::write(out_stream, device_stream) };
        Ok(VX_CUDA_OK)
    })
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::ffi::CStr;
    use std::io::Write;
    use std::mem::MaybeUninit;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use futures::TryStreamExt;
    use parking_lot::Mutex;
    use rstest::rstest;
    use tempfile::NamedTempFile;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::memory::BufferAllocatorRef;
    use vortex::array::memory::MemorySessionExt;
    use vortex::array::memory::StaticBufferAllocator;
    use vortex::array::stats::Precision;
    use vortex::array::stream::ArrayStreamAdapter;
    use vortex::array::validity::Validity;
    use vortex::buffer::BitBuffer;
    use vortex::buffer::Buffer;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::NativePType;
    use vortex::dtype::Nullability;
    use vortex::error::VortexError;
    use vortex::error::VortexResult;
    use vortex::error::vortex_ensure_eq;
    use vortex::error::vortex_err;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::layout::LayoutStrategy;
    use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex::layout::layouts::table::TableStrategy;
    use vortex::layout::segments::SegmentFuture;
    use vortex::layout::segments::SegmentId;
    use vortex::layout::segments::SegmentSource;
    use vortex::scan::Partition;
    use vortex::scan::ScanRequest;
    use vortex_cuda::arrow::ARROW_DEVICE_CUDA;
    use vortex_cuda::arrow::ArrowArray;
    use vortex_cuda::arrow::release_device_array;
    use vortex_cuda::arrow::release_schema;
    use vortex_cuda_driver::CudaContext;
    use vortex_cuda_driver::event;
    use vortex_cuda_driver::memory;
    use vortex_cuda_driver::sys::CUevent;
    use vortex_cuda_macros::cuda_not_available;
    use vortex_cuda_macros::test as cuda_test;
    use vortex_ffi::vx_array_free as free_test_array;
    use vortex_ffi::vx_error_code;
    use vortex_ffi::vx_error_free;
    use vortex_ffi::vx_error_get_code;
    use vortex_ffi::vx_error_message;
    use vortex_ffi::vx_partition_new;
    use vortex_ffi::vx_session_free as free_test_session;

    use super::*;

    #[test]
    fn test_host_pool_concurrent_failure_tokens() {
        unsafe extern "C" fn fail(
            _ctx: *mut c_void,
            bytes: usize,
            _stream: *mut c_void,
            _pointer: *mut u64,
            failure: *mut u64,
        ) -> *mut c_void {
            unsafe {
                *failure = bytes as u64;
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn release(_ctx: *mut c_void) {}
        unsafe extern "C" fn release_failure(_ctx: *mut c_void, _token: u64) {}
        let pool = Arc::new(HostMemoryPool(Arc::new(HostMemoryPoolOwner(
            vx_cuda_memory_pool {
                pool: ptr::null_mut(),
                ctx: ptr::null_mut(),
                allocate: Some(fail),
                release_charge: Some(release),
                release_failure: Some(release_failure),
                release: Some(release),
            },
        ))));
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let threads = [17usize, 29].map(|bytes| {
                let pool = &pool;
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    let error = unsafe {
                        vortex_cuda::CudaMemoryPool::allocate(pool.as_ref(), bytes, ptr::null_mut())
                    }
                    .expect_err("callback fails");
                    assert!(
                        error
                            .to_string()
                            .contains(&format!("[vortex_pool_failure={bytes}]"))
                    );
                })
            });
            for thread in threads {
                thread.join().unwrap();
            }
        });
    }

    #[derive(Debug, Default)]
    struct FailureTokens {
        live: Mutex<HashSet<u64>>,
        released: AtomicUsize,
        contexts_released: AtomicUsize,
        fail_registration: bool,
    }

    fn failure_test_pool(state: Arc<FailureTokens>) -> HostMemoryPool {
        unsafe extern "C" fn fail(
            ctx: *mut c_void,
            bytes: usize,
            _stream: *mut c_void,
            _pointer: *mut u64,
            failure: *mut u64,
        ) -> *mut c_void {
            let state = unsafe { &*ctx.cast::<Arc<FailureTokens>>() };
            let token = if state.fail_registration {
                0
            } else {
                bytes as u64
            };
            if token != 0 {
                state.live.lock().insert(token);
            }
            unsafe { *failure = token };
            ptr::null_mut()
        }
        unsafe extern "C" fn release_failure(ctx: *mut c_void, token: u64) {
            let state = unsafe { &*ctx.cast::<Arc<FailureTokens>>() };
            state.live.lock().remove(&token);
            state.released.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "C" fn release_charge(_token: *mut c_void) {}
        unsafe extern "C" fn release(ctx: *mut c_void) {
            let state = unsafe { Box::from_raw(ctx.cast::<Arc<FailureTokens>>()) };
            state.contexts_released.fetch_add(1, Ordering::SeqCst);
        }
        HostMemoryPool(Arc::new(HostMemoryPoolOwner(vx_cuda_memory_pool {
            pool: ptr::null_mut(),
            ctx: Box::into_raw(Box::new(state)).cast(),
            allocate: Some(fail),
            release_charge: Some(release_charge),
            release_failure: Some(release_failure),
            release: Some(release),
        })))
    }

    fn failed_pool_allocation(pool: &HostMemoryPool, bytes: usize) -> VortexError {
        let error = unsafe { vortex_cuda::CudaMemoryPool::allocate(pool, bytes, ptr::null_mut()) }
            .expect_err("callback fails");
        assert!(
            std::error::Error::source(&error)
                .expect("typed allocation source")
                .is::<DeviceAllocationFailure>()
        );
        error
    }

    #[test]
    fn test_host_pool_dropped_failure_tokens() {
        let state = Arc::new(FailureTokens::default());
        let pool = failure_test_pool(Arc::clone(&state));
        let retained = Arc::new(failed_pool_allocation(&pool, 17));
        let other_split = failed_pool_allocation(&pool, 29);
        std::thread::scope(|scope| {
            for bytes in 100..164 {
                let pool = &pool;
                scope.spawn(move || drop(failed_pool_allocation(pool, bytes)));
            }
        });
        assert_eq!(state.released.load(Ordering::SeqCst), 64);
        assert_eq!(*state.live.lock(), HashSet::from_iter([17, 29]));
        try_or(ptr::null_mut(), (), || {
            Err::<(), _>(failed_pool_allocation(&pool, 222))
        });
        assert_eq!(*state.live.lock(), HashSet::from_iter([17, 29]));
        let shared = VortexError::from(Arc::clone(&retained));
        drop(retained);
        let mut ffi_error = ptr::null_mut();
        let status = try_or(&raw mut ffi_error, VX_CUDA_ERR, || {
            Err::<c_int, _>(shared.with_context("surfaced split"))
        });
        assert_eq!(status, VX_CUDA_ERR);
        assert!(!ffi_error.is_null());
        // Rust has exported the error but C++ has not handled it. It must still own token 17.
        drop(pool);
        drop(other_split);
        assert_eq!(*state.live.lock(), HashSet::from_iter([17]));
        assert_eq!(state.contexts_released.load(Ordering::SeqCst), 0);
        unsafe { vx_error_free(ffi_error) };
        assert!(state.live.lock().is_empty());
        assert_eq!(state.released.load(Ordering::SeqCst), 67);
        assert_eq!(state.contexts_released.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_host_pool_failure_registration_fallback() {
        let state = Arc::new(FailureTokens {
            fail_registration: true,
            ..Default::default()
        });
        let pool = failure_test_pool(Arc::clone(&state));
        let error = failed_pool_allocation(&pool, 17);
        assert!(
            error
                .to_string()
                .contains("failure-token registration failed")
        );
        assert!(error.to_string().contains("[vortex_pool_failure=0]"));
        drop(pool);
        assert_eq!(state.contexts_released.load(Ordering::SeqCst), 0);
        // Discarding an FFI error is also an ownership boundary.
        try_or(ptr::null_mut(), (), || Err::<(), _>(error));
        assert!(state.live.lock().is_empty());
        assert_eq!(state.released.load(Ordering::SeqCst), 0);
        assert_eq!(state.contexts_released.load(Ordering::SeqCst), 1);
    }

    #[cuda_test]
    fn test_host_pool_stream_failure_tokens_live_until_release() -> VortexResult<()> {
        let session = VortexSession::default().with_some(CudaSession::try_default()?);
        for checked in [false, true] {
            let state = Arc::new(FailureTokens::default());
            let pool = failure_test_pool(Arc::clone(&state));
            let errors = vec![
                Err::<ArrayRef, _>(failed_pool_allocation(&pool, 17)),
                Err(failed_pool_allocation(&pool, 29)),
            ];
            let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
            let arrays = ArrayStreamAdapter::new(dtype, futures::stream::iter(errors)).boxed();
            let mut ctx = CudaSession::create_execution_ctx(&session)?;
            if checked {
                ctx = ctx.with_integer_export_fields(vec![("key".into(), PType::I32)]);
            }
            let mut stream = ArrowDeviceArrayStream::new(arrays, ctx, ffi_runtime());
            let mut array = ArrowDeviceArray::empty();
            let get_next = stream.get_next.expect("get_next");
            assert_ne!(unsafe { get_next(&raw mut stream, &raw mut array) }, 0);
            assert!(stream_error(&mut stream).contains("[vortex_pool_failure=17]"));
            assert_eq!(*state.live.lock(), HashSet::from_iter([17, 29]));
            if checked {
                // Re-polling a checked failure must retain the same owned error, rather
                // than converting it into an unowned string and releasing its token.
                assert_ne!(unsafe { get_next(&raw mut stream, &raw mut array) }, 0);
                assert!(stream_error(&mut stream).contains("[vortex_pool_failure=17]"));
                assert_eq!(state.released.load(Ordering::SeqCst), 0);
            }
            drop(pool);
            assert_eq!(state.contexts_released.load(Ordering::SeqCst), 0);
            unsafe { stream.release.expect("release")(&raw mut stream) };
            assert!(state.live.lock().is_empty());
            assert_eq!(state.released.load(Ordering::SeqCst), 2);
            assert_eq!(state.contexts_released.load(Ordering::SeqCst), 1);
        }
        Ok(())
    }

    #[test]
    fn test_stream_identity_requires_matching_ordinal_and_context() -> VortexResult<()> {
        // These address tokens exercise the production predicate only, never CUDA APIs.
        let mut first = 0u8;
        let mut second = 0u8;
        let first = (&raw mut first).cast();
        let second = (&raw mut second).cast();
        validate_identity(7, 7, first, Some(first), first)?;
        assert!(validate_identity(-1, 7, first, Some(first), first).is_err());
        assert!(validate_identity(3, 7, first, Some(first), first).is_err());
        assert!(validate_identity(7, 7, first, None, first).is_err());
        assert!(validate_identity(7, 7, first, Some(second), first).is_err());
        assert!(validate_identity(7, 7, first, Some(first), second).is_err());
        Ok(())
    }

    #[test]
    fn test_session_device_and_stream_validation_reject_invalid_inputs_without_cuda() {
        let mut error = ptr::null_mut();
        // SAFETY: Outputs are writable; null inputs are explicitly accepted for validation.
        unsafe {
            assert!(vx_cuda_session_new_on_device(-1, &raw mut error).is_null());
            assert!(!error.is_null());
            assert_eq!(
                vx_error_get_code(error),
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            );
            assert!(take_error_message(error).unwrap().contains("nonnegative"));
            error = ptr::null_mut();
            assert_eq!(
                vx_cuda_session_validate_stream(ptr::null(), 0, ptr::null_mut(), &raw mut error),
                VX_CUDA_ERR
            );
            assert!(!error.is_null());
            assert_eq!(
                vx_error_get_code(error),
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            );
            assert!(take_error_message(error).is_some());
            let session = test_session(VortexSession::default());
            error = ptr::null_mut();
            assert_eq!(
                vx_cuda_session_validate_stream(session, 0, ptr::null_mut(), &raw mut error),
                VX_CUDA_ERR
            );
            assert!(!error.is_null());
            assert_eq!(
                vx_error_get_code(error),
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            );
            assert!(take_error_message(error).unwrap().contains("no CUDA state"));
            assert!(
                vx_session_ref(session)
                    .unwrap()
                    .get_opt::<CudaSession>()
                    .is_none()
            );
            free_test_session(session);
        }
        assert!(CudaSession::try_new(i32::MAX as usize + 1).is_err());
    }

    fn cuda_result<T>(result: Result<T, vortex_cuda_driver::DriverError>) -> VortexResult<T> {
        result.map_err(|error| vortex_err!("CUDA test setup failed: {error}"))
    }

    struct RestoreContext(Option<sys::CUcontext>);
    impl Drop for RestoreContext {
        fn drop(&mut self) {
            // SAFETY: The captured caller context remains externally owned; null unbinds.
            if let Err(error) = unsafe {
                vortex_cuda_driver::device::set_current_context(self.0.unwrap_or(ptr::null_mut()))
            } {
                // Preserve any original test error or panic. Reporting is best effort so a
                // broken stderr cannot panic during cleanup or mask the original failure.
                let _report_result = writeln!(
                    std::io::stderr().lock(),
                    "Failed to restore CUDA context during test cleanup: {error}"
                );
            }
        }
    }

    #[cuda_test]
    fn test_selected_session_restores_context_and_rejects_foreign_streams() -> VortexResult<()> {
        cuda_result(vortex_cuda_driver::device::init())?;
        let _restore = RestoreContext(cuda_result(vortex_cuda_driver::device::current_context())?);
        let other = cuda_result(CudaContext::new_non_primary(0, 0))?;
        let other_stream = cuda_result(other.new_stream())?;
        let selected = CudaSession::try_new(0)?;
        assert_eq!(
            cuda_result(vortex_cuda_driver::device::current_context())?,
            Some(other.cu_ctx())
        );
        assert!(CudaSession::try_new(i32::MAX as usize).is_err());
        assert_eq!(
            cuda_result(vortex_cuda_driver::device::current_context())?,
            Some(other.cu_ctx())
        );
        let producer = selected.stream()?;
        assert_eq!(producer.context().ordinal(), 0);
        assert_eq!(producer.context().cu_ctx(), selected.context().cu_ctx());
        let selected_stream = cuda_result(selected.context().new_stream())?;
        let mut error = ptr::null_mut();
        // SAFETY: The error output is writable; the constructor returns an owned handle.
        let session = unsafe { vx_cuda_session_new_on_device(0, &raw mut error) };
        assert!(!session.is_null());
        assert!(error.is_null());
        // SAFETY: Session and both owned streams remain live throughout each validation call.
        unsafe {
            assert_eq!(
                vx_cuda_session_validate_stream(
                    session,
                    0,
                    selected_stream.cu_stream().cast(),
                    &raw mut error
                ),
                VX_CUDA_OK
            );
            assert!(error.is_null());
            assert_eq!(
                vx_cuda_session_validate_stream(
                    session,
                    0,
                    other_stream.cu_stream().cast(),
                    &raw mut error
                ),
                VX_CUDA_ERR
            );
            assert!(
                take_error_message(error)
                    .unwrap()
                    .contains("stream context")
            );
            cuda_result(other.bind_to_thread())?;
            error = ptr::null_mut();
            assert_eq!(
                vx_cuda_session_validate_stream(
                    session,
                    0,
                    selected_stream.cu_stream().cast(),
                    &raw mut error
                ),
                VX_CUDA_ERR
            );
            assert!(
                take_error_message(error)
                    .unwrap()
                    .contains("current CUDA context")
            );
            assert_eq!(
                cuda_result(vortex_cuda_driver::device::current_context())?,
                Some(other.cu_ctx())
            );
            cuda_result(selected_stream.context().bind_to_thread())?;
            for stream in [
                ptr::null_mut(),
                ptr::without_provenance_mut(1),
                ptr::without_provenance_mut(2),
            ] {
                error = ptr::null_mut();
                assert_eq!(
                    vx_cuda_session_validate_stream(session, 0, stream, &raw mut error),
                    VX_CUDA_ERR
                );
                assert!(
                    take_error_message(error)
                        .unwrap()
                        .contains("explicit non-default")
                );
            }
            error = ptr::null_mut();
            assert_eq!(
                vx_cuda_session_validate_stream(
                    session,
                    1,
                    selected_stream.cu_stream().cast(),
                    &raw mut error
                ),
                VX_CUDA_ERR
            );
            assert!(take_error_message(error).unwrap().contains("device ID"));
            free_test_session(session);
        }
        drop(producer);
        drop(selected_stream);
        drop(other_stream);
        drop(other);
        Ok(())
    }

    fn test_session(session: VortexSession) -> *mut vx_session {
        Box::into_raw(Box::new(session)).cast::<vx_session>()
    }

    fn test_array(array: impl IntoArray) -> *const vx_array {
        Box::into_raw(Box::new(array.into_array())).cast::<vx_array>()
    }

    fn stream_error(stream: &mut ArrowDeviceArrayStream) -> String {
        // SAFETY: The callback and returned C string belong to this live stream.
        unsafe {
            stream
                .get_last_error
                .and_then(|callback| callback(stream).as_ref())
                .map(|message| CStr::from_ptr(message).to_string_lossy().into_owned())
                .unwrap_or_default()
        }
    }

    fn stream_schema(stream: &mut ArrowDeviceArrayStream) -> FFI_ArrowSchema {
        let mut schema = FFI_ArrowSchema::empty();
        let get_schema = stream.get_schema.expect("missing get_schema");
        // SAFETY: This live stream owns the callback; schema is writable.
        assert_eq!(
            unsafe { get_schema(stream, (&raw mut schema).cast()) },
            0,
            "{}",
            stream_error(stream)
        );
        schema
    }

    /// # Safety
    /// `session` and `array` must be valid borrowed FFI handles for the duration of the call.
    unsafe fn export_array(
        session: *const vx_session,
        array: *const vx_array,
    ) -> (FFI_ArrowSchema, ArrowDeviceArray) {
        let mut error = ptr::null_mut();
        let mut schema = FFI_ArrowSchema::empty();
        let mut device_array = ArrowDeviceArray::empty();
        // SAFETY: The caller guarantees valid handles; all outputs are live and writable.
        let status = unsafe {
            vx_cuda_array_export_arrow_device(
                session,
                array,
                &raw mut schema,
                &raw mut device_array,
                &raw mut error,
            )
        };
        assert_eq!(status, VX_CUDA_OK);
        assert!(error.is_null());
        (schema, device_array)
    }

    fn view(value: &str) -> vx_view {
        vx_view {
            ptr: value.as_ptr().cast(),
            len: value.len(),
        }
    }

    fn names(values: &[&str]) -> VortexResult<FieldNames> {
        let views: Vec<_> = values.iter().map(|name| view(name)).collect();
        // SAFETY: All views and their string bytes remain live throughout parsing.
        unsafe { scan_columns(views.as_ptr(), views.len()) }
    }

    fn assert_error<T>(result: VortexResult<T>, message: &str) {
        let error = result.err().expect("expected an error");
        assert!(error.to_string().contains(message), "{error}");
    }

    fn session() -> VortexSession {
        VortexSession::default().with_handle(ffi_runtime().handle())
    }

    fn table() -> VortexResult<StructArray> {
        StructArray::try_new(
            ["ids", "unused", "値.x"].into(),
            vec![
                PrimitiveArray::from_iter(0u32..5).into_array(),
                PrimitiveArray::from_iter([1.0f64, 2.0, 3.0, 4.0, 5.0]).into_array(),
                PrimitiveArray::from_option_iter([Some(10i64), None, Some(30), None, Some(50)])
                    .into_array(),
            ],
            5,
            Validity::NonNullable,
        )
    }

    fn file_bytes(
        session: &VortexSession,
        array: ArrayRef,
        strategy: Arc<dyn LayoutStrategy>,
    ) -> VortexResult<ByteBuffer> {
        let mut bytes = ByteBufferMut::empty();
        ffi_runtime().block_on(
            session
                .write_options()
                .with_strategy(strategy)
                .write(&mut bytes, array.to_array_stream()),
        )?;
        Ok(bytes.freeze())
    }

    fn open_file(
        session: &VortexSession,
        array: ArrayRef,
        strategy: Arc<dyn LayoutStrategy>,
    ) -> VortexResult<VortexFile> {
        session
            .open_options()
            .open_buffer(file_bytes(session, array, strategy)?)
    }

    fn flat_ids_file(session: &VortexSession, rows: u32) -> VortexResult<VortexFile> {
        let ids = PrimitiveArray::from_iter(0..rows).into_array();
        let rows = ids.len();
        let input = StructArray::try_new(["ids"].into(), vec![ids], rows, Validity::NonNullable)?
            .into_array();
        open_file(session, input, Arc::new(FlatLayoutStrategy::default()))
    }

    struct RejectSegments {
        inner: Arc<dyn SegmentSource>,
        forbidden: Vec<SegmentId>,
        rejected: AtomicUsize,
    }

    impl SegmentSource for RejectSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            if self.forbidden.contains(&id) {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                return Box::pin(async move {
                    Err(vortex_err!("unselected column segment requested: {id}"))
                });
            }
            self.inner.request(id)
        }
    }

    /// # Safety
    /// `error` must be null or an owned FFI error, consumed by this call.
    unsafe fn take_error_message(error: *mut vx_error) -> Option<String> {
        if error.is_null() {
            return None;
        }
        // SAFETY: The error remains live while its message is copied, then is freed exactly once.
        let message = unsafe { vx_error_message(error).as_str() }
            .map(str::to_owned)
            .unwrap_or_else(|error| error.to_string());
        unsafe { vx_error_free(error) };
        Some(message)
    }

    struct OwnedDeviceStream(ArrowDeviceArrayStream);

    impl Drop for OwnedDeviceStream {
        fn drop(&mut self) {
            if let Some(release) = self.0.release {
                // SAFETY: This owner holds the live stream and releases it exactly once.
                unsafe { release(&raw mut self.0) };
            }
        }
    }

    fn open_stream(
        session: &VortexSession,
        path: &str,
        options: &vx_cuda_scan_options,
        columns: &[&str],
    ) -> OwnedDeviceStream {
        let mut output = MaybeUninit::<ArrowDeviceArrayStream>::uninit();
        let mut error = ptr::null_mut();
        let handle = test_session(session.clone());
        let columns: Vec<_> = columns.iter().map(|name| view(name)).collect();
        // SAFETY: All borrowed inputs and writable outputs are live for this call.
        let status = unsafe {
            vx_cuda_scan_path_arrow_device_stream_projected(
                handle,
                view(path),
                options,
                columns.as_ptr(),
                columns.len(),
                output.as_mut_ptr(),
                &raw mut error,
            )
        };
        // SAFETY: This call owns both the session handle and any returned error.
        let message = unsafe {
            free_test_session(handle);
            take_error_message(error)
        };
        assert_eq!(
            status,
            VX_CUDA_OK,
            "{}",
            message.as_deref().unwrap_or("no FFI error")
        );
        // SAFETY: A successful call initialized the stream, which owns its session state.
        let stream = OwnedDeviceStream(unsafe { output.assume_init() });
        assert!(message.is_none(), "unexpected FFI error: {message:?}");
        assert!(stream.0.release.is_some(), "missing release");
        stream
    }

    /// # Safety
    /// `array` must be a live Arrow primitive array of `T` on the current CUDA context.
    /// Its producer's sync event must have completed before this call.
    unsafe fn read_primitive<T: NativePType>(
        array: &ArrowArray,
        nullability: Nullability,
    ) -> VortexResult<ArrayRef> {
        assert!(array.release.is_some());
        assert!(array.dictionary.is_null());
        assert_eq!(array.n_buffers, 2);
        assert_eq!(array.n_children, 0);
        assert!(!array.buffers.is_null());
        let len = usize::try_from(array.length)?;
        let offset = usize::try_from(array.offset)?;
        // SAFETY: The live primitive array owns two buffer pointers.
        let buffers = unsafe { std::slice::from_raw_parts(array.buffers, 2) };
        let mut values = vec![T::default(); offset + len];
        // SAFETY: The synchronized data buffer contains offset + len values of T and remains live.
        unsafe { memory::memcpy_dtoh_sync(&mut values, buffers[1] as u64) }
            .map_err(|error| vortex_err!("copying Arrow values: {error}"))?;

        let validity = if buffers[0].is_null() {
            assert_eq!(array.null_count, 0);
            match nullability {
                Nullability::NonNullable => Validity::NonNullable,
                Nullability::Nullable => Validity::AllValid,
            }
        } else {
            let mut bytes = vec![0u8; (offset + len).div_ceil(8)];
            // SAFETY: The synchronized bitmap covers offset + len bits and remains live.
            unsafe { memory::memcpy_dtoh_sync(&mut bytes, buffers[0] as u64) }
                .map_err(|error| vortex_err!("copying Arrow validity: {error}"))?;
            let bits = BitBuffer::new_with_offset(ByteBuffer::from(bytes), len, offset);
            assert_eq!(array.null_count, i64::try_from(len - bits.true_count())?);
            match nullability {
                Nullability::NonNullable => {
                    assert_eq!(array.null_count, 0);
                    Validity::NonNullable
                }
                Nullability::Nullable => Validity::from(bits),
            }
        };
        Ok(PrimitiveArray::new(Buffer::from(values).slice(offset..), validity).into_array())
    }

    /// Wait for a live exported array before reading its device buffers.
    fn synchronize_device_array(array: &ArrowDeviceArray) -> VortexResult<Arc<CudaContext>> {
        assert_eq!(array.device_type, ARROW_DEVICE_CUDA);
        let context = CudaContext::new(usize::try_from(array.device_id)?)
            .map_err(|error| vortex_err!("opening Arrow device context: {error}"))?;
        context
            .bind_to_thread()
            .map_err(|error| vortex_err!("binding Arrow device context: {error}"))?;
        if !array.sync_event.is_null() {
            // SAFETY: Arrow's CUDA sync_event points to a live event handle owned by this batch.
            unsafe { event::synchronize(*array.sync_event.cast::<CUevent>()) }
                .map_err(|error| vortex_err!("waiting for Arrow device batch: {error}"))?;
        }
        Ok(context)
    }

    /// Read the fixture's projected Int64/UInt32 columns through the public Arrow Device ABI.
    ///
    /// # Safety
    /// `array` must be a live batch from the fixture's projected stream, with its schema checked.
    unsafe fn read_projected_batch(array: &ArrowDeviceArray) -> VortexResult<ArrayRef> {
        let _context = synchronize_device_array(array)?;
        let array = &array.array;
        assert!(array.dictionary.is_null());
        assert_eq!(array.offset, 0);
        assert_eq!(array.null_count, 0);
        assert_eq!(array.n_children, 2);
        assert!(!array.children.is_null());
        // SAFETY: The live struct owns two children matching the previously checked schema.
        let fields = unsafe {
            let values = (*array.children).as_ref().expect("missing values child");
            let ids = (*array.children.add(1))
                .as_ref()
                .expect("missing ids child");
            assert_eq!(values.length, array.length);
            assert_eq!(ids.length, array.length);
            vec![
                read_primitive::<i64>(values, Nullability::Nullable)?,
                read_primitive::<u32>(ids, Nullability::NonNullable)?,
            ]
        };
        Ok(StructArray::try_new(
            ["値.x", "ids"].into(),
            fields,
            usize::try_from(array.length)?,
            Validity::NonNullable,
        )?
        .into_array())
    }

    fn read_projected_batches(stream: &mut ArrowDeviceArrayStream) -> VortexResult<Vec<ArrayRef>> {
        let get_next = stream.get_next.expect("missing get_next");
        let mut batches = Vec::new();
        loop {
            let mut array = ArrowDeviceArray::empty();
            // SAFETY: This live stream owns the callback; array is writable.
            let status = unsafe { get_next(stream, &raw mut array) };
            vortex_ensure_eq!(status, 0, "get_next failed: {}", stream_error(stream));
            if array.array.release.is_none() {
                break;
            }
            // SAFETY: The fixture's schema was checked, and this batch remains live during readback.
            let batch = unsafe { read_projected_batch(&array) };
            release_device_array(&mut array);
            batches.push(batch?);
        }
        Ok(batches)
    }

    #[test]
    fn test_projection_names_are_owned_and_zero_count_means_all() -> VortexResult<()> {
        let parsed = {
            let name = String::from("値.x");
            names(&[&name, "ids", ""])?
        };
        assert_eq!(parsed, ["値.x", "ids", ""]);
        // SAFETY: Zero count ignores the pointer, including a null pointer.
        assert!(unsafe { scan_columns(ptr::null(), 0) }?.is_empty());
        let empty = vx_view {
            ptr: ptr::null(),
            len: 0,
        };
        // SAFETY: A null, zero-length view is a valid empty name.
        assert_eq!(unsafe { scan_columns(&raw const empty, 1) }?, [""]);
        Ok(())
    }

    #[test]
    fn test_projection_rejects_invalid_names_and_counts() {
        let invalid_utf8 = vx_view {
            ptr: [0xffu8].as_ptr().cast(),
            len: 1,
        };
        let null_name = vx_view {
            ptr: ptr::null(),
            len: 1,
        };
        let long_name = vx_view {
            ptr: "x".as_ptr().cast(),
            len: usize::MAX,
        };
        let duplicate = String::from("x");
        let aligned = [view("x"), view(&duplicate)];
        let misaligned = aligned.as_ptr().cast::<u8>().wrapping_add(1).cast();
        for (columns, count, message) in [
            (ptr::null(), 1, "null CUDA scan columns"),
            (aligned.as_ptr(), usize::MAX, "column count is too large"),
            (misaligned, 1, "unaligned CUDA scan columns"),
            (&raw const invalid_utf8, 1, "invalid utf-8"),
            (&raw const null_name, 1, "null vx_view pointer"),
            (&raw const long_name, 1, "name is too long"),
            (aligned.as_ptr(), 2, "duplicate CUDA scan column: \"x\""),
        ] {
            // SAFETY: Invalid pointer/length combinations must be rejected before dereferencing;
            // all remaining views and bytes are live.
            assert_error(unsafe { scan_columns(columns, count) }, message);
        }
    }

    #[test]
    fn test_projected_scan_zero_batch_rows_preserves_large_layout_span() -> VortexResult<()> {
        let session = session();
        // Exceed the default scan split cap to catch accidentally leaving it enabled.
        let file = flat_ids_file(&session, 1_000_000)?;
        for columns in [names(&[])?, names(&["ids"])?] {
            let splits = projected_scan(&file, columns, 0)?.full_file_splits()?;
            assert_eq!(splits, [0, 1_000_000]);
        }
        Ok(())
    }

    #[test]
    fn test_projected_scan_exact_batch_rows_with_final_tail() -> VortexResult<()> {
        let session = session();
        let file = flat_ids_file(&session, 10)?;
        for columns in [names(&[])?, names(&["ids"])?] {
            let batches: Vec<ArrayRef> = ffi_runtime().block_on(
                projected_scan(&file, columns, 3)?
                    .into_array_stream()?
                    .try_collect(),
            )?;
            let lengths: Vec<_> = batches.iter().map(|batch| batch.len()).collect();
            assert_eq!(lengths, [3, 3, 3, 1]);
            let mut offset = 0u32;
            for batch in batches {
                let end = offset + u32::try_from(batch.len())?;
                let expected = StructArray::from_fields(&[(
                    "ids",
                    PrimitiveArray::from_iter(offset..end).into_array(),
                )])?;
                assert_arrays_eq!(batch, expected, &mut session.create_execution_ctx());
                offset = end;
            }
        }
        Ok(())
    }

    #[test]
    fn test_projection_cpu_never_requests_unselected_column_segments() -> VortexResult<()> {
        let session = session();
        let input = table()?;
        let columns = names(&["値.x", "ids"])?;
        let expected = input.project(columns.as_ref())?.into_array();
        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let strategy = Arc::new(TableStrategy::new(Arc::clone(&flat), flat));
        let file = open_file(&session, input.into_array(), strategy)?;
        // TableStrategy writes one flat child per column, so child 1 is exactly the unused column.
        let children = file.footer().layout().children()?;
        let forbidden = children[1].segment_ids();
        assert!(!forbidden.is_empty());
        let source = Arc::new(RejectSegments {
            inner: file.segment_source(),
            forbidden,
            rejected: AtomicUsize::new(0),
        });
        let file = file.with_segment_source(Arc::<RejectSegments>::clone(&source));
        let actual = ffi_runtime().block_on(
            projected_scan(&file, columns, 2)?
                .into_array_stream()?
                .read_all(),
        )?;
        assert_arrays_eq!(actual, expected, &mut session.create_execution_ctx());
        assert_eq!(source.rejected.load(Ordering::Relaxed), 0);
        // The same reader must fail without projection, proving the guard actually observes reads.
        assert_error(
            ffi_runtime().block_on(
                projected_scan(&file, names(&[])?, 0)?
                    .into_array_stream()?
                    .read_all(),
            ),
            "unselected column segment requested",
        );
        assert!(source.rejected.load(Ordering::Relaxed) > 0);
        Ok(())
    }

    #[test]
    fn test_projection_ffi_validation_without_cuda() {
        let mut stream = ArrowDeviceArrayStream {
            device_type: -1,
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::null_mut(),
        };
        let mut error = ptr::null_mut();
        // SAFETY: Output pointers are writable; invalid columns must fail before session/path use.
        let status = unsafe {
            vx_cuda_scan_path_arrow_device_stream_projected(
                ptr::null(),
                view(""),
                ptr::null(),
                ptr::null(),
                1,
                &raw mut stream,
                &raw mut error,
            )
        };
        // SAFETY: This call owns the returned error and frees it exactly once.
        let message = unsafe { take_error_message(error) }.expect("missing FFI error");
        assert_eq!(status, VX_CUDA_ERR, "{message}");
        assert!(
            message.contains("null CUDA scan columns with nonzero count"),
            "{message}"
        );
        assert_eq!(stream.device_type, -1);
        assert!(stream.release.is_none());
        error = ptr::null_mut();
        // SAFETY: Null output is rejected before any other input is used; error is writable.
        assert_eq!(
            unsafe {
                vx_cuda_scan_path_arrow_device_stream_projected(
                    ptr::null(),
                    view(""),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    &raw mut error,
                )
            },
            VX_CUDA_ERR
        );
        // SAFETY: This call owns the returned error and frees it exactly once.
        let message = unsafe { take_error_message(error) }.expect("missing FFI error");
        assert!(
            message.contains("null ArrowDeviceArrayStream output"),
            "{message}"
        );
    }

    /// Fails the first request for each segment, then delegates; counts every request.
    struct FlakySegments {
        inner: Arc<dyn SegmentSource>,
        seen: Mutex<HashSet<SegmentId>>,
        requests: AtomicUsize,
    }

    impl SegmentSource for FlakySegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requests.fetch_add(1, Ordering::Relaxed);
            if self.seen.lock().insert(id) {
                return Box::pin(async move { Err(vortex_err!("transient failure for {id}")) });
            }
            self.inner.request(id)
        }
    }

    #[test]
    fn test_reused_cuda_flat_reader_retains_no_results_across_scans() -> VortexResult<()> {
        // A reused reader must not pin decoded arrays or failures: a transient failure is
        // retried by the next scan, and each scan requests its segments again.
        let session = session();
        register_cuda_layout(&session);
        let input = table()?.into_array();
        let file = open_file(&session, input.clone(), cuda_write_strategy(&session, 2))?;
        let flaky = Arc::new(FlakySegments {
            inner: file.segment_source(),
            seen: Default::default(),
            requests: AtomicUsize::new(0),
        });
        let reader = file
            .with_segment_source(Arc::<FlakySegments>::clone(&flaky))
            .layout_reader()?;
        let scan = || -> VortexResult<Vec<ArrayRef>> {
            ffi_runtime().block_on(
                ScanBuilder::new(session.clone(), Arc::clone(&reader))
                    .into_array_stream()?
                    .try_collect(),
            )
        };
        assert!(scan().is_err(), "first scan sees the transient failures");
        let first = flaky.requests.load(Ordering::Relaxed);
        let batches = scan()?;
        let actual = ChunkedArray::try_new(batches, input.dtype().clone())?.into_array();
        assert_arrays_eq!(actual, input, &mut session.create_execution_ctx());
        let second = flaky.requests.load(Ordering::Relaxed) - first;
        drop(scan()?);
        let third = flaky.requests.load(Ordering::Relaxed) - first - second;
        assert!(second > 0);
        assert_eq!(third, second, "every scan requests its segments again");
        Ok(())
    }

    unsafe extern "C" fn count_release(context: *mut c_void) {
        // SAFETY: The context is the leaked counter installed by `counted_descriptor`.
        unsafe { &*context.cast::<AtomicUsize>() }.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn fail_read(
        _: *mut c_void,
        _: *mut vortex_ffi::vx_host_read_range,
        _: usize,
        _: *mut std::ffi::c_char,
        _: usize,
    ) -> i32 {
        1
    }

    fn counted_descriptor(released: &'static AtomicUsize) -> vx_host_read_source {
        vx_host_read_source {
            context: ptr::from_ref(released).cast_mut().cast(),
            release: Some(count_release),
            read_ranges: Some(fail_read),
            size: 4096,
            max_batch_ranges: 1,
            max_read_bytes: 4096,
            max_concurrent_reads: 1,
            max_inflight_bytes: 4096,
        }
    }

    #[test]
    fn test_cuda_read_source_releases_descriptor_once_without_cuda_session() {
        // Null and CPU-only sessions fail after adoption, so the caller's owner is released
        // exactly once and no CUDA state is created implicitly.
        let cpu = test_session(session());
        for handle in [ptr::null(), cpu.cast_const()] {
            let released: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
            let source = counted_descriptor(released);
            let mut error = ptr::null_mut();
            // SAFETY: The descriptor and error output are valid for this call.
            let ds = unsafe {
                vx_cuda_data_source_new_read_source(
                    handle,
                    &raw const source,
                    ptr::null(),
                    &raw mut error,
                )
            };
            assert!(ds.is_null());
            // SAFETY: A failed call returns an owned error.
            let message = unsafe { take_error_message(error) }.unwrap();
            assert!(
                message.contains("session"),
                "unexpected error for {handle:?}: {message}"
            );
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }
        // SAFETY: The CPU session handle is live and owned by this test.
        let reader = unsafe { vx_session_ref(cpu) }.unwrap();
        assert!(reader.get_opt::<CudaSession>().is_none());
        unsafe { vortex_ffi::vx_session_free(cpu) };
    }

    #[test]
    fn test_cuda_metadata_read_source_releases_descriptor_on_invalid_handles() {
        let cpu = test_session(session());
        for handle in [ptr::null(), cpu.cast_const()] {
            let released: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
            let source = counted_descriptor(released);
            let mut error = ptr::null_mut();
            // SAFETY: All descriptors and output pointers are live; NULL metadata is rejected.
            let ds = unsafe {
                vx_cuda_data_source_new_read_source_with_metadata(
                    handle,
                    &raw const source,
                    ptr::null(),
                    ptr::null(),
                    &raw mut error,
                )
            };
            assert!(ds.is_null());
            // SAFETY: A failed opener returns an owned error.
            assert!(unsafe { take_error_message(error) }.is_some());
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }
        // SAFETY: This is the owned CPU session created for this test.
        unsafe { free_test_session(cpu) };
    }

    #[test]
    fn fused_ffi_membership_callback_applied_declined_error_and_prior() -> VortexResult<()> {
        struct Probe {
            keys: Vec<i64>,
            mode: i32,
        }
        unsafe extern "C" fn probe(
            ctx: *mut c_void,
            keys: *const c_void,
            key_type: vx_cuda_key_type,
            rows: i64,
            prior: *const u32,
            _stream: *mut c_void,
            out: *mut u32,
        ) -> c_int {
            // This ABI-only test supplies host buffers; production supplies device buffers.
            let ctx = unsafe { &*ctx.cast::<Probe>() };
            if ctx.mode != 0 {
                return ctx.mode;
            }
            if !matches!(key_type, vx_cuda_key_type::VX_CUDA_KEY_I64) {
                return -2;
            }
            let Ok(rows) = usize::try_from(rows) else {
                return -2;
            };
            let keys = unsafe { std::slice::from_raw_parts(keys.cast::<i64>(), rows) };
            let out = unsafe { std::slice::from_raw_parts_mut(out, rows.div_ceil(32)) };
            out.fill(0);
            for (r, k) in keys.iter().enumerate() {
                if ctx.keys.contains(k)
                    && (prior.is_null() || unsafe { *prior.add(r / 32) } & (1 << (r % 32)) != 0)
                {
                    out[r / 32] |= 1 << (r % 32);
                }
            }
            0
        }
        let mut context = Probe {
            keys: vec![1, 7],
            mode: 0,
        };
        let name = "key";
        let source = vx_cuda_membership_source {
            name: vx_view {
                ptr: name.as_ptr().cast(),
                len: name.len(),
            },
            ctx: (&raw mut context).cast(),
            probe: Some(probe),
            selectivity_rank: 0,
            num_keys: 2,
            generation: 42,
        };
        let parsed = unsafe { copy_membership_source(&source) }?;
        assert_eq!(parsed.generation, Some(42));
        let unknown = vx_cuda_membership_source {
            generation: 0,
            ..source
        };
        assert_eq!(
            unsafe { copy_membership_source(&unknown) }?.generation,
            None
        );
        let keys = [1i64, 3, 7, 1, 9];
        let mut output = [0u32];
        let prior = [0b00111u32];
        assert!((parsed.probe)(
            keys.as_ptr() as u64,
            PType::I64,
            keys.len(),
            prior.as_ptr() as u64,
            0,
            output.as_mut_ptr() as u64
        )?);
        assert_eq!(output, [0b00101]); // includes zero tail bits
        context.mode = 1;
        assert!(!(parsed.probe)(
            keys.as_ptr() as u64,
            PType::I64,
            keys.len(),
            0,
            0,
            output.as_mut_ptr() as u64
        )?);
        context.mode = -1;
        assert!(
            (parsed.probe)(
                keys.as_ptr() as u64,
                PType::I64,
                keys.len(),
                0,
                0,
                output.as_mut_ptr() as u64
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn integration_options_accept_all_flag_combinations() -> VortexResult<()> {
        assert_eq!(
            vx_cuda_integration_options::default().parse()?,
            vortex_cuda::IntegrationOptions::default()
        );
        for disabled in 0..256 {
            let options = vx_cuda_integration_options { disabled }.parse()?;
            assert_eq!(options.engine_types, disabled & 1 == 0);
            assert_eq!(options.engine_memory, disabled & 2 == 0);
            assert_eq!(options.prepared_scans, disabled & 4 == 0);
            assert_eq!(options.encoded_filters, disabled & 8 == 0);
            assert_eq!(options.fused_filter, disabled & 16 != 0);
            assert_eq!(options.fused_decline_memo, disabled & 32 == 0);
            assert_eq!(options.fused_membership, disabled & 64 == 0);
            assert_eq!(options.fused_strings, disabled & 128 == 0);
        }
        assert!(
            vx_cuda_integration_options { disabled: 256 }
                .parse()
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_resident_read_source_releases_both_owners_on_failure() {
        let cpu = test_session(session());
        for handle in [ptr::null(), cpu.cast_const()] {
            for invalid_ranges in [false, true] {
                let host_released = Box::leak(Box::new(AtomicUsize::new(0)));
                let resident_released = Box::leak(Box::new(AtomicUsize::new(0)));
                let source = counted_descriptor(host_released);
                let mut error = ptr::null_mut();
                // SAFETY: Live descriptors/counters; null ranges with nonzero count are rejected.
                let ds = unsafe {
                    vx_cuda_data_source_new_resident_read_source(
                        handle,
                        &raw const source,
                        ptr::null(),
                        ptr::null(),
                        usize::from(invalid_ranges),
                        ptr::from_ref(resident_released).cast_mut().cast(),
                        Some(count_release),
                        &raw mut error,
                    )
                };
                assert!(ds.is_null());
                // SAFETY: Failed calls return one owned error.
                assert!(unsafe { take_error_message(error) }.is_some());
                assert_eq!(host_released.load(Ordering::SeqCst), 1);
                assert_eq!(resident_released.load(Ordering::SeqCst), 1);
            }
        }
        // SAFETY: This test owns the CPU-only session handle.
        unsafe { vortex_ffi::vx_session_free(cpu) };
    }

    #[test]
    fn test_cuda_path_source_rejects_export_options_and_cpu_sessions() {
        let cpu = test_session(session());
        let open = |options: &vx_cuda_scan_options| {
            let mut error = ptr::null_mut();
            // SAFETY: Live session, readable options and path bytes, writable error output.
            let ds = unsafe {
                vx_cuda_data_source_new_path(
                    cpu,
                    view("/nonexistent.vortex"),
                    options,
                    &raw mut error,
                )
            };
            assert!(ds.is_null());
            // SAFETY: A failed call returns an owned error.
            unsafe { take_error_message(error) }.unwrap()
        };
        for options in [
            vx_cuda_scan_options {
                flags: VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE,
                ..Default::default()
            },
            vx_cuda_scan_options {
                batch_rows: 8,
                ..Default::default()
            },
        ] {
            assert!(open(&options).contains("only VX_CUDA_SCAN_FLAG_DIRECT_IO"));
        }
        let message = open(&vx_cuda_scan_options::default());
        assert!(message.contains("no CUDA state"), "{message}");
        // SAFETY: The CPU session handle is live and owned by this test.
        unsafe { vortex_ffi::vx_session_free(cpu) };
    }

    #[test]
    fn test_register_layout_reads_cuda_flat_without_gpu() -> VortexResult<()> {
        let writer = session();
        register_cuda_layout(&writer);
        let input = table()?.into_array();
        let bytes = file_bytes(&writer, input.clone(), cuda_write_strategy(&writer, 2))?;

        let reader = session();
        let unregistered = (|| -> VortexResult<Vec<ArrayRef>> {
            let file = session().open_options().open_buffer(bytes.clone())?;
            ffi_runtime().block_on(file.scan()?.into_array_stream()?.try_collect())
        })();
        assert!(unregistered.is_err(), "CUDA-flat read without registration");
        let handle = test_session(reader.clone());
        let mut error = ptr::null_mut();
        // SAFETY: The handle is live and the error output is writable.
        unsafe {
            assert_eq!(vx_cuda_register_layout(handle, &raw mut error), VX_CUDA_OK);
            assert!(error.is_null());
            // Repeated registration is a no-op.
            assert_eq!(vx_cuda_register_layout(handle, &raw mut error), VX_CUDA_OK);
            assert!(error.is_null());
            assert_eq!(
                vx_cuda_register_layout(ptr::null(), &raw mut error),
                VX_CUDA_ERR
            );
            assert!(!error.is_null());
            vx_error_free(error);
            vortex_ffi::vx_session_free(handle);
        }
        let file = reader.open_options().open_buffer(bytes)?;
        let batches: Vec<ArrayRef> =
            ffi_runtime().block_on(file.scan()?.into_array_stream()?.try_collect())?;
        let actual = ChunkedArray::try_new(batches, input.dtype().clone())?.into_array();
        assert_arrays_eq!(actual, input, &mut reader.create_execution_ctx());
        Ok(())
    }

    #[cuda_test]
    fn test_projection_gpu_values_and_validity() -> VortexResult<()> {
        let session = session().with_some(CudaSession::try_default()?);
        register_cuda_layout(&session);
        let input = table()?;
        let columns = ["値.x", "ids"];
        let expected = input.project(names(&columns)?.as_ref())?.into_array();
        let mut file = NamedTempFile::new()?;
        file.write_all(&file_bytes(
            &session,
            input.into_array(),
            cuda_write_strategy(&session, 5),
        )?)?;
        let path = file
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("non-UTF-8 test path"))?;
        let options = vx_cuda_scan_options {
            batch_rows: 2,
            ..Default::default()
        };
        let mut stream = open_stream(&session, path, &options, &columns);
        // The stream must retain its session state after the caller releases its session.
        drop(session);
        let schema = stream_schema(&mut stream.0);
        let expected_fields = vec![
            Field::new("値.x", DataType::Int64, true),
            Field::new("ids", DataType::UInt32, false),
        ];
        assert_eq!(Schema::try_from(&schema)?, Schema::new(expected_fields));
        let batches = read_projected_batches(&mut stream.0)?;
        assert_eq!(
            batches.iter().map(|batch| batch.len()).collect::<Vec<_>>(),
            [2, 2, 1]
        );
        let actual = ChunkedArray::try_new(batches, expected.dtype().clone())?.into_array();
        assert_arrays_eq!(
            actual,
            expected,
            &mut VortexSession::default().create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_scan_options_default_to_buffered_io() -> VortexResult<()> {
        let options = vx_cuda_scan_options::default();

        for pointer in [ptr::null(), &raw const options] {
            // SAFETY: Each pointer is either null or points to the live options above.
            let parsed = unsafe { scan_options(pointer) }?;
            assert_eq!(parsed.read_at_options, PooledFileReadAtOptions::default());
            assert_eq!(parsed.batch_rows, 0);
            assert_eq!(parsed.dictionary_export, DictionaryExport::Decode);
            assert_eq!(parsed.varbin_export_layout, None);
        }
        Ok(())
    }

    #[test]
    // Direct I/O adds a second case only on Linux.
    #[cfg_attr(not(target_os = "linux"), expect(clippy::single_element_loop))]
    fn test_maps_scan_options() -> VortexResult<()> {
        let buffered = PooledFileReadAtOptions::default();
        for (flags, batch_rows, read_at_options) in [
            (0, 8192, buffered),
            #[cfg(target_os = "linux")]
            (VX_CUDA_SCAN_FLAG_DIRECT_IO, 0, buffered.with_direct_io()),
        ] {
            let options = vx_cuda_scan_options { flags, batch_rows };
            // SAFETY: options lives for the duration of parsing.
            let parsed = unsafe { scan_options(&raw const options) }?;
            assert_eq!(parsed.read_at_options, read_at_options, "flags={flags}");
            assert_eq!(parsed.batch_rows, batch_rows, "flags={flags}");
        }
        Ok(())
    }

    #[test]
    fn test_gpu_decode_options() -> VortexResult<()> {
        let zero = vx_cuda_scan_options::default();
        for options in [ptr::null(), &raw const zero] {
            // SAFETY: the non-null pointer refers to the live initialized options.
            assert!(!unsafe { scan_options(options) }?.require_gpu_decode);
        }
        for required in [false, true] {
            for parse in [scan_options, partition_scan_options] {
                let options = vx_cuda_scan_options {
                    flags: if required {
                        VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE
                    } else {
                        0
                    },
                    batch_rows: 0,
                };
                // SAFETY: options remains live and initialized.
                let parsed = unsafe { parse(&raw const options) }?;
                assert_eq!(parsed.require_gpu_decode, required);
            }
        }
        assert_eq!(VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE, 256);
        Ok(())
    }

    #[vortex_cuda_macros::test]
    fn scan_context_respects_decode_options() -> VortexResult<()> {
        let session = VortexSession::default().with_some(CudaSession::try_default()?);
        let original = session.get::<CudaSession>().context().cu_ctx();
        for required in [false, true] {
            for parse in [scan_options, partition_scan_options] {
                let options = vx_cuda_scan_options {
                    flags: VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE
                        | VX_CUDA_SCAN_FLAG_VARBIN_VIEW
                        | if required {
                            VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE
                        } else {
                            0
                        },
                    batch_rows: 0,
                };
                // SAFETY: options remains live and initialized.
                let parsed = unsafe { parse(&raw const options) }?;
                let mut ctx = scan_export_ctx(&session, &parsed)?;
                assert_eq!(ctx.require_gpu_decode(), required);
                assert!(Arc::ptr_eq(
                    session.get::<CudaSession>().pinned_buffer_pool(),
                    ctx.execution_ctx()
                        .session()
                        .get::<CudaSession>()
                        .pinned_buffer_pool(),
                ));
                assert_eq!(ctx.stream().context().cu_ctx(), original);
                let array = DictArray::try_new(
                    PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
                    VarBinViewArray::from_iter_str(["short", "a longer out-of-line string"])
                        .into_array(),
                )?
                .into_array();
                let mut exported =
                    ffi_runtime().block_on(array.export_device_array_with_schema(&mut ctx))?;
                let field = Field::try_from(&exported.schema)?;
                assert!(
                    matches!(field.data_type(), DataType::Dictionary(_, values) if **values == DataType::Utf8View)
                );
                release_device_array(&mut exported.array);
                release_schema(&mut exported.schema);
            }
        }
        assert!(!CudaSession::create_execution_ctx(&session)?.require_gpu_decode());
        Ok(())
    }

    #[test]
    fn test_scan_options_reject_unknown_flags() {
        for flags in [
            1 << 9,
            1 << 10,
            1 << 31,
            VX_CUDA_SCAN_FLAG_DIRECT_IO | (1 << 10),
        ] {
            let options = vx_cuda_scan_options {
                flags,
                batch_rows: 0,
            };
            // SAFETY: options remains live throughout parsing.
            let error = unsafe { scan_options(&raw const options) }
                .err()
                .expect("unknown flags must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("unsupported CUDA scan option flags"),
                "{error}"
            );
        }
    }

    struct TrackedPartition {
        drops: Arc<AtomicUsize>,
        executions: Arc<AtomicUsize>,
    }

    impl Drop for TrackedPartition {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl Partition for TrackedPartition {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn index(&self) -> usize {
            0
        }

        fn row_count(&self) -> Precision<u64> {
            Precision::Exact(0)
        }

        fn byte_size(&self) -> Precision<u64> {
            Precision::Exact(0)
        }

        fn execute(self: Box<Self>) -> VortexResult<SendableArrayStream> {
            self.executions.fetch_add(1, Ordering::SeqCst);
            Err(vortex_err!("tracked partition execution failed"))
        }
    }

    enum NullArgument {
        None,
        Stream,
        Partition,
        Session,
        Error,
    }

    #[rstest]
    #[case::unknown_low(1 << 10, 0, false, NullArgument::None, "unsupported CUDA scan option flags: 0x400")]
    #[case::unknown_high(1 << 31, 0, false, NullArgument::None, "unsupported CUDA scan option flags: 0x80000000")]
    #[case::conflicting_dictionary(VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE | VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE, 0, false, NullArgument::None, "conflicting CUDA dictionary export flags")]
    #[case::conflicting_varbin(VX_CUDA_SCAN_FLAG_VARBIN | VX_CUDA_SCAN_FLAG_VARBIN_VIEW, 0, false, NullArgument::None, "conflicting CUDA VarBin export flags")]
    #[case::batch_rows(
        0,
        64,
        false,
        NullArgument::None,
        "CUDA partition scans do not support DIRECT_IO or batch_rows options"
    )]
    #[cfg_attr(
        target_os = "linux",
        case::direct_io(
            VX_CUDA_SCAN_FLAG_DIRECT_IO,
            0,
            false,
            NullArgument::None,
            "CUDA partition scans do not support DIRECT_IO or batch_rows options"
        )
    )]
    #[case::null_stream(
        0,
        0,
        false,
        NullArgument::Stream,
        "null ArrowDeviceArrayStream output"
    )]
    #[case::null_partition(0, 0, false, NullArgument::Partition, "null vx_partition")]
    #[case::null_session(0, 0, false, NullArgument::Session, "null vx_session")]
    #[case::null_error(1 << 10, 0, false, NullArgument::Error, "")]
    #[case::legacy_null_stream(
        0,
        0,
        true,
        NullArgument::Stream,
        "null ArrowDeviceArrayStream output"
    )]
    #[case::legacy_null_partition(0, 0, true, NullArgument::Partition, "null vx_partition")]
    #[case::legacy_null_session(0, 0, true, NullArgument::Session, "null vx_session")]
    #[case::legacy_null_error(0, 0, true, NullArgument::Error, "")]
    fn test_partition_scan_failure_consumes_without_execution(
        #[case] flags: u32,
        #[case] batch_rows: usize,
        #[case] legacy: bool,
        #[case] null: NullArgument,
        #[case] message: &str,
    ) {
        let drops = Arc::new(AtomicUsize::new(0));
        let executions = Arc::new(AtomicUsize::new(0));
        let partition = if matches!(null, NullArgument::Partition) {
            ptr::null_mut()
        } else {
            vx_partition_new(Box::new(TrackedPartition {
                drops: Arc::clone(&drops),
                executions: Arc::clone(&executions),
            }))
        };
        let session = test_session(VortexSession::default());
        let options = vx_cuda_scan_options { flags, batch_rows };
        let mut stream = ArrowDeviceArrayStream {
            device_type: -42,
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::dangling_mut::<u8>().cast(),
        };
        let mut error = ptr::null_mut();
        // SAFETY: Live handles and outputs are provided except the deliberately null argument.
        // The entry point consumes the partition, including on failure.
        unsafe {
            let session_input = if matches!(null, NullArgument::Session)
                || (legacy && matches!(null, NullArgument::Error))
            {
                ptr::null()
            } else {
                session
            };
            let output = if matches!(null, NullArgument::Stream) {
                ptr::null_mut()
            } else {
                &raw mut stream
            };
            let error_out = if matches!(null, NullArgument::Error) {
                ptr::null_mut()
            } else {
                &raw mut error
            };
            let status = if legacy {
                vx_cuda_partition_scan_arrow_device_stream(
                    session_input,
                    partition,
                    output,
                    error_out,
                )
            } else {
                vx_cuda_partition_scan_arrow_device_stream_with_options(
                    session_input,
                    partition,
                    &raw const options,
                    output,
                    error_out,
                )
            };
            assert_eq!(status, VX_CUDA_ERR);
            if matches!(null, NullArgument::Error) {
                assert!(error.is_null());
            } else {
                assert!(!error.is_null());
                let view = vx_error_message(error);
                let text =
                    std::str::from_utf8(std::slice::from_raw_parts(view.ptr.cast(), view.len))
                        .expect("error message is UTF-8");
                assert!(text.contains(message), "{text}");
                vx_error_free(error);
            }
            free_test_session(session);
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            usize::from(!partition.is_null())
        );
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert_eq!(stream.device_type, -42);
        assert_eq!(stream.private_data, ptr::dangling_mut::<u8>().cast());
        assert!(stream.get_schema.is_none());
        assert!(stream.get_next.is_none());
        assert!(stream.get_last_error.is_none());
        assert!(stream.release.is_none());
    }

    #[rstest]
    #[case::context_failure(false, 0, "export context setup failed")]
    #[case::execution_failure(true, 1, "tracked partition execution failed")]
    fn test_partition_scan_preparation_and_execution_failures(
        #[case] prepare_succeeds: bool,
        #[case] expected_executions: usize,
        #[case] message: &str,
    ) {
        let drops = Arc::new(AtomicUsize::new(0));
        let executions = Arc::new(AtomicUsize::new(0));
        let partition = vx_partition_new(Box::new(TrackedPartition {
            drops: Arc::clone(&drops),
            executions: Arc::clone(&executions),
        }));
        let session = test_session(VortexSession::default());
        let options = vx_cuda_scan_options::default();
        let mut stream = ArrowDeviceArrayStream {
            device_type: -42,
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::dangling_mut::<u8>().cast(),
        };
        let mut error = ptr::null_mut();
        let mut preparations = 0;
        // SAFETY: All handles and outputs are live; the shared entry point body consumes partition.
        // Only CUDA context setup is substituted so execution failures can run without a GPU.
        let status = unsafe {
            partition_scan_with_options(
                session,
                partition,
                &raw const options,
                &raw mut stream,
                &raw mut error,
                |_, _| {
                    preparations += 1;
                    vortex_ensure!(prepare_succeeds, "export context setup failed");
                    Ok(|_| unreachable!("failed execution must not construct an Arrow stream"))
                },
            )
        };
        // SAFETY: This test owns the returned error and borrowed session and frees each once.
        let text = unsafe {
            free_test_session(session);
            take_error_message(error)
        }
        .expect("missing FFI error");
        assert_eq!(status, VX_CUDA_ERR);
        assert!(text.contains(message), "{text}");
        assert_eq!(preparations, 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(executions.load(Ordering::SeqCst), expected_executions);
        assert_eq!(stream.device_type, -42);
        assert_eq!(stream.private_data, ptr::dangling_mut::<u8>().cast());
        assert!(stream.get_schema.is_none());
        assert!(stream.get_next.is_none());
        assert!(stream.get_last_error.is_none());
        assert!(stream.release.is_none());
    }

    #[cuda_test]
    fn test_scan_context_preserves_session_resources_and_policy() -> VortexResult<()> {
        // A distinct allocator detects accidental reconstruction of a default session.
        let allocator = BufferAllocatorRef::new(StaticBufferAllocator);
        let session = VortexSession::default()
            .with_some(CudaSession::try_default()?)
            .with_allocator(allocator.clone());
        // SAFETY: Null options selects defaults.
        let options = unsafe { scan_options(ptr::null()) }?;
        let mut ctx = scan_export_ctx(session_with_cuda(&session), &options)?;

        assert_eq!(
            session.get::<CudaSession>().dictionary_export(),
            DictionaryExport::Preserve
        );
        assert!(ctx.execution_ctx().allocator().ptr_eq(&allocator));
        let export_session = ctx.execution_ctx().session();
        assert!(Arc::ptr_eq(
            session.get::<CudaSession>().pinned_buffer_pool(),
            export_session.get::<CudaSession>().pinned_buffer_pool(),
        ));
        let array = DictArray::try_new(
            PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
            PrimitiveArray::from_iter([10i32, 20]).into_array(),
        )?
        .into_array();
        let mut exported =
            ffi_runtime().block_on(array.export_device_array_with_schema(&mut ctx))?;
        release_device_array(&mut exported.array);
        assert_eq!(
            Field::try_from(&exported.schema)?.data_type(),
            &DataType::Int32
        );
        Ok(())
    }

    #[cuda_test]
    fn test_export_primitive_arrow_device() -> VortexResult<()> {
        let session = test_session(VortexSession::default());
        let array = test_array(PrimitiveArray::from_iter(0u32..5));
        // SAFETY: Both handles remain live until cleanup below.
        let (mut schema, mut device_array) = unsafe { export_array(session, array) };

        let field = Field::try_from(&schema)?;
        assert_eq!(field, Field::new("", DataType::UInt32, false));
        assert_eq!(device_array.array.length, 5);
        assert_eq!(device_array.array.n_buffers, 2);
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(device_array.reserved, [0; 3]);
        assert!(device_array.array.release.is_some());

        let _context = synchronize_device_array(&device_array)?;
        // SAFETY: The checked schema describes the live, synchronized UInt32 export.
        let actual =
            unsafe { read_primitive::<u32>(&device_array.array, Nullability::NonNullable) }?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter(0u32..5),
            &mut VortexSession::default().create_execution_ctx()
        );
        unsafe {
            release_device_array(&mut device_array);
            release_schema(&mut schema);
            free_test_array(array);
            free_test_session(session);
        }
        Ok(())
    }

    #[cuda_test]
    fn test_export_struct_arrow_device_table() -> VortexResult<()> {
        let session = test_session(VortexSession::default());
        let array = test_array(StructArray::try_new(
            ["ids", "values"].into(),
            vec![
                PrimitiveArray::from_iter(0u32..3).into_array(),
                PrimitiveArray::from_iter([10i64, 20, 30]).into_array(),
            ],
            3,
            Validity::NonNullable,
        )?);
        // SAFETY: Both handles remain live until cleanup below.
        let (mut schema, mut device_array) = unsafe { export_array(session, array) };

        let arrow_schema = Schema::try_from(&schema)?;
        assert_eq!(
            arrow_schema,
            Schema::new(vec![
                Field::new("ids", DataType::UInt32, false),
                Field::new("values", DataType::Int64, false)
            ])
        );

        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(device_array.reserved, [0; 3]);
        assert_eq!(device_array.array.length, 3);
        assert_eq!(device_array.array.n_buffers, 1);
        assert_eq!(device_array.array.n_children, 2);
        assert!(device_array.array.release.is_some());

        let _context = synchronize_device_array(&device_array)?;
        let children = unsafe { std::slice::from_raw_parts(device_array.array.children, 2) };
        // SAFETY: Both children match the checked schema and their producer event is complete.
        let actual_ids = unsafe { read_primitive::<u32>(&*children[0], Nullability::NonNullable) }?;
        let actual_values =
            unsafe { read_primitive::<i64>(&*children[1], Nullability::NonNullable) }?;
        let mut ctx = VortexSession::default().create_execution_ctx();
        assert_arrays_eq!(actual_ids, PrimitiveArray::from_iter(0u32..3), &mut ctx);
        assert_arrays_eq!(
            actual_values,
            PrimitiveArray::from_iter([10i64, 20, 30]),
            &mut ctx
        );
        for child in children {
            let child = unsafe { &**child };
            assert_eq!(child.length, 3);
            assert_eq!(child.n_buffers, 2);
            assert!(child.release.is_some());
        }

        unsafe {
            release_device_array(&mut device_array);
            assert!(device_array.array.release.is_none());
            release_schema(&mut schema);
            free_test_array(array);
            free_test_session(session);
        }
        Ok(())
    }

    #[test]
    fn test_cuda_session_mem_pool_rejects_null_session() {
        let mut error = ptr::null_mut();
        // SAFETY: Null sessions are rejected; the error output is writable.
        let pool = unsafe { vx_cuda_session_mem_pool(ptr::null(), &raw mut error) };
        assert!(pool.is_null());
        // SAFETY: This call owns the returned error and frees it exactly once.
        let message = unsafe { take_error_message(error) }.expect("missing FFI error");
        assert!(message.contains("null vx_session"), "{message}");
    }

    #[cuda_test]
    fn test_cuda_session_mem_pool_overrides() -> VortexResult<()> {
        unsafe extern "C" fn release_session(ctx: *mut c_void) {
            // SAFETY: The external pool owns the private session handle until release.
            unsafe { free_test_session(ctx.cast()) };
        }

        let cuda = CudaSession::try_default()?;
        let context_pool = cuda.context().mem_pool().cast::<c_void>();
        let base = test_session(VortexSession::default().with_some(cuda));
        let mut error = ptr::null_mut();
        // SAFETY: The base session stays live throughout. The private session owns the
        // borrowed pool and transfers to the external session through its release callback.
        unsafe {
            assert_eq!(vx_cuda_session_mem_pool(base, &raw mut error), context_pool);
            assert!(error.is_null());
            let private = vx_cuda_session_with_integration_options(
                base,
                vx_cuda_integration_options {
                    disabled: VX_CUDA_INTEGRATION_DISABLE_ENGINE_MEMORY,
                },
                &raw mut error,
            );
            assert!(error.is_null());
            let pool = vx_cuda_session_mem_pool(private, &raw mut error);
            assert!(error.is_null());
            assert!(!pool.is_null());
            assert_ne!(pool, context_pool);
            let external = vx_cuda_session_with_memory_pool(
                base,
                vx_cuda_memory_pool {
                    pool,
                    ctx: private.cast(),
                    allocate: None,
                    release_charge: None,
                    release_failure: None,
                    release: Some(release_session),
                },
                &raw mut error,
            );
            assert!(error.is_null());
            assert_eq!(vx_cuda_session_mem_pool(external, &raw mut error), pool);
            assert!(error.is_null());
            free_test_session(external);
            free_test_session(base);
        }
        Ok(())
    }

    #[cuda_test]
    fn test_cuda_session_new_export() -> VortexResult<()> {
        let mut error = ptr::null_mut();
        let session = unsafe { vx_cuda_session_new(&raw mut error) };
        assert!(error.is_null());
        assert!(!session.is_null());

        // SAFETY: The session remains live until cleanup below; error is writable.
        let pool = unsafe { vx_cuda_session_mem_pool(session, &raw mut error) };
        assert!(error.is_null());

        let array = test_array(PrimitiveArray::from_iter(0u32..5));
        // SAFETY: Both handles remain live until cleanup below.
        let (mut schema, mut device_array) = unsafe { export_array(session, array) };
        assert_eq!(device_array.array.length, 5);
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(
            Field::try_from(&schema)?,
            Field::new("", DataType::UInt32, false)
        );
        let _context = synchronize_device_array(&device_array)?;
        // SAFETY: The checked schema describes the live, synchronized UInt32 export.
        let actual =
            unsafe { read_primitive::<u32>(&device_array.array, Nullability::NonNullable) }?;
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter(0u32..5),
            &mut VortexSession::default().create_execution_ctx()
        );

        // SAFETY: The same session is still live; error is writable.
        let pool_after_export = unsafe { vx_cuda_session_mem_pool(session, &raw mut error) };
        assert!(error.is_null());
        assert_eq!(pool_after_export, pool);

        unsafe {
            release_device_array(&mut device_array);
            release_schema(&mut schema);
            free_test_array(array);
            vortex_ffi::vx_session_free(session);
        }
        Ok(())
    }

    #[cuda_not_available]
    #[test]
    fn test_export_reports_cuda_initialization_error() {
        let session = test_session(VortexSession::default());
        let array = test_array(PrimitiveArray::from_iter(0u32..5));
        let mut schema = FFI_ArrowSchema::empty();
        let mut device_array = ArrowDeviceArray::empty();
        let mut error = ptr::null_mut();

        let status = unsafe {
            vx_cuda_array_export_arrow_device(
                session,
                array,
                &raw mut schema,
                &raw mut device_array,
                &raw mut error,
            )
        };
        assert_eq!(status, VX_CUDA_ERR);
        assert!(!error.is_null());
        unsafe {
            vx_error_free(error);
            free_test_array(array);
            free_test_session(session);
        }
    }

    #[rstest]
    #[case::decode(VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE, DictionaryExport::Decode, None)]
    #[case::preserve(
        VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE,
        DictionaryExport::Preserve,
        None
    )]
    #[case::varbin(
        VX_CUDA_SCAN_FLAG_VARBIN,
        DictionaryExport::Decode,
        Some(VarBinExportLayout::VarBin)
    )]
    #[case::view(
        VX_CUDA_SCAN_FLAG_VARBIN_VIEW,
        DictionaryExport::Decode,
        Some(VarBinExportLayout::VarBinView)
    )]
    #[case::combined(VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE | VX_CUDA_SCAN_FLAG_VARBIN_VIEW, DictionaryExport::Preserve, Some(VarBinExportLayout::VarBinView))]
    fn test_export_flags(
        #[case] flags: u32,
        #[case] dictionary: DictionaryExport,
        #[case] layout: Option<VarBinExportLayout>,
    ) -> VortexResult<()> {
        let options = vx_cuda_scan_options {
            flags,
            batch_rows: 0,
        };
        // SAFETY: The options are initialized and live throughout parsing.
        let parsed = unsafe { scan_options(&raw const options) }?;
        assert_eq!(parsed.dictionary_export, dictionary);
        assert_eq!(parsed.varbin_export_layout, layout);
        Ok(())
    }

    #[rstest]
    #[case::dictionary(VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE | VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE)]
    #[case::varbin(VX_CUDA_SCAN_FLAG_VARBIN | VX_CUDA_SCAN_FLAG_VARBIN_VIEW)]
    fn test_conflicting_export_flags(#[case] flags: u32) {
        let options = vx_cuda_scan_options {
            flags,
            batch_rows: 0,
        };
        // SAFETY: The options are initialized and live throughout parsing.
        assert_error(
            unsafe { scan_options(&raw const options) },
            "conflicting CUDA",
        );
    }

    #[rstest]
    #[case::batch_rows(0, 64)]
    #[cfg_attr(target_os = "linux", case::direct_io(VX_CUDA_SCAN_FLAG_DIRECT_IO, 0))]
    fn test_partition_options_reject_path_settings(#[case] flags: u32, #[case] batch_rows: usize) {
        let options = vx_cuda_scan_options { flags, batch_rows };
        // SAFETY: The options are initialized and live throughout parsing.
        assert_error(
            unsafe { partition_scan_options(&raw const options) },
            "do not support",
        );
    }

    #[test]
    fn test_partition_options_default_to_decode() -> VortexResult<()> {
        let options = vx_cuda_scan_options::default();
        for pointer in [ptr::null(), &raw const options] {
            // SAFETY: Both null and these initialized, live options are valid inputs.
            let parsed = unsafe { partition_scan_options(pointer) }?;
            assert_eq!(parsed.dictionary_export, DictionaryExport::Decode);
            assert_eq!(parsed.varbin_export_layout, None);
        }
        Ok(())
    }

    #[rstest]
    #[case::inherit(0, DataType::Utf8View)]
    #[case::varbin(VX_CUDA_SCAN_FLAG_VARBIN, DataType::Utf8)]
    #[case::view(VX_CUDA_SCAN_FLAG_VARBIN_VIEW, DataType::Utf8View)]
    #[vortex_cuda_macros::test]
    fn test_scan_context_string_export_flags(
        #[case] layout_flag: u32,
        #[case] expected: DataType,
        #[values(false, true)] preserve: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::default().with_some(
            CudaSession::try_default()?.with_varbin_export_layout(VarBinExportLayout::VarBinView),
        );
        let options = vx_cuda_scan_options {
            flags: layout_flag
                | if preserve {
                    VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE
                } else {
                    VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE
                },
            batch_rows: 0,
        };
        // SAFETY: These initialized options remain live throughout parsing.
        let options = unsafe { scan_options(&raw const options) }?;
        let mut ctx = scan_export_ctx(&session, &options)?;
        let array = DictArray::try_new(
            PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
            VarBinViewArray::from_iter_str(["short", "a longer out-of-line string"]).into_array(),
        )?
        .into_array();
        let mut exported =
            ffi_runtime().block_on(array.export_device_array_with_schema(&mut ctx))?;
        let field = Field::try_from(&exported.schema)?;
        if preserve {
            let DataType::Dictionary(_, value) = field.data_type() else {
                panic!("expected dictionary schema: {field:?}");
            };
            assert_eq!(value.as_ref(), &expected);
            assert!(!exported.array.array.dictionary.is_null());
        } else {
            assert_eq!(field.data_type(), &expected);
            assert!(exported.array.array.dictionary.is_null());
        }
        release_device_array(&mut exported.array);
        assert_eq!(
            session.get::<CudaSession>().dictionary_export(),
            DictionaryExport::Preserve
        );
        assert_eq!(
            session.get::<CudaSession>().varbin_export_layout(),
            VarBinExportLayout::VarBinView
        );
        Ok(())
    }

    // Requires a GPU: empty streams use dtype-only schemas with either dictionary policy.
    #[rstest]
    #[case::inherit(0, "vu", "vz")]
    #[case::varbin(VX_CUDA_SCAN_FLAG_VARBIN, "u", "z")]
    #[case::view(VX_CUDA_SCAN_FLAG_VARBIN_VIEW, "vu", "vz")]
    #[vortex_cuda_macros::test]
    fn test_empty_stream_export_flags(
        #[case] layout_flag: u32,
        #[case] utf8_format: &str,
        #[case] binary_format: &str,
        #[values(false, true)] binary: bool,
        #[values(false, true)] preserve: bool,
        #[values(false, true)] filtered_partition: bool,
    ) -> VortexResult<()> {
        let session = session().with_some(
            CudaSession::try_default()?.with_varbin_export_layout(VarBinExportLayout::VarBinView),
        );
        let values = if filtered_partition {
            vec!["first", "second"]
        } else {
            vec![]
        };
        let input = if binary {
            VarBinViewArray::from_iter_bin(values).into_array()
        } else {
            VarBinViewArray::from_iter_str(values).into_array()
        };
        let bytes = file_bytes(&session, input, Arc::new(FlatLayoutStrategy::default()))?;
        let mut file = NamedTempFile::new()?;
        file.write_all(&bytes)?;
        let path = file
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("non-UTF-8 test path"))?;
        let partition = if filtered_partition {
            let file = session.open_options().open_buffer(bytes)?;
            let source = file.data_source()?;
            let request = ScanRequest {
                filter: Some(vortex::expr::lit(false)),
                ..Default::default()
            };
            let scan = ffi_runtime().block_on(source.scan(request))?;
            let partition = ffi_runtime()
                .block_on(scan.partitions().try_next())?
                .ok_or_else(|| vortex_err!("missing test partition"))?;
            vx_partition_new(partition)
        } else {
            ptr::null_mut()
        };
        let options = vx_cuda_scan_options {
            flags: layout_flag
                | if preserve {
                    VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE
                } else {
                    VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE
                },
            batch_rows: 0,
        };
        let handle = test_session(session);
        let mut output = MaybeUninit::<ArrowDeviceArrayStream>::uninit();
        let mut error = ptr::null_mut();
        // SAFETY: All handles and outputs are live; the partition entry consumes its owned handle.
        let status = unsafe {
            if filtered_partition {
                vx_cuda_partition_scan_arrow_device_stream_with_options(
                    handle,
                    partition,
                    &raw const options,
                    output.as_mut_ptr(),
                    &raw mut error,
                )
            } else {
                vx_cuda_scan_path_arrow_device_stream_with_options(
                    handle,
                    view(path),
                    &raw const options,
                    output.as_mut_ptr(),
                    &raw mut error,
                )
            }
        };
        // SAFETY: This test owns the session handle and any returned error.
        let message = unsafe {
            free_test_session(handle);
            take_error_message(error)
        };
        assert_eq!(status, VX_CUDA_OK, "{message:?}");
        assert!(message.is_none());
        // SAFETY: The successful entry point initialized output.
        let mut stream = OwnedDeviceStream(unsafe { output.assume_init() });
        let schema = stream_schema(&mut stream.0);
        assert_eq!(
            schema.format(),
            if binary { binary_format } else { utf8_format }
        );
        assert!(schema.dictionary().is_none());
        let mut batch = ArrowDeviceArray::empty();
        let get_next = stream.0.get_next.expect("missing get_next");
        // SAFETY: The callback belongs to the live stream and batch is writable.
        let status = unsafe { get_next(&raw mut stream.0, &raw mut batch) };
        let end = batch.array.release.is_none();
        release_device_array(&mut batch);
        assert_eq!(status, 0, "{}", stream_error(&mut stream.0));
        assert!(end, "empty or fully filtered stream must immediately end");
        Ok(())
    }

    // Requires a GPU: exercise both public stream entry points, including their export wiring.
    #[rstest]
    #[case::preserve(VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE, "vu", true)]
    #[case::varbin(VX_CUDA_SCAN_FLAG_VARBIN, "u", false)]
    #[case::view(VX_CUDA_SCAN_FLAG_VARBIN_VIEW, "vu", false)]
    #[case::preserve_varbin(VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE | VX_CUDA_SCAN_FLAG_VARBIN, "u", true)]
    #[case::preserve_view(VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE | VX_CUDA_SCAN_FLAG_VARBIN_VIEW, "vu", true)]
    #[vortex_cuda_macros::test]
    fn test_stream_entry_points_export_flags(
        #[case] flags: u32,
        #[case] value_format: &str,
        #[case] preserve: bool,
        #[values(false, true)] partition_scan: bool,
    ) -> VortexResult<()> {
        let session = session().with_some(
            CudaSession::try_default()?.with_varbin_export_layout(VarBinExportLayout::VarBinView),
        );
        let input = DictArray::try_new(
            PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
            VarBinViewArray::from_iter_str(["short", "a longer out-of-line string"]).into_array(),
        )?
        .into_array();
        let bytes = file_bytes(&session, input, Arc::new(FlatLayoutStrategy::default()))?;
        let mut file = NamedTempFile::new()?;
        file.write_all(&bytes)?;
        let path = file
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("non-UTF-8 test path"))?;
        let partition = if partition_scan {
            let file = session.open_options().open_buffer(bytes)?;
            let source = file.data_source()?;
            let scan = ffi_runtime().block_on(source.scan(ScanRequest::default()))?;
            let partition = ffi_runtime()
                .block_on(scan.partitions().try_next())?
                .ok_or_else(|| vortex_err!("missing test partition"))?;
            vx_partition_new(partition)
        } else {
            ptr::null_mut()
        };
        let options = vx_cuda_scan_options {
            flags,
            batch_rows: 0,
        };
        let handle = test_session(session);
        let mut output = MaybeUninit::<ArrowDeviceArrayStream>::uninit();
        let mut error = ptr::null_mut();
        // SAFETY: All handles and outputs are live; the partition entry consumes its owned handle.
        let status = unsafe {
            if partition_scan {
                vx_cuda_partition_scan_arrow_device_stream_with_options(
                    handle,
                    partition,
                    &raw const options,
                    output.as_mut_ptr(),
                    &raw mut error,
                )
            } else {
                vx_cuda_scan_path_arrow_device_stream_with_options(
                    handle,
                    view(path),
                    &raw const options,
                    output.as_mut_ptr(),
                    &raw mut error,
                )
            }
        };
        // SAFETY: This test owns the session handle and any error returned by the entry point.
        let message = unsafe {
            free_test_session(handle);
            take_error_message(error)
        };
        assert_eq!(status, VX_CUDA_OK, "{message:?}");
        assert!(message.is_none());
        // SAFETY: A successful entry point initialized output and transferred its ownership here.
        let mut stream = OwnedDeviceStream(unsafe { output.assume_init() });
        let schema = stream_schema(&mut stream.0);
        assert_eq!(schema.dictionary().is_some(), preserve);
        if let Some(dictionary) = schema.dictionary() {
            // The Arrow Device exporter widens unsigned codes to signed indices for cuDF.
            let DataType::Dictionary(indices, _) = Field::try_from(&schema)?.data_type().clone()
            else {
                panic!("expected dictionary schema");
            };
            assert_eq!(indices.as_ref(), &DataType::Int16);
            assert_eq!(dictionary.format(), value_format);
        } else {
            assert_eq!(schema.format(), value_format);
        }
        let mut batch = ArrowDeviceArray::empty();
        let get_next = stream.0.get_next.expect("missing get_next");
        // SAFETY: The callback belongs to the live stream and batch is writable output storage.
        let status = unsafe { get_next(&raw mut stream.0, &raw mut batch) };
        let dictionary_present = !batch.array.dictionary.is_null();
        let length = batch.array.length;
        let device_type = batch.device_type;
        let batch_present = batch.array.release.is_some();
        release_device_array(&mut batch);
        assert_eq!(status, 0, "{}", stream_error(&mut stream.0));
        assert!(batch_present);
        assert_eq!(length, 3);
        assert_eq!(device_type, ARROW_DEVICE_CUDA);
        assert_eq!(dictionary_present, preserve);
        Ok(())
    }
}
