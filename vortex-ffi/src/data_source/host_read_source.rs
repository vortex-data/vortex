// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Owned caller-supplied encoded-byte transport.

use std::ffi::c_char;
use std::ffi::c_void;
use std::io;
use std::ptr;
use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use tokio::sync::Semaphore;
use vortex::array::buffer::BufferHandle;
use vortex::array::memory::BufferAllocatorRef;
use vortex::array::memory::MemorySessionExt;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::OpenOptionsSessionExt;
use vortex::io::ReadAtRequest;
use vortex::io::ReadAtStream;
use vortex::io::VortexReadAt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::Handle;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;

use super::vx_data_source;
use super::vx_data_source_from_file;
use crate::RUNTIME;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::vx_error;
use crate::session::vx_session;

/// One exact positional read. Only `bytes_read` and the destination bytes may be modified.
/// The destination is valid only until the synchronous callback returns.
#[repr(C)]
pub struct vx_host_read_range {
    /// Source byte offset.
    pub offset: u64,
    /// Writable destination with `length` bytes and the requested alignment.
    pub destination: *mut u8,
    /// Exact requested length.
    pub length: usize,
    /// Callback must set this to the number of initialized bytes (initially zero).
    pub bytes_read: usize,
}

/// Owned, immutable-size, thread-safe host reader descriptor.
///
/// All reads must observe the same byte generation for the lifetime of dependent
/// sources, scans and arrays, including reads after the original source is dropped.
/// A provider unable to preserve that generation must fail the read when it changes;
/// immutable size alone is insufficient because retained footer metadata describes bytes.
///
/// Callbacks must not unwind and may run concurrently on blocking I/O workers.
/// `read_ranges` returns zero on success; nonzero fails the entire batch. It may
/// write a NUL-terminated diagnostic into `error` (at most `error_capacity` bytes).
/// Every range must report exactly `length` initialized bytes on success.
/// The callback must drain all writes before returning, including on failure.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_host_read_source {
    /// Owned callback context. NULL is allowed for stateless callbacks.
    pub context: *mut c_void,
    /// Required release function, called exactly once after ownership transfer.
    pub release: Option<unsafe extern "C" fn(*mut c_void)>,
    /// Required synchronous exact-read callback.
    pub read_ranges: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut vx_host_read_range,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
    >,
    /// Immutable source size in bytes.
    pub size: u64,
    /// Maximum ranges in one callback; also limits native read concurrency.
    pub max_batch_ranges: u32,
    /// Maximum bytes in one range.
    pub max_read_bytes: u32,
    /// Maximum active callbacks for this source.
    pub max_concurrent_reads: u32,
    /// Maximum total destination bytes in admitted callbacks, not retained results.
    pub max_inflight_bytes: u32,
}

/// Optional limits for assembling logical reads from bounded callback fragments.
///
/// The live bound covers serialized allocation storage, including alignment padding,
/// until the last buffer, clone or slice is released. It does not cover decoded arrays,
/// allocator bookkeeping, GPU allocations or scratch space. Budget pressure fails
/// promptly rather than waiting for buffers retained by the same scan.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_host_read_assembly_limits {
    /// Maximum requested bytes in one logical read, before alignment padding.
    pub max_logical_read_bytes: u64,
    /// Maximum live serialized allocation bytes shared by this source and its scans.
    pub max_live_bytes: u64,
}

mod assembly;
mod borrowed;
pub use borrowed::vx_host_borrowed_range;
pub use borrowed::vx_host_read_borrowing;

struct Owner(vx_host_read_source);
// SAFETY: the public callback contract requires context and callbacks to be thread-safe.
unsafe impl Send for Owner {}
// SAFETY: immutable descriptor; synchronization of context is the caller's responsibility.
unsafe impl Sync for Owner {}
impl Drop for Owner {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: ownership transfers once, and the last Arc drops after all callbacks.
            unsafe { release(self.0.context) };
        }
    }
}

/// Adopted reader and shared admission for layered transports.
#[derive(Clone)]
pub struct HostReader {
    owner: Arc<Owner>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    callbacks: Arc<Semaphore>,
    bytes: Arc<Semaphore>,
    assembly: Option<Arc<assembly::AssemblyBudget>>,
    batch_assembly: bool,
    logical_concurrency: Option<usize>,
    borrowing: Option<borrowed::Borrowing>,
}

impl HostReader {
    /// Immutable transport bounds: size, ranges, range bytes, callbacks, in-flight bytes.
    pub fn transport_bounds(&self) -> (u64, u32, u32, u32, u32) {
        let o = &self.owner.0;
        (
            o.size,
            o.max_batch_ranges,
            o.max_read_bytes,
            o.max_concurrent_reads,
            o.max_inflight_bytes,
        )
    }

    /// Callback context, retained by this reader and every admitted blocking job.
    pub fn context(&self) -> *mut c_void {
        self.owner.0.context
    }

    /// Runtime used by host and layered device callbacks.
    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }

    /// Share callback/transport admission with a layered reader. Move the returned permits
    /// into the blocking job, so cancellation cannot return credits before writes finish.
    pub async fn admit_external(
        &self,
        bytes: u32,
    ) -> VortexResult<(
        tokio::sync::OwnedSemaphorePermit,
        tokio::sync::OwnedSemaphorePermit,
    )> {
        vortex_ensure!(bytes <= self.owner.0.max_inflight_bytes,
            External: invalid_argument("external read exceeds in-flight bound"));
        let callbacks = Arc::clone(&self.callbacks)
            .acquire_owned()
            .await
            .map_err(|e| vortex_err!("reader admission closed: {e}"))?;
        let bytes = Arc::clone(&self.bytes)
            .acquire_many_owned(bytes)
            .await
            .map_err(|e| vortex_err!("reader byte admission closed: {e}"))?;
        Ok((callbacks, bytes))
    }

    /// Charge external serialized storage to the same live budget as host assemblies.
    /// Requires assembly limits; pressure fails promptly. The caller retains this token
    /// through the last clone/slice, and releases storage before the token.
    pub fn reserve_external(&self, request: ReadAtRequest) -> VortexResult<Arc<dyn Send + Sync>> {
        let budget = self.assembly.as_ref().ok_or_else(
            || vortex_err!(External: invalid_argument("device reader requires assembly limits")),
        )?;
        let (charge, _) = self.assembly_plan(request, budget)?;
        let device_charge = request
            .length
            .checked_add(256)
            .ok_or_else(|| vortex_err!("device buffer charge overflow"))?;
        Ok(Arc::new(
            budget.reserve(request, charge.max(device_charge))?,
        ))
    }
    fn new(owner: Arc<Owner>, session: &VortexSession) -> VortexResult<Self> {
        let opts = &owner.0;
        vortex_ensure!(opts.read_ranges.is_some(), External: invalid_argument("host reader needs read_ranges"));
        vortex_ensure!(opts.release.is_some(), External: invalid_argument("host reader needs release"));
        vortex_ensure!(opts.max_batch_ranges > 0 && opts.max_read_bytes > 0 && opts.max_concurrent_reads > 0 && opts.max_inflight_bytes > 0,
            External: invalid_argument("host reader bounds must be nonzero"));
        vortex_ensure!(opts.max_read_bytes <= opts.max_inflight_bytes,
            External: invalid_argument("host reader read bound exceeds in-flight byte bound"));
        vortex_ensure!(opts.max_concurrent_reads as usize <= Semaphore::MAX_PERMITS && opts.max_inflight_bytes as usize <= Semaphore::MAX_PERMITS,
            External: invalid_argument("host reader bounds exceed platform semaphore capacity"));
        Ok(Self {
            callbacks: Arc::new(Semaphore::new(opts.max_concurrent_reads as usize)),
            bytes: Arc::new(Semaphore::new(opts.max_inflight_bytes as usize)),
            owner,
            handle: session.handle(),
            allocator: session.allocator(),
            assembly: None,
            batch_assembly: false,
            logical_concurrency: None,
            borrowing: None,
        })
    }

    fn read_batch(
        &self,
        requests: Arc<[ReadAtRequest]>,
    ) -> BoxFuture<'static, VortexResult<Vec<BufferHandle>>> {
        let reader = self.clone();
        async move {
            let opts = &reader.owner.0;
            vortex_ensure!(requests.len() <= opts.max_batch_ranges as usize,
                External: invalid_argument("host reader batch exceeds range bound"));
            let mut total = 0u32;
            for request in requests.iter() {
                vortex_ensure!(request.length <= opts.max_read_bytes as usize,
                    External: invalid_argument("host reader range exceeds byte bound"));
                let end = request.offset.checked_add(request.length as u64)
                    .ok_or_else(|| vortex_err!(External: invalid_argument("host reader range overflow")))?;
                vortex_ensure!(end <= opts.size, External: invalid_argument("host reader range exceeds source size"));
                total = total.checked_add(u32::try_from(request.length).map_err(|_| vortex_err!(External: invalid_argument("host reader range exceeds u32")))?)
                    .ok_or_else(|| vortex_err!(External: invalid_argument("host reader batch byte overflow")))?;
            }
            vortex_ensure!(total <= opts.max_inflight_bytes,
                External: invalid_argument("host reader batch exceeds in-flight byte bound"));
            if requests.is_empty() { return Ok(Vec::new()); }
            // Admission waits asynchronously, before allocating any destination memory.
            let callbacks = Arc::clone(&reader.callbacks).acquire_owned().await
                .map_err(|err| vortex_err!("host reader admission closed: {err}"))?;
            let bytes = Arc::clone(&reader.bytes).acquire_many_owned(total).await
                .map_err(|err| vortex_err!("host reader byte admission closed: {err}"))?;
            let handle = reader.handle.clone();
            handle.spawn_blocking(move || {
                // These permits and the owner belong to the job, not its awaiting future.
                let _permits = (callbacks, bytes);
                let mut buffers = requests.iter().map(|r|
                    reader.allocator.with_capacity_aligned::<u8>(r.length, r.alignment)
                ).collect::<Vec<_>>();
                let mut ranges = requests.iter().zip(buffers.iter_mut()).map(|(r,b)| vx_host_read_range {
                    offset: r.offset, destination: b.as_mut_ptr(), length: r.length, bytes_read: 0,
                }).collect::<Vec<_>>();
                let mut error = [0u8; 1024];
                let callback = reader.owner.0.read_ranges.ok_or_else(|| vortex_err!("missing read callback"))?;
                // SAFETY: buffers, descriptors, error storage and owner survive the synchronous call.
                let status = unsafe { callback(reader.owner.0.context, ranges.as_mut_ptr(), ranges.len(), error.as_mut_ptr().cast(), error.len()) };
                if status != 0 {
                    let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
                    return Err(io::Error::other(format!("host reader callback failed ({status}): {}", String::from_utf8_lossy(&error[..end]))).into());
                }
                for ((range, request), buffer) in ranges.iter().zip(requests.iter()).zip(buffers.iter()) {
                    if range.bytes_read != request.length || range.length != request.length || range.offset != request.offset || range.destination != buffer.as_ptr().cast_mut() {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "host reader did not complete the exact requested range").into());
                    }
                }
                Ok(buffers.into_iter().zip(requests.iter()).map(|(mut buffer, request)| {
                    // SAFETY: the callback reported full initialization of this exact destination.
                    unsafe { buffer.set_len(request.length) };
                    BufferHandle::new_host(buffer.freeze())
                }).collect())
            }).await
        }.boxed()
    }
}

impl VortexReadAt for HostReader {
    fn concurrency(&self) -> usize {
        self.logical_concurrency
            .unwrap_or(self.owner.0.max_batch_ranges as usize)
    }
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let size = self.owner.0.size;
        async move { Ok(size) }.boxed()
    }
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        if self.borrowing.is_some() {
            return self.read_borrow_or_copy(ReadAtRequest::new(offset, length, alignment));
        }
        if self.assembly.is_some() {
            return self.read_assembled(ReadAtRequest::new(offset, length, alignment));
        }
        let read = self.read_batch(Arc::from([ReadAtRequest::new(offset, length, alignment)]));
        async move {
            read.await?
                .pop()
                .ok_or_else(|| vortex_err!("missing host read result"))
        }
        .boxed()
    }
    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        if self.borrowing.is_some()
            && (self.assembly.is_some() || requests.len() <= self.owner.0.max_batch_ranges as usize)
        {
            let reader = self.clone();
            let concurrency = self.owner.0.max_concurrent_reads as usize;
            return stream::iter(0..requests.len())
                .map(move |i| {
                    let request = requests[i];
                    let read = reader.read_borrow_or_copy(request);
                    async move { (request, read.await) }
                })
                .buffer_unordered(concurrency)
                .boxed();
        }
        if self.assembly.is_some() {
            let reader = self.clone();
            let concurrency = self
                .logical_concurrency
                .unwrap_or(self.owner.0.max_concurrent_reads as usize);
            if !self.batch_assembly {
                return stream::iter(0..requests.len())
                    .map(move |i| {
                        let request = requests[i];
                        let read = reader.read_assembled(request);
                        async move { (request, read.await) }
                    })
                    .buffer_unordered(concurrency)
                    .boxed();
            }
            return stream::unfold((requests, 0), move |(requests, begin)| {
                let reader = reader.clone();
                async move {
                    if begin == requests.len() {
                        return None;
                    }
                    let opts = &reader.owner.0;
                    let mut end = begin + 1;
                    let mut bytes = requests[begin].length;
                    // Large requests keep their original bounded fragment assembly. Small
                    // neighbours must reach the host callback together so it can coalesce.
                    if bytes <= opts.max_read_bytes as usize {
                        while end < requests.len() && end - begin < opts.max_batch_ranges as usize {
                            let length = requests[end].length;
                            if length > opts.max_read_bytes as usize
                                || length > (opts.max_inflight_bytes as usize).saturating_sub(bytes)
                            {
                                break;
                            }
                            bytes += length;
                            end += 1;
                        }
                    }
                    let batch: Arc<[ReadAtRequest]> = Arc::from(&requests[begin..end]);
                    let read = reader.read_assembled_batch(Arc::clone(&batch));
                    let result = async move {
                        match read.await {
                            Ok(buffers) => stream::iter(
                                buffers
                                    .into_iter()
                                    .enumerate()
                                    .map(move |(i, buffer)| (batch[i], Ok(buffer))),
                            )
                            .boxed(),
                            Err(error) => stream::iter(0..batch.len())
                                .map(move |i| (batch[i], Err(error.clone())))
                                .boxed(),
                        }
                    };
                    Some((result, (requests, end)))
                }
            })
            .buffer_unordered(concurrency)
            .flatten()
            .boxed();
        }
        let read = self.read_batch(Arc::clone(&requests));
        stream::once(async move {
            match read.await {
                Ok(buffers) => stream::iter(
                    buffers
                        .into_iter()
                        .enumerate()
                        .map(move |(i, buffer)| (requests[i], Ok(buffer))),
                )
                .boxed(),
                Err(error) => {
                    // Rejected batches may be arbitrarily large: do not allocate a second
                    // result vector while reporting the admission failure.
                    stream::iter(0..requests.len())
                        .map(move |i| (requests[i], Err(error.clone())))
                        .boxed()
                }
            }
        })
        .flatten()
        .boxed()
    }
}

/// Open one Vortex file over an owned positional reader, bypassing path-keyed footer caches.
///
/// If `source` and its `release` callback are non-NULL, ownership of its context
/// transfers at entry, including on validation/open failure; do not reuse the
/// descriptor. A missing descriptor or release callback is rejected without
/// taking ownership. The descriptor itself is copied. NULL context is allowed.
/// The owner survives dependent scans and active callbacks. Dropping a waiting
/// scan cannot cancel an already-started callback or release its destinations.
///
/// # Safety
/// `source` must be readable for the call; its callbacks must obey the descriptor
/// contract. `session` must be live or NULL; `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new_read_source(
    session: *const vx_session,
    source: *const vx_host_read_source,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || {
        // SAFETY: The caller supplies a readable descriptor and a null or live session.
        let (reader, size) = unsafe { vx_host_read_source_reader(session, source, ptr::null()) }?;
        open_host_read_source(session, reader, size)
    })
}

/// Open the file behind an adopted host reader as a host-resident single-file source.
fn open_host_read_source(
    session: *const vx_session,
    reader: Arc<dyn VortexReadAt>,
    size: u64,
) -> VortexResult<*const vx_data_source> {
    // The reader helper checked the session handle before adopting the descriptor's reader.
    let session = vx_session::as_ref(session);
    let file = RUNTIME.block_on(
        session
            .open_options()
            .with_file_size(size)
            .open_read(reader),
    )?;
    vx_data_source_from_file(file, Some(size), session, false)
}

/// Open a Vortex file using bounded callback fragments and lifetime-accounted assembly.
///
/// Ownership transfer follows [`vx_data_source_new_read_source`], including invalid
/// session or assembly limits. Both assembly limits must be nonzero and fit the
/// platform's allocation capacity; the logical bound must not exceed the live bound.
/// Every read, including metadata, uses the same live budget. A fragmented request
/// whose alignment exceeds `source.max_read_bytes` is explicitly rejected.
///
/// # Safety
/// `source` and `assembly_limits` must be readable or NULL; callbacks must obey the
/// descriptor contract. `session` must be live or NULL; `err`, if non-NULL, writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new_read_source_with_assembly(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || {
        // Adopt the descriptor first, so missing limits still release it exactly once.
        // SAFETY: The caller supplies a readable descriptor and limits, and a null or live session.
        let (reader, size) =
            unsafe { vx_host_read_source_reader(session, source, assembly_limits) }?;
        vortex_ensure!(!assembly_limits.is_null(), External: invalid_argument("missing host assembly limits"));
        open_host_read_source(session, reader, size)
    })
}

/// Build a reader over a host read source for layered FFI crates (for example, device-placed
/// CUDA opens). Ownership transfer and validation follow [`vx_data_source_new_read_source`]: a
/// descriptor with a release callback is adopted at entry, before `session` is validated, so it
/// is released exactly once on every failure. A non-NULL `assembly_limits` selects
/// [`vx_data_source_new_read_source_with_assembly`] semantics. Returns the reader and the
/// source's declared size; callers must not perform fallible work before calling this.
///
/// # Safety
/// `source` and `assembly_limits` must be readable or NULL; callbacks must obey the descriptor
/// contract. `session` must be NULL or a live session handle for this call.
pub unsafe fn vx_host_read_source_reader(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
) -> VortexResult<(Arc<dyn VortexReadAt>, u64)> {
    // SAFETY: Forward the caller's handle, descriptor and callback contract.
    unsafe { host_read_source_reader(session, source, assembly_limits, false) }
        .map(|(reader, size)| (reader as Arc<dyn VortexReadAt>, size))
}

/// Build an owned reader whose assembly preserves small logical ranges in bounded batches.
/// Large ranges still use bounded fragment assembly. Otherwise follows
/// [`vx_host_read_source_reader`], including ownership transfer on entry and failure.
///
/// # Safety
/// The handle, descriptor, limits and callbacks must obey [`vx_host_read_source_reader`].
pub unsafe fn vx_host_read_source_reader_batched(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
) -> VortexResult<(Arc<dyn VortexReadAt>, u64)> {
    // SAFETY: Forward the caller's handle, descriptor and callback contract.
    unsafe { host_read_source_reader(session, source, assembly_limits, true) }
        .map(|(reader, size)| (reader as Arc<dyn VortexReadAt>, size))
}

/// Build a metadata-backed batched assembly reader with a separate logical width.
/// Zero preserves the descriptor's batch width. Overrides require assembly, and are
/// bounded to 1..63. Callback shape, permits, byte and assembly budgets stay unchanged.
///
/// # Safety
/// Follows [`vx_host_read_source_reader`].
pub unsafe fn vx_host_read_source_reader_scheduled(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    concurrency: u32,
) -> VortexResult<(Arc<dyn VortexReadAt>, u64)> {
    // SAFETY: Forward the descriptor adoption and scheduling contracts.
    unsafe { vx_host_read_source_reader_shared(session, source, assembly_limits, concurrency) }
        .map(|(reader, size)| (reader as Arc<dyn VortexReadAt>, size))
}

/// Adopt a scheduled host reader, exposing shared admission to layered transports.
///
/// # Safety
/// Follows [`vx_host_read_source_reader_scheduled`], including ownership transfer on failure.
pub unsafe fn vx_host_read_source_reader_shared(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    concurrency: u32,
) -> VortexResult<(Arc<HostReader>, u64)> {
    // SAFETY: Adopt first, including on invalid scheduling options.
    let (mut reader, size) =
        unsafe { host_read_source_reader(session, source, assembly_limits, true) }?;
    vortex_ensure!(concurrency <= 63, External: invalid_argument("logical read concurrency must be 0..63"));
    vortex_ensure!(concurrency == 0 || !assembly_limits.is_null(),
        External: invalid_argument("logical read concurrency requires batched assembly"));
    // The reader was just constructed and has no other owners yet.
    let host = Arc::get_mut(&mut reader)
        .ok_or_else(|| vortex_err!("new host reader unexpectedly shared"))?;
    host.logical_concurrency = (concurrency != 0).then_some(concurrency as usize);
    Ok((reader, size))
}

unsafe fn host_read_source_reader(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    batch_assembly: bool,
) -> VortexResult<(Arc<HostReader>, u64)> {
    vortex_ensure!(!source.is_null(), External: invalid_argument("missing host reader descriptor"));
    // SAFETY: caller supplies a readable descriptor for this call.
    let source = unsafe { *source };
    vortex_ensure!(source.release.is_some(), External: invalid_argument("host reader needs release to transfer ownership"));
    let owner = Arc::new(Owner(source));
    vortex_ensure!(!session.is_null(), External: invalid_argument("missing session"));
    let session = vx_session::as_ref(session);
    let mut reader = if assembly_limits.is_null() {
        HostReader::new(owner, session)?
    } else {
        // SAFETY: caller supplies readable assembly limits for this call.
        HostReader::new_with_assembly(owner, session, unsafe { *assembly_limits })?
    };
    reader.batch_assembly = batch_assembly;
    Ok((Arc::new(reader), source.size))
}

#[cfg(test)]
mod tests;
