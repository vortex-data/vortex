// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Device destinations with synchronous or event-backed completion over shared admission.

use std::ffi::c_char;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::OpenOptionsSessionExt;
use vortex::io::ReadAtRequest;
use vortex::io::ReadAtStream;
use vortex::io::VortexReadAt;
use vortex::io::runtime::BlockingRuntime;
use vortex_cuda::CudaOpenOptionsExt;
use vortex_cuda::CudaSessionExt;
use vortex_cuda::VortexCudaStream;
use vortex_ffi::HostReader;
use vortex_ffi::vx_host_read_source_reader_shared;

use super::*;

/// An exact bounded file range written to device memory; only bytes_read may be changed.
#[repr(C)]
pub struct vx_cuda_device_read_range {
    /// Source byte offset.
    pub offset: u64,
    /// Final device destination, valid until the callback returns.
    pub destination: *mut u8,
    /// Requested bytes.
    pub length: usize,
    /// Must equal length on success; initially zero.
    pub bytes_read: usize,
}

type ReadDevice = unsafe extern "C" fn(
    *mut c_void,
    *mut vx_cuda_device_read_range,
    usize,
    i32,
    *mut c_void,
    *mut c_char,
    usize,
) -> i32;

// The async provider adopts the stream lease at entry, including failure, and may
// retain it through registry teardown to preserve its CUDA context. After return it
// may only wait on submission events, never query, record on, or drain the borrowed stream.
type ReadDeviceAsync = unsafe extern "C" fn(
    *mut c_void,
    *mut vx_cuda_device_read_range,
    usize,
    i32,
    *mut c_void,
    *mut c_void,
    unsafe extern "C" fn(*mut c_void),
    *mut c_char,
    usize,
) -> i32;

#[derive(Clone, Copy)]
enum ReadCallback {
    Synchronous(ReadDevice),
    Asynchronous(ReadDeviceAsync),
}

unsafe extern "C" fn release_stream(context: *mut c_void) {
    // SAFETY: invoke transfers exactly one strong stream reference to the provider.
    drop(unsafe { Arc::from_raw(context.cast::<vortex_cuda_driver::CudaStream>()) });
}

#[derive(Clone)]
struct DeviceReader {
    host: Arc<HostReader>,
    stream: VortexCudaStream,
    callback: ReadCallback,
}

impl DeviceReader {
    fn asynchronous(&self) -> bool {
        matches!(self.callback, ReadCallback::Asynchronous(_))
    }

    fn read_batch(
        &self,
        requests: Arc<[ReadAtRequest]>,
    ) -> BoxFuture<'static, VortexResult<Vec<BufferHandle>>> {
        let reader = self.clone();
        async move {
            let (size, max_ranges, max_read, _, max_inflight) = reader.host.transport_bounds();
            vortex_ensure!(!requests.is_empty() && requests.len() <= max_ranges as usize,
                External: invalid_argument("device read batch exceeds range bound"));
            let mut storage = Vec::with_capacity(requests.len());
            let mut total = 0usize;
            for &r in requests.iter() {
                vortex_ensure!(r.offset.checked_add(r.length as u64).is_some_and(|end| end <= size),
                    External: invalid_argument("device read exceeds source size"));
                vortex_ensure!(r.alignment.as_usize() <= 256,
                    External: invalid_argument("device reader alignment exceeds 256 bytes"));
                vortex_ensure!(requests.len() == 1 || r.length <= max_read as usize,
                    External: invalid_argument("only a single large device read may be fragmented"));
                total = total
                    .checked_add(r.length)
                    .ok_or_else(|| vortex_err!("device batch overflow"))?;
                storage.push((r.length, reader.host.reserve_external(r)?));
            }
            // A large logical allocation is charged to the live budget, while only its
            // largest transport group is charged to in-flight bytes. Groups run sequentially.
            let group_bytes = (max_ranges as usize)
                .saturating_mul(max_read as usize)
                .min(max_inflight as usize);
            let admitted = total.min(group_bytes);
            vortex_ensure!(requests.len() == 1 || total <= group_bytes,
                External: invalid_argument("device batch exceeds transport byte bound"));
            let permits = reader.host.admit_external(u32::try_from(admitted)?).await?;
            reader
                .host
                .handle()
                .spawn_blocking(move || {
                    let keepalive = (Arc::clone(&reader.host), permits);
                    // SAFETY: callback descriptors are bounded below, storage and adopted context
                    // belong to this blocking job. Synchronous providers drain; asynchronous
                    // providers retain external sources until the supplied stream completes.
                    unsafe {
                        let read = |pointers: &[u64]| {
                            if requests.len() > 1 || requests[0].length == 0 {
                                let ranges = requests
                                    .iter()
                                    .zip(pointers)
                                    .map(|(r, &p)| vx_cuda_device_read_range {
                                        offset: r.offset,
                                        destination: p as *mut u8,
                                        length: r.length,
                                        bytes_read: 0,
                                    })
                                    .collect();
                                return reader.invoke(ranges);
                            }
                            let request = requests[0];
                            let mut start = 0usize;
                            while start < request.length {
                                let mut ranges = Vec::new();
                                let mut bytes = 0usize;
                                while start < request.length
                                    && ranges.len() < max_ranges as usize
                                    && bytes < group_bytes
                                {
                                    let length = (request.length - start)
                                        .min(max_read as usize)
                                        .min(group_bytes - bytes);
                                    ranges.push(vx_cuda_device_read_range {
                                        offset: request.offset + start as u64,
                                        destination: (pointers[0] + start as u64) as *mut u8,
                                        length,
                                        bytes_read: 0,
                                    });
                                    bytes += length;
                                    start += length;
                                }
                                reader.invoke(ranges)?;
                                if reader.asynchronous() && start < request.length {
                                    // Earlier transport groups must finish before reusing this
                                    // bounded in-flight byte allowance. This is a real admission
                                    // boundary, not the redundant final publication drain.
                                    // This is Vortex's owned stream, kept alive by reader;
                                    // the provider's borrowed-stream handoff is already over.
                                    let event = reader.stream.record_event(Some(
                                        sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                                    )).map_err(|e| vortex_err!("device transport group event: {e}"))?;
                                    event.synchronize()
                                        .map_err(|e| vortex_err!("device transport group completion: {e}"))?;
                                }
                            }
                            Ok(())
                        };
                        if reader.asynchronous() {
                            reader.stream.read_device_buffers_async(storage, keepalive, read)
                        } else {
                            let _keepalive = keepalive;
                            reader.stream.read_device_buffers(storage, read)
                        }
                    }
                })
                .await
        }
        .boxed()
    }

    fn invoke(&self, mut ranges: Vec<vx_cuda_device_read_range>) -> VortexResult<()> {
        let expected: Vec<_> = ranges
            .iter()
            .map(|r| (r.offset, r.destination, r.length))
            .collect();
        let mut error = [0u8; 1024];
        let device = i32::try_from(self.stream.context().ordinal())?;
        // SAFETY: the adopted descriptor owns context; final allocations and descriptors
        // survive the call. In async mode the callback submits all DMA before returning
        // (including failure); Vortex then records tracked writers and a completion lease.
        let status = unsafe {
            match self.callback {
                ReadCallback::Synchronous(callback) => callback(
                    self.host.context(),
                    ranges.as_mut_ptr(),
                    ranges.len(),
                    device,
                    self.stream.cu_stream().cast(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                ),
                ReadCallback::Asynchronous(callback) => {
                    let owner = Arc::into_raw(Arc::clone(&*self.stream)).cast_mut().cast();
                    callback(
                        self.host.context(),
                        ranges.as_mut_ptr(),
                        ranges.len(),
                        device,
                        self.stream.cu_stream().cast(),
                        owner,
                        release_stream,
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                }
            }
        };
        vortex_ensure!(
            status == 0,
            "device reader callback failed ({status}): {}",
            String::from_utf8_lossy(
                &error[..error.iter().position(|&b| b == 0).unwrap_or(error.len())]
            )
        );
        for (range, &(offset, destination, length)) in ranges.iter().zip(&expected) {
            vortex_ensure!(
                range.offset == offset
                    && range.destination == destination
                    && range.length == length
                    && range.bytes_read == length,
                "device reader did not complete the exact requested range"
            );
        }
        Ok(())
    }
}

impl VortexReadAt for DeviceReader {
    fn concurrency(&self) -> usize {
        self.host.concurrency()
    }
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.host.size()
    }
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let read = self.read_batch(Arc::from([ReadAtRequest::new(offset, length, alignment)]));
        async move {
            read.await?
                .pop()
                .ok_or_else(|| vortex_err!("missing device result"))
        }
        .boxed()
    }
    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let reader = self.clone();
        let (_, max_ranges, max_read, _, max_inflight) = self.host.transport_bounds();
        let concurrency = self.concurrency();
        stream::unfold((requests, 0), move |(requests, begin)| {
            let reader = reader.clone();
            async move {
                if begin == requests.len() {
                    return None;
                }
                let mut end = begin + 1;
                let mut bytes = requests[begin].length;
                if bytes <= max_read as usize {
                    while end < requests.len() && end - begin < max_ranges as usize {
                        let length = requests[end].length;
                        if length > max_read as usize
                            || length > (max_inflight as usize).saturating_sub(bytes)
                        {
                            break;
                        }
                        bytes += length;
                        end += 1;
                    }
                }
                let batch: Arc<[ReadAtRequest]> = Arc::from(&requests[begin..end]);
                let read = reader.read_batch(Arc::clone(&batch));
                let result = async move {
                    match read.await {
                        Ok(buffers) => stream::iter(
                            buffers
                                .into_iter()
                                .enumerate()
                                .map(move |(i, b)| (batch[i], Ok(b))),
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
        .boxed()
    }
}

/// Open a metadata-backed CUDA source with host control reads and direct device data reads.
/// The host descriptor is adopted at entry (including failure). The device callback shares
/// its context and owner; no separate release callback exists. Assembly limits are required.
/// Host and device reads share callback permits, in-flight bytes and live assembly charges.
///
/// # Safety
/// Follows vx_cuda_data_source_new_read_source_scheduled. `read_device` must be thread-safe,
/// must not unwind, must preserve the retained generation, and must drain all submitted DMA
/// before returning, including on failure. Only bytes_read and destination bytes may change.
/// Device identity and the CUDA stream are supplied per callback and must be respected.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_device_read_source(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    concurrency: u32,
    read_device: Option<ReadDevice>,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    unsafe {
        open_device_read_source(
            session,
            source,
            assembly_limits,
            metadata,
            concurrency,
            read_device.map(ReadCallback::Synchronous),
            error_out,
        )
    }
}

/// Asynchronous counterpart of `vx_cuda_data_source_new_device_read_source`.
/// Vortex records a completion event after each logical callback batch and publishes
/// tracked writers. Destinations, reader permits and budgets survive event completion.
///
/// # Safety
/// Same adoption/bounds rules as the synchronous opener. The callback must submit all
/// copies exclusively to the supplied stream before return, even on failure, and retain
/// all external sources until that stream completes. It must not unwind. The callback adopts
/// the supplied strong stream lease on every path. Before return it must record any
/// completion events needed for source retirement. Deferred paths may only use those
/// events or provider-owned streams, even while retaining the lease.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn vx_cuda_data_source_new_device_read_source_async(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    concurrency: u32,
    read_device: Option<ReadDeviceAsync>,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    unsafe {
        open_device_read_source(
            session,
            source,
            assembly_limits,
            metadata,
            concurrency,
            read_device.map(ReadCallback::Asynchronous),
            error_out,
        )
    }
}

unsafe fn open_device_read_source(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    concurrency: u32,
    read_device: Option<ReadCallback>,
    error_out: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(error_out, ptr::null(), || {
        // SAFETY: adopt before checking CUDA/metadata/device callback, including all failures.
        let (host, size) = unsafe {
            vx_host_read_source_reader_shared(session, source, assembly_limits, concurrency)
        }?;
        vortex_ensure!(!assembly_limits.is_null(), External: invalid_argument("device reader requires assembly limits"));
        let callback = read_device.ok_or_else(
            || vortex_err!(External: invalid_argument("missing device read callback")),
        )?;
        vortex_ensure!(!metadata.is_null(), External: invalid_argument("missing file metadata"));
        // SAFETY: live or null handles per the public opener contract.
        let session = existing_cuda_session(unsafe { vx_session_ref(session) }?)?;
        let footer = unsafe { vx_file_metadata_footer(metadata) }?;
        let reader = DeviceReader {
            host: Arc::clone(&host),
            stream: session.cuda_session().stream()?,
            callback,
        };
        let file = ffi_runtime().block_on(
            session
                .open_options()
                .with_file_size(size)
                .with_footer(footer)
                .with_cuda()
                .open_read_with_data(host, reader),
        )?;
        vx_data_source_from_file(file, Some(size), session, true)
    })
}

#[cfg(test)]
mod tests;
