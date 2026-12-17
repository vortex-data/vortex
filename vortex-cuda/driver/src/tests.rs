// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io;
use std::io::Write;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::CudaContext;
use crate::CudaStream;
use crate::DevicePtr;
use crate::DevicePtrMut;
use crate::DriverError;
use crate::HostSlice;
use crate::SyncOnDrop;
use crate::device;
use crate::error::log_error;
use crate::mem_pool;
use crate::memory;
use crate::sys;
use crate::sys::CUmemPool_attribute as PoolAttr;

#[derive(Clone, Default)]
struct LogBuffer(Arc<Mutex<Vec<u8>>>);

impl Write for LogBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn capture_logs<T>(f: impl FnOnce() -> T) -> (T, String) {
    let buffer = LogBuffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::ERROR)
        .without_time()
        .with_ansi(false)
        .with_target(false)
        .with_writer(move || writer.clone())
        .finish();
    let result = tracing::subscriber::with_default(subscriber, f);
    let output = String::from_utf8(buffer.0.lock().clone()).expect("UTF-8 logs");
    (result, output)
}

/// A context and two streams, or `None` without a CUDA driver or device.
///
/// Any other failure fails the test, rather than passing it without running it.
fn streams() -> Option<(Arc<CudaContext>, Arc<CudaStream>, Arc<CudaStream>)> {
    if !driver_available(sys::driver_load_error()) {
        return None;
    }
    let context = match CudaContext::new(0) {
        Ok(context) => context,
        Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) => return None,
        Err(error) => panic!("CUDA initialization failed: {error}"),
    };
    let first = context.new_stream().expect("stream");
    let second = context.new_stream().expect("stream");
    Some((context, first, second))
}

fn driver_available(error: Option<&sys::DriverLoadError>) -> bool {
    match error {
        None => true,
        Some(sys::DriverLoadError::LibraryUnavailable) => false,
        Some(error) => panic!("CUDA driver loading failed: {error}"),
    }
}

#[test]
fn missing_driver_skips_tests() {
    assert!(!driver_available(Some(
        &sys::DriverLoadError::LibraryUnavailable
    )));
}

#[test]
fn loaded_driver_runs_tests() {
    assert!(driver_available(None));
}

#[test]
#[should_panic(expected = "CUDA driver loading failed: cuMemAllocAsync: undefined symbol")]
fn missing_driver_symbol_fails_tests() {
    driver_available(Some(&sys::DriverLoadError::MissingSymbol(
        "cuMemAllocAsync: undefined symbol".to_owned(),
    )));
}

#[test]
fn host_device_round_trip() -> Result<(), DriverError> {
    let Some((_context, stream, _)) = streams() else {
        return Ok(());
    };
    let values: Vec<u32> = (0..100_000).collect();
    let device = stream.clone_htod(&values)?;
    assert_eq!(stream.clone_dtoh(&device)?, values);
    assert_eq!(stream.clone_dtoh(&device.slice(10..20))?, &values[10..20]);
    Ok(())
}

/// A write on one stream is visible to reads on another, through views as well.
#[test]
fn cross_stream_reads_follow_writes() -> Result<(), DriverError> {
    let Some((_context, writer, reader)) = streams() else {
        return Ok(());
    };
    for round in 0..50u8 {
        let mut device = writer.alloc_zeros::<u8>(64 << 20)?;
        {
            let bytes = device.num_bytes();
            let (pointer, record) = device.device_ptr_mut(&writer)?;
            // SAFETY: The allocation holds `bytes` bytes.
            let result =
                unsafe { sys::cuMemsetD8Async(pointer, round, bytes, writer.cu_stream()) }.result();
            let finished = record.finish();
            result.inspect_err(|_| {
                if let Err(error) = finished {
                    log_error("finish device access after test memset", error);
                }
            })?;
            finished?;
        }
        let tail = reader.clone_dtoh(&device.slice((64 << 20) - 16..))?;
        assert!(tail.iter().all(|value| *value == round));
    }
    Ok(())
}

/// A free after a read on another stream waits for that read, and the memory a later
/// allocation reuses is not overwritten under it.
#[test]
fn frees_follow_reads_on_other_streams() -> Result<(), DriverError> {
    let Some((_context, owner, reader)) = streams() else {
        return Ok(());
    };
    let source = owner.clone_htod(&vec![7u8; 32 << 20])?;
    let mut copies = Vec::new();
    for _ in 0..8 {
        // SAFETY: Fully written by the copy below.
        let mut target = unsafe { reader.alloc::<u8>(32 << 20) }?;
        reader.memcpy_dtod(&source, &mut target)?;
        copies.push(target);
    }
    let ((), logs) = capture_logs(|| drop(source));
    assert!(logs.is_empty(), "source cleanup reported errors: {logs}");
    let reused = owner.clone_htod(&vec![9u8; 32 << 20])?;
    for copy in &copies {
        assert!(reader.clone_dtoh(copy)?.iter().all(|value| *value == 7));
    }
    assert!(owner.clone_dtoh(&reused)?.iter().all(|value| *value == 9));
    Ok(())
}

/// Recycling an adopted buffer on its original stream follows outstanding reads on other streams.
#[test]
fn external_release_follows_reads() -> Result<(), DriverError> {
    let Some((_context, owner, reader)) = streams() else {
        return Ok(());
    };
    let bytes = 4 << 20;
    let ptr = owner.alloc_raw(bytes)?;
    let release = Arc::new(Mutex::new(None));
    let observed = Arc::clone(&release);
    // SAFETY: This is the sole owner of the allocation. Its release recycles and frees the
    // whole range on the stream returned by the access tracker.
    let mut source = unsafe {
        crate::CudaSlice::<u8>::from_external(ptr, bytes, Arc::clone(&owner), move |stream| {
            let clear = stream.memset_d8_raw(ptr, 0, bytes);
            *observed.lock() = Some(clear.and_then(|()| stream.free_raw(ptr)));
        })
    };
    owner.memcpy_htod_borrowed(&vec![7u8; bytes], &mut source)?;
    let copy = reader.clone_dtod(&source)?;
    drop(source);
    release.lock().take().expect("release called")?;
    assert!(reader.clone_dtoh(&copy)?.iter().all(|b| *b == 7));
    Ok(())
}

/// Writes and cross-stream reads reuse events returned by earlier allocations.
#[test]
fn events_are_pooled() -> Result<(), DriverError> {
    let Some((context, first, second)) = streams() else {
        return Ok(());
    };
    for _ in 0..100 {
        let device = first.clone_htod(&[1u32; 1024])?;
        let (_pointer, record) = device.device_ptr(&second)?;
        record.finish()?;
    }
    // One write event and one read event, reused for every buffer.
    assert!(context.pooled_events() <= 2);
    Ok(())
}

/// A host slice whose acquisition fails before a copy can be enqueued.
struct FailedHostSlice(DriverError);

// SAFETY: Both methods return an error before the caller gets a slice to copy.
unsafe impl HostSlice<u32> for FailedHostSlice {
    fn len(&self) -> usize {
        4
    }

    unsafe fn stream_synced_slice<'a>(
        &'a self,
        _stream: &'a CudaStream,
    ) -> Result<(&'a [u32], SyncOnDrop<'a>), DriverError> {
        Err(self.0)
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        _stream: &'a CudaStream,
    ) -> Result<(&'a mut [u32], SyncOnDrop<'a>), DriverError> {
        Err(self.0)
    }
}

#[test]
fn host_acquisition_errors_return_directly_without_poisoning_context() -> Result<(), DriverError> {
    let Some((context, stream, _)) = streams() else {
        return Ok(());
    };
    let error = DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE);
    let mut host = FailedHostSlice(error);
    let mut device = stream.clone_htod(&[7u32; 4])?;
    assert_eq!(stream.memcpy_htod(&host, &mut device), Err(error));
    assert_eq!(stream.memcpy_dtoh(&device, &mut host), Err(error));
    assert_eq!(stream.clone_htod(&host).err(), Some(error));
    context.bind_to_thread()?;
    assert_eq!(stream.clone_dtoh(&device)?, [7; 4]);
    Ok(())
}

/// Memory of one context cannot be accessed from another context's stream.
#[test]
fn rejects_access_from_another_context() -> Result<(), DriverError> {
    let Some((_context, owner, _)) = streams() else {
        return Ok(());
    };
    let other = CudaContext::new_non_primary(0, 0)?;
    let stream = other.new_stream()?;
    let mut device = owner.clone_htod(&[1u32; 16])?;
    let access = std::panic::catch_unwind(AssertUnwindSafe(|| drop(device.device_ptr(&stream))));
    assert!(access.is_err());
    let empty_upload = std::panic::catch_unwind(AssertUnwindSafe(|| {
        stream.memcpy_htod_borrowed(&[], &mut device)
    }));
    assert!(empty_upload.is_err());
    drop(device);
    Ok(())
}

/// A host slice and its independently reported length.
struct ShortHostSlice([u32; 4], usize);

// SAFETY: Both methods return the array's slice and the guard that protects it on the same stream.
unsafe impl HostSlice<u32> for ShortHostSlice {
    fn len(&self) -> usize {
        self.1
    }

    unsafe fn stream_synced_slice<'a>(
        &'a self,
        stream: &'a CudaStream,
    ) -> Result<(&'a [u32], SyncOnDrop<'a>), DriverError> {
        // SAFETY: The caller must enqueue copies on this stream and keep the host slice borrowed
        // until finishing or dropping the guard. We pass that stream and guard through unchanged.
        unsafe { self.0.stream_synced_slice(stream) }
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> Result<(&'a mut [u32], SyncOnDrop<'a>), DriverError> {
        // SAFETY: The caller must enqueue copies on this stream and keep the host slice borrowed
        // until finishing or dropping the guard. We pass that stream and guard through unchanged.
        unsafe { self.0.stream_synced_mut_slice(stream) }
    }
}

/// Host copies are bounded by the slices they copy, not by the reported lengths.
#[test]
fn host_copies_check_copied_slices() -> Result<(), DriverError> {
    let Some((_context, stream, _)) = streams() else {
        return Ok(());
    };
    let mut host = ShortHostSlice([7; 4], 1);
    let mut device = stream.alloc_zeros::<u32>(1)?;
    let upload =
        std::panic::catch_unwind(AssertUnwindSafe(|| stream.memcpy_htod(&host, &mut device)));
    assert!(upload.is_err());
    let borrowed_upload = std::panic::catch_unwind(AssertUnwindSafe(|| {
        stream.memcpy_htod_borrowed(&[7u32; 4], &mut device)
    }));
    assert!(borrowed_upload.is_err());
    stream.memcpy_dtoh(&device, &mut host)?;
    assert_eq!(host.0, [0, 7, 7, 7]);
    Ok(())
}

#[test]
fn test_clone_htod_allocates_the_copied_slice_length() -> Result<(), DriverError> {
    let Some((_context, stream, _)) = streams() else {
        return Ok(());
    };
    let elements = [7; 4];
    let device = stream.clone_htod(&ShortHostSlice(elements, 8))?;
    assert_eq!(device.len(), elements.len());
    assert_eq!(stream.clone_dtoh(&device)?, elements);
    Ok(())
}

/// Reinterpreting memory as more elements than fit fails, even if their size overflows.
#[test]
fn transmute_rejects_overflowing_lengths() -> Result<(), DriverError> {
    let Some((_context, stream, _)) = streams() else {
        return Ok(());
    };
    let device = stream.alloc_zeros::<u8>(16)?;
    // SAFETY: Zeroed bytes are valid `u32`s, and allocations are aligned for them.
    unsafe {
        assert!(device.transmute::<u32>(4).is_some());
        assert!(device.transmute::<u32>(5).is_none());
        assert!(device.transmute::<u32>(usize::MAX / 2 + 1).is_none());
    }
    Ok(())
}

/// Empty allocations succeed with either allocator and support every access.
#[test]
fn empty_allocations() -> Result<(), DriverError> {
    let Some((_context, owner, other)) = streams() else {
        return Ok(());
    };
    let device = owner.clone_htod(&Vec::<u32>::new())?;
    let mut copy = other.alloc_zeros::<u32>(0)?;
    other.memcpy_htod_borrowed(&[], &mut copy)?;
    other.memcpy_dtod(&device, &mut copy)?;
    assert!(owner.clone_dtoh(&copy)?.is_empty());
    drop(device);
    drop(copy);
    Ok(())
}

#[test]
fn finishing_host_slice_guard_binds_context() -> Result<(), DriverError> {
    let Some((context, stream, _)) = streams() else {
        return Ok(());
    };
    // SAFETY: Clearing the calling thread's current context does not destroy it.
    unsafe { sys::cuCtxSetCurrent(std::ptr::null_mut()) }.result()?;

    let host = [1u8; 16];
    // SAFETY: The test finishes the guard without enqueueing a copy.
    let (_, guard) = unsafe { host.stream_synced_slice(&stream) }?;
    guard.finish()?;
    let mut current = std::ptr::null_mut();
    // SAFETY: The driver writes the calling thread's current context.
    unsafe { sys::cuCtxGetCurrent(&raw mut current) }.result()?;
    assert_eq!(current, context.cu_ctx());
    Ok(())
}

/// A copy from a borrowed page-locked slice no longer reads it once the copy returns, so the
/// slice can be reused right away.
#[test]
fn page_locked_slices_are_read_before_copies_return() -> Result<(), DriverError> {
    let Some((_context, stream, writer)) = streams() else {
        return Ok(());
    };
    let len = 1 << 20;
    // SAFETY: The context is current after `streams`, and the memory is freed below.
    let pointer = unsafe { memory::malloc_host(len, 0) }?;
    // SAFETY: We exclusively own `len` bytes and initialize them before forming the slice.
    let host = unsafe {
        pointer.cast::<u8>().write_bytes(1, len);
        std::slice::from_raw_parts_mut(pointer.cast::<u8>(), len)
    };
    let mut device = stream.alloc_zeros::<u8>(len)?;
    stream.memcpy_htod(&*host, &mut device)?;
    host.fill(2);
    assert!(stream.clone_dtoh(&device)?.iter().all(|byte| *byte == 1));

    // Reading on the allocation stream must also follow a borrowed upload on a different stream,
    // even when prior work is queued ahead of the upload.
    let _scratch = writer.alloc_zeros::<u8>(16 << 20)?;
    writer.memcpy_htod_borrowed(host, &mut device)?;
    host.fill(3);
    stream.memcpy_dtoh(&device, host)?;
    assert!(host.iter().all(|byte| *byte == 2));
    // SAFETY: The copies accessing the memory completed.
    unsafe { memory::free_host(pointer) }?;
    Ok(())
}

/// Large pageable allocations (often `mmap`-backed) and smaller heap allocations can be dropped
/// or overwritten immediately after `memcpy_htod_borrowed` returns without racing driver staging.
#[test]
fn borrowed_pageable_uploads_can_be_freed_immediately() -> Result<(), DriverError> {
    let Some((_context, stream, _)) = streams() else {
        return Ok(());
    };
    let mut uploads = Vec::new();
    for round in 1..=12u8 {
        for (len, overwrite_before_drop) in [(16 << 20, false), (256 << 10, true)] {
            // SAFETY: Fully initialized by `memcpy_htod_borrowed` before any read.
            let mut device = unsafe { stream.alloc::<u8>(len) }?;
            let mut host = vec![round; len];
            stream.memcpy_htod_borrowed(&host, &mut device)?;
            if overwrite_before_drop {
                host.fill(!round);
            }
            drop(host);
            uploads.push((round, device));
        }
    }
    for (expected, device) in uploads {
        let copied = stream.clone_dtoh(&device)?;
        assert!(copied.into_iter().all(|byte| byte == expected));
    }
    Ok(())
}

fn pooled_stream() -> Option<Arc<CudaStream>> {
    let (context, stream, _) = streams()?;
    if !context.has_async_alloc() {
        return None;
    }
    assert!(!context.mem_pool().is_null());
    Some(stream)
}

fn pool_attribute(
    pool: sys::CUmemoryPool,
    attr: sys::CUmemPool_attribute,
) -> Result<u64, DriverError> {
    let mut value = 0u64;
    // SAFETY: These tests pass live pools and attributes with u64 values.
    unsafe { mem_pool::get_attribute(pool, attr, (&raw mut value).cast()) }?;
    Ok(value)
}

#[test]
fn retaining_pool_threshold_is_half_device_memory() -> Result<(), DriverError> {
    let Some(stream) = pooled_stream() else {
        return Ok(());
    };
    let context = stream.context();
    let threshold = pool_attribute(
        context.mem_pool(),
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
    )?;
    let mut total = 0;
    // SAFETY: The context keeps the device valid; the driver writes its memory size.
    unsafe { sys::cuDeviceTotalMem_v2(&raw mut total, context.cu_device()) }.result()?;
    assert_eq!(threshold, total as u64 / 2);
    Ok(())
}

#[test]
fn retaining_pool_keeps_freed_memory() -> Result<(), DriverError> {
    let Some(stream) = pooled_stream() else {
        return Ok(());
    };
    let pool = stream.context().mem_pool();
    let used = PoolAttr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT;
    let reserved = PoolAttr::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT;
    let device = stream.alloc_zeros::<u32>(1024)?;
    stream.synchronize()?;
    assert!(pool_attribute(pool, used)? > 0);

    drop(device);
    stream.synchronize()?;
    assert_eq!(pool_attribute(pool, used)?, 0);
    assert!(pool_attribute(pool, reserved)? > 0);
    Ok(())
}

#[test]
fn streams_allocate_from_the_same_retaining_pool() -> Result<(), DriverError> {
    let Some(first) = pooled_stream() else {
        return Ok(());
    };
    let pool = first.context().mem_pool();
    let second = first.context().new_stream()?;
    assert_eq!(second.context().mem_pool(), pool);

    let _a = first.alloc_zeros::<u32>(1024)?;
    let _b = second.alloc_zeros::<u32>(1024)?;
    first.synchronize()?;
    second.synchronize()?;
    assert!(pool_attribute(pool, PoolAttr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)? >= 8192);
    Ok(())
}

#[test]
fn retaining_pool_does_not_change_device_pool() -> Result<(), DriverError> {
    if !driver_available(sys::driver_load_error()) {
        return Ok(());
    }
    match CudaContext::device_count() {
        Ok(0) | Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) => return Ok(()),
        Ok(_) => {}
        Err(error) => return Err(error),
    }
    let device = device::get(0)?;
    // SAFETY: The driver is initialized and the device handle is valid.
    let supports_pools = unsafe {
        device::get_attribute(
            device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
        )
    }?;
    if supports_pools == 0 {
        return Ok(());
    }
    // Capture the device policy before creating any Vortex-owned pool.
    // SAFETY: The device handle is valid.
    let device_pool = unsafe { device::get_mem_pool(device) }?;
    let attr = PoolAttr::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
    let threshold = pool_attribute(device_pool, attr)?;

    let context = CudaContext::new(0)?;
    assert!(!context.mem_pool().is_null());
    assert_ne!(context.mem_pool(), device_pool);
    // SAFETY: The device handle remains valid.
    assert_eq!(unsafe { device::get_mem_pool(device) }?, device_pool);
    assert_eq!(pool_attribute(device_pool, attr)?, threshold);
    Ok(())
}
