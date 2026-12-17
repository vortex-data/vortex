// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;
use std::time::Instant;

use futures::channel::oneshot;
use parking_lot::Mutex;
use vortex_ffi::vx_host_read_range;
use vortex_ffi::vx_session_free;

use super::*;

#[derive(Default)]
struct State {
    released: AtomicUsize,
    calls: AtomicUsize,
    completed: Mutex<Vec<Vec<u8>>>,
    ranges: Mutex<Vec<(u64, usize)>>,
    fail: AtomicBool,
    short: AtomicBool,
    mutate: AtomicBool,
    gate: AtomicBool,
    asynchronous: AtomicBool,
    ungate: AtomicBool,
    started: Mutex<Option<oneshot::Sender<()>>>,
}

unsafe extern "C" fn release(context: *mut c_void) {
    // SAFETY: exactly one Arc was transferred by descriptor().
    let state = unsafe { Arc::from_raw(context.cast::<State>()) };
    state.released.fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn host_read(
    _: *mut c_void,
    _: *mut vx_host_read_range,
    _: usize,
    _: *mut c_char,
    _: usize,
) -> i32 {
    1
}

fn descriptor(state: &Arc<State>) -> vx_host_read_source {
    vx_host_read_source {
        context: Arc::into_raw(Arc::clone(state)).cast_mut().cast(),
        release: Some(release),
        read_ranges: Some(host_read),
        size: 16384,
        max_batch_ranges: 2,
        max_read_bytes: 1024,
        max_concurrent_reads: 1,
        max_inflight_bytes: 2048,
    }
}

unsafe extern "C" fn wait_stream(context: *mut c_void) {
    // SAFETY: the active read callback retains this state until stream synchronization.
    let state = unsafe { &*context.cast::<State>() };
    while !state.ungate.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}

unsafe extern "C" fn device_read(
    context: *mut c_void,
    ranges: *mut vx_cuda_device_read_range,
    count: usize,
    device: i32,
    stream: *mut c_void,
    _: *mut c_char,
    _: usize,
) -> i32 {
    // SAFETY: the reader supplies live descriptors, device destinations and context.
    let state = unsafe { &*context.cast::<State>() };
    if device != 0 || count > 2 {
        return 1;
    }
    state.calls.fetch_add(1, Ordering::SeqCst);
    let stream = stream.cast();
    if state.gate.swap(false, Ordering::AcqRel) {
        // SAFETY: the active callback retains state and stream through synchronization.
        if unsafe { vortex_cuda_driver::stream::launch_host_function(stream, wait_stream, context) }
            .is_err()
        {
            return 1;
        }
    }
    let mut failed = false;
    for range in unsafe { std::slice::from_raw_parts_mut(ranges, count) } {
        if range.length > 1024 {
            failed = true;
            break;
        }
        state.ranges.lock().push((range.offset, range.length));
        // SAFETY: this range is within the final allocation and the supplied stream owns it.
        if unsafe {
            vortex_cuda_driver::memory::memset_d8_async(
                range.destination as u64,
                7,
                range.length,
                stream,
            )
        }
        .is_err()
        {
            failed = true;
            break;
        }
        range.bytes_read =
            range.length - usize::from(state.short.load(Ordering::Acquire) && range.length > 0);
        if state.mutate.load(Ordering::Acquire) {
            range.offset += 1;
        }
    }
    if let Some(started) = state.started.lock().take() {
        let _ = started.send(());
    }
    if state.asynchronous.load(Ordering::Acquire) {
        return i32::from(failed || state.fail.load(Ordering::Acquire));
    }
    // SAFETY: drain even an injected failure after partially submitting DMA.
    if unsafe { vortex_cuda_driver::stream::synchronize(stream) }.is_err() {
        failed = true;
    }
    if !failed {
        for range in unsafe { std::slice::from_raw_parts(ranges, count) } {
            let mut bytes = vec![0u8; range.length];
            // SAFETY: the final destinations remain owned by the blocking read
            // job, and the preceding checked synchronization finished all writes.
            if unsafe {
                vortex_cuda_driver::memory::memcpy_dtoh_sync(&mut bytes, range.destination as u64)
            }
            .is_err()
            {
                failed = true;
                break;
            }
            state.completed.lock().push(bytes);
        }
    }
    i32::from(failed || state.fail.load(Ordering::Acquire))
}

unsafe extern "C" fn device_read_async(
    context: *mut c_void,
    ranges: *mut vx_cuda_device_read_range,
    count: usize,
    device: i32,
    stream: *mut c_void,
    owner: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    message: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: this test provider only enqueues; Vortex retains the stream through
    // its completion event, and there are no later provider stream queries.
    let status = unsafe { device_read(context, ranges, count, device, stream, message, capacity) };
    unsafe { release(owner) };
    status
}

fn reader(state: &Arc<State>, live: u64) -> VortexResult<DeviceReader> {
    let mut error = ptr::null_mut();
    // SAFETY: error output is writable; device 0 is selected explicitly.
    let raw = unsafe { vx_cuda_session_new_on_device(0, &raw mut error) };
    vortex_ensure!(!raw.is_null(), "CUDA test session creation failed");
    let source = descriptor(state);
    let limits = vx_host_read_assembly_limits {
        max_logical_read_bytes: 8192,
        max_live_bytes: live,
    };
    // SAFETY: adopt the descriptor once, and borrow the live session for construction.
    let result =
        unsafe { vx_host_read_source_reader_shared(raw, &raw const source, &raw const limits, 2) }
            .and_then(|(host, _)| {
                let session = unsafe { vx_session_ref(raw) }?;
                Ok(DeviceReader {
                    host,
                    stream: session.cuda_session().stream()?,
                    callback: ReadCallback::Synchronous(device_read),
                })
            });
    // SAFETY: stream and host reader retain their own dependencies.
    unsafe { vx_session_free(raw) };
    result
}

#[test]
fn device_opener_adopts_owner_on_invalid_options() {
    for invalid in 0..4 {
        let state = Arc::new(State::default());
        let source = descriptor(&state);
        let session = vx_session_new_with(|s| s);
        let limits = vx_host_read_assembly_limits {
            max_logical_read_bytes: 8192,
            max_live_bytes: 16384,
        };
        let mut error = ptr::null_mut();
        // SAFETY: live descriptor/limits/output; deliberately invalid handles/options are rejected.
        let opened = unsafe {
            vx_cuda_data_source_new_device_read_source(
                if invalid == 0 { ptr::null() } else { session },
                &raw const source,
                if invalid == 1 {
                    ptr::null()
                } else {
                    &raw const limits
                },
                ptr::null(),
                if invalid == 2 { 64 } else { 0 },
                if invalid == 3 {
                    None
                } else {
                    Some(device_read)
                },
                &raw mut error,
            )
        };
        assert!(opened.is_null());
        assert!(!error.is_null());
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
        unsafe {
            vortex_ffi::vx_error_free(error);
            vx_session_free(session);
        }
    }
}

#[vortex_cuda_macros::test]
fn device_reader_fragments_exactly_and_keeps_live_charge_through_slices() -> VortexResult<()> {
    let state = Arc::new(State::default());
    let reader = reader(&state, 8192)?;
    let handle = ffi_runtime().block_on(reader.read_at(17, 4097, Alignment::new(256)))?;
    assert!(handle.is_on_device());
    assert_eq!(handle.len(), 4097);
    assert_eq!(
        *state.ranges.lock(),
        vec![
            (17, 1024),
            (1041, 1024),
            (2065, 1024),
            (3089, 1024),
            (4113, 1)
        ]
    );
    assert_eq!(handle.clone().into_host_sync().as_slice(), vec![7; 4097]);
    let slice = handle.slice(0..1);
    drop(handle);
    assert!(
        ffi_runtime()
            .block_on(reader.read_at(0, 4097, Alignment::new(256)))
            .is_err()
    );
    drop(slice);
    assert!(
        ffi_runtime()
            .block_on(reader.read_at(0, 4097, Alignment::new(256)))
            .is_ok()
    );
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

#[vortex_cuda_macros::test]
fn device_reader_rejects_short_mutated_failed_and_out_of_bound_reads() -> VortexResult<()> {
    let state = Arc::new(State::default());
    let reader = reader(&state, 16384)?;
    for flag in [&state.short, &state.mutate, &state.fail] {
        flag.store(true, Ordering::Release);
        assert!(
            ffi_runtime()
                .block_on(reader.read_at(0, 17, Alignment::new(1)))
                .is_err()
        );
        flag.store(false, Ordering::Release);
    }
    let calls = state.calls.load(Ordering::SeqCst);
    for (offset, length, alignment) in [(16380, 8, 1), (u64::MAX, 8, 1), (0, 8193, 1), (0, 8, 512)]
    {
        assert!(
            ffi_runtime()
                .block_on(reader.read_at(offset, length, Alignment::new(alignment)))
                .is_err()
        );
    }
    assert_eq!(state.calls.load(Ordering::SeqCst), calls);
    let requests = Arc::from([
        ReadAtRequest::new(7, 17, Alignment::new(1)),
        ReadAtRequest::new(100, 31, Alignment::new(1)),
    ]);
    let results = ffi_runtime().block_on(reader.read_ranges(requests).collect::<Vec<_>>());
    assert_eq!(results.len(), 2);
    for (_, result) in results {
        assert!(result?.is_on_device());
    }
    Ok(())
}

struct Ungate(Arc<State>);
impl Drop for Ungate {
    fn drop(&mut self) {
        self.0.ungate.store(true, Ordering::Release);
    }
}

#[vortex_cuda_macros::test]
fn device_reader_cancellation_retains_destinations_and_owner_until_dma_drains() -> VortexResult<()>
{
    let state = Arc::new(State::default());
    let reader = reader(&state, 16384)?;
    let (send, recv) = oneshot::channel();
    *state.started.lock() = Some(send);
    state.gate.store(true, Ordering::Release);
    let guard = Ungate(Arc::clone(&state));
    let task = ffi_runtime()
        .handle()
        .spawn(reader.read_at(0, 1024, Alignment::new(256)));
    ffi_runtime()
        .block_on(recv)
        .map_err(|e| vortex_err!("callback did not start: {e}"))?;
    drop(task);
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 0);
    drop(guard);
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.released.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    let completed = state.completed.lock();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0], vec![7; 1024]);
    Ok(())
}

#[vortex_cuda_macros::test]
fn device_reader_async_retains_admission_budget_and_cancelled_sources() -> VortexResult<()> {
    for fail in [false, true] {
        let state = Arc::new(State::default());
        let mut reader = reader(&state, 8192)?;
        reader.callback = ReadCallback::Asynchronous(device_read_async);
        state.asynchronous.store(true, Ordering::Release);
        state.fail.store(fail, Ordering::Release);
        state.gate.store(true, Ordering::Release);
        let guard = Ungate(Arc::clone(&state));
        // A callback that only enqueues must return while its stream gate is still closed,
        // even when it reports failure after submitting the copies.
        let (send, recv) = mpsc::channel();
        let job_reader = reader.clone();
        let job = std::thread::spawn(move || {
            let result = ffi_runtime().block_on(job_reader.read_at(0, 1024, Alignment::new(256)));
            drop(send.send(result));
        });
        let read = recv
            .recv_timeout(Duration::from_secs(10))
            .map_err(|e| vortex_err!("submission must return before the stream gate opens: {e}"))?;
        job.join()
            .map_err(|_| vortex_err!("submission job panicked"))?;
        assert_eq!(state.released.load(Ordering::SeqCst), 0);
        if fail {
            assert!(read.is_err());
        } else {
            let handle = read?;
            let slice = handle.slice(7..31);
            drop(handle);
            drop(slice); // Cancel every caller-owned destination while the copy is gated.
        }
        // The dropped destination's charge still belongs to its transfer event.
        let error = ffi_runtime()
            .block_on(reader.read_at(0, 7168, Alignment::new(256)))
            .expect_err("live charge retained through completion");
        assert!(error.to_string().contains("budget unavailable"));
        // Callback and byte permits remain held too. Polling a fresh small read cannot
        // enter the provider until the first transfer's completion lease retires.
        let mut pending = Box::pin(reader.read_at(2048, 32, Alignment::new(1)));
        assert!(
            futures::executor::block_on(async { futures::poll!(pending.as_mut()) }).is_pending()
        );
        assert_eq!(state.calls.load(Ordering::SeqCst), 1);
        drop(pending);
        drop(reader);
        assert_eq!(state.released.load(Ordering::SeqCst), 0);
        drop(guard);
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.released.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
    }
    Ok(())
}
