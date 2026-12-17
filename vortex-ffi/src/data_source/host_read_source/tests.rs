// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(
    clippy::disallowed_types,
    reason = "Deterministic blocking callback tests pair std Mutex with std Condvar"
)]
#![allow(
    clippy::unwrap_in_result,
    reason = "Test assertions fail directly on poisoned mutexes or worker panics"
)]

use std::sync::Barrier;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use futures::TryStreamExt;
use futures::channel::oneshot;
use futures::future::AbortHandle;
use futures::future::Abortable;
use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::error::VortexError;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::file::WriteOptionsSessionExt;

use super::*;
use crate::data_source::vx_data_source_free;
use crate::error::vx_error_free;
use crate::session::vx_session_free;
use crate::session::vx_session_new;
use crate::tests::assert_no_error;

struct State {
    bytes: vortex::buffer::ByteBuffer,
    calls: AtomicUsize,
    borrow_mode: AtomicUsize,
    borrow_releases: AtomicUsize,
    max_ranges: AtomicUsize,
    max_bytes: AtomicUsize,
    expected_alignment: AtomicUsize,
    fail_at: AtomicUsize,
    partial_at: AtomicUsize,
    mutate: AtomicUsize,
    ranges: Mutex<Vec<(u64, usize)>>,
    released: AtomicUsize,
    fail: AtomicBool,
    partial: AtomicBool,
    entered: Option<mpsc::Sender<()>>,
    barrier: Option<Arc<Barrier>>,
    gate: (Mutex<bool>, Condvar),
    released_tx: Option<mpsc::Sender<()>>,
    released_async: Mutex<Option<oneshot::Sender<()>>>,
}

impl State {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            // Match a pooled provider's stable alignment for zero-copy callback tests.
            bytes: vortex::buffer::ByteBuffer::copy_from_aligned(bytes, Alignment::new(4096)),
            calls: AtomicUsize::new(0),
            borrow_mode: AtomicUsize::new(0),
            borrow_releases: AtomicUsize::new(0),
            max_ranges: AtomicUsize::new(0),
            max_bytes: AtomicUsize::new(0),
            expected_alignment: AtomicUsize::new(256),
            fail_at: AtomicUsize::new(usize::MAX),
            partial_at: AtomicUsize::new(usize::MAX),
            mutate: AtomicUsize::new(0),
            ranges: Mutex::new(Vec::new()),
            released: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
            partial: AtomicBool::new(false),
            entered: None,
            barrier: None,
            gate: (Mutex::new(true), Condvar::new()),
            released_tx: None,
            released_async: Mutex::new(None),
        }
    }
}

unsafe extern "C" fn release(context: *mut c_void) {
    // SAFETY: each test descriptor transfers one Box exactly once.
    let state = unsafe { Box::from_raw(context.cast::<Arc<State>>()) };
    state.released.fetch_add(1, Ordering::SeqCst);
    if let Some(tx) = state.released_async.lock().unwrap().take() {
        // Cancellation may drop the observer first; releasing the owner must still finish.
        let _ = tx.send(());
    }
    if let Some(tx) = &state.released_tx {
        tx.send(()).unwrap();
    }
}

unsafe extern "C" fn read(
    context: *mut c_void,
    ranges: *mut vx_host_read_range,
    count: usize,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: reader owns the Box and lends its range array for this callback.
    let state = unsafe { &*context.cast::<Arc<State>>() };
    let ranges = unsafe { std::slice::from_raw_parts_mut(ranges, count) };
    let call = state.calls.fetch_add(1, Ordering::SeqCst) + 1;
    state.max_ranges.fetch_max(count, Ordering::SeqCst);
    state
        .max_bytes
        .fetch_max(ranges.iter().map(|r| r.length).sum(), Ordering::SeqCst);
    if let Some(tx) = &state.entered {
        tx.send(()).unwrap();
    }
    if let Some(barrier) = &state.barrier {
        barrier.wait();
    }
    let (lock, cv) = &state.gate;
    let guard = cv.wait_while(lock.lock().unwrap(), |open| !*open).unwrap();
    drop(guard);
    if state.fail.load(Ordering::SeqCst) || call == state.fail_at.load(Ordering::SeqCst) {
        // Intentionally no NUL: the diagnostic must remain bounded.
        unsafe { ptr::write_bytes(error, b'x', capacity) };
        return 7;
    }
    for range in ranges {
        state
            .ranges
            .lock()
            .unwrap()
            .push((range.offset, range.length));
        assert_eq!(
            range.destination as usize % state.expected_alignment.load(Ordering::SeqCst),
            0
        );
        let length = range.length
            - usize::from(
                (state.partial.load(Ordering::SeqCst)
                    || call == state.partial_at.load(Ordering::SeqCst))
                    && range.length > 0,
            );
        // SAFETY: Vortex supplied length writable bytes; requested ranges were validated.
        unsafe {
            ptr::copy_nonoverlapping(
                state
                    .bytes
                    .as_ptr()
                    .add(usize::try_from(range.offset).unwrap()),
                range.destination,
                length,
            )
        };
        range.bytes_read = length;
        match state.mutate.load(Ordering::SeqCst) {
            1 => range.offset += 1,
            2 => range.length += 1,
            3 => range.destination = ptr::null_mut(),
            _ => {}
        }
    }
    0
}

fn descriptor(state: Arc<State>) -> vx_host_read_source {
    vx_host_read_source {
        size: state.bytes.len() as u64,
        context: Box::into_raw(Box::new(state)).cast(),
        release: Some(release),
        read_ranges: Some(read),
        max_batch_ranges: 8,
        max_read_bytes: 1 << 20,
        max_concurrent_reads: 2,
        max_inflight_bytes: 2 << 20,
    }
}

fn reader(state: Arc<State>) -> HostReader {
    HostReader::new(
        Arc::new(Owner(descriptor(state))),
        &VortexSession::default().with_handle(RUNTIME.handle()),
    )
    .unwrap()
}

#[test]
fn test_data_source_host_reader_ranges_alignment_and_errors() -> VortexResult<()> {
    let state = Arc::new(State::new((0..=255).collect()));
    let reader = reader(Arc::clone(&state));
    RUNTIME.block_on(async {
        let result = reader.read_at(5, 17, Alignment::new(4096)).await?;
        let host = result.to_host().await;
        assert_eq!(host.as_ptr() as usize % 4096, 0);
        assert_eq!(host.as_slice(), &state.bytes[5..22]);
        let requests = Arc::from([
            ReadAtRequest::new(50, 10, Alignment::new(256)),
            ReadAtRequest::new(100, 20, Alignment::new(512)),
        ]);
        let results = reader.read_ranges(requests).collect::<Vec<_>>().await;
        assert_eq!(results.len(), 2);
        for (request, result) in results {
            assert_eq!(
                result?.to_host().await.as_slice(),
                &state.bytes[usize::try_from(request.offset).unwrap()
                    ..usize::try_from(request.offset).unwrap() + request.length]
            );
        }
        let calls = state.calls.load(Ordering::SeqCst);
        for (offset, length) in [(u64::MAX, 2), (250, 20), (0, (1 << 20) + 1)] {
            assert!(
                reader
                    .read_at(offset, length, Alignment::none())
                    .await
                    .is_err()
            );
        }
        let too_many = Arc::from(vec![ReadAtRequest::new(0, 1, Alignment::none()); 9]);
        assert!(reader.read_batch(too_many).await.is_err());
        assert_eq!(state.calls.load(Ordering::SeqCst), calls);
        state.partial.store(true, Ordering::SeqCst);
        assert!(reader.read_at(0, 4, Alignment::none()).await.is_err());
        state.fail.store(true, Ordering::SeqCst);
        let error = reader
            .read_at(0, 4, Alignment::none())
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("callback failed (7)"));
        assert!(error.len() < 1400);
        Ok::<_, VortexError>(())
    })?;
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_data_source_host_reader_concurrent_callbacks() -> VortexResult<()> {
    let barrier = Arc::new(Barrier::new(3));
    let mut state = State::new(vec![1; 256]);
    state.barrier = Some(Arc::clone(&barrier));
    let state = Arc::new(state);
    let reader = reader(Arc::clone(&state));
    let worker = std::thread::spawn(move || {
        RUNTIME.block_on(async move {
            futures::try_join!(
                reader.read_at(0, 16, Alignment::none()),
                reader.read_at(64, 16, Alignment::none())
            )
        })
    });
    barrier.wait();
    worker.join().unwrap()?;
    assert_eq!(state.calls.load(Ordering::SeqCst), 2);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_data_source_host_reader_dropped_open_retains_owner_and_destinations() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (released_tx, released_rx) = mpsc::channel();
    let mut state = State::new(vec![42; 4096]);
    state.entered = Some(entered_tx);
    state.released_tx = Some(released_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let mut source = descriptor(Arc::clone(&state));
    source.max_read_bytes = 4096;
    source.max_inflight_bytes = 4096;
    let reader = HostReader::new(
        Arc::new(Owner(source)),
        &VortexSession::default().with_handle(RUNTIME.handle()),
    )
    .unwrap();
    let active = reader.clone();
    let (abort, registration) = AbortHandle::new_pair();
    let worker = std::thread::spawn(move || {
        RUNTIME.block_on(Abortable::new(
            async move {
                VortexSession::default()
                    .with_handle(RUNTIME.handle())
                    .open_options()
                    .open_read(active)
                    .await
            },
            registration,
        ))
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(reader.bytes.available_permits(), 0);
    let mut waiting = reader.read_at(0, 4096, Alignment::none());
    assert!(
        waiting
            .as_mut()
            .poll(&mut std::task::Context::from_waker(
                &futures::task::noop_waker()
            ))
            .is_pending()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    drop(waiting);
    assert_eq!(reader.callbacks.available_permits(), 1);
    drop(reader);
    abort.abort();
    assert!(worker.join().unwrap().is_err());
    assert_eq!(state.released.load(Ordering::SeqCst), 0);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    released_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
}

#[test]
fn test_data_source_host_reader_validation_and_open_failure_release_once() {
    unsafe {
        let session = vx_session_new();
        for bad in 0..4 {
            let state = Arc::new(State::new(vec![0; 256]));
            let mut source = descriptor(Arc::clone(&state));
            if bad == 0 {
                source.max_batch_ranges = 0;
            }
            if bad == 1 {
                source.read_ranges = None;
            }
            if bad == 2 {
                source.max_read_bytes = source.max_inflight_bytes + 1;
            }
            let mut error = ptr::null_mut();
            let ds = vx_data_source_new_read_source(session, &raw const source, &raw mut error);
            assert!(ds.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            assert_eq!(state.released.load(Ordering::SeqCst), 1);
        }
        let state = Arc::new(State::new(vec![0; 256]));
        let source = descriptor(Arc::clone(&state));
        let mut error = ptr::null_mut();
        assert!(
            vx_data_source_new_read_source(ptr::null(), &raw const source, &raw mut error)
                .is_null()
        );
        vx_error_free(error);
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
        vx_session_free(session);
    }
}

#[test]
fn test_data_source_host_reader_opens_real_file_and_repeated_scans() -> VortexResult<()> {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    let array = PrimitiveArray::from_iter(0u64..1000).into_array();
    let mut bytes = Vec::new();
    RUNTIME.block_on(
        session
            .write_options()
            .write(&mut bytes, array.to_array_stream()),
    )?;
    // Round-trip through a real temporary file, rather than hand-constructing file bytes.
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), &bytes)?;
    let (released_tx, released_rx) = oneshot::channel();
    let state = Arc::new(State::new(std::fs::read(file.path())?));
    *state.released_async.lock().unwrap() = Some(released_tx);
    unsafe {
        let ffi_session = vx_session_new();
        let source = descriptor(Arc::clone(&state));
        let mut error = ptr::null_mut();
        let ds = vx_data_source_new_read_source(ffi_session, &raw const source, &raw mut error);
        assert_no_error(error);
        assert!(!ds.is_null());
        vx_data_source_free(ds);
        vx_session_free(ffi_session);
    }
    // Dropping a file cancels its background segment driver. Drive cancellation
    // to completion before asserting release, rather than relying on scheduling.
    RUNTIME.block_on(released_rx).unwrap();
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    let file = RUNTIME.block_on(session.open_options().open_read(reader(state)))?;
    for _ in 0..2 {
        let arrays = RUNTIME.block_on(file.scan()?.into_array_stream()?.try_collect::<Vec<_>>())?;
        assert_eq!(arrays.iter().map(|a| a.len()).sum::<usize>(), 1000);
    }
    Ok(())
}

#[test]
fn test_data_source_host_reader_projection_and_selection_avoid_payload() -> VortexResult<()> {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    let count = 100_000u64;
    let array = StructArray::from_fields(&[
        (
            "wanted",
            PrimitiveArray::from_iter(0u64..count).into_array(),
        ),
        (
            "unused",
            PrimitiveArray::from_iter((0u64..count).scan(17u64, |state, _| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                Some(*state)
            }))
            .into_array(),
        ),
    ])?
    .into_array();
    let mut bytes = Vec::new();
    RUNTIME.block_on(
        session
            .write_options()
            .write(&mut bytes, array.to_array_stream()),
    )?;
    let state = Arc::new(State::new(bytes));
    let file = RUNTIME.block_on(
        session
            .open_options()
            .with_initial_read_size(0)
            .open_read(reader(Arc::clone(&state))),
    )?;
    let projection = get_item("wanted", root()).bind(file.dtype())?;
    for _ in 0..2 {
        let arrays = RUNTIME.block_on(
            file.scan()?
                .with_projection(projection.clone())
                .with_row_range(20..30)
                .into_array_stream()?
                .try_collect::<Vec<_>>(),
        )?;
        let mut ctx = session.create_execution_ctx();
        let mut values = Vec::new();
        for array in arrays {
            values.extend(
                array
                    .execute::<PrimitiveArray>(&mut ctx)?
                    .into_buffer::<u64>()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(values, (20..30).collect::<Vec<_>>());
    }
    let projected = state.ranges.lock().unwrap().clone();
    state.ranges.lock().unwrap().clear();
    RUNTIME.block_on(file.scan()?.into_array_stream()?.try_collect::<Vec<_>>())?;
    let full = state.ranges.lock().unwrap();
    assert!(
        full.iter().any(|r| !projected.contains(r)),
        "full scan must read a payload segment omitted by projection"
    );
    Ok(())
}

#[test]
fn test_data_source_host_reader_empty_and_eof() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![1; 8]));
    let reader = reader(Arc::clone(&state));
    RUNTIME.block_on(async {
        assert!(reader.read_batch(Arc::from([])).await?.is_empty());
        assert!(
            reader
                .read_ranges(Arc::from([]))
                .collect::<Vec<_>>()
                .await
                .is_empty()
        );
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        let result = reader.read_at(8, 0, Alignment::new(64)).await?;
        assert!(result.to_host().await.is_empty());
        assert_eq!(*state.ranges.lock().unwrap(), vec![(8, 0)]);
        let calls = state.calls.load(Ordering::SeqCst);
        assert!(reader.read_at(9, 0, Alignment::none()).await.is_err());
        assert_eq!(state.calls.load(Ordering::SeqCst), calls);
        Ok::<_, VortexError>(())
    })?;
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_data_source_host_reader_rejected_ownership_stays_with_caller() {
    // SAFETY: session/error handles and descriptors remain live during each call.
    unsafe {
        let session = vx_session_new();
        let mut error = ptr::null_mut();
        assert!(vx_data_source_new_read_source(session, ptr::null(), &raw mut error).is_null());
        assert!(!error.is_null());
        vx_error_free(error);
        let state = Arc::new(State::new(vec![1; 8]));
        let mut source = descriptor(Arc::clone(&state));
        source.release = None;
        error = ptr::null_mut();
        assert!(
            vx_data_source_new_read_source(session, &raw const source, &raw mut error).is_null()
        );
        assert!(!error.is_null());
        vx_error_free(error);
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        assert_eq!(state.released.load(Ordering::SeqCst), 0);
        // Missing release rejected ownership transfer: caller must reclaim its original Box.
        release(source.context);
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
        vx_session_free(session);
    }
}

#[test]
fn test_data_source_host_reader_callback_ceiling_blocks_third() -> VortexResult<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut state = State::new(vec![1; 256]);
    state.entered = Some(entered_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let reader = reader(Arc::clone(&state));
    let worker_reader = reader.clone();
    let worker = std::thread::spawn(move || {
        RUNTIME.block_on(async move {
            futures::try_join!(
                worker_reader.read_at(0, 16, Alignment::none()),
                worker_reader.read_at(64, 16, Alignment::none())
            )
        })
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(reader.callbacks.available_permits(), 0);
    assert!(reader.bytes.available_permits() >= 16);
    let mut third = reader.read_at(128, 16, Alignment::none());
    assert!(
        third
            .as_mut()
            .poll(&mut std::task::Context::from_waker(
                &futures::task::noop_waker()
            ))
            .is_pending()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 2);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    worker.join().unwrap()?;
    let third = RUNTIME.block_on(third)?;
    assert_eq!(RUNTIME.block_on(third.to_host()).as_slice(), &[1; 16]);
    assert_eq!(state.calls.load(Ordering::SeqCst), 3);
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

fn assembly_reader(state: Arc<State>, logical: u64, live: u64) -> HostReader {
    let mut source = descriptor(state);
    source.max_read_bytes = 512;
    source.max_inflight_bytes = 1024;
    source.max_batch_ranges = 2;
    source.max_concurrent_reads = 2;
    HostReader::new_with_assembly(
        Arc::new(Owner(source)),
        &VortexSession::default().with_handle(RUNTIME.handle()),
        vx_host_read_assembly_limits {
            max_logical_read_bytes: logical,
            max_live_bytes: live,
        },
    )
    .unwrap()
}

fn assembly_used(reader: &HostReader) -> usize {
    reader.assembly.as_ref().unwrap().used()
}

fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !predicate() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for resource release"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn test_host_assembly_fragments_and_streams_large_request_lists() -> VortexResult<()> {
    let state = Arc::new(State::new((0..8192).map(|i| (i % 251) as u8).collect()));
    let mut reader = assembly_reader(Arc::clone(&state), 8192, 16384);
    reader.batch_assembly = true;
    RUNTIME.block_on(async {
        let result = reader.read_at(7, 2501, Alignment::new(256)).await?;
        assert_eq!(assembly_used(&reader), 2501 + 256);
        let host = result.to_host().await;
        assert_eq!(host.as_ptr() as usize % 256, 0);
        assert_eq!(host.as_slice(), &state.bytes[7..2508]);
        assert_eq!(state.calls.load(Ordering::SeqCst), 3);
        assert_eq!(state.max_ranges.load(Ordering::SeqCst), 2);
        assert_eq!(state.max_bytes.load(Ordering::SeqCst), 1024);
        assert_eq!(
            *state.ranges.lock().unwrap(),
            vec![(7, 512), (519, 512), (1031, 512), (1543, 512), (2055, 453)]
        );
        drop(host);
        drop(result);
        assert_eq!(assembly_used(&reader), 0);
        // More logical requests than the callback range cap; their combined bytes
        // also exceed the active callback budget. Each identity appears exactly once.
        let requests: Arc<[ReadAtRequest]> = Arc::from(
            (0..7)
                .map(|i| ReadAtRequest::new(i * 700, 600, Alignment::new(256)))
                .collect::<Vec<_>>(),
        );
        let mut results = reader.read_ranges(Arc::clone(&requests));
        let mut seen = Vec::new();
        while let Some((request, result)) = results.next().await {
            let result = result?;
            let host = result.to_host().await;
            let offset = usize::try_from(request.offset)?;
            assert_eq!(
                host.as_slice(),
                &state.bytes[offset..offset + request.length]
            );
            assert_eq!(request.alignment, Alignment::new(256));
            seen.push(request.offset);
        }
        seen.sort_unstable();
        assert_eq!(seen, requests.iter().map(|r| r.offset).collect::<Vec<_>>());
        assert_eq!(assembly_used(&reader), 0);
        assert_eq!(state.max_ranges.load(Ordering::SeqCst), 2);
        assert_eq!(state.max_bytes.load(Ordering::SeqCst), 1024);
        assert!(reader.read_ranges(Arc::from([])).next().await.is_none());
        Ok::<_, VortexError>(())
    })?;
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_host_assembly_batches_small_logical_ranges_and_keeps_leases() -> VortexResult<()> {
    let state = Arc::new(State::new((0..8192).map(|i| (i % 251) as u8).collect()));
    let mut reader = assembly_reader(Arc::clone(&state), 4096, 8192);
    reader.batch_assembly = true;
    RUNTIME.block_on(async {
        let requests: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(7, 17, Alignment::new(256)),
            ReadAtRequest::new(103, 19, Alignment::new(256)),
        ]);
        let mut stream = reader.read_ranges(requests);
        let mut held = Vec::new();
        while let Some((request, result)) = stream.next().await {
            let result = result?;
            let offset = usize::try_from(request.offset)?;
            assert_eq!(
                result.to_host().await.as_slice(),
                &state.bytes[offset..offset + request.length]
            );
            held.push(result);
        }
        assert_eq!(state.calls.load(Ordering::SeqCst), 1);
        assert_eq!(state.max_ranges.load(Ordering::SeqCst), 2);
        assert_eq!(state.max_bytes.load(Ordering::SeqCst), 36);
        assert_eq!(assembly_used(&reader), 17 + 19 + 2 * 256);
        let clone = held[0].clone();
        drop(held);
        assert_eq!(assembly_used(&reader), 17 + 256);
        drop(clone);
        assert_eq!(assembly_used(&reader), 0);
        Ok::<_, VortexError>(())
    })
}

#[test]
fn test_host_assembly_budget_tracks_last_clone_and_slice() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![42; 4096]));
    let reader = assembly_reader(state, 2048, 2304);
    RUNTIME.block_on(async {
        let result = reader.read_at(0, 2048, Alignment::new(256)).await?;
        let host = result.to_host().await;
        let clone = host.clone();
        let slice = host.slice(256..512);
        drop(result);
        drop(host);
        drop(clone);
        assert_eq!(assembly_used(&reader), 2304);
        let error = reader
            .clone()
            .read_at(0, 1, Alignment::none())
            .now_or_never()
            .expect("budget exhaustion must fail without waiting")
            .err()
            .unwrap();
        assert!(error.to_string().contains("live byte budget unavailable"));
        assert_eq!(slice.as_slice(), &[42; 256]);
        drop(slice);
        assert_eq!(assembly_used(&reader), 0);
        let result = reader.read_at(0, 1, Alignment::none()).await?;
        assert_eq!(assembly_used(&reader), 257);
        drop(result);
        assert_eq!(assembly_used(&reader), 0);
        Ok::<_, VortexError>(())
    })
}

#[test]
fn test_host_assembly_rejects_ranges_allocation_and_alignment_before_callbacks() -> VortexResult<()>
{
    let state = Arc::new(State::new(vec![0; 8192]));
    let reader = assembly_reader(Arc::clone(&state), 4096, 4096);
    RUNTIME.block_on(async {
        for (offset, length, alignment, message) in [
            (u64::MAX, 2, Alignment::none(), "range overflow"),
            (8190, 3, Alignment::none(), "source size"),
            (0, 4097, Alignment::none(), "logical byte bound"),
            (
                0,
                4096,
                Alignment::none(),
                "allocation exceeds live byte bound",
            ),
            (
                0,
                1024,
                Alignment::new(1024),
                "alignment exceeds fragment bound",
            ),
            (0, 1, Alignment::MAX, "allocation exceeds platform limit"),
        ] {
            let error = reader
                .read_at(offset, length, alignment)
                .await
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains(message), "{error}");
        }
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        assert_eq!(assembly_used(&reader), 0);
        let empty = reader.read_at(8192, 0, Alignment::new(4096)).await?;
        assert!(empty.to_host().await.is_empty());
        assert_eq!(assembly_used(&reader), 0);
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        // A single unfragmented request can still honor alignment above the cap.
        let small = reader.read_at(0, 16, Alignment::new(1024)).await?;
        assert_eq!(small.to_host().await.as_ptr() as usize % 1024, 0);
        Ok::<_, VortexError>(())
    })
}

#[test]
fn test_host_assembly_allocation_arithmetic_is_checked() {
    let state = Arc::new(State::new(Vec::new()));
    let mut source = descriptor(state);
    source.size = u64::MAX;
    let reader = HostReader::new_with_assembly(
        Arc::new(Owner(source)),
        &VortexSession::default().with_handle(RUNTIME.handle()),
        vx_host_read_assembly_limits {
            max_logical_read_bytes: isize::MAX as u64,
            max_live_bytes: isize::MAX as u64,
        },
    )
    .unwrap();
    let error = RUNTIME
        .block_on(reader.read_at(0, isize::MAX as usize, Alignment::none()))
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("allocation exceeds platform limit"),
        "{error}"
    );
    assert_eq!(assembly_used(&reader), 0);
}

#[test]
fn test_host_assembly_partial_failure_and_changed_descriptors_release_budget() -> VortexResult<()> {
    for mode in 0..5 {
        let state = Arc::new(State::new(vec![19; 4096]));
        let reader = assembly_reader(Arc::clone(&state), 4096, 8192);
        if mode == 0 {
            state.fail_at.store(2, Ordering::SeqCst);
        }
        if mode == 1 {
            state.partial_at.store(2, Ordering::SeqCst);
        }
        if mode >= 2 {
            state.mutate.store(mode - 1, Ordering::SeqCst);
        }
        let error = RUNTIME
            .block_on(reader.read_at(5, 2500, Alignment::new(256)))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("logical offset=5 length=2500"), "{error}");
        assert!(error.contains("fragment"));
        if mode < 2 {
            assert_eq!(state.calls.load(Ordering::SeqCst), 2);
        }
        if mode == 0 {
            assert!(error.contains("callback failed (7)"));
        }
        assert_eq!(assembly_used(&reader), 0);
        drop(reader);
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
    }
    Ok(())
}

#[test]
fn test_host_assembly_cancel_after_start_drains_only_current_group() -> VortexResult<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut state = State::new(vec![7; 4096]);
    state.entered = Some(entered_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let reader = assembly_reader(Arc::clone(&state), 4096, 8192);
    let budget = Arc::clone(reader.assembly.as_ref().unwrap());
    let active = reader.clone();
    let (abort, registration) = AbortHandle::new_pair();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let result = RUNTIME.block_on(Abortable::new(
            active.read_at(0, 2500, Alignment::new(256)),
            registration,
        ));
        done_tx.send(result.is_err()).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(budget.used(), 2756);
    assert_eq!(reader.bytes.available_permits(), 0);
    abort.abort();
    assert!(done_rx.recv_timeout(Duration::from_secs(10)).unwrap());
    worker.join().unwrap();
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 0);
    assert_eq!(budget.used(), 2756);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    wait_until(|| budget.used() == 0 && state.released.load(Ordering::SeqCst) == 1);
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert_eq!(*state.ranges.lock().unwrap(), vec![(0, 512), (512, 512)]);
    Ok(())
}

#[test]
fn test_host_assembly_small_batch_cancel_keeps_budget_until_callback_drains() -> VortexResult<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut state = State::new(vec![7; 4096]);
    state.entered = Some(entered_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let reader = assembly_reader(Arc::clone(&state), 4096, 8192);
    let budget = Arc::clone(reader.assembly.as_ref().unwrap());
    let active = reader.clone();
    let (abort, registration) = AbortHandle::new_pair();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let requests = Arc::from([
            ReadAtRequest::new(7, 17, Alignment::new(256)),
            ReadAtRequest::new(103, 19, Alignment::new(256)),
        ]);
        let result = RUNTIME.block_on(Abortable::new(
            active.read_assembled_batch(requests),
            registration,
        ));
        done_tx.send(result.is_err()).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let charge = 17 + 19 + 2 * 256;
    assert_eq!(budget.used(), charge);
    abort.abort();
    assert!(done_rx.recv_timeout(Duration::from_secs(10)).unwrap());
    worker.join().unwrap();
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 0);
    assert_eq!(budget.used(), charge);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    wait_until(|| budget.used() == 0 && state.released.load(Ordering::SeqCst) == 1);
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.max_ranges.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn test_host_assembly_cancel_waiting_admission_starts_no_callback() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![1; 4096]));
    let reader = assembly_reader(Arc::clone(&state), 4096, 8192);
    let permits = RUNTIME
        .block_on(Arc::clone(&reader.callbacks).acquire_many_owned(2))
        .unwrap();
    let mut read = reader.read_at(0, 2500, Alignment::new(256));
    assert!(
        read.as_mut()
            .poll(&mut std::task::Context::from_waker(
                &futures::task::noop_waker()
            ))
            .is_pending()
    );
    assert_eq!(assembly_used(&reader), 2756);
    assert_eq!(state.calls.load(Ordering::SeqCst), 0);
    drop(read);
    assert_eq!(assembly_used(&reader), 0);
    drop(permits);
    assert_eq!(reader.callbacks.available_permits(), 2);
    Ok(())
}

#[test]
fn test_host_assembly_independent_reads_obey_active_byte_budget() -> VortexResult<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut state = State::new(vec![23; 4096]);
    state.entered = Some(entered_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let reader = assembly_reader(Arc::clone(&state), 4096, 8192);
    let active = reader.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let result = RUNTIME.block_on(active.read_at(0, 2500, Alignment::new(256)));
        done_tx.send(result).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let mut second = reader.read_at(0, 600, Alignment::new(256));
    assert!(
        second
            .as_mut()
            .poll(&mut std::task::Context::from_waker(
                &futures::task::noop_waker()
            ))
            .is_pending()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert_eq!(reader.bytes.available_permits(), 0);
    assert_eq!(assembly_used(&reader), 2756 + 856);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    let second = RUNTIME.block_on(second)?;
    let first = done_rx.recv_timeout(Duration::from_secs(10)).unwrap()?;
    worker.join().unwrap();
    assert_eq!(RUNTIME.block_on(first.to_host()).as_slice(), &[23; 2500]);
    assert_eq!(RUNTIME.block_on(second.to_host()).as_slice(), &[23; 600]);
    assert!(state.max_bytes.load(Ordering::SeqCst) <= 1024);
    drop(first);
    drop(second);
    assert_eq!(assembly_used(&reader), 0);
    Ok(())
}

#[test]
fn test_host_assembly_constructor_validation_transfers_owner_once() {
    // SAFETY: every descriptor and limits pointer remains readable during its call.
    unsafe {
        let session = vx_session_new();
        for case in 0..7 {
            let state = Arc::new(State::new(vec![0; 256]));
            let source = descriptor(Arc::clone(&state));
            let limits = match case {
                0 => vx_host_read_assembly_limits {
                    max_logical_read_bytes: 0,
                    max_live_bytes: 100,
                },
                1 => vx_host_read_assembly_limits {
                    max_logical_read_bytes: 100,
                    max_live_bytes: 0,
                },
                2 => vx_host_read_assembly_limits {
                    max_logical_read_bytes: 101,
                    max_live_bytes: 100,
                },
                3 => vx_host_read_assembly_limits {
                    max_logical_read_bytes: 100,
                    max_live_bytes: u64::MAX,
                },
                _ => vx_host_read_assembly_limits {
                    max_logical_read_bytes: 4096,
                    max_live_bytes: 8192,
                },
            };
            let mut error = ptr::null_mut();
            let result = vx_data_source_new_read_source_with_assembly(
                if case == 5 { ptr::null() } else { session },
                &raw const source,
                if case == 4 {
                    ptr::null()
                } else {
                    &raw const limits
                },
                &raw mut error,
            );
            assert!(result.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            assert_eq!(state.released.load(Ordering::SeqCst), 1);
        }
        vx_session_free(session);
    }
}

#[test]
fn test_host_assembly_callback_failure_and_cancel_subprocess_exit() -> VortexResult<()> {
    const CHILD: &str = "VORTEX_HOST_ASSEMBLY_EXIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        test_host_assembly_partial_failure_and_changed_descriptors_release_budget()?;
        test_host_assembly_cancel_after_start_drains_only_current_group()?;
        return Ok(());
    }
    let mut child = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "data_source::host_read_source::tests::test_host_assembly_callback_failure_and_cancel_subprocess_exit", "--nocapture"])
        .env(CHILD, "1")
        .spawn()?;
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait()? {
            assert!(
                status.success(),
                "assembly failure/cancellation child failed: {status}"
            );
            break;
        }
        if std::time::Instant::now() >= deadline {
            child.kill()?;
            child.wait()?;
            panic!("assembly failure/cancellation subprocess did not exit");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

unsafe extern "C" fn read_generation_checked(
    context: *mut c_void,
    ranges: *mut vx_host_read_range,
    count: usize,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: the reader retains its descriptor context through this callback.
    let state = unsafe { &*context.cast::<Arc<State>>() };
    if state.calls.load(Ordering::SeqCst) > 0 {
        let diagnostic = b"source generation changed\0";
        // SAFETY: error has capacity writable bytes according to the callback contract.
        unsafe {
            ptr::copy_nonoverlapping(
                diagnostic.as_ptr(),
                error.cast(),
                diagnostic.len().min(capacity),
            )
        };
        return 11;
    }
    // SAFETY: this callback forwards the unchanged live descriptor storage.
    unsafe { read(context, ranges, count, error, capacity) }
}

#[test]
fn test_host_assembly_generation_failure_after_partial_progress() {
    let state = Arc::new(State::new(vec![9; 4096]));
    let mut source = descriptor(Arc::clone(&state));
    source.read_ranges = Some(read_generation_checked);
    source.max_read_bytes = 512;
    source.max_inflight_bytes = 1024;
    source.max_batch_ranges = 2;
    let reader = HostReader::new_with_assembly(
        Arc::new(Owner(source)),
        &VortexSession::default().with_handle(RUNTIME.handle()),
        vx_host_read_assembly_limits {
            max_logical_read_bytes: 4096,
            max_live_bytes: 8192,
        },
    )
    .unwrap();
    let error = RUNTIME
        .block_on(reader.read_at(0, 2500, Alignment::new(256)))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("source generation changed"));
    assert!(error.contains("fragment group offset=1024 length=1024"));
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert_eq!(assembly_used(&reader), 0);
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
}

#[test]
fn test_host_assembly_opens_real_file_and_repeated_scans() -> VortexResult<()> {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    let array = PrimitiveArray::from_iter(0u64..10_000).into_array();
    let mut bytes = Vec::new();
    RUNTIME.block_on(
        session
            .write_options()
            .write(&mut bytes, array.to_array_stream()),
    )?;
    let state = Arc::new(State::new(bytes));
    state.expected_alignment.store(1, Ordering::SeqCst);
    let limits = vx_host_read_assembly_limits {
        max_logical_read_bytes: 1 << 20,
        max_live_bytes: 1 << 24,
    };
    let (released_tx, released_rx) = oneshot::channel();
    *state.released_async.lock().unwrap() = Some(released_tx);
    // SAFETY: session, descriptor, limits and error slot remain live throughout the call.
    unsafe {
        let ffi_session = vx_session_new();
        let mut source = descriptor(Arc::clone(&state));
        source.max_read_bytes = 512;
        source.max_inflight_bytes = 1024;
        source.max_batch_ranges = 2;
        let mut error = ptr::null_mut();
        let ds = vx_data_source_new_read_source_with_assembly(
            ffi_session,
            &raw const source,
            &raw const limits,
            &raw mut error,
        );
        assert_no_error(error);
        assert!(!ds.is_null());
        vx_data_source_free(ds);
        vx_session_free(ffi_session);
    }
    let (done_tx, done_rx) = mpsc::channel();
    let release_worker = std::thread::spawn(move || {
        RUNTIME.block_on(released_rx).unwrap();
        done_tx.send(()).unwrap();
    });
    done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    release_worker.join().unwrap();
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    let reader = assembly_reader(
        Arc::clone(&state),
        limits.max_logical_read_bytes,
        limits.max_live_bytes,
    );
    let budget = Arc::clone(reader.assembly.as_ref().unwrap());
    let file = RUNTIME.block_on(session.open_options().open_read(reader))?;
    for _ in 0..2 {
        let arrays = RUNTIME.block_on(file.scan()?.into_array_stream()?.try_collect::<Vec<_>>())?;
        let mut values = Vec::new();
        let mut ctx = session.create_execution_ctx();
        for array in arrays {
            values.extend(
                array
                    .execute::<PrimitiveArray>(&mut ctx)?
                    .into_buffer::<u64>()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(values, (0..10_000).collect::<Vec<_>>());
    }
    assert!(state.max_bytes.load(Ordering::SeqCst) <= 1024);
    assert!(state.max_ranges.load(Ordering::SeqCst) <= 2);
    let (release_tx, release_rx) = oneshot::channel();
    *state.released_async.lock().unwrap() = Some(release_tx);
    drop(file);
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        RUNTIME.block_on(release_rx).unwrap();
        done_tx.send(()).unwrap();
    });
    done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    worker.join().unwrap();
    assert_eq!(budget.used(), 0);
    Ok(())
}

unsafe extern "C" fn borrow_range(
    context: *mut c_void,
    offset: u64,
    length: usize,
    alignment: usize,
    out: *mut vx_host_borrowed_range,
    _error: *mut c_char,
    _capacity: usize,
) -> i32 {
    // SAFETY: base descriptor owns this boxed Arc throughout all borrow callbacks.
    let state = unsafe { &*context.cast::<Arc<State>>() };
    if let Some(tx) = &state.entered {
        tx.send(()).unwrap();
    }
    let (lock, cv) = &state.gate;
    drop(cv.wait_while(lock.lock().unwrap(), |open| !*open).unwrap());
    match state.borrow_mode.load(Ordering::SeqCst) {
        1 => return 0,
        4 => return -7,
        _ => {}
    }
    let offset = usize::try_from(offset).unwrap();
    assert!(offset + length <= state.bytes.len());
    // SAFETY: validation bounds offset in the immutable provider storage.
    let mut data = unsafe { state.bytes.as_ptr().add(offset) };
    if state.borrow_mode.load(Ordering::SeqCst) == 2 && (data as usize).is_multiple_of(alignment) {
        // Deliberately malformed success: Vortex must release without dereferencing it.
        data = unsafe { data.add(1) };
    }
    if state.borrow_mode.load(Ordering::SeqCst) == 3 {
        data = ptr::null();
    }
    // SAFETY: Vortex lends one writable out descriptor; the token owns provider storage.
    unsafe {
        *out = vx_host_borrowed_range {
            data,
            token: Box::into_raw(Box::new(Arc::clone(state))).cast(),
        }
    };
    1
}

unsafe extern "C" fn release_borrow(_context: *mut c_void, token: *mut c_void) {
    // SAFETY: a successful borrow transferred exactly this boxed Arc.
    let state = unsafe { Box::from_raw(token.cast::<Arc<State>>()) };
    state.borrow_releases.fetch_add(1, Ordering::SeqCst);
}

fn borrowing_reader(state: Arc<State>, assembly: bool) -> VortexResult<HostReader> {
    let mut reader = reader(state);
    if assembly {
        reader.assembly = Some(Arc::new(assembly::AssemblyBudget::new(
            vx_host_read_assembly_limits {
                max_logical_read_bytes: 4096,
                max_live_bytes: 4096,
            },
        )?));
    }
    reader.enable_borrowing(vx_host_read_borrowing {
        try_borrow: Some(borrow_range),
        release_borrow: Some(release_borrow),
    })?;
    Ok(reader)
}

#[test]
fn test_host_borrow_zero_copy_last_clone_slice_release() -> VortexResult<()> {
    for assembly in [false, true] {
        let state = Arc::new(State::new(vec![42; 4096]));
        let reader = borrowing_reader(Arc::clone(&state), assembly)?;
        let live = Arc::clone(&reader.borrowing.as_ref().unwrap().live_bytes);
        let buffer = RUNTIME.block_on(reader.read_at(16, 2048, Alignment::none()))?;
        let host = RUNTIME.block_on(buffer.to_host());
        assert_eq!(host.as_ptr(), unsafe { state.bytes.as_ptr().add(16) });
        assert_eq!(host.as_slice(), &[42; 2048]);
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        assert_eq!(live.load(Ordering::Acquire), 2048);
        if let Some(budget) = &reader.assembly {
            assert_eq!(budget.used(), 0);
        }
        let clone = buffer.clone();
        let slice = host.slice(256..512);
        drop(buffer);
        drop(host);
        drop(reader);
        drop(clone);
        assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 0);
        assert_eq!(state.released.load(Ordering::SeqCst), 0);
        std::thread::spawn(move || {
            assert_eq!(slice.as_slice(), &[42; 256]);
            drop(slice);
        })
        .join()
        .unwrap();
        assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 1);
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
        assert_eq!(live.load(Ordering::Acquire), 0);
    }
    Ok(())
}

#[test]
fn test_host_borrow_range_stream_probes_each_request_without_copying() -> VortexResult<()> {
    for assembly in [false, true] {
        let state = Arc::new(State::new(vec![42; 4096]));
        let mut reader = borrowing_reader(Arc::clone(&state), assembly)?;
        // Assembly-enabled streams may contain more requests than one transport batch.
        if assembly {
            Arc::get_mut(&mut reader.owner).unwrap().0.max_batch_ranges = 2;
        }
        let requests = Arc::from([
            ReadAtRequest::new(16, 256, Alignment::none()),
            ReadAtRequest::new(512, 256, Alignment::none()),
            ReadAtRequest::new(1024, 256, Alignment::none()),
        ]);
        RUNTIME.block_on(async {
            let results = reader.read_ranges(requests).collect::<Vec<_>>().await;
            assert_eq!(results.len(), 3);
            for (request, result) in results {
                let buffer = result?;
                let host = buffer.to_host().await;
                // SAFETY: every request is wholly inside the immutable provider storage.
                assert_eq!(host.as_ptr(), unsafe {
                    state.bytes.as_ptr().add(usize::try_from(request.offset)?)
                });
                assert_eq!(host.as_slice(), &[42; 256]);
            }
            VortexResult::Ok(())
        })?;
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 3);
        assert_eq!(
            reader
                .borrowing
                .as_ref()
                .unwrap()
                .live_bytes
                .load(Ordering::Acquire),
            0
        );
        if let Some(budget) = &reader.assembly {
            assert_eq!(budget.used(), 0);
        }
    }
    Ok(())
}

#[test]
fn test_host_borrow_decline_uses_copy_budget() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![9; 4096]));
    state.borrow_mode.store(1, Ordering::SeqCst);
    state.expected_alignment.store(1, Ordering::SeqCst);
    let reader = borrowing_reader(Arc::clone(&state), true)?;
    let buffer = RUNTIME.block_on(reader.read_at(0, 1024, Alignment::none()))?;
    assert_eq!(RUNTIME.block_on(buffer.to_host()).as_slice(), &[9; 1024]);
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert!(reader.assembly.as_ref().unwrap().used() >= 1024);
    assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 0);
    drop(buffer);
    assert_eq!(reader.assembly.as_ref().unwrap().used(), 0);
    Ok(())
}

#[test]
fn test_host_borrow_alignment_and_null_success_release_once() -> VortexResult<()> {
    for mode in [2, 3] {
        let state = Arc::new(State::new(vec![9; 4096]));
        state.borrow_mode.store(mode, Ordering::SeqCst);
        let reader = borrowing_reader(Arc::clone(&state), true)?;
        assert!(
            RUNTIME
                .block_on(reader.read_at(0, 1024, Alignment::new(4096)))
                .is_err()
        );
        assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 1);
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            reader
                .borrowing
                .as_ref()
                .unwrap()
                .live_bytes
                .load(Ordering::Acquire),
            0
        );
    }
    Ok(())
}

#[test]
fn test_host_borrow_logical_limits_and_error_do_not_copy() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![9; 8192]));
    let reader = borrowing_reader(Arc::clone(&state), true)?;
    assert!(
        RUNTIME
            .block_on(reader.read_at(0, 4097, Alignment::none()))
            .is_err()
    );
    assert!(
        RUNTIME
            .block_on(reader.read_at(u64::MAX, 10, Alignment::none()))
            .is_err()
    );
    state.borrow_mode.store(4, Ordering::SeqCst);
    assert!(
        RUNTIME
            .block_on(reader.read_at(0, 1024, Alignment::none()))
            .is_err()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 0);
    assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 0);
    Ok(())
}

#[test]
fn test_host_borrow_ignores_exhausted_copy_budgets() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![9; 4096]));
    let reader = borrowing_reader(Arc::clone(&state), true)?;
    state.borrow_mode.store(1, Ordering::SeqCst);
    state.expected_alignment.store(1, Ordering::SeqCst);
    let copied = RUNTIME.block_on(reader.read_at(0, 3000, Alignment::none()))?;
    // A second copied read cannot fit the live assembly budget.
    assert!(
        RUNTIME
            .block_on(reader.read_at(0, 2048, Alignment::none()))
            .is_err()
    );
    let permits = Arc::clone(&reader.bytes)
        .try_acquire_many_owned(reader.owner.0.max_inflight_bytes)
        .unwrap();
    state.borrow_mode.store(0, Ordering::SeqCst);
    let borrowed = RUNTIME.block_on(reader.read_at(0, 2048, Alignment::new(4096)))?;
    assert_eq!(
        RUNTIME.block_on(borrowed.to_host()).as_ptr(),
        state.bytes.as_ptr()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    drop((borrowed, copied, permits));
    assert_eq!(reader.assembly.as_ref().unwrap().used(), 0);
    assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_host_borrow_cancel_keeps_context_and_callback_permit() -> VortexResult<()> {
    let (entered_tx, entered_rx) = mpsc::channel();
    let mut state = State::new(vec![7; 4096]);
    state.entered = Some(entered_tx);
    *state.gate.0.get_mut().unwrap() = false;
    let state = Arc::new(state);
    let reader = borrowing_reader(Arc::clone(&state), true)?;
    let active = reader.clone();
    let callbacks = Arc::clone(&reader.callbacks);
    let budget = Arc::clone(reader.assembly.as_ref().unwrap());
    let (abort, registration) = AbortHandle::new_pair();
    let worker = std::thread::spawn(move || {
        assert!(
            RUNTIME
                .block_on(Abortable::new(
                    active.read_at(0, 2048, Alignment::none()),
                    registration,
                ))
                .is_err()
        );
    });
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(callbacks.available_permits(), 1);
    assert_eq!(budget.used(), 0);
    assert_eq!(
        reader.bytes.available_permits(),
        reader.owner.0.max_inflight_bytes as usize
    );
    abort.abort();
    worker.join().unwrap();
    drop(reader);
    assert_eq!(callbacks.available_permits(), 1);
    assert_eq!(state.released.load(Ordering::SeqCst), 0);
    *state.gate.0.lock().unwrap() = true;
    state.gate.1.notify_all();
    wait_until(|| state.released.load(Ordering::SeqCst) == 1);
    assert_eq!(callbacks.available_permits(), 2);
    assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 1);
    assert_eq!(state.calls.load(Ordering::SeqCst), 0);
    Ok(())
}

#[test]
fn test_host_borrow_metadata_scan_does_not_cache_borrowed_bytes() -> VortexResult<()> {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    let array = PrimitiveArray::from_iter(0u64..10_000).into_array();
    let mut bytes = Vec::new();
    RUNTIME.block_on(
        session
            .write_options()
            .write(&mut bytes, array.to_array_stream()),
    )?;
    // This independent buffer supplies the detached footer, never the segment bytes under test.
    let metadata_file = session
        .open_options()
        .open_buffer(vortex::buffer::ByteBuffer::from(bytes.clone()))?;
    let footer = metadata_file.footer().clone();
    let state = Arc::new(State::new(bytes));
    state.expected_alignment.store(1, Ordering::SeqCst);
    let mut reader = borrowing_reader(Arc::clone(&state), false)?;
    reader.assembly = Some(Arc::new(assembly::AssemblyBudget::new(
        vx_host_read_assembly_limits {
            max_logical_read_bytes: 1 << 20,
            max_live_bytes: 1 << 24,
        },
    )?));
    let live = Arc::clone(&reader.borrowing.as_ref().unwrap().live_bytes);
    let file = RUNTIME.block_on(
        session
            .open_options()
            .without_segment_cache()
            .with_file_size(state.bytes.len() as u64)
            .with_footer(footer)
            .open_read(reader),
    )?;
    for _ in 0..2 {
        let arrays = RUNTIME.block_on(file.scan()?.into_array_stream()?.try_collect::<Vec<_>>())?;
        assert!(!arrays.is_empty());
        // Explicit drop matches the per-split inspection boundary; do not poll the runtime
        // or wait for queued cancellation before asserting the borrow has been released.
        drop(arrays);
        assert_eq!(live.load(Ordering::Acquire), 0);
    }
    assert!(state.borrow_releases.load(Ordering::SeqCst) > 0);
    Ok(())
}

#[test]
fn test_host_borrow_extension_validation_adopts_legacy_descriptor() {
    // SAFETY: all handles/descriptors/error slots stay live through their calls.
    unsafe {
        let session = vx_session_new();
        for missing_session in [false, true] {
            let state = Arc::new(State::new(vec![1; 4096]));
            let source = descriptor(Arc::clone(&state));
            let callbacks = vx_host_read_borrowing {
                try_borrow: Some(borrow_range),
                release_borrow: None,
            };
            let mut error = ptr::null_mut();
            let result = borrowed::vx_data_source_new_read_source_borrowed(
                if missing_session {
                    ptr::null()
                } else {
                    session
                },
                &raw const source,
                ptr::null(),
                &raw const callbacks,
                ptr::null(),
                &raw mut error,
            );
            assert!(result.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            assert_eq!(state.released.load(Ordering::SeqCst), 1);
            assert_eq!(state.borrow_releases.load(Ordering::SeqCst), 0);
        }
        vx_session_free(session);
    }
}

#[test]
fn test_scheduled_host_reader_width_preserves_callback_bounds() -> VortexResult<()> {
    // SAFETY: Each descriptor below transfers its owner once.
    let session = unsafe { vx_session_new() };
    for width in [0, 1, 4, 16, 63] {
        let state = Arc::new(State::new((0..=255).collect()));
        state.expected_alignment.store(1, Ordering::SeqCst);
        let mut source = descriptor(Arc::clone(&state));
        source.max_batch_ranges = 2;
        source.max_read_bytes = 32;
        source.max_inflight_bytes = 64;
        let limits = vx_host_read_assembly_limits {
            max_logical_read_bytes: 128,
            max_live_bytes: 8192,
        };
        // SAFETY: Live session and readable descriptor/limits with valid callbacks.
        let (reader, _) = unsafe {
            vx_host_read_source_reader_scheduled(
                session,
                &raw const source,
                &raw const limits,
                width,
            )
        }?;
        assert_eq!(
            reader.concurrency(),
            if width == 0 { 2 } else { width as usize }
        );
        RUNTIME.block_on(async {
            let requests = Arc::from([
                ReadAtRequest::new(0, 8, Alignment::none()),
                ReadAtRequest::new(32, 8, Alignment::none()),
                ReadAtRequest::new(64, 8, Alignment::none()),
                ReadAtRequest::new(96, 8, Alignment::none()),
                ReadAtRequest::new(128, 100, Alignment::none()),
            ]);
            let results = reader.read_ranges(requests).collect::<Vec<_>>().await;
            assert_eq!(results.len(), 5);
            for (request, result) in results {
                let offset = usize::try_from(request.offset)?;
                assert_eq!(
                    result?.to_host().await.as_slice(),
                    &state.bytes[offset..offset + request.length]
                );
            }
            Ok::<_, VortexError>(())
        })?;
        assert!(state.max_ranges.load(Ordering::SeqCst) <= 2);
        assert!(state.max_bytes.load(Ordering::SeqCst) <= 64);
        drop(reader);
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
    }
    // SAFETY: No readers still use the live handle.
    unsafe { vx_session_free(session) };
    Ok(())
}

#[test]
fn test_scheduled_host_reader_rejects_unassembled_width_and_releases() -> VortexResult<()> {
    // SAFETY: Creates a fresh owned session.
    let session = unsafe { vx_session_new() };
    let limits = vx_host_read_assembly_limits {
        max_logical_read_bytes: 128,
        max_live_bytes: 8192,
    };
    for (width, assembly) in [(4, ptr::null()), (64, &raw const limits)] {
        let state = Arc::new(State::new(vec![1; 256]));
        let source = descriptor(Arc::clone(&state));
        // SAFETY: Live handle, readable inputs, valid callbacks; each owner transfers once.
        assert!(
            unsafe {
                vx_host_read_source_reader_scheduled(session, &raw const source, assembly, width)
            }
            .is_err()
        );
        assert_eq!(state.released.load(Ordering::SeqCst), 1);
        assert_eq!(state.calls.load(Ordering::SeqCst), 0);
    }
    // Unassembled legacy readers retain their batch width and batch validation.
    let state = Arc::new(State::new(vec![1; 256]));
    let source = descriptor(Arc::clone(&state));
    // SAFETY: Readable descriptor and live handle, adopting this owner once.
    let (reader, _) = unsafe {
        vx_host_read_source_reader_scheduled(session, &raw const source, ptr::null(), 0)
    }?;
    assert_eq!(reader.concurrency(), source.max_batch_ranges as usize);
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    // SAFETY: No readers still use the live handle.
    unsafe { vx_session_free(session) };
    Ok(())
}

#[test]
fn test_external_reader_shares_host_admission_and_live_budget() -> VortexResult<()> {
    let state = Arc::new(State::new(vec![7; 4096]));
    state.expected_alignment.store(1, Ordering::SeqCst);
    let reader = HostReader::new_with_assembly(
        Arc::new(Owner(descriptor(Arc::clone(&state)))),
        &VortexSession::default().with_handle(RUNTIME.handle()),
        vx_host_read_assembly_limits {
            max_logical_read_bytes: 4096,
            max_live_bytes: 4096,
        },
    )?;
    let permits = RUNTIME.block_on(reader.admit_external(2 << 20))?;
    assert_eq!(reader.callbacks.available_permits(), 1);
    assert_eq!(reader.bytes.available_permits(), 0);
    assert!(
        reader
            .read_at(0, 17, Alignment::none())
            .now_or_never()
            .is_none()
    );
    assert_eq!(state.calls.load(Ordering::SeqCst), 0);
    drop(permits);
    assert_eq!(reader.callbacks.available_permits(), 2);
    assert_eq!(reader.bytes.available_permits(), 2 << 20);

    let request = ReadAtRequest::new(0, 2048, Alignment::none());
    let host = RUNTIME.block_on(reader.read_at(0, 2048, Alignment::none()))?;
    assert!(reader.reserve_external(request).is_err());
    drop(host);
    let device_charge = reader.reserve_external(request)?;
    assert_eq!(reader.assembly.as_ref().unwrap().used(), 2048 + 256);
    assert!(
        RUNTIME
            .block_on(reader.read_at(0, 2048, Alignment::none()))
            .is_err()
    );
    drop(device_charge);
    assert_eq!(reader.assembly.as_ref().unwrap().used(), 0);
    drop(reader);
    assert_eq!(state.released.load(Ordering::SeqCst), 1);
    Ok(())
}
