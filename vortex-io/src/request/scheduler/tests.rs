// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Wake;
use std::task::Waker;

use vortex_buffer::ByteBuffer;

use super::*;
use crate::CoalesceConfig;
use crate::request::IoRequest;

fn spec(concurrency: usize, coalesce: Option<CoalesceConfig>) -> ObjectSpec {
    ObjectSpec {
        identity: ObjectIdentity::unique("test"),
        open: None,
        concurrency,
        coalesce,
        len: None,
    }
}

fn request(intent: IoIntent, id: u32, offset: u64) -> IoRequest {
    IoRequest {
        intent,
        request: IoRequestId(id),
        read: ByteRead::range(offset, 4, Alignment::none()),
    }
}

/// Answers a read with bytes equal to their offset's low byte.
fn answer(read: &PhysicalRead) -> VortexResult<ReadResult> {
    let ByteRead::Range { offset, len, .. } = read.read else {
        unreachable!()
    };
    let bytes: Vec<u8> = (offset..offset + u64::from(len))
        .map(|b| b.to_le_bytes()[0])
        .collect();
    Ok(ReadResult::bytes(BufferHandle::new_host(ByteBuffer::from(
        bytes,
    ))))
}

fn take(scheduler: &IoScheduler) -> Vec<PhysicalRead> {
    let mut reads = Vec::new();
    scheduler.take_reads(usize::MAX, &mut reads);
    reads
}

fn drain(session: &mut IoSession) -> Vec<Completion> {
    let mut ready = Vec::new();
    if let Poll::Ready(Err(error)) =
        session.poll_completions(&mut Context::from_waker(Waker::noop()), &mut ready)
    {
        panic!("{error}");
    }
    ready
}

fn range_of(read: &PhysicalRead) -> (u64, u32) {
    match read.read {
        ByteRead::Range { offset, len, .. } => (offset, len),
        ByteRead::Suffix { .. } => unreachable!(),
    }
}

const NEAR: Option<CoalesceConfig> = Some(CoalesceConfig::new(4, 1 << 20));

#[test]
fn reads_form_late_and_see_every_neighbour_once_a_slot_frees() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(1, NEAR));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    let owner = IoOwnerId(0);
    session.submit(
        &scope,
        object,
        owner,
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    let first = take(&scheduler);
    assert_eq!(first.iter().map(range_of).collect::<Vec<_>>(), vec![(0, 4)]);

    // The only slot is busy: demand accumulates and nothing forms.
    session.submit(
        &scope,
        object,
        owner,
        &mut vec![
            request(IoIntent::Fetch, 1, 8),
            request(IoIntent::Fetch, 2, 16),
        ],
    )?;
    assert!(take(&scheduler).is_empty());

    scheduler.complete(first[0].id, answer(&first[0]));
    let second = take(&scheduler);
    assert_eq!(
        second.iter().map(range_of).collect::<Vec<_>>(),
        vec![(8, 12)]
    );
    scheduler.complete(second[0].id, answer(&second[0]));

    let mut delivered: Vec<_> = drain(&mut session)
        .into_iter()
        .map(|c| (c.request, c.result.map(|r| r.bytes.to_host_sync().to_vec())))
        .map(|(id, bytes)| (id.0, bytes.ok()))
        .collect();
    delivered.sort();
    assert_eq!(
        delivered,
        vec![
            (0, Some(vec![0, 1, 2, 3])),
            (1, Some(vec![8, 9, 10, 11])),
            (2, Some(vec![16, 17, 18, 19])),
        ]
    );
    Ok(())
}

#[test]
fn announce_is_absorbed_never_seeds_and_is_kept_for_its_scope() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(4, NEAR));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Announce, 0, 4)],
    )?;
    assert!(take(&scheduler).is_empty());

    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 1, 0)],
    )?;
    let reads = take(&scheduler);
    assert_eq!(reads.iter().map(range_of).collect::<Vec<_>>(), vec![(0, 8)]);
    scheduler.complete(reads[0].id, answer(&reads[0]));
    assert_eq!(drain(&mut session).len(), 1);
    session.release(IoOwnerId(0));

    // A later owner of the scope fetches the announced bytes without another read.
    session.submit(
        &scope,
        object,
        IoOwnerId(1),
        &mut vec![request(IoIntent::Fetch, 0, 4)],
    )?;
    assert!(take(&scheduler).is_empty());
    let delivered = drain(&mut session);
    assert_eq!(delivered.len(), 1);
    assert_eq!(
        delivered[0]
            .result
            .as_ref()
            .map(|r| r.bytes.to_host_sync().to_vec())
            .ok(),
        Some(vec![4, 5, 6, 7])
    );
    Ok(())
}

#[test]
fn demand_released_before_forming_is_never_read() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(1, None));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    session.submit(
        &scope,
        object,
        IoOwnerId(1),
        &mut vec![request(IoIntent::Fetch, 0, 100)],
    )?;
    let first = take(&scheduler);
    assert_eq!(first.len(), 1);

    // Owner 1 retires before a slot frees, and owner 0 while its read is in flight.
    session.release(IoOwnerId(1));
    session.release(IoOwnerId(0));
    scheduler.complete(first[0].id, answer(&first[0]));
    assert!(take(&scheduler).is_empty());
    assert!(drain(&mut session).is_empty());
    assert_eq!(session.bytes_held(), 0);

    // Dropping a scope removes its interest the same way.
    session.submit(
        &scope,
        object,
        IoOwnerId(2),
        &mut vec![request(IoIntent::Prefetch, 0, 200)],
    )?;
    drop(scope);
    assert!(take(&scheduler).is_empty());
    assert_eq!(scheduler.live_scopes(), 0);
    Ok(())
}

#[test]
fn sessions_share_one_read_of_one_target() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(4, None));
    let (first_scope, second_scope) = (scheduler.scope(), scheduler.scope());
    let mut first = scheduler.session();
    let mut second = scheduler.session();
    first.submit(
        &first_scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    second.submit(
        &second_scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 3, 0)],
    )?;
    let reads = take(&scheduler);
    assert_eq!(reads.len(), 1);
    assert_eq!(first.bytes_held(), 4);
    scheduler.complete(reads[0].id, answer(&reads[0]));
    assert_eq!(drain(&mut first)[0].request, IoRequestId(0));
    assert_eq!(drain(&mut second)[0].request, IoRequestId(3));
    Ok(())
}

#[test]
fn a_failed_read_fails_its_fetches() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(4, None));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    let reads = take(&scheduler);
    scheduler.complete(reads[0].id, Err(vortex_err!("disk on fire")));
    let delivered = drain(&mut session);
    assert!(
        delivered[0]
            .result
            .as_ref()
            .is_err_and(|e| e.to_string().contains("disk on fire"))
    );
    Ok(())
}

#[test]
fn a_suffix_of_an_object_of_known_length_is_read_as_a_range() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(ObjectSpec {
        len: Some(100),
        ..spec(4, NEAR)
    });
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![IoRequest {
            intent: IoIntent::Fetch,
            request: IoRequestId(0),
            read: ByteRead::Suffix { len: 10 },
        }],
    )?;
    let reads = take(&scheduler);
    assert_eq!(
        reads.iter().map(range_of).collect::<Vec<_>>(),
        vec![(90, 10)]
    );
    scheduler.complete(reads[0].id, answer(&reads[0]));
    let delivered = drain(&mut session);
    assert_eq!(
        delivered[0].result.as_ref().ok().and_then(|r| r.object_len),
        Some(100)
    );
    Ok(())
}

/// A suffix longer than an object returns the whole object, whether the scheduler knows its
/// length and reads a range, or the store reports it with the bytes.
#[test]
fn a_suffix_longer_than_its_object_returns_the_whole_object() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let known = scheduler.register(ObjectSpec {
        len: Some(6),
        ..spec(4, None)
    });
    let unknown = scheduler.register(spec(4, None));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    for (owner, object) in [known, unknown].into_iter().enumerate() {
        session.submit(
            &scope,
            object,
            IoOwnerId(owner as u64),
            &mut vec![IoRequest {
                intent: IoIntent::Fetch,
                request: IoRequestId(0),
                read: ByteRead::Suffix { len: 10 },
            }],
        )?;
    }
    let reads = take(&scheduler);
    assert_eq!(reads.len(), 2);
    assert_eq!(range_of(&reads[0]), (0, 6));
    scheduler.complete(reads[0].id, answer(&reads[0]));
    assert_eq!(reads[1].read, ByteRead::Suffix { len: 10 });
    scheduler.complete(
        reads[1].id,
        Ok(ReadResult {
            bytes: BufferHandle::new_host(ByteBuffer::from(vec![0u8; 6])),
            object_len: Some(6),
        }),
    );
    let delivered = drain(&mut session);
    assert_eq!(delivered.len(), 2);
    for completion in &delivered {
        let result = completion.result.as_ref().map_err(|e| vortex_err!("{e}"))?;
        assert_eq!(result.bytes.len(), 6);
        assert_eq!(result.object_len, Some(6));
    }
    Ok(())
}

#[derive(Default)]
struct CountingWaker(AtomicUsize);

impl Wake for CountingWaker {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn a_pending_poll_is_woken_by_the_completion() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(4, None));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    let reads = take(&scheduler);

    let wakes = Arc::new(CountingWaker::default());
    let waker = Waker::from(Arc::clone(&wakes));
    let mut ready = Vec::new();
    assert!(
        session
            .poll_completions(&mut Context::from_waker(&waker), &mut ready)
            .is_pending()
    );
    let read = reads.into_iter().next().expect("one read");
    std::thread::spawn({
        let scheduler = Arc::clone(&scheduler);
        move || scheduler.complete(read.id, answer(&read))
    })
    .join()
    .map_err(|_| vortex_err!("the completing thread panicked"))?;
    assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
    assert!(matches!(
        session.poll_completions(&mut Context::from_waker(&waker), &mut ready),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(ready.len(), 1);
    Ok(())
}

/// A read whose object is unregistered and whose demand is gone while it is in flight still
/// completes, and its bytes reach no one.
#[test]
fn a_read_outliving_its_object_and_demand_is_dropped() -> VortexResult<()> {
    let scheduler = IoScheduler::new();
    let object = scheduler.register(spec(1, None));
    let scope = scheduler.scope();
    let mut session = scheduler.session();
    session.submit(
        &scope,
        object,
        IoOwnerId(0),
        &mut vec![request(IoIntent::Fetch, 0, 0)],
    )?;
    let reads = take(&scheduler);
    assert_eq!(reads.len(), 1);

    let wakes = Arc::new(CountingWaker::default());
    let waker = Waker::from(Arc::clone(&wakes));
    let mut ready = Vec::new();
    assert!(
        session
            .poll_completions(&mut Context::from_waker(&waker), &mut ready)
            .is_pending()
    );
    session.release(IoOwnerId(0));
    drop(scope);
    scheduler.unregister(object);
    scheduler.complete(reads[0].id, answer(&reads[0]));

    assert_eq!(wakes.0.load(Ordering::SeqCst), 0);
    assert!(drain(&mut session).is_empty());
    assert_eq!(session.bytes_held(), 0);
    assert!(take(&scheduler).is_empty());
    Ok(())
}
