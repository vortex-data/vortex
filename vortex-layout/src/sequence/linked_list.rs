// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A doubly linked list of live sequence IDs in lexicographic order.
//! Only the head can proceed. Dropping it wakes its successor.
//! Disjoint branches can update their neighbours concurrently.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::Weak;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;

use parking_lot::Mutex;

/// Owns a position in the list until it is dropped.
pub(super) struct Entry(Arc<Mutex<Node>>);

#[derive(Default)]
struct Node {
    previous: Option<Weak<Mutex<Self>>>,
    next: Option<Arc<Mutex<Self>>>,
    waiter: Option<Waker>,
}

impl Entry {
    /// Start an independent list with a single entry.
    pub(super) fn new() -> Self {
        Self(Default::default())
    }

    /// Insert a new successor between this entry and its current successor.
    pub(super) fn insert_after(&mut self) -> Self {
        let mut current = self.0.lock();
        let entry = Arc::new(Mutex::new(Node {
            previous: Some(Arc::downgrade(&self.0)),
            next: current.next.clone(),
            waiter: None,
        }));
        if let Some(next) = current.next.replace(Arc::clone(&entry)) {
            next.lock().previous = Some(Arc::downgrade(&entry));
        }
        Self(entry)
    }

    /// Wait for all predecessors to leave. Cancelling the wait keeps this entry in place.
    pub(super) fn wait_until_head(&mut self) -> impl Future<Output = ()> {
        WaitUntilHead(&self.0)
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        // Take locks in sequence order. If a predecessor finishes before its lock is acquired,
        // retry with the new predecessor. A waiter can proceed only when it becomes the head.
        loop {
            let mut current = self.0.lock();
            let Some(previous) = current.previous.as_ref().and_then(Weak::upgrade) else {
                let wake = current.next.take().and_then(|next| {
                    let mut next = next.lock();
                    next.previous = None;
                    next.waiter.take()
                });
                drop(current);
                if let Some(waker) = wake {
                    waker.wake();
                }
                return;
            };
            drop(current);

            let mut predecessor = previous.lock();
            if predecessor
                .next
                .as_ref()
                .is_none_or(|next| !Arc::ptr_eq(next, &self.0))
            {
                continue;
            }
            let mut current = self.0.lock();
            if let Some(next) = &current.next {
                next.lock().previous = current.previous.clone();
            }
            predecessor.next = current.next.take();
            return;
        }
    }
}

struct WaitUntilHead<'a>(&'a Mutex<Node>);

impl Future for WaitUntilHead<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut node = self.0.lock();
        if node.previous.is_none() {
            return Poll::Ready(());
        }
        node.waiter = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl Drop for WaitUntilHead<'_> {
    fn drop(&mut self) {
        self.0.lock().waiter = None;
    }
}

#[cfg(test)]
mod tests {
    use std::pin::pin;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Context;
    use std::task::Wake;
    use std::task::Waker;

    use super::Entry;

    #[derive(Default)]
    struct CountingWaker(AtomicUsize);

    impl Wake for CountingWaker {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn cancelled_wait_releases_its_waker_before_the_next_wait() {
        let mut left = Entry::new();
        let mut right = left.insert_after();
        let first = Arc::new(CountingWaker::default());
        {
            let waker = Waker::from(Arc::clone(&first));
            let mut wait = pin!(right.wait_until_head());
            assert!(
                wait.as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            );
        }
        assert_eq!(Arc::strong_count(&first), 1);

        let second = Arc::new(CountingWaker::default());
        let waker = Waker::from(Arc::clone(&second));
        let mut cx = Context::from_waker(&waker);
        let mut wait = pin!(right.wait_until_head());
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        drop(left);
        assert_eq!(first.0.load(Ordering::Relaxed), 0);
        assert_eq!(second.0.load(Ordering::Relaxed), 1);
        assert!(wait.poll(&mut cx).is_ready());
    }
}
