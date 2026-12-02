// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::ops::Bound::Excluded;
use std::ops::Bound::Included;
use std::pin::Pin;
use std::task::Context;
use std::task::Poll;

use futures::Stream;
use pin_project_lite::pin_project;
use tracing::trace;
use vortex_buffer::Alignment;
use vortex_error::VortexExpect;

use super::ReadRequest;
use super::RequestId;
use super::request::CoalescedRequest;
use super::request::IoRequest;
use crate::CoalesceConfig;
use crate::segments::ReadEvent;
use crate::segments::RequestMetrics;

pin_project! {
    /// Converts request lifecycle events into batches of physical reads.
    ///
    /// Polled requests become eligible in registration order. An eligible request may absorb nearby
    /// registered requests according to `coalesce_window`. Each poll emits every physical read
    /// currently available, up to `batch_size`; it never waits for a full batch.
    pub(crate) struct IoRequestStream<S> {
        #[pin]
        events: S,
        // True after the event source closes; buffered requests may still remain.
        inner_done: bool,
        coalesce_window: Option<CoalesceConfig>,
        // Maximum physical reads returned by one stream item.
        batch_size: usize,
        state: State,
    }
}

impl<S> IoRequestStream<S> {
    // FIXME(ngates): split this into coalesce_distance and max_read_size. We should keep
    //  expanding the request by coalesce_distance, but stop if we hit max_read_size.
    pub(crate) fn new(
        events: S,
        coalesce_window: Option<CoalesceConfig>,
        coalesced_buffer_alignment: Alignment,
        batch_size: usize,
        metrics: RequestMetrics,
    ) -> Self
    where
        S: Stream<Item = ReadEvent> + Unpin + Send + 'static,
    {
        assert!(batch_size > 0, "I/O request batch size must be non-zero");
        IoRequestStream {
            events,
            inner_done: false,
            coalesce_window,
            batch_size,
            state: State::new(metrics, coalesced_buffer_alignment),
        }
    }
}

impl<S> Stream for IoRequestStream<S>
where
    S: Stream<Item = ReadEvent> + Unpin + Send + 'static,
{
    type Item = Vec<IoRequest>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        // Apply all events already available before choosing work. This gives coalescing visibility
        // into registered neighbors without delaying emission for future events.
        loop {
            match this.events.as_mut().poll_next(cx) {
                Poll::Ready(Some(event)) => {
                    this.state.on_event(event);
                }
                Poll::Ready(None) => {
                    *this.inner_done = true;
                    break;
                }
                Poll::Pending => {
                    break;
                }
            }
        }

        // Emit a partial batch immediately so the downstream driver can fill free I/O slots.
        let mut batch = Vec::with_capacity(*this.batch_size);
        while batch.len() < *this.batch_size {
            let Some(request) = this.state.next(this.coalesce_window.as_ref()) else {
                break;
            };
            batch.push(request);
        }
        if !batch.is_empty() {
            return Poll::Ready(Some(batch));
        }

        // Unpolled requests cannot initiate I/O, so a closed source is done once none are eligible.
        if *this.inner_done && this.state.polled_requests.is_empty() {
            return Poll::Ready(None);
        }

        // A new poll/drop/register event will wake us.
        Poll::Pending
    }
}

/// The state of the I/O request stream.
struct State {
    // Maintains the set of pending requests, ordered by insertion.
    requests: BTreeMap<RequestId, ReadRequest>,

    // Maintains a set of polled requests, ordered by insertion.
    // Note that we intentionally choose a (polled, insertion) priority, such that earlier requests
    // still complete first if both an early and late request have been polled. First-polled
    // and most-recently-polled both have issues of priority inversion for our use-case.
    polled_requests: BTreeMap<RequestId, ReadRequest>,

    // Spatial index - allows us to find nearby requests for coalescing sorted by offset.
    requests_by_offset: BTreeSet<(u64, RequestId)>,

    // Metrics for tracking I/O request patterns
    metrics: RequestMetrics,
    coalesced_buffer_alignment: Alignment,
}

impl State {
    fn new(metrics: RequestMetrics, coalesced_buffer_alignment: Alignment) -> Self {
        Self {
            requests: BTreeMap::new(),
            polled_requests: BTreeMap::new(),
            requests_by_offset: BTreeSet::new(),
            metrics,
            coalesced_buffer_alignment,
        }
    }

    #[allow(clippy::cognitive_complexity)]
    fn on_event(&mut self, event: ReadEvent) {
        trace!(?event, "Received ReadEvent");
        match event {
            ReadEvent::Request(req) => {
                if req.callback.is_canceled() {
                    trace!(?req, "ReadRequest dropped before registration");
                    return;
                }
                self.requests_by_offset.insert((req.offset, req.id));
                self.requests.insert(req.id, req);
            }
            ReadEvent::Polled(req_id) => {
                if let Some(req) = self.requests.remove(&req_id) {
                    if req.callback.is_canceled() {
                        self.requests_by_offset.remove(&(req.offset, req_id));
                        trace!(?req, "ReadRequest dropped before poll");
                    } else {
                        self.polled_requests.insert(req_id, req);
                    }
                }
            }
            ReadEvent::Dropped(req_id) => {
                if let Some(req) = self.requests.remove(&req_id) {
                    self.requests_by_offset.remove(&(req.offset, req_id));
                    trace!(?req, "ReadRequest dropped before poll");
                }
                if let Some(req) = self.polled_requests.remove(&req_id) {
                    self.requests_by_offset.remove(&(req.offset, req_id));
                    trace!(?req, "ReadRequest dropped after poll");
                }
            }
        }
    }

    /// Get the next request, if any.
    fn next(&mut self, coalesce_window: Option<&CoalesceConfig>) -> Option<IoRequest> {
        match coalesce_window {
            None => self.next_uncoalesced().map(|request| {
                self.metrics.individual_requests.add(1);
                IoRequest::new_single(request)
            }),
            Some(window) => self.next_coalesced(window).map(|request| {
                match request.requests().len() {
                    1 => self.metrics.individual_requests.add(1),
                    num_requests => {
                        self.metrics.coalesced_requests.add(1);
                        self.metrics
                            .num_requests_coalesced
                            .update(num_requests as f64);
                    }
                };
                IoRequest::new_coalesced(request)
            }),
        }
    }

    /// Find the next uncoalesced request, choosing only polled requests.
    fn next_uncoalesced(&mut self) -> Option<ReadRequest> {
        while let Some((req_id, req)) = self.polled_requests.pop_first() {
            self.requests_by_offset.remove(&(req.offset, req_id));
            if req.callback.is_canceled() {
                trace!("Dropping canceled request");
                continue;
            }
            return Some(req);
        }
        None
    }

    /// Coalesce nearby requests into a single range while aligning the range start down to the
    /// global maximum segment alignment.
    ///
    /// Example (file offsets):
    /// [x, x, x, x, x, x, A, A, A, A, A, x, B]
    /// A aligned to 2, B aligned to 4
    /// Coalesced range starts at 4, so the buffer is:
    /// [x, x, A, A, A, A, A, x, B]
    /// A stays 2-aligned, B stays 4-aligned
    fn next_coalesced(&mut self, window: &CoalesceConfig) -> Option<CoalescedRequest> {
        // Find the next valid request in priority order
        let first_req = self.next_uncoalesced()?;

        let mut requests = vec![first_req];
        let mut current_start = requests[0].offset;
        let mut current_end = requests[0].offset + requests[0].length as u64;
        let align = self.coalesced_buffer_alignment.as_usize() as u64;

        let mut canceled_keys = Vec::new();
        let mut scanned_bounds = None;
        loop {
            let scan_start = (
                current_start.saturating_sub(window.distance),
                RequestId::MIN,
            );
            let scan_end = (current_end.saturating_add(window.distance), RequestId::MAX);
            let (left, right) = match scanned_bounds {
                None => (None, Some(self.requests_by_offset.range(scan_start..=scan_end))),
                Some((prev_start, prev_end)) => (
                    (scan_start < prev_start)
                        .then(|| self.requests_by_offset.range(scan_start..prev_start)),
                    (scan_end > prev_end).then(|| {
                        self.requests_by_offset
                            .range((Excluded(prev_end), Included(scan_end)))
                    }),
                ),
            };
            if left.is_none() && right.is_none() {
                break;
            }
            scanned_bounds = Some((scan_start, scan_end));

            // Scan the left range first to select candidates in offset order.
            for &(req_offset, req_id) in left.into_iter().chain(right).flatten() {
                let req = self
                    .polled_requests
                    .get(&req_id)
                    .or_else(|| self.requests.get(&req_id))
                    .vortex_expect("Missing request in requests_by_offset");

                if req.callback.is_canceled() {
                    canceled_keys.push((req_offset, req_id));
                    continue;
                }

                // The scan bounds already ensure the request starts within coalescing distance.
                let req_end = req_offset + req.length as u64;
                let new_start = current_start.min(req_offset);
                let new_end = current_end.max(req_end);
                let aligned_start = new_start - (new_start % align);
                if new_end - aligned_start > window.max_size {
                    // The aligned span can only grow. Leave this request for a later read.
                    continue;
                }

                current_start = new_start;
                current_end = new_end;
                let req = self
                    .polled_requests
                    .remove(&req_id)
                    .or_else(|| self.requests.remove(&req_id))
                    .vortex_expect("Missing request in requests_by_offset");
                requests.push(req);
            }
        }

        // Update the spatial index once the range iterators have finished borrowing it.
        for req in &requests[1..] {
            self.requests_by_offset.remove(&(req.offset, req.id));
        }
        for key @ (_, req_id) in canceled_keys {
            self.requests_by_offset.remove(&key);
            self.polled_requests
                .remove(&req_id)
                .or_else(|| self.requests.remove(&req_id));
        }

        // Sort requests by offset for correct slicing in resolve
        requests.sort_unstable_by_key(|r| r.offset);

        let aligned_start = current_start - (current_start % align);

        trace!(
            "Coalesced {} requests into range {}..{} (len={})",
            requests.len(),
            aligned_start,
            current_end,
            current_end - aligned_start,
        );

        Some(
            CoalescedRequest::try_new(
                aligned_start..current_end,
                self.coalesced_buffer_alignment,
                requests,
            )
            .vortex_expect("each request is correctly constructed and range.start <= range.end"),
        )
    }
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use futures::channel::mpsc;
    use futures::stream;
    use rstest::rstest;
    use vortex_array::buffer::BufferHandle;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexError;
    use vortex_error::VortexResult;
    use vortex_error::vortex_panic;
    use vortex_metrics::DefaultMetricsRegistry;
    use vortex_metrics::MetricValue;
    use vortex_metrics::MetricsRegistry;

    use super::*;
    use crate::segments::read::request::IoRequestInner;
    use crate::segments::slot::Completer;
    use crate::segments::slot::SharedRead;

    /// A completer and the read it fills, which the request is canceled without.
    fn channel() -> (Completer, SharedRead) {
        let (shared, completer) = SharedRead::new(None);
        (completer, shared)
    }

    fn create_request(id: usize, offset: u64, length: usize) -> (ReadRequest, SharedRead) {
        let (tx, rx) = channel();
        (
            ReadRequest {
                id,
                offset,
                length,
                alignment: Alignment::none(),
                callback: tx,
            },
            rx,
        )
    }

    async fn collect_outputs(
        events: Vec<ReadEvent>,
        coalesce_window: Option<CoalesceConfig>,
    ) -> Vec<IoRequest> {
        collect_outputs_with_alignment(events, coalesce_window, Alignment::none()).await
    }

    async fn collect_outputs_with_alignment(
        events: Vec<ReadEvent>,
        coalesce_window: Option<CoalesceConfig>,
        coalesced_buffer_alignment: Alignment,
    ) -> Vec<IoRequest> {
        let event_stream = stream::iter(events);
        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let io_stream = IoRequestStream::new(
            event_stream,
            coalesce_window,
            coalesced_buffer_alignment,
            1024,
            metrics,
        );
        io_stream.concat().await
    }

    #[tokio::test]
    async fn test_single_request() {
        let (req, _rx) = create_request(1, 100, 50);
        let events = vec![ReadEvent::Request(req), ReadEvent::Polled(1)];

        let outputs = collect_outputs(events, None).await;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].offset(), 100);
        assert_eq!(outputs[0].len(), 50);
    }

    #[tokio::test]
    async fn test_poll_order_priority() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 100, 10);
        let (req3, _rx3) = create_request(3, 200, 10);

        let events = vec![
            // Insert in different order
            ReadEvent::Request(req2),
            ReadEvent::Request(req1),
            ReadEvent::Request(req3),
            // Poll in a different order from request IDs.
            ReadEvent::Polled(3),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
        ];

        let outputs = collect_outputs(events, None).await;
        assert_eq!(outputs.len(), 3);

        // Request IDs preserve registration priority independently of polling order.
        let offsets: Vec<u64> = outputs.iter().map(|req| req.offset()).collect();
        assert_eq!(offsets, vec![0, 100, 200]); // req1, req2, req3
    }

    #[tokio::test]
    async fn test_bounded_request_batches() {
        let mut events = Vec::new();
        let mut receivers = Vec::new();
        for id in 0..5 {
            let (request, recv) = create_request(id, id as u64 * 10, 10);
            events.push(ReadEvent::Request(request));
            events.push(ReadEvent::Polled(id));
            receivers.push(recv);
        }

        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let batches =
            IoRequestStream::new(stream::iter(events), None, Alignment::none(), 2, metrics)
                .collect::<Vec<_>>()
                .await;

        assert_eq!(receivers.len(), 5);
        assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 1]);
        assert_eq!(
            batches
                .into_iter()
                .flatten()
                .map(|request| request.offset())
                .collect::<Vec<_>>(),
            [0, 10, 20, 30, 40]
        );
    }

    #[test]
    fn test_partial_batch_emits_without_waiting_for_more_events() {
        let (sender, receiver) = mpsc::unbounded();
        let (request, _recv) = create_request(1, 0, 10);
        assert!(sender.unbounded_send(ReadEvent::Request(request)).is_ok());
        assert!(sender.unbounded_send(ReadEvent::Polled(1)).is_ok());

        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let mut batches = Box::pin(IoRequestStream::new(
            receiver,
            None,
            Alignment::none(),
            32,
            metrics,
        ));

        // Keep `sender` alive: the input is pending, not finished, and the partial batch must still
        // be returned by the current poll rather than waiting for 31 more requests.
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        let Poll::Ready(Some(batch)) = batches.as_mut().poll_next(&mut context) else {
            vortex_panic!("partial batch was not emitted by the current poll");
        };
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].offset(), 0);
        drop(sender);
    }

    #[tokio::test]
    async fn test_coalesce_adjacent() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 10, 10);
        let (req3, _rx3) = create_request(3, 20, 10);

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Request(req3),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
            ReadEvent::Polled(3),
        ];

        let outputs = collect_outputs(
            events,
            Some(CoalesceConfig {
                distance: 0,
                max_size: 1024,
            }),
        )
        .await;
        assert_eq!(outputs.len(), 1);

        match outputs[0].inner() {
            IoRequestInner::Coalesced(coalesced) => {
                assert_eq!(*coalesced.range(), 0..30);
                assert_eq!(coalesced.requests().len(), 3);
            }
            _ => panic!("Expected coalesced request"),
        }
    }

    #[rstest]
    #[case::small(256)]
    #[case::repro(4096)]
    #[tokio::test]
    async fn test_coalesce_touching_requests_emits_one_read(
        #[case] num_requests: usize,
    ) -> VortexResult<()> {
        const PAGE_SIZE: usize = 4096;
        let mut events = Vec::with_capacity(num_requests + 1);
        let mut receivers = Vec::with_capacity(num_requests);
        for id in 0..num_requests {
            let (request, receiver) = create_request(id, (id * PAGE_SIZE) as u64, PAGE_SIZE);
            events.push(ReadEvent::Request(request));
            receivers.push(receiver);
        }
        events.push(ReadEvent::Polled(0));

        let outputs = collect_outputs(events, Some(CoalesceConfig::new(0, 16 * 1024 * 1024))).await;
        let [output] = <[_; 1]>::try_from(outputs)
            .unwrap_or_else(|outputs| panic!("Expected a single physical read, got {outputs:?}"));
        let read_size = num_requests * PAGE_SIZE;
        assert_eq!((output.offset(), output.len()), (0, read_size));

        let mut data = vec![0; read_size];
        for (id, page) in data.chunks_exact_mut(PAGE_SIZE).enumerate() {
            page[..4].copy_from_slice(&(id as u32).to_le_bytes());
        }
        output.resolve(Ok(BufferHandle::new_host(ByteBuffer::from(data))));
        for (id, receiver) in receivers.into_iter().enumerate() {
            let page = receiver.await.map_err(VortexError::from)?;
            assert_eq!(page.len(), PAGE_SIZE);
            assert_eq!(page.as_host()[..4], (id as u32).to_le_bytes());
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_coalesce_with_gap() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 15, 10); // 5 byte gap

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
        ];

        // Gap is 5, window is 6 - should coalesce
        let outputs = collect_outputs(
            events,
            Some(CoalesceConfig {
                distance: 6,
                max_size: 1024,
            }),
        )
        .await;
        assert_eq!(outputs.len(), 1);
        match outputs[0].inner() {
            IoRequestInner::Coalesced(c) => assert_eq!(c.requests().len(), 2),
            _ => panic!("Expected coalesced"),
        }
    }

    #[tokio::test]
    async fn test_coalesce_alignment_adjustment() {
        let (tx1, _rx1) = channel();
        let (tx2, _rx2) = channel();

        let req1 = ReadRequest {
            id: 1,
            offset: 6,
            length: 5,
            alignment: Alignment::new(2),
            callback: tx1,
        };
        let req2 = ReadRequest {
            id: 2,
            offset: 12,
            length: 1,
            alignment: Alignment::new(4),
            callback: tx2,
        };

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
        ];

        let outputs = collect_outputs_with_alignment(
            events,
            Some(CoalesceConfig {
                distance: 1,
                max_size: 1024,
            }),
            Alignment::new(4),
        )
        .await;

        assert_eq!(outputs.len(), 1);
        match outputs[0].inner() {
            IoRequestInner::Coalesced(coalesced) => {
                assert_eq!(*coalesced.range(), 4..13);
                assert_eq!(coalesced.requests().len(), 2);
                assert_eq!(coalesced.alignment(), Alignment::new(4));
                for req in coalesced.requests() {
                    let rel = req.offset - coalesced.range().start;
                    assert_eq!(rel % req.alignment.as_usize() as u64, 0);
                }
            }
            _ => panic!("Expected coalesced request"),
        }
    }

    #[tokio::test]
    async fn test_dropped_requests() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 100, 10);
        let (req3, _rx3) = create_request(3, 200, 10);

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Request(req3),
            ReadEvent::Dropped(1), // Drop before poll
            ReadEvent::Polled(2),
            ReadEvent::Polled(3),
            ReadEvent::Dropped(3), // Drop after poll
        ];

        let outputs = collect_outputs(events, None).await;
        assert_eq!(outputs.len(), 1); // Only req2 should remain
        assert_eq!(outputs[0].offset(), 100);
    }

    #[tokio::test]
    async fn test_cancelled_requests() {
        let (tx1, rx1) = channel();
        let (tx2, _rx2) = channel();

        // Drop rx1 to cancel request 1
        drop(rx1);

        let req1 = ReadRequest {
            id: 1,
            offset: 0,
            length: 10,
            alignment: Alignment::none(),
            callback: tx1,
        };
        let req2 = ReadRequest {
            id: 2,
            offset: 100,
            length: 10,
            alignment: Alignment::none(),
            callback: tx2,
        };

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
        ];

        let outputs = collect_outputs(events, None).await;
        assert_eq!(outputs.len(), 1); // Only req2, req1 was cancelled
        assert_eq!(outputs[0].offset(), 100);
    }

    #[test]
    fn test_on_event_cleans_cancelled_requests_early() {
        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let mut state = State::new(metrics, Alignment::none());

        // Cancel before registration: request should never enter state indexes.
        let (tx1, rx1) = channel();
        drop(rx1);
        let req1 = ReadRequest {
            id: 1,
            offset: 10,
            length: 4,
            alignment: Alignment::none(),
            callback: tx1,
        };
        state.on_event(ReadEvent::Request(req1));
        assert!(state.requests.is_empty());
        assert!(state.polled_requests.is_empty());
        assert!(state.requests_by_offset.is_empty());

        // Cancel after registration but before first poll: should be removed on Polled event.
        let (tx2, rx2) = channel();
        let req2 = ReadRequest {
            id: 2,
            offset: 20,
            length: 8,
            alignment: Alignment::none(),
            callback: tx2,
        };
        state.on_event(ReadEvent::Request(req2));
        drop(rx2);
        state.on_event(ReadEvent::Polled(2));
        assert!(state.requests.is_empty());
        assert!(state.polled_requests.is_empty());
        assert!(state.requests_by_offset.is_empty());
    }

    #[tokio::test]
    async fn test_unpolled_requests_ignored() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 100, 10);

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            // No Polled events
        ];

        let outputs = collect_outputs(events, None).await;
        assert_eq!(outputs.len(), 0);
    }

    #[tokio::test]
    async fn test_coalesce_expansion_around_polled() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 50, 10); // This one polled first
        let (req3, _rx3) = create_request(3, 100, 10);

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Request(req3),
            ReadEvent::Polled(2), // Poll middle request
        ];

        let outputs = collect_outputs(
            events,
            Some(CoalesceConfig {
                distance: 60,
                max_size: 1024,
            }),
        )
        .await;
        assert_eq!(outputs.len(), 1);

        match outputs[0].inner() {
            IoRequestInner::Coalesced(coalesced) => {
                assert_eq!(*coalesced.range(), 0..110);
                assert_eq!(coalesced.requests().len(), 3);
                // Should be sorted by offset
                assert_eq!(coalesced.requests()[0].offset, 0);
                assert_eq!(coalesced.requests()[1].offset, 50);
                assert_eq!(coalesced.requests()[2].offset, 100);
            }
            _ => panic!("Expected coalesced request"),
        }
    }

    #[tokio::test]
    async fn test_coalesce_left_expansion_takes_priority_at_aligned_size_limit() {
        let (seed, _seed_rx) = create_request(0, 28, 4);
        let (left, _left_rx) = create_request(1, 24, 4);
        let (right, _right_rx) = create_request(2, 36, 4);
        let (far_left, _far_left_rx) = create_request(3, 20, 4);
        let (far_right, _far_right_rx) = create_request(4, 44, 4);
        let events = vec![
            ReadEvent::Request(seed),
            ReadEvent::Request(left),
            ReadEvent::Request(right),
            ReadEvent::Request(far_left),
            ReadEvent::Request(far_right),
            ReadEvent::Polled(0),
            ReadEvent::Polled(4),
        ];

        // A second pass reaches offsets 20 and 44. Either fits alone, but taking offset 20
        // first moves the aligned start to 16, leaving offset 44 for the next read.
        let outputs =
            collect_outputs_with_alignment(events, Some(CoalesceConfig::new(4, 24)), Alignment::new(8))
                .await;
        let [first, second] = outputs.as_slice() else {
            panic!("Expected two physical reads, got {outputs:?}");
        };
        assert_eq!(first.range(), 16..40);
        assert_eq!(second.range(), 40..48);
    }

    #[tokio::test]
    async fn test_coalesce_canceled_candidate_does_not_bridge_gap() {
        let (sender, events) = mpsc::unbounded();
        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let mut io_stream = IoRequestStream::new(
            events,
            Some(CoalesceConfig::new(0, 16)),
            Alignment::none(),
            1024,
            metrics,
        );

        let (seed, _seed_rx) = create_request(0, 0, 4);
        let (bridge, bridge_rx) = create_request(1, 4, 4);
        let (neighbor, _neighbor_rx) = create_request(2, 8, 4);
        for request in [seed, bridge, neighbor] {
            sender.unbounded_send(ReadEvent::Request(request)).unwrap();
        }

        // Poll once to register the requests before canceling the bridge.
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        assert!(Pin::new(&mut io_stream).poll_next(&mut context).is_pending());
        drop(bridge_rx);

        sender.unbounded_send(ReadEvent::Polled(0)).unwrap();
        sender.unbounded_send(ReadEvent::Polled(2)).unwrap();
        drop(sender);

        let outputs: Vec<IoRequest> = io_stream.concat().await;
        assert_eq!(
            outputs.iter().map(IoRequest::range).collect::<Vec<_>>(),
            [0..4, 8..12],
        );
    }

    #[tokio::test]
    async fn test_empty_stream() {
        let outputs = collect_outputs(vec![], None).await;
        assert_eq!(outputs.len(), 0);
    }

    #[tokio::test]
    async fn test_mixed_coalesced_and_single() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 10, 10);
        let (req3, _rx3) = create_request(3, 1000, 10);

        let events = vec![
            // First group - will coalesce
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
            // Second group - single request, far away
            ReadEvent::Request(req3),
            ReadEvent::Polled(3),
        ];

        let outputs = collect_outputs(
            events,
            Some(CoalesceConfig {
                distance: 5,
                max_size: 1024,
            }),
        )
        .await;
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].range(), 0..20);
        assert_eq!(outputs[1].range(), 1000..1010);
    }

    #[tokio::test]
    async fn test_metrics_tracking() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 10, 10);
        let (req3, _rx3) = create_request(3, 1000, 10);

        let events = vec![
            // First group - will coalesce (2 requests)
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
            // Second group - single request, far away
            ReadEvent::Request(req3),
            ReadEvent::Polled(3),
        ];

        let event_stream = stream::iter(events);
        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        let io_stream = IoRequestStream::new(
            event_stream,
            Some(CoalesceConfig {
                distance: 5,
                max_size: 1024,
            }),
            Alignment::none(),
            1024,
            metrics,
        );

        let outputs: Vec<IoRequest> = io_stream.concat().await;
        assert_eq!(outputs.len(), 2);

        let snapshot = metrics_registry.snapshot();
        let mut individual_count = 0u64;
        let mut coalesced_operations = 0u64;
        let mut coalesced_histogram_count = 0usize;

        for metric in snapshot.iter() {
            match metric.value() {
                MetricValue::Counter(counter) => {
                    if metric.name() == "io.requests.individual" {
                        individual_count = counter.value();
                    } else if metric.name() == "io.requests.coalesced" {
                        coalesced_operations = counter.value();
                    }
                }
                MetricValue::Histogram(histogram)
                    if metric.name() == "io.requests.coalesced.num_coalesced" =>
                {
                    coalesced_histogram_count = histogram.count();
                }
                _ => {}
            }
        }

        // Should have 1 individual request (req3) and 1 coalesced operation (req1+req2)
        assert_eq!(individual_count, 1, "Expected 1 individual request");
        assert_eq!(coalesced_operations, 1, "Expected 1 coalesced operation");
        assert_eq!(
            coalesced_histogram_count, 1,
            "Expected 1 histogram entry for coalesced count"
        );
    }

    #[tokio::test]
    async fn test_metrics_individual_only() {
        let (req1, _rx1) = create_request(1, 0, 10);
        let (req2, _rx2) = create_request(2, 100, 10);

        let events = vec![
            ReadEvent::Request(req1),
            ReadEvent::Request(req2),
            ReadEvent::Polled(1),
            ReadEvent::Polled(2),
        ];

        let event_stream = stream::iter(events);
        let metrics_registry = DefaultMetricsRegistry::default();
        let metrics = RequestMetrics::new(&metrics_registry, vec![]);
        // No coalescing window - should be individual requests
        let io_stream = IoRequestStream::new(event_stream, None, Alignment::none(), 1024, metrics);

        let outputs: Vec<IoRequest> = io_stream.concat().await;
        assert_eq!(outputs.len(), 2);

        // Check metrics
        let snapshot = metrics_registry.snapshot();
        let mut individual_count = 0_u64;
        let mut coalesced_operations = None;

        for metric in snapshot.iter() {
            if let MetricValue::Counter(counter) = metric.value() {
                if metric.name() == "io.requests.individual" {
                    individual_count = counter.value();
                } else if metric.name() == "io.requests.coalesced" {
                    coalesced_operations = Some(counter.value());
                }
            }
        }

        // Should have 2 individual requests and no coalesced operations
        assert_eq!(individual_count, 2, "Expected 2 individual requests");
        assert_eq!(
            coalesced_operations,
            Some(0),
            "Expected 0 coalesced operations"
        );
    }
}
