// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adapts pipeline execution to the planner I/O and compute protocol.

use std::ops::Range;
use std::sync::Arc;

use rustc_hash::FxHashMap;
use vortex_array::ArrayRef;
use vortex_array::buffer::BufferHandle;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_io::request;
use vortex_io::request::IoBatch;
use vortex_io::request::IoIntent;

use super::io::ScanSegments;
use crate::execution::pipeline::ReadId;
use crate::execution::pipeline::Scan;
use crate::execution::pipeline::Turn;
use crate::planning::planner::State;
use crate::source::SegmentId;

/// Rows a running plan produced, in row order.
#[derive(Clone)]
pub(super) struct Piece {
    /// Orders the piece among the outputs of one scan.
    pub(super) rows: Range<u64>,
    /// The selected rows the piece holds.
    pub(super) array: ArrayRef,
}

/// What one [`ScanAdaptor::compute`] produced.
pub(super) enum AdaptorStep {
    /// Control returns to the owner with CPU work still ready.
    Yield,
    /// Requests to publish, each returned once.
    NeedsIO(IoBatch),
    /// Rows the plan produced.
    Piece(Piece),
}

/// Adapts a pipeline [`Scan`] to the planner I/O and compute protocol.
///
/// Each scan read of a segment the scan holds is handed back at once; every other becomes a
/// `Fetch` of the segment's byte range, and each delivery is retained and handed back to the scan
/// under its own id at the segment's alignment.
pub(super) struct ScanAdaptor {
    scan: Scan,
    /// A turn already taken while batching reads, retained for the next compute.
    pending: Option<Turn>,
    done: bool,
    /// Orders the pieces handed out.
    next_piece: u64,
    segments: Arc<ScanSegments>,
    /// Published and undelivered requests, with the scan read and segment each one answers.
    outstanding: FxHashMap<u32, (ReadId, SegmentId)>,
    /// A delivery the scan could not take, reported by the next compute.
    failed: Option<VortexError>,
    /// The protocol id the next published request gets.
    next_id: u32,
}

impl ScanAdaptor {
    /// Wraps a scan, numbering requests uniquely within this adaptor's lifetime.
    pub(super) fn new(scan: Scan, segments: Arc<ScanSegments>) -> Self {
        Self {
            scan,
            pending: None,
            done: false,
            next_piece: 0,
            segments,
            outstanding: FxHashMap::default(),
            failed: None,
            next_id: 0,
        }
    }

    /// The owner's protocol state while the scan is running.
    pub(super) fn state(&self) -> State {
        match &self.pending {
            _ if self.failed.is_some() => State::NeedsCompute,
            _ if self.done => State::Done,
            Some(Turn::Waiting) => State::Waiting,
            _ => State::NeedsCompute,
        }
    }

    pub(super) fn compute(&mut self) -> VortexResult<AdaptorStep> {
        if let Some(error) = self.failed.take() {
            return Err(error);
        }
        Ok(match self.step()? {
            Turn::Waiting | Turn::Done => AdaptorStep::Yield,
            Turn::Output(_, array) => AdaptorStep::Piece(self.piece(array)),
            Turn::Read(read) => {
                // Publish every read the scan has ready together, so the owner can coalesce them.
                let mut batch = Vec::new();
                let mut next = Turn::Read(read);
                loop {
                    match next {
                        Turn::Read(read) => {
                            if let Some(request) = self.request(read.id, read.segment_id)? {
                                batch.push(request);
                            }
                        }
                        turn => {
                            if !matches!(turn, Turn::Waiting) {
                                self.pending = Some(turn);
                                self.done = false;
                            }
                            break;
                        }
                    }
                    next = self.step()?;
                }
                if batch.is_empty() {
                    // Every read was held and is delivered: the scan has CPU work again.
                    AdaptorStep::Yield
                } else {
                    AdaptorStep::NeedsIO(batch)
                }
            }
        })
    }

    fn step(&mut self) -> VortexResult<Turn> {
        let turn = match self.pending.take() {
            Some(Turn::Waiting) | None => self.scan.step()?,
            Some(turn) => turn,
        };
        match &turn {
            Turn::Done => self.done = true,
            Turn::Waiting => self.pending = Some(Turn::Waiting),
            Turn::Read(_) | Turn::Output(..) => {}
        }
        Ok(turn)
    }

    fn piece(&mut self, array: ArrayRef) -> Piece {
        let start = self.next_piece;
        self.next_piece += 1;
        Piece {
            rows: start..start + 1,
            array,
        }
    }

    /// The request for a scan read, or `None` when the segment is held and was delivered.
    fn request(
        &mut self,
        read: ReadId,
        segment_id: SegmentId,
    ) -> VortexResult<Option<request::IoRequest>> {
        if let Some(bytes) = self.segments.held(segment_id) {
            self.deliver(read, segment_id, bytes)
                .map_err(|error| error.with_context(format!("delivering segment {segment_id}")))?;
            return Ok(None);
        }
        let byte_read = self.segments.byte_read(segment_id)?;
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| vortex_err!("ScanAdaptor ran out of request ids"))?;
        self.outstanding.insert(id, (read, segment_id));
        Ok(Some(request::IoRequest {
            intent: IoIntent::Fetch,
            request: request::IoRequestId(id),
            read: byte_read,
        }))
    }

    /// Hands a delivered read to the scan. The driver only delivers requests this adaptor
    /// published, so anything else is a driver bug. Bytes the scan cannot take fail the owner's
    /// next compute.
    pub(super) fn set_io_result(&mut self, id: request::IoRequestId, bytes: BufferHandle) {
        let Some((read, segment_id)) = self.outstanding.remove(&id.0) else {
            vortex_panic!("ScanAdaptor: delivery of {id:?}, which is not outstanding");
        };
        self.segments.retain(segment_id, &bytes);
        if let Err(error) = self.deliver(read, segment_id, bytes)
            && self.failed.is_none()
        {
            self.failed = Some(error.with_context(format!("delivering segment {segment_id}")));
        }
    }

    fn deliver(
        &mut self,
        read: ReadId,
        segment_id: SegmentId,
        bytes: BufferHandle,
    ) -> VortexResult<()> {
        // A source that reads at the segment's alignment makes this a check, not a copy.
        let alignment = self.segments.location(segment_id)?.alignment;
        let bytes = BufferHandle::new_host(bytes.try_into_host_sync()?.aligned(alignment));
        self.scan.deliver(read, bytes)?;
        if matches!(self.pending, Some(Turn::Waiting)) {
            self.pending = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
