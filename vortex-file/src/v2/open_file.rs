// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Opening a file inside a scan: a planner that reads the footer through the scan's I/O and
//! continues into the file's own work.

use std::sync::Arc;

use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_io::request::ByteRead;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoIntent;
use vortex_io::request::IoRequest;
use vortex_io::request::IoRequestId;
use vortex_io::request::IoScheduler;
use vortex_io::request::ObjectId;
use vortex_io::request::ObjectRegistration;
use vortex_io::request::ObjectSpec;
use vortex_io::request::ReadResult;
use vortex_io::session::IoSchedulerSessionExt;
use vortex_layout::scan::v2::ScanFile;
use vortex_scan::planning::planner::Planner;
use vortex_scan::planning::planner::PlannerOutput;
use vortex_scan::planning::planner::State;
use vortex_session::VortexSession;

use crate::DeserializeStep;
use crate::Footer;
use crate::FooterDeserializer;
use crate::VortexOpenOptions;
use crate::open::INITIAL_READ_SIZE;
use crate::open::footer_scan_source;

/// What an opened file continues into, given its footer and a scan input over it: typically
/// [`Expand`](PlannerOutput::Expand) of the file's parts, or `Done` when the footer rules the file
/// out.
pub type OpenedFile = Box<dyn FnOnce(Footer, ScanFile) -> VortexResult<PlannerOutput> + Send>;

enum Phase {
    /// Nothing requested yet.
    Start,
    /// Waiting for the file's tail.
    Tail,
    /// Waiting for bytes before the tail that the footer needs.
    More(FooterDeserializer, u64),
    Done,
}

/// Reads a file's footer and continues into what [`OpenedFile`] makes of it.
///
/// The footer is read as one [`ByteRead::Suffix`] of the file's tail, which the scheduler issues
/// as a range when the file's length is known, and which reports the length otherwise. A tail
/// too short for the footer is followed by one more range. The planner keeps the file registered
/// until it finishes; the scan it continues into registers the same object for itself.
pub struct OpenFilePlanner {
    session: VortexSession,
    object: ObjectRegistration,
    spec: ObjectSpec,
    tail: u32,
    phase: Phase,
    next_request: u32,
    waiting: Option<IoRequestId>,
    result: Option<ReadResult>,
    next: Option<OpenedFile>,
}

impl OpenFilePlanner {
    /// Opens the file `spec` describes, registering it with the session's I/O scheduler, and
    /// reads its last `tail` bytes first: the exact footer region when a manifest records it,
    /// else enough for the largest postscript.
    pub fn new(
        session: &VortexSession,
        spec: ObjectSpec,
        tail: Option<u32>,
        next: OpenedFile,
    ) -> Self {
        Self::with_scheduler(session, &session.io_scheduler(), spec, tail, next)
    }

    /// Opens the file `spec` describes as [`new`](Self::new) does, registering it with
    /// `scheduler`: the scheduler of the scan the planner runs in, when that is not the session's.
    pub fn with_scheduler(
        session: &VortexSession,
        scheduler: &Arc<IoScheduler>,
        spec: ObjectSpec,
        tail: Option<u32>,
        next: OpenedFile,
    ) -> Self {
        let object = scheduler.registration(spec.clone());
        Self {
            session: session.clone(),
            object,
            spec,
            tail: tail.unwrap_or(INITIAL_READ_SIZE as u32),
            phase: Phase::Start,
            next_request: 0,
            waiting: None,
            result: None,
            next: Some(next),
        }
    }

    /// The object the planner reads, for the [`Open`](PlannerOutput::Open) that starts it.
    pub fn object(&self) -> ObjectId {
        self.object.id()
    }

    fn fetch(&mut self, read: ByteRead) -> PlannerOutput {
        let request = IoRequestId(self.next_request);
        self.next_request += 1;
        self.waiting = Some(request);
        PlannerOutput::NeedsIO(vec![IoRequest {
            intent: IoIntent::Fetch,
            request,
            read,
        }])
    }

    fn take_result(&mut self) -> VortexResult<ReadResult> {
        self.result
            .take()
            .ok_or_else(|| vortex_err!("the file's footer read was not delivered"))
    }

    /// Deserializes as far as the bytes read allow: reads more, or continues into the file.
    fn advance(
        &mut self,
        mut deserializer: FooterDeserializer,
        file_size: u64,
    ) -> VortexResult<PlannerOutput> {
        let footer = match deserializer.deserialize()? {
            DeserializeStep::NeedMoreData { offset, len } => {
                let output = self.fetch(ByteRead::range(
                    offset,
                    u32::try_from(len)?,
                    Alignment::none(),
                ));
                self.phase = Phase::More(deserializer, file_size);
                return Ok(output);
            }
            DeserializeStep::NeedFileSize => {
                vortex_bail!(
                    "the footer read of {} did not report its size",
                    self.location()
                )
            }
            DeserializeStep::Done(footer) => footer,
        };
        self.phase = Phase::Done;
        footer.validate_file_size(file_size)?;
        let buffer = deserializer.buffer();
        let initial_offset = file_size - buffer.len() as u64;
        let initial = VortexOpenOptions::collect_initial_segments(initial_offset, buffer, &footer)?;
        let source = footer_scan_source(&footer, self.spec.clone(), Some(file_size), initial);
        let file = ScanFile {
            layout: Arc::clone(footer.layout()),
            locations: footer.segment_locations(),
            source,
            cache: None,
        };
        let next = self
            .next
            .take()
            .ok_or_else(|| vortex_err!("a file was opened twice"))?;
        next(footer, file)
    }

    fn location(&self) -> &str {
        &self.spec.identity.location
    }
}

impl IoConsumer for OpenFilePlanner {
    fn set_io_result(&mut self, request: IoRequestId, result: BufferHandle) {
        self.set_io_read(request, ReadResult::bytes(result));
    }

    fn set_io_read(&mut self, request: IoRequestId, result: ReadResult) {
        if self
            .waiting
            .take_if(|waiting| *waiting == request)
            .is_none()
        {
            vortex_panic!("OpenFilePlanner: delivery of {request:?}, which is not outstanding");
        }
        self.result = Some(result);
    }
}

impl Planner for OpenFilePlanner {
    fn state(&self) -> State {
        match self.phase {
            Phase::Done => State::Done,
            _ if self.waiting.is_some() => State::Waiting,
            _ => State::NeedsCompute,
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        match std::mem::replace(&mut self.phase, Phase::Done) {
            Phase::Start => {
                self.phase = Phase::Tail;
                Ok(self.fetch(ByteRead::Suffix { len: self.tail }))
            }
            Phase::Tail => {
                let result = self.take_result()?;
                let file_size = result.object_len.or(self.spec.len).ok_or_else(|| {
                    vortex_err!(
                        "the tail read of {} did not report its size",
                        self.location()
                    )
                })?;
                let deserializer =
                    Footer::deserializer(result.bytes.try_into_host_sync()?, self.session.clone())
                        .with_size(file_size);
                self.advance(deserializer, file_size)
            }
            Phase::More(mut deserializer, file_size) => {
                let result = self.take_result()?;
                deserializer.prefix_data(result.bytes.try_into_host_sync()?);
                self.advance(deserializer, file_size)
            }
            Phase::Done => Ok(PlannerOutput::Done),
        }
    }
}

#[cfg(test)]
mod tests;
