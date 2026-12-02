// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Where a scan's segments come from: bytes it already holds, or byte ranges of its object.

use std::sync::Arc;

use vortex_array::buffer::BufferHandle;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::request::ByteRead;
use vortex_io::request::IoScheduler;
use vortex_io::request::ObjectId;
use vortex_io::request::ObjectSpec;
use vortex_utils::aliases::hash_map::HashMap;

use super::retain::RetainedSegments;
use crate::execution::SegmentLocation;
use crate::source::SegmentId;

/// A scan's segments: their locations in the scan's object, the ones held without I/O, and the
/// recently read ones the file's scans retain.
pub(crate) struct ScanSegments {
    locations: Arc<[SegmentLocation]>,
    resident: Arc<HashMap<SegmentId, ByteBuffer>>,
    retained: Arc<RetainedSegments>,
}

impl ScanSegments {
    pub(crate) fn new(
        locations: Arc<[SegmentLocation]>,
        resident: Arc<HashMap<SegmentId, ByteBuffer>>,
        retained: Arc<RetainedSegments>,
    ) -> Self {
        Self {
            locations,
            resident,
            retained,
        }
    }

    /// The segment's bytes when they are held, so reading it needs no I/O.
    pub(crate) fn held(&self, id: SegmentId) -> Option<BufferHandle> {
        if let Some(bytes) = self.resident.get(&id) {
            return Some(BufferHandle::new_host(bytes.clone()));
        }
        self.retained.get(id)
    }

    /// The byte range of the scan's object that holds the segment.
    pub(crate) fn byte_read(&self, id: SegmentId) -> VortexResult<ByteRead> {
        let location = self.location(id)?;
        Ok(ByteRead::range(
            location.offset,
            location.length,
            location.alignment,
        ))
    }

    /// Keeps a segment just read for the file's later chunks and scans.
    pub(crate) fn retain(&self, id: SegmentId, bytes: &BufferHandle) {
        self.retained.insert(id, bytes);
    }

    pub(crate) fn location(&self, id: SegmentId) -> VortexResult<SegmentLocation> {
        self.locations
            .get(*id as usize)
            .copied()
            .ok_or_else(|| vortex_err!("segment {id} has no known location"))
    }
}

/// A scan's object, registered with its session's scheduler while the scan lives.
pub(crate) struct ScanObject {
    scheduler: Arc<IoScheduler>,
    id: ObjectId,
}

impl ScanObject {
    pub(crate) fn register(scheduler: Arc<IoScheduler>, spec: ObjectSpec) -> Self {
        let id = scheduler.register(spec);
        Self { scheduler, id }
    }

    pub(crate) fn scheduler(&self) -> &Arc<IoScheduler> {
        &self.scheduler
    }

    pub(crate) fn id(&self) -> ObjectId {
        self.id
    }
}

impl Drop for ScanObject {
    fn drop(&mut self) {
        self.scheduler.unregister(self.id);
    }
}
