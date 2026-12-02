// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Source inputs and byte access for scans.

use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_buffer::ByteBuffer;
use vortex_io::VortexReadAt;
use vortex_io::request::ObjectIdentity;
use vortex_io::request::ObjectSpec;
pub use vortex_io::segments::SegmentFuture;
pub use vortex_io::segments::SegmentId;
use vortex_io::segments::SegmentReadAt;
pub use vortex_io::segments::SegmentSource;
use vortex_utils::aliases::hash_map::HashMap;

use crate::execution::SegmentLocation;
use crate::execution::cache::ScanCache;
use crate::plan::LazyPlanRef;

/// The plan and byte source used to prepare a scan.
///
/// The lazy root defers lowering until preparation runs on a compute task. Segment identifiers
/// are local to this input. Reuse a cache only while the plan, dtype, locations, and source
/// describe the same data.
#[derive(Clone)]
pub struct ScanInput {
    /// The dtype of the root plan.
    pub dtype: DType,
    /// The root plan, initialized without reading payloads.
    pub root: LazyPlanRef,
    /// Byte locations indexed by source-local segment identifiers.
    pub locations: Arc<[SegmentLocation]>,
    /// Where the segments' bytes are read.
    pub source: ScanSource,
    /// State shared by repeated scans of this input.
    pub cache: Option<ScanCache>,
}

/// Where a scan reads its segments' bytes: the object that holds them, and those already held.
///
/// A scan registers the object with its session's I/O scheduler and requests each segment it
/// needs as a byte range of the object, unless the segment is resident.
#[derive(Clone)]
pub struct ScanSource {
    /// The object the segments' locations index into.
    pub object: ObjectSpec,
    /// Segments whose bytes are already held, such as those a file's footer read covered.
    pub resident: Arc<HashMap<SegmentId, ByteBuffer>>,
}

impl ScanSource {
    /// Segments read from `read`, identified by `identity`, with nothing resident.
    pub fn read_at(identity: Arc<ObjectIdentity>, read: Arc<dyn VortexReadAt>) -> Self {
        Self {
            object: ObjectSpec::read_at(identity, read),
            resident: Arc::default(),
        }
    }

    /// Segments served whole by `segments`, for a source that is not byte-addressable itself.
    pub fn segments(segments: Arc<dyn SegmentSource>, locations: &[SegmentLocation]) -> Self {
        let read: Arc<dyn VortexReadAt> = Arc::new(SegmentReadAt::new(segments, locations));
        Self::read_at(ObjectIdentity::unique("segments"), read)
    }

    /// Treats `resident` as held, so a scan reads them without I/O.
    pub fn with_resident(mut self, resident: HashMap<SegmentId, ByteBuffer>) -> Self {
        self.resident = Arc::new(resident);
        self
    }
}
