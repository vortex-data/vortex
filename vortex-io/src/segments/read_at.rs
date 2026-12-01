// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_utils::aliases::hash_map::HashMap;

use super::SegmentId;
use super::SegmentLocation;
use super::SegmentSource;
use crate::VortexReadAt;

/// Positional reads of whole segments, served by a [`SegmentSource`].
///
/// For sources that are not byte-addressable themselves, such as in-memory test sources and
/// sources that route or cache segments. Every read must be exactly one segment's bytes, so
/// reads of it never coalesce; the segment source may still coalesce on its own.
pub struct SegmentReadAt {
    segments: Arc<dyn SegmentSource>,
    by_range: HashMap<(u64, u32), SegmentId>,
    size: u64,
}

/// Reads in flight at once: enough for a source that coalesces on its own to see neighbours.
const SEGMENT_READ_CONCURRENCY: usize = 64;

impl SegmentReadAt {
    /// Serves reads of the segments at `locations` from `segments`.
    pub fn new(segments: Arc<dyn SegmentSource>, locations: &[SegmentLocation]) -> Self {
        let mut by_range = HashMap::default();
        for (id, location) in locations.iter().enumerate() {
            let id = SegmentId::try_from(id).vortex_expect("segment ids fit u32");
            by_range
                .entry((location.offset, location.length))
                .or_insert(id);
        }
        let size = locations
            .iter()
            .map(|location| location.offset + u64::from(location.length))
            .max()
            .unwrap_or_default();
        Self {
            segments,
            by_range,
            size,
        }
    }
}

impl VortexReadAt for SegmentReadAt {
    fn concurrency(&self) -> usize {
        SEGMENT_READ_CONCURRENCY
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let size = self.size;
        async move { Ok(size) }.boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let segment = u32::try_from(length)
            .ok()
            .and_then(|length| self.by_range.get(&(offset, length)).copied());
        let Some(segment) = segment else {
            return async move {
                vortex_bail!("no segment spans exactly {length} bytes from offset {offset}")
            }
            .boxed();
        };
        let read = self.segments.request(segment);
        async move { read.await?.ensure_aligned(alignment) }.boxed()
    }
}
