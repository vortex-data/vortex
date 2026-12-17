// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pin-scoped array metadata. Host pins keep host templates and upload one segment per scan.

use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex::array::ArrayRef;
use vortex::array::buffer::BufferHandle;
use vortex::array::serde::SerializedArray;
use vortex::buffer::ByteBuffer;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::layout::Layout;
use vortex::layout::segments::SegmentFuture;
use vortex::layout::segments::SegmentId;
use vortex::session::VortexSession;
use vortex::session::registry::ReadContext;
use vortex::utils::aliases::hash_map::HashMap;

use crate::CudaBufferExt;
use crate::layout::CudaFlat;

#[derive(Default)]
pub(crate) struct ResidentArrays(HashMap<SegmentId, Prepared>);
struct Prepared {
    tree: ByteBuffer,
    host_buffers: Arc<HashMap<u32, ByteBuffer>>,
    context: ReadContext,
    template: Arc<Rebind>,
    device: bool,
}
struct Rebind {
    array: ArrayRef,
    buffers: Vec<Option<Range<usize>>>,
    slots: Vec<Option<Rebind>>,
    changes: bool,
}

fn pointer(buffer: &BufferHandle) -> VortexResult<usize> {
    if let Some(host) = buffer.as_host_opt() {
        Ok(host.as_ptr() as usize)
    } else {
        Ok(usize::try_from(buffer.cuda_device_address()?)?)
    }
}
impl Rebind {
    fn new(array: ArrayRef, base: usize, len: usize) -> VortexResult<Self> {
        let buffers = array
            .buffer_handles()
            .iter()
            .map(|b| {
                let ptr = pointer(b)?;
                Ok(ptr
                    .checked_sub(base)
                    .filter(|start| start.checked_add(b.len()).is_some_and(|end| end <= len))
                    .map(|start| start..start + b.len()))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let slots = array
            .slots()
            .iter()
            .map(|slot| slot.clone().map(|a| Self::new(a, base, len)).transpose())
            .collect::<VortexResult<Vec<_>>>()?;
        let changes =
            buffers.iter().any(Option::is_some) || slots.iter().flatten().any(|s| s.changes);
        Ok(Self {
            array,
            buffers,
            slots,
            changes,
        })
    }
    fn bind(&self, segment: &BufferHandle) -> VortexResult<ArrayRef> {
        if !self.changes {
            return Ok(self.array.clone());
        }
        let mut array = self.array.clone();
        if self.buffers.iter().any(Option::is_some) {
            let buffers = array
                .buffer_handles()
                .into_iter()
                .zip(&self.buffers)
                .map(|(old, range)| range.as_ref().map_or(old, |r| segment.slice(r.clone())))
                .collect::<Vec<_>>();
            // SAFETY: This is the very same immutable segment generation, uploaded as one unit.
            array = unsafe { array.with_buffers(buffers) }?;
        }
        if self.slots.iter().flatten().any(|s| s.changes) {
            let slots = self
                .slots
                .iter()
                .map(|s| s.as_ref().map(|s| s.bind(segment)).transpose())
                .collect::<VortexResult<_>>()?;
            // SAFETY: Slot shape and values are identical; only encoded buffer placement changes.
            array = unsafe { array.with_slots(slots) }?;
        }
        Ok(array)
    }
}
impl ResidentArrays {
    pub(crate) fn prepare(
        &mut self,
        id: SegmentId,
        flat: &Layout<CudaFlat>,
        segment: BufferHandle,
        session: &VortexSession,
    ) -> VortexResult<()> {
        let parts = SerializedArray::from_flatbuffer_and_segment_with_overrides(
            flat.array_tree().clone(),
            segment.clone(),
            flat.host_buffers(),
        )?;
        let array = parts.decode(
            flat.dtype(),
            usize::try_from(flat.row_count())?,
            flat.array_ctx(),
            session,
        )?;
        let prepared = Prepared {
            tree: flat.array_tree().clone(),
            host_buffers: Arc::clone(flat.host_buffers()),
            context: flat.array_ctx().clone(),
            template: Arc::new(Rebind::new(array, pointer(&segment)?, segment.len())?),
            device: segment.is_on_device(),
        };
        if let Some(old) = self.0.get(&id) {
            vortex_ensure!(
                old.tree == prepared.tree
                    && old.host_buffers == prepared.host_buffers
                    && old.context.ids() == prepared.context.ids()
                    && old.template.array.dtype() == prepared.template.array.dtype()
                    && old.template.array.len() == prepared.template.array.len(),
                "resident segment has conflicting array metadata"
            );
        } else {
            self.0.insert(id, prepared);
        }
        Ok(())
    }
    pub(crate) fn request(
        &self,
        id: SegmentId,
        tree: &ByteBuffer,
        read_segment: impl FnOnce() -> SegmentFuture,
    ) -> Option<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let prepared = self.0.get(&id)?;
        if prepared.tree != *tree {
            return None;
        }
        let template = Arc::clone(&prepared.template);
        if prepared.device {
            Some(async move { Ok(template.array.clone()) }.boxed())
        } else {
            let segment = read_segment();
            Some(async move { template.bind(&segment.await?) }.boxed())
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::buffer::Buffer;

    use super::*;

    #[test]
    fn test_resident_array_cache_is_per_pin_and_checks_tree() -> VortexResult<()> {
        let id = SegmentId::from(0);
        let tree = ByteBuffer::from(vec![1u8, 2, 3]);
        let make = |values: Vec<i32>| -> VortexResult<(ResidentArrays, ArrayRef)> {
            let array = PrimitiveArray::from_iter(values).into_array();
            let buffer = array.buffer_handles()[0].clone();
            let mut cache = ResidentArrays::default();
            cache.0.insert(
                id,
                Prepared {
                    tree: tree.clone(),
                    host_buffers: Arc::new(HashMap::new()),
                    context: ReadContext::new([]),
                    device: true,
                    template: Arc::new(Rebind::new(
                        array.clone(),
                        pointer(&buffer)?,
                        buffer.len(),
                    )?),
                },
            );
            Ok((cache, array))
        };
        // Same segment number, serialized shape, schema and row count in two different pins.
        let (first, a) = make(vec![11, 12])?;
        let (second, b) = make(vec![71, 72])?;
        let unused =
            || -> SegmentFuture { panic!("device metadata cache must not request the segment") };
        let from_a = futures::executor::block_on(first.request(id, &tree, unused).expect("first"))?;
        let from_b =
            futures::executor::block_on(second.request(id, &tree, unused).expect("second"))?;
        assert!(ArrayRef::ptr_eq(&from_a, &a));
        assert!(ArrayRef::ptr_eq(&from_b, &b));
        assert!(!ArrayRef::ptr_eq(&from_a, &from_b));
        assert!(
            first
                .request(id, &ByteBuffer::from(vec![4u8]), unused)
                .is_none()
        );
        // Host rebinding retains inlined buffers while moving only segment-backed buffers.
        let original = a.buffer_handles()[0].clone();
        let plan = Rebind::new(a, pointer(&original)?, original.len())?;
        let uploaded = BufferHandle::new_host(Buffer::from(vec![11i32, 12]).into_byte_buffer());
        let rebound = plan.bind(&uploaded)?;
        assert_eq!(pointer(&rebound.buffer_handles()[0])?, pointer(&uploaded)?);
        assert_eq!(pointer(&from_a.buffer_handles()[0])?, pointer(&original)?);
        Ok(())
    }
}
