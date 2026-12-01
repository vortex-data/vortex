// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Alignment;

use super::*;

fn range(offset: u64) -> ByteRead {
    ByteRead::range(offset, 4, Alignment::none())
}

fn empty() -> BufferHandle {
    BufferHandle::new_host(vortex_buffer::ByteBuffer::empty())
}

#[test]
fn byte_reads_ignore_alignment_when_compared() {
    assert_eq!(
        ByteRead::range(8, 4, Alignment::new(8)),
        ByteRead::range(8, 4, Alignment::none())
    );
    assert_ne!(range(8), range(12));
    assert_ne!(range(8), ByteRead::Suffix { len: 4 });
}

#[test]
fn slot_allocates_fresh_ids_and_hands_back_one_result() {
    let mut slot = IoSlot::default();
    assert!(!slot.is_waiting());
    let batch = slot.issue(range(0));
    assert_eq!(batch[0].request, IoRequestId(0));
    assert!(slot.is_waiting());
    slot.deliver(IoRequestId(0), empty());
    assert!(!slot.is_waiting());
    assert!(slot.take().is_some());
    assert!(slot.take().is_none());
    let batch = slot.issue(range(0));
    assert_eq!(batch[0].request, IoRequestId(1));
}

#[test]
#[should_panic(expected = "not outstanding")]
fn slot_rejects_unknown_ids() {
    let mut slot = IoSlot::default();
    slot.issue(range(0));
    slot.deliver(IoRequestId(7), empty());
}
