// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::size_of;

use vortex_buffer::ByteBuffer;
use vortex_utils::ProjectRetainedSize;
use vortex_utils::RetainedSize;

use crate::scalar::ScalarValue;
use crate::scalar::UnionValue;

#[test]
fn test_union_projection_counts_child_box_only_when_present() {
    let inner_null = ScalarValue::Union(UnionValue::new(0, None));
    let present_child = ScalarValue::Union(UnionValue::new(
        0,
        Some(ScalarValue::Binary(ByteBuffer::copy_from([1u8]))),
    ));
    let mut size = RetainedSize::new();

    inner_null.visit_retained(&mut size);
    assert_eq!(size.total_bytes(), 0);
    present_child.visit_retained(&mut size);

    assert_eq!(size.total_bytes(), size_of::<ScalarValue>() + 1);
}
