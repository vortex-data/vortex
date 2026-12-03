// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::size_of;

use vortex_buffer::ByteBuffer;
use vortex_utils::ProjectRetainedSize;
use vortex_utils::RetainedSize;

use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::StructFields;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::UnionValue;

#[test]
fn test_scalar_projection_tracks_maximum_shared_buffer_view() {
    let bytes = ByteBuffer::copy_from([0u8; 8]);
    let dtype = DType::Struct(
        StructFields::from_iter([("payload", DType::Binary(Nullability::NonNullable))]),
        Nullability::NonNullable,
    );
    let make_scalar = |buffer| {
        Scalar::new(
            dtype.clone(),
            Some(ScalarValue::Tuple(vec![Some(ScalarValue::Binary(buffer))])),
        )
    };
    let short = make_scalar(bytes.slice(..3));
    let long = make_scalar(bytes);

    let mut short_first = RetainedSize::new();
    short.visit_retained(&mut short_first);
    long.visit_retained(&mut short_first);

    let mut long_first = RetainedSize::new();
    long.visit_retained(&mut long_first);
    short.visit_retained(&mut long_first);

    assert_eq!(short_first.total_bytes(), long_first.total_bytes());
}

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
