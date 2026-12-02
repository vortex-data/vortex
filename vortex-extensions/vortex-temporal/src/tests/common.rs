// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared array fixtures for temporal tests.
//!
//! The primitive builder preserves declared nullability for all-valid and empty storage.

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_session::VortexSession;

pub(crate) static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    vortex_aggregates::initialize(&session);
    crate::initialize(&session);
    session
});

pub(crate) fn primitive_array<T: NativePType + Copy>(
    values: &[Option<T>],
    nullability: Nullability,
) -> ArrayRef {
    match nullability {
        Nullability::NonNullable => PrimitiveArray::from_iter(values.iter().map(|value| {
            *value
                .as_ref()
                .expect("non-nullable fixture values must be present")
        }))
        .into_array(),
        Nullability::Nullable => {
            PrimitiveArray::from_option_iter(values.iter().copied()).into_array()
        }
    }
}
