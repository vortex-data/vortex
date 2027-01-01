// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
mod integer_bounds;
pub use array::PrimitiveArrayExt;
pub use array::PrimitiveArraySlotsExt;
pub use array::PrimitiveData;
pub use array::PrimitiveDataParts;
pub use array::PrimitiveSlots;
pub use array::chunk_range;
pub use array::patch_chunk;
pub use integer_bounds::IntegerBounds;
pub(crate) use integer_bounds::SessionMinMax;
pub use integer_bounds::integer_bounds;
pub use integer_bounds::integer_is_sorted;
pub use integer_bounds::integer_is_strict_sorted;
pub(crate) use integer_bounds::is_sorted_slice;
pub(crate) use integer_bounds::is_strict_sorted_slice;
pub(crate) use integer_bounds::session_min_max;
pub use vtable::PrimitiveArray;

pub(crate) mod compute;

mod vtable;
pub use vtable::Primitive;

pub(crate) fn initialize(session: &VortexSession) {
    vtable::initialize(session);
    compute::rules::register_parent_rules(session);
}

mod native_value;
pub use native_value::NativeValue;
use vortex_session::VortexSession;

#[cfg(test)]
mod tests;
