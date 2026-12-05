// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub use array::ListArrayExt;
pub use array::ListArraySlotsExt;
pub use array::ListData;
pub use array::ListDataParts;
pub use array::ListSlots;
pub use array::ListSlotsView;
pub use array::known_offset_span;
pub use vtable::ListArray;

pub(crate) mod compute;

mod element_mask;
pub(crate) use element_mask::element_mask_from_offsets;

mod rebuild;
pub(crate) use rebuild::drop_unreferenced_elements;
pub(crate) use rebuild::null_runs_holding_elements;

mod vtable;
pub use vtable::List;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    compute::initialize(session);
    compute::rules::register_parent_rules(session);
}

#[cfg(feature = "_test-harness")]
mod test_harness;

#[cfg(test)]
mod tests;
