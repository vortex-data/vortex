// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared structural operations for fixed-width canonical arrays.

mod array;
pub(crate) mod filter;
mod patch;
pub(crate) mod take;
pub(crate) mod vtable;

pub(crate) use self::array::FixedWidthArray;
pub(crate) use self::array::with_values;
pub(crate) use self::patch::patch;
