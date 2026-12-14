// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execution kernels and optimizer rules for fixed-size binary arrays.
//!
//! Row counts are independent of payload length so the kernels can represent zero-width values.

mod cast;
mod fill_null;
mod fixed_width;
pub(crate) mod rules;
