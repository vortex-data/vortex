// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregate framework and cross-encoding tests.

pub(crate) use definedness::TestU64Ext;

mod accumulator;
mod chunked_kernel;
mod combined;
mod core_consistency;
mod definedness;
mod extension_validation;
mod grouped;
mod listview_is_constant;
mod proto;
mod stats;
mod struct_is_constant;
mod union_uncompressed_size;
