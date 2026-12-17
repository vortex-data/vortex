// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Layout trees, layout readers, scan planning, and segment IO.
//!
//! A [`Layout`] is the serialized, row-counted representation of an array tree. It records logical
//! dtype, child layout relationships, segment ids, and encoding metadata; it does not own the
//! segment bytes. A [`LayoutReader`] pairs a layout with a [`SegmentSource`](segments::SegmentSource)
//! and session so scans can evaluate projections and filters.
//!
//! Most users enter this crate through file APIs, but extension authors implement [`VTable`] and
//! [`LayoutStrategy`] to add new on-disk organizations.
//!
//! Scanning is built with [`scan::scan_builder::ScanBuilder`]. It accepts a bound projection,
//! optional bound filter, optional row range, [`Selection`](vortex_scan::selection::Selection),
//! split strategy, and task concurrency settings, then produces array streams or iterators.
pub mod arrays;
pub mod layouts;
pub mod lowering;
pub mod plan;

pub use children::*;
pub use encoding::*;
pub use layout::*;
pub use reader::*;
pub use reader_context::*;
pub use serde::*;
pub use strategy::*;
use vortex_session::VortexSession;
use vortex_session::registry::Interner;
pub use vtable::*;
pub mod aliases;
pub use vortex_scan::analysis;
mod children;
pub mod display;
mod encoding;
pub mod expr_cache;
pub mod flatbuffers;
mod layout;
pub mod partition;
mod reader;
mod reader_context;
pub mod scan;
pub mod segment_hints;
pub mod segments;
pub mod sequence;
mod serde;
pub mod session;
mod strategy;
#[cfg(test)]
mod test;
mod vtable;

pub type LayoutContext = Interner;

/// Register this crate's scalar functions with the session, so that they execute from its kernel
/// registry.
pub fn initialize(session: &VortexSession) {
    layouts::zoned::aggregates::bloom_filter::initialize(session);
}
