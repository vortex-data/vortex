// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! **Experimental proof of concept.** This crate is not a table format. It is an example of
//! Vortex's scanning API applied to many files, and its API may change or be removed without
//! notice. It is not published; the DuckDB extension's `vortex_table_scan` builds on it.
//!
//! The table is deliberately minimal. A [`Manifest`], itself a Vortex file, lists the data files
//! with where each one's footer starts. A [`TableScan`] is one scan whose units are the files: a
//! worker that claims a file opens it through an [`Openable`] with one read of its footer, drops
//! it when its statistics rule out the filter, and continues into the file's parts. See
//! `examples/table_scan.rs`.

pub mod manifest;
pub mod scan;
pub mod source;

pub use manifest::Manifest;
pub use manifest::ManifestEntry;
pub use scan::TableFile;
pub use scan::TableScan;
pub use source::TableSource;
pub use vortex_io::FileSystemOpenable;
pub use vortex_io::Openable;
pub use vortex_io::ReadAtOpenable;

#[cfg(test)]
mod tests;
