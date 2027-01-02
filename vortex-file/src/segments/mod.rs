// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod cache;
#[allow(
    dead_code,
    reason = "Connected by the next encryption stack change in #12788"
)]
mod decrypt;
pub(crate) mod writer;

pub use cache::*;
pub use vortex_io::segments::BufferSegmentSource;
pub use vortex_io::segments::FileSegmentSource;
pub use vortex_io::segments::ReadEvent;
pub use vortex_io::segments::RequestMetrics;
