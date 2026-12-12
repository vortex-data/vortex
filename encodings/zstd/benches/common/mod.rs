// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared inputs for the Zstd filter and take benchmarks.

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::VarBinViewArray;
use vortex_session::VortexSession;
use vortex_zstd::Zstd;

/// Few enough rows that inflating every frame stays inside CodSpeed's 1 ms per iteration.
pub const NUM_VALUES: usize = 1_024;
/// Gives 16 frames. `vortex_btrblocks` writes 8,192 values per frame, which the row budget above
/// cannot afford, so the frames are scaled down and only their count is kept meaningful.
const VALUES_PER_FRAME: usize = 64;

pub static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_zstd::initialize(&session);
    session
});

/// The benchmark values as a [`ZstdArray`] of [`VALUES_PER_FRAME`]-row frames.
///
/// [`ZstdArray`]: vortex_zstd::ZstdArray
pub static COMPRESSED: LazyLock<ArrayRef> = LazyLock::new(|| {
    let mut ctx = SESSION.create_execution_ctx();
    Zstd::from_var_bin_view_without_dict(&values(), 3, VALUES_PER_FRAME, &mut ctx)
        .unwrap()
        .into_array()
});

/// The same values uncompressed, so the decompression a shape drives can be told apart from the
/// cost of applying the selection.
///
/// Local only: these cases time `VarBinViewArray`, not Zstd, so they stay out of CodSpeed.
#[cfg(not(codspeed))]
pub static UNCOMPRESSED: LazyLock<ArrayRef> = LazyLock::new(|| values().into_array());

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    /// Selection clusters into the leading frames; the rest are never inflated.
    LeadingTenth,
    /// Selection clusters into two separate groups of frames.
    TwoClusters,
    /// One run of rows, which slices out the frames around it.
    Contiguous,
    /// Selection reaches every frame, so a full decompress is unavoidable.
    Spread,
    /// Dense enough that every frame is needed and most rows are asked for.
    Dense,
}

pub const SHAPES: &[Shape] = &[
    Shape::LeadingTenth,
    Shape::TwoClusters,
    Shape::Contiguous,
    Shape::Spread,
    Shape::Dense,
];

pub fn selected(shape: Shape, row: usize) -> bool {
    match shape {
        Shape::LeadingTenth => row < NUM_VALUES / 10 && row.is_multiple_of(8),
        Shape::TwoClusters => {
            (row < NUM_VALUES / 50 || (NUM_VALUES * 3 / 5..NUM_VALUES * 62 / 100).contains(&row))
                && row.is_multiple_of(4)
        }
        Shape::Contiguous => (NUM_VALUES / 4..NUM_VALUES * 3 / 4).contains(&row),
        Shape::Spread => {
            // A cheap hash so the selection is spread without pulling in an rng. One row in 16
            // leaves about four rows in each frame, and none of the frames empty.
            let mut state = row as u64 ^ 0x9e37_79b9_7f4a_7c15;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.is_multiple_of(16)
        }
        Shape::Dense => !row.is_multiple_of(20),
    }
}

/// Values compressible enough that skipping a frame is worth the bookkeeping.
fn values() -> VarBinViewArray {
    VarBinViewArray::from_iter_str((0..NUM_VALUES).map(|index| {
        format!(
            "session-{index:07}-{}-region-{}",
            ["alpha", "beta", "gamma", "delta", "epsilon"][index % 5],
            ["us-east-1", "us-west-2", "eu-central-1"][index % 3]
        )
    }))
}
