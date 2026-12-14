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

/// Three frames, the fewest that let a selection skip one between two it needs.
pub const NUM_VALUES: usize = 3 * VALUES_PER_FRAME;
/// `vortex_btrblocks` writes 8,192 values per frame. Inflating frames that large costs several
/// times CodSpeed's 1 ms per iteration, so the frames are scaled down.
const VALUES_PER_FRAME: usize = 1_024;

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
    /// Selection clusters into the first and last frames; the one between is never inflated.
    TwoClusters,
    /// Selection reaches every frame, so a full decompress is unavoidable.
    Spread,
}

pub const SHAPES: &[Shape] = &[Shape::TwoClusters, Shape::Spread];

pub fn selected(shape: Shape, row: usize) -> bool {
    match shape {
        Shape::TwoClusters => {
            (row < NUM_VALUES / 50 || (NUM_VALUES * 4 / 5..NUM_VALUES * 82 / 100).contains(&row))
                && row.is_multiple_of(4)
        }
        Shape::Spread => {
            // A cheap hash so the selection is spread without pulling in an rng. One row in 16
            // leaves about 64 rows in each frame.
            let mut state = row as u64 ^ 0x9e37_79b9_7f4a_7c15;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.is_multiple_of(16)
        }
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
