// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub const NUM_VALUES: usize = 262_144;
/// Matches `vortex_btrblocks::schemes::string::ZstdScheme`, giving 32 frames.
pub const VALUES_PER_FRAME: usize = 8_192;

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
    /// The same rows as a clustered request but descending, which no mask can name.
    OutOfOrder,
}

pub const SHAPES: &[Shape] = &[
    Shape::LeadingTenth,
    Shape::TwoClusters,
    Shape::Contiguous,
    Shape::Spread,
    Shape::Dense,
    Shape::OutOfOrder,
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
            // A cheap hash so the selection is spread without pulling in an rng.
            let mut state = row as u64 ^ 0x9e37_79b9_7f4a_7c15;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.is_multiple_of(100)
        }
        Shape::Dense => !row.is_multiple_of(20),
        Shape::OutOfOrder => row.is_multiple_of(64),
    }
}

/// Values compressible enough that skipping a frame is worth the bookkeeping.
pub fn values() -> Vec<String> {
    (0..NUM_VALUES)
        .map(|index| {
            format!(
                "session-{index:07}-{}-region-{}",
                ["alpha", "beta", "gamma", "delta", "epsilon"][index % 5],
                ["us-east-1", "us-west-2", "eu-central-1"][index % 3]
            )
        })
        .collect()
}
