// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adjacent differences shared by Sequence, FastLanes Delta and PiecewiseSequence.

use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_compressor::aligned_chunk_slices;
use vortex_fastlanes::FL_CHUNK_SIZE;

use crate::ArrayAndStats;

pub(super) const SAMPLE_CHUNKS: u32 = 4;
const LANE_LEN: usize = 64;

#[derive(Default)]
pub(super) struct DeltaStats {
    pub(super) possible_sequence: bool,
    pub(super) lane_span: u64,
    changes: usize,
    rows: usize,
}

impl DeltaStats {
    /// Allow two changes per 64 sampled rows on average. This only gates the size trial.
    pub(super) fn has_long_runs(&self) -> bool {
        // A single reset between equal-step runs changes the delta twice.
        self.changes <= self.rows / (LANE_LEN / 2)
    }
}

/// For i64, a FastLanes lane is 64 consecutive values. Other widths have a different
/// layout and nullable inputs require filling, so Delta keeps its native estimator there.
pub(super) fn delta_stats(data: &ArrayAndStats) -> Option<Arc<DeltaStats>> {
    if data.array().dtype() != &DType::from(PType::I64) || data.array_len() < LANE_LEN {
        return None;
    }
    Some(data.get_or_insert_with(|| {
        let array = data.array_as_primitive();
        let values = array.as_slice::<i64>();
        let step = values[1].wrapping_sub(values[0]);
        let mut stats = DeltaStats {
            possible_sequence: step != 0,
            ..Default::default()
        };
        // Each lane starts with a zero residual, including the padded final lane.
        let (mut min, mut max) = (0i64, 0i64);
        let ranges = aligned_chunk_slices(values.len(), FL_CHUNK_SIZE, SAMPLE_CHUNKS)
            .unwrap_or_else(|| vec![(0, values.len())]);
        for (start, end) in ranges {
            let sample = &values[start..end];
            stats.rows += sample.len();
            // Never difference the end of one sample with the start of another.
            let mut previous = None;
            for (i, pair) in sample.windows(2).enumerate() {
                let delta = pair[1].wrapping_sub(pair[0]);
                stats.possible_sequence &= delta == step;
                stats.changes += usize::from(previous.is_some_and(|d| d != delta));
                previous = Some(delta);
                // Logical runs can cross lane boundaries. Delta restarts from a fresh base.
                if (i + 1) % LANE_LEN != 0 {
                    min = min.min(delta);
                    max = max.max(delta);
                }
            }
        }
        stats.lane_span = max.abs_diff(min);
        stats
    }))
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::sample_aligned_chunks;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_fastlanes::FL_CHUNK_SIZE;
    use vortex_fastlanes::delta_compress;
    use vortex_sequence::Sequence;

    use super::SAMPLE_CHUNKS;
    use super::delta_stats;
    use crate::ArrayAndStats;
    use crate::GenerateStatsOptions;
    use crate::SESSION;
    use crate::schemes::integer::SequenceScheme;

    #[test]
    fn unsampled_tail_still_breaks_a_sequence() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&SequenceScheme]);
        // The aligned sample never includes the last partial chunk.
        let array = PrimitiveArray::from_iter((0..8192i64).chain([-1])).into_array();
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(!compressed.is::<Sequence>());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn span_matches_fastlanes_including_lane_resets_and_padding() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for len in [1025, 65_536] {
            let input = PrimitiveArray::from_iter((0..len).map(|i| {
                let base = if i / 64 % 2 == 0 { i64::MAX } else { 0 };
                base.wrapping_add((i % 64) * (i / 64 - 20))
            }))
            .into_array();
            let sampled = sample_aligned_chunks(&input, FL_CHUNK_SIZE, SAMPLE_CHUNKS)
                .unwrap_or_else(|| input.clone())
                .execute::<PrimitiveArray>(&mut ctx)?;
            let (_, deltas) = delta_compress(&sampled, &mut ctx)?;
            let reference =
                ArrayAndStats::new(deltas.into_array(), GenerateStatsOptions::default());
            let data = ArrayAndStats::new(input, GenerateStatsOptions::default());
            let stats = delta_stats(&data).ok_or_else(|| vortex_err!("Missing i64 statistics"))?;
            assert_eq!(
                stats.lane_span,
                reference.integer_stats(&mut ctx).erased().max_minus_min()
            );
        }
        Ok(())
    }
}
