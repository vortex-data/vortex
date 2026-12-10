// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This crate contains an implementation of the floating point compression algorithm from the
//! paper ["ALP: Adaptive Lossless floating-Point Compression"][paper] by Afroozeh et al.
//!
//! The compressor has two variants, classic ALP which is well-suited for data that does not use
//! the full precision, and "real doubles", values that do.
//!
//! Classic ALP will return small integers, and it is meant to be cascaded with other integer
//! compression techniques such as bit-packing and frame-of-reference encoding. Combined this allows
//! for significant compression on the order of what you can get for integer values.
//!
//! ALP-RD is generally terminal, and in the ideal case it can represent an f64 is just 49 bits,
//! though generally it is closer to 54 bits per value or ~12.5% compression.
//!
//! [paper]: https://ir.cwi.nl/pub/33334/33334.pdf

use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::sum::Sum;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_compute::lane_kernels::for_each_mask_word;
use vortex_mask::MaskValues;
use vortex_session::VortexSession;

pub use self::alp::*;
pub use self::alp_rd::*;

mod alp;
mod alp_rd;

/// Collects up to `max_sample` valid elements from `values`, spread across `mask` in contiguous
/// runs of `block` elements, without inspecting null slots.
///
/// Because [`MaskValues`] always has at least one set bit, the returned vector is non-empty
/// whenever `max_sample > 0`.
pub(crate) fn sample_valid_values<T: Copy>(
    values: &[T],
    mask: &MaskValues,
    max_sample: usize,
    block: usize,
) -> Vec<T> {
    let bit_buffer = mask.bit_buffer();
    let true_count = mask.true_count();
    let target = true_count.min(max_sample);
    if target == 0 {
        return Vec::new();
    }
    let mut sample = Vec::with_capacity(target);

    if true_count <= max_sample {
        for (start, end) in bit_buffer.set_slices() {
            sample.extend_from_slice(&values[start..end]);
        }
        return sample;
    }

    let num_blocks = (max_sample / block.max(1)).max(1);
    let base_quota = max_sample / num_blocks;
    let quota_rem = max_sample % num_blocks;
    let gap_total = true_count - max_sample;
    let (base_gap, gap_rem) = if num_blocks > 1 {
        (gap_total / (num_blocks - 1), gap_total % (num_blocks - 1))
    } else {
        (0, 0)
    };

    let mut block_idx = 0;
    let mut block_rank_start = 0;
    let mut rank = 0;

    for_each_mask_word(bit_buffer, |valid_word, word_start, _word_len| {
        if block_idx >= num_blocks || valid_word == 0 {
            return;
        }
        let word_ones = valid_word.count_ones() as usize;
        let word_rank_start = rank;
        let word_rank_end = rank + word_ones;
        rank = word_rank_end;

        if word_rank_end <= block_rank_start {
            return;
        }

        let mut bits = valid_word;
        let mut r = word_rank_start;
        while block_idx < num_blocks && bits != 0 {
            let block_quota = base_quota + usize::from(block_idx < quota_rem);
            let block_rank_end = block_rank_start + block_quota;
            if word_rank_end <= block_rank_start {
                break;
            }
            while r < block_rank_start && bits != 0 {
                bits &= bits - 1;
                r += 1;
            }
            while r < block_rank_end && bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                sample.push(values[word_start + bit]);
                bits &= bits - 1;
                r += 1;
            }
            if r >= block_rank_end {
                block_rank_start = block_rank_end + base_gap + usize::from(block_idx < gap_rem);
                block_idx += 1;
            }
        }
    });

    sample
}

/// Initialize ALP encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(ALP, ALP);
    session.register_array(ALPRD, ALPRD);
    alp::initialize(session);
    alp_rd::initialize(session);

    // Register the ALP-specific aggregate kernels.
    session.aggregate_fns().register_aggregate_kernel(
        ALP.id(),
        Some(Sum.id()),
        &compute::aggregate::ALPAggregateKernel,
    );
    session.aggregate_fns().register_aggregate_kernel(
        ALP.id(),
        Some(Max.id()),
        &compute::aggregate::ALPAggregateKernel,
    );
    session.aggregate_fns().register_aggregate_kernel(
        ALP.id(),
        Some(Min.id()),
        &compute::aggregate::ALPAggregateKernel,
    );
    session.aggregate_fns().register_aggregate_kernel(
        ALP.id(),
        Some(NanCount.id()),
        &compute::nan_count::ALPNanCountKernel,
    );
}

#[cfg(test)]
pub(crate) fn dirty_null_values_f32() -> Vec<f32> {
    [
        f32::NAN,
        f32::from_bits(0xdead_beef),
        1e30_f32,
        -1e30_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
    ]
    .into_iter()
    .chain((0u32..16).map(|p| f32::from_bits((0x2000 + p * 0x0333) << 16 | 0x5a5a)))
    .collect()
}

#[cfg(test)]
pub(crate) fn dirty_null_values_f64() -> Vec<f64> {
    [
        f64::NAN,
        f64::from_bits(0xdead_beef_cafe_babe),
        1e300_f64,
        -1e300_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
    ]
    .into_iter()
    .chain((0u64..16).map(|p| f64::from_bits((0x2000 + p * 0x0333) << 48 | 0x5a5a_1234_5678)))
    .collect()
}

#[cfg(test)]
mod tests {
    use vortex_mask::Mask;

    use crate::sample_valid_values;

    #[test]
    fn test_sample_valid_values_matches_filtered_ranks_across_word_boundaries() {
        let offset = 13;
        let len = 500;
        let valid_flags: Vec<bool> = (0..offset + len)
            .map(|idx| idx % 3 != 0 && idx % 17 != 0)
            .collect();
        let sliced_mask = Mask::from_iter(valid_flags.iter().copied()).slice(offset..offset + len);
        let Mask::Values(mask_values) = sliced_mask else {
            panic!("expected Mask::Values");
        };
        let values: Vec<usize> = (0..len).collect();

        let (max_sample, block) = (67, 11);
        let sample = sample_valid_values(&values, &mask_values, max_sample, block);

        let filtered: Vec<usize> = (0..len).filter(|&i| valid_flags[offset + i]).collect();
        let num_blocks = (max_sample / block).max(1);
        let (base_quota, quota_rem) = (max_sample / num_blocks, max_sample % num_blocks);
        let total_gap = filtered.len() - max_sample;
        let (base_gap, gap_rem) = (total_gap / (num_blocks - 1), total_gap % (num_blocks - 1));
        let mut expected = Vec::with_capacity(max_sample);
        let mut pos = 0;
        for b in 0..num_blocks {
            let quota = base_quota + usize::from(b < quota_rem);
            expected.extend_from_slice(&filtered[pos..pos + quota]);
            pos += quota + base_gap + usize::from(b < gap_rem);
        }

        assert_eq!(sample, expected);
    }
}
