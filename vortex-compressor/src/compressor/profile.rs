// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cheap checks, on a sample, of whether a chunk still looks like the chunk a plan was made for.

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Bool;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_error::VortexResult;

use super::CascadingCompressor;
use super::cascade::exact_uncompressed_size;
use super::sample::sample_rows;
use crate::scheme::CompressorContext;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeState;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

/// Added to both sides of a comparison, so that small fractions of the rows do not count as a
/// change.
const SMOOTHING: f64 = 1.0 / 16.0;

/// The factor by which a fraction has to change to count as a change of the data.
const SHIFT_FACTOR: f64 = 2.0;

/// The properties of a sample that decide which schemes are worth trying.
///
/// The output of the current winner can hide a change that favors another scheme. Bit-packing, for
/// example, needs as many bits for a few distinct values as for many in the same range.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct SampleShape {
    /// The number of rows of the whole chunk. Some schemes only pay off for enough rows.
    rows: usize,
    /// The fraction of the rows that are null.
    nulls: f64,
    /// Distinct values per valid row, where it is known.
    distinct: Option<f64>,
    /// Runs of equal values per valid row, where it is known.
    runs: Option<f64>,
}

impl SampleShape {
    /// Measures `sample`, whose stats have to include distinct values, of a chunk of `rows` rows.
    fn measure(
        sample: &ArrayAndStats,
        rows: usize,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let array = sample.array();
        let dtype = array.dtype();

        let (values, distinct, runs) = if dtype.is_int() {
            let stats = sample.integer_stats(exec_ctx);
            (
                stats.value_count(),
                stats.distinct_count(),
                Some(stats.run_count()),
            )
        } else if dtype.is_float() {
            let stats = sample.float_stats(exec_ctx);
            let runs = stats.value_count() / stats.average_run_length().max(1);
            (stats.value_count(), stats.distinct_count(), Some(runs))
        } else if dtype.is_utf8() || dtype.is_binary() {
            let stats = sample.varbinview_stats(exec_ctx);
            (stats.value_count(), stats.estimated_distinct_count(), None)
        } else if let Some(bools) = array.as_opt::<Bool>() {
            let stats = sample.bool_stats(exec_ctx);
            // Each run of set bits also ends a run of unset bits.
            let runs = 2 * bools.to_bit_buffer().set_slices().count();
            (stats.value_count(), None, Some(u32::try_from(runs)?))
        } else {
            let nulls = array.invalid_count(exec_ctx)?;
            return Ok(Self {
                rows,
                nulls: nulls as f64 / array.len().max(1) as f64,
                ..Self::default()
            });
        };

        let per_value = |count: u32| f64::from(count) / f64::from(values.max(1));
        Ok(Self {
            rows,
            nulls: 1.0 - f64::from(values) / array.len().max(1) as f64,
            distinct: distinct.map(per_value),
            runs: runs.map(per_value),
        })
    }

    /// Returns whether `next` looks like different data.
    pub(super) fn is_shifted(&self, next: &Self) -> bool {
        let rows_ratio = next.rows as f64 / self.rows.max(1) as f64;
        let is_resized = !(1.0 / SHIFT_FACTOR..=SHIFT_FACTOR).contains(&rows_ratio);

        let shifted = |before: f64, after: f64| {
            let ratio = (after + SMOOTHING) / (before + SMOOTHING);
            !(1.0 / SHIFT_FACTOR..=SHIFT_FACTOR).contains(&ratio)
        };
        let either_shifted = |before: Option<f64>, after: Option<f64>| {
            before
                .zip(after)
                .is_some_and(|(before, after)| shifted(before, after))
        };

        is_resized
            || shifted(self.nulls, next.nulls)
            || either_shifted(self.distinct, next.distinct)
            || either_shifted(self.runs, next.runs)
    }
}

/// A sample of a chunk, for the checks before a replay.
pub(super) struct ChunkSample {
    /// The canonical sample.
    data: ArrayAndStats,
    /// The shape of the sample.
    shape: SampleShape,
}

impl ChunkSample {
    /// Samples the canonical `array`.
    pub(super) fn new(array: &ArrayRef, exec_ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let canonical: Canonical = sample_rows(array).execute(exec_ctx)?;
        let data = ArrayAndStats::new(
            canonical.into_array(),
            GenerateStatsOptions {
                count_distinct_values: true,
            },
        );
        let shape = SampleShape::measure(&data, array.len(), exec_ctx)?;
        Ok(Self { data, shape })
    }

    /// Returns the uncompressed size of the valid rows of the sample.
    pub(super) fn valid_nbytes(&self, exec_ctx: &mut ExecutionCtx) -> VortexResult<f64> {
        let nbytes = exact_uncompressed_size(self.data.array(), exec_ctx)?;
        Ok(nbytes as f64 * (1.0 - self.shape.nulls))
    }

    /// Returns the shape of the sample.
    pub(super) fn shape(&self) -> SampleShape {
        self.shape
    }
}

impl CascadingCompressor {
    /// Returns the ratio at which `scheme` encodes `sample` with the trained `state`, without
    /// compressing the children, or `None` if `state` cannot represent the sample.
    ///
    /// The ratio leaves out the trained table, whose size does not depend on how well it fits.
    ///
    /// A trained table that no longer fits the data can make the output larger than the input. This
    /// finds out before the whole chunk is encoded.
    pub(super) fn trained_ratio(
        &self,
        scheme: &dyn Scheme,
        state: &SchemeState,
        sample: &ChunkSample,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<f64>> {
        let sample_ctx = compress_ctx.clone().with_sampling().as_leaf();
        let Some(encoded) = scheme.encode_with(&sample.data, state, &sample_ctx, exec_ctx)? else {
            return Ok(None);
        };

        let compressed = self.compress_encoded(scheme.id(), encoded, &sample_ctx, exec_ctx)?;
        let after = compressed
            .nbytes()
            .saturating_sub(scheme.fixed_nbytes(&compressed));
        let before = exact_uncompressed_size(sample.data.array(), exec_ctx)?;
        Ok(Some(super::compression_ratio(before, after)))
    }
}
