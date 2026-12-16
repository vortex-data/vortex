// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arithmetic runs with independently compressed starts, lengths, and steps.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PiecewiseSequence;
use vortex_array::arrays::PiecewiseSequenceArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_buffer::BufferMut;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;

use super::delta_stats::delta_stats;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;

/// Compress non-nullable i64 columns made up of long constant-step sequences.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PiecewiseSequenceScheme;

impl Scheme for PiecewiseSequenceScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.piecewise-sequence"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype() == &DType::from(PType::I64)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![PiecewiseSequence.id()]
    }

    fn num_children(&self) -> usize {
        3
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: self.id(),
            children: ChildSelection::All,
        }]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if !delta_stats(data).is_some_and(|stats| stats.has_long_runs()) {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        // Price all three children with the same sample as the other cascading schemes.
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let primitive = data.array_as_primitive();
        let values = primitive.as_slice::<i64>();
        let len = values.len();
        let mut starts = BufferMut::with_capacity(len / 64);
        let mut lengths = BufferMut::with_capacity(len / 64);
        let mut steps = BufferMut::with_capacity(len / 64);
        let mut start = 0;
        while start < len {
            // Bound expansion when the sample misses an irregular region.
            if starts.len() >= len / 3 {
                return Ok(Encoded::leaf(data.array().clone()));
            }
            let first = values[start];
            let step = values.get(start + 1).map_or(0, |x| x.wrapping_sub(first));
            let mut end = (start + 2).min(len);
            while end < len && values[end].wrapping_sub(values[end - 1]) == step {
                end += 1;
            }
            starts.push(first);
            lengths.push(u64::try_from(end - start)?);
            steps.push(step);
            start = end;
        }

        Ok(Encoded::new(
            vec![
                Child::new(self, 0, starts.freeze().into_array()),
                Child::new(self, 1, lengths.freeze().into_array()),
                Child::new(self, 2, steps.freeze().into_array()),
            ],
            Vec::new(),
            move |children, _| {
                let [starts, lengths, steps] = children.compressed()?;
                PiecewiseSequenceArray::try_new_i64(starts, lengths, steps, len)
                    .map(IntoArray::into_array)
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PiecewiseSequence;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_sequence::Sequence;

    use super::PiecewiseSequenceScheme;
    use crate::SESSION;
    use crate::schemes::integer::DeltaScheme;
    use crate::schemes::integer::SequenceScheme;

    static DELTA: DeltaScheme = DeltaScheme::new(1.25);

    #[test]
    fn selects_between_exact_and_piecewise_sequences() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![
            &SequenceScheme,
            &PiecewiseSequenceScheme,
            &DELTA,
        ]);
        let exact = PrimitiveArray::from_iter((0..65_536i64).map(|i| i * 53_000)).into_array();
        let compressed = compressor.compress(&exact, &mut ctx)?;
        assert!(compressed.is::<Sequence>());
        assert_arrays_eq!(compressed, exact, &mut ctx);

        let runs = PrimitiveArray::from_iter((0..65_536i64).map(|i| {
            let series = i / 135;
            let step = if series % 2 == 0 { 53_000 } else { -53_000 };
            1_796_760_043_339 + series * 17 + (i % 135) * step
        }))
        .into_array();
        let compressed = compressor.compress(&runs, &mut ctx)?;
        assert!(compressed.is::<PiecewiseSequence>());
        assert_arrays_eq!(compressed, runs, &mut ctx);
        Ok(())
    }

    #[test]
    fn unsampled_tail_still_breaks_a_sequence() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&SequenceScheme, &PiecewiseSequenceScheme]);
        // The aligned sample never includes the last partial chunk.
        let values = (0..8192i64).chain([-1]);
        let array = PrimitiveArray::from_iter(values).into_array();
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(!compressed.is::<Sequence>());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn irregular_gaps_skip_piecewise() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PiecewiseSequenceScheme]);
        let array = PrimitiveArray::from_iter((0..4096i64).map(|i| i + i / 4)).into_array();
        let compressed = compressor.compress(&array, &mut ctx)?;
        assert!(!compressed.is::<PiecewiseSequence>());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }
}
