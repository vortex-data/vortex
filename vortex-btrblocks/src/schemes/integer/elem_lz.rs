// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Element-aligned LZ77 integer compression scheme (`vortex.int.elem_lz`).

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::match_each_integer_ptype;
use vortex_compressor::builtins::BinaryDictScheme;
use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::builtins::FloatDictScheme;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::builtins::StringDictScheme;
use vortex_compressor::scheme::AncestorExclusion;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_elem_lz::ElemLZ;
use vortex_elem_lz::elem_lz_id;
use vortex_elem_lz::probe_elem_lz_fast;
use vortex_error::VortexResult;

use super::IntRLEScheme;
use super::RunEndScheme;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::boolean::BoolRunEndScheme;

/// Minimum array length before considering element-aligned LZ77.
const MIN_ELEM_LZ_LEN: usize = 1024;

/// Number of elements probed in `expected_compression_ratio` to quickly reject incompressible
/// columns without paying full sample-cascade cost.
const PROBE_LEN: usize = 1024;

/// Maximum ratio of `ElemLZ` estimated size to bit-packed literals-only size (~22% savings gate
/// so ElemLZ does not slow down queries for tiny size wins).
const MAX_REL_RATIO: f64 = 0.78;

/// Minimum average match length (in elements) required to pick `ElemLZ`, avoiding columns with
/// huge sequence counts of tiny 2-element matches that hurt decode throughput.
const MIN_AVG_MATCH_LEN: f64 = 2.5;

/// Element-aligned LZ77 integer scheme (`vortex.int.elem_lz`).
///
/// Extracts repeated element sequences (RLE + LZ77 matches) into compact sequence buffers and
/// cascades the remaining `literals` child back through BtrBlocks (`Pivco`, `PivcoBytes`, `FoR`,
/// `BitPacked`, etc.).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ElemLZScheme;

impl Scheme for ElemLZScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.elem_lz"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![elem_lz_id()]
    }

    /// Child 0: `literals`.
    fn num_children(&self) -> usize {
        1
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: ElemLZScheme.id(),
            children: ChildSelection::One(0),
        }]
    }

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![
            AncestorExclusion::any_ancestor(IntDictScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(FloatDictScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(StringDictScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(BinaryDictScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(DecimalDictScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(RunEndScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::any_ancestor(BoolRunEndScheme.id(), ChildSelection::One(0)),
            AncestorExclusion::any_ancestor(IntRLEScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::any_ancestor(IntRLEScheme.id(), ChildSelection::One(2)),
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if compress_ctx.finished_cascading() || data.array_len() < MIN_ELEM_LZ_LEN {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let stats = data.integer_stats(exec_ctx);
        let range = stats.erased().max_minus_min();
        if range == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let prim = data.array_as_primitive();
        let probe_len = prim.len().min(PROBE_LEN);
        let probe = match_each_integer_ptype!(prim.ptype(), |T| {
            probe_elem_lz_fast(&prim.as_slice::<T>()[..probe_len])
        });

        // Skip columns with no matches or tiny average match length (high sequence overhead hurts
        // decode throughput for negligible size gain).
        if probe.num_matches == 0
            || (probe.matched_elems as f64 / probe.num_matches as f64) < MIN_AVG_MATCH_LEN
        {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // Require at least ~22% element reduction and ~22% total estimated bit savings over
        // bit-packed literals alone so we don't hurt query speed for marginal gains.
        let bp_bits = (64 - range.leading_zeros()).max(1) as f64;
        let lit_frac = probe.num_lits as f64 / probe_len as f64;
        let seq_bpv = (probe.seq_bytes * 8) as f64 / probe_len as f64;
        let est_bpv = lit_frac * bp_bits + seq_bpv;

        if lit_frac > MAX_REL_RATIO || est_bpv > MAX_REL_RATIO * bp_bits {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let prim = data.array_as_primitive();
        let dtype = prim.dtype().clone();
        let len = prim.len();
        let validity = prim.validity()?;
        let (literals_prim, lz_data) = ElemLZ::encode_parts(prim, &validity, exec_ctx)?;

        Ok(Encoded::new(
            vec![Child::new(self, 0, literals_prim.into_array())],
            Vec::new(),
            move |children, _| {
                let [literals] = children.compressed()?;
                let validity = children.validity()?;
                Ok(ElemLZ::try_new(dtype, len, lz_data, literals, validity)?.into_array())
            },
        )
        .with_validity(validity))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_elem_lz::ElemLZ;
    use vortex_elem_lz::ElemLZArraySlotsExt;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::ElemLZScheme;
    use crate::schemes::integer::BITPACKING_V1;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::integer::PivcoScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_elem_lz::initialize(&session);
        vortex_pivco::initialize(&session);
        vortex_fastlanes::initialize(&session);
        session
    });

    static PIVCO: PivcoScheme = PivcoScheme::auto();

    #[test]
    fn elem_lz_cascades_literals_through_btrblocks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Repeating 16-element structured motif with wide dynamic range so ElemLZ beats
        // FoR/BitPacking/Pivco alone and cascades its literals child.
        let motif: [u32; 16] = [
            10_000, 10_001, 500_000, 500_005, 1_234_567, 42, 42, 42, 999_999, 10_000, 77_777,
            88_888, 123, 456, 789, 10_000,
        ];
        let data: Vec<u32> = (0..8192).map(|i| motif[i % motif.len()]).collect();
        let prim = PrimitiveArray::from_iter(data).into_array();

        let compressor =
            CascadingCompressor::new(vec![&ElemLZScheme, &FOR_V1, &BITPACKING_V1, &PIVCO]);
        let compressed = compressor.compress(&prim, &mut ctx)?;
        let elem_lz = compressed
            .as_opt::<ElemLZ>()
            .expect("expected ElemLZ at root");
        assert!(elem_lz.literals().len() < 128);
        assert_arrays_eq!(compressed, prim, &mut ctx);
        Ok(())
    }
}
