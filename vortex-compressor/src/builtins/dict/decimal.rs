// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decimal-specific dictionary encoding implementation.
//!
//! Vortex encoders must always produce unsigned integer codes; signed codes are only accepted for
//! external compatibility.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_array::arrays::Dict;
use vortex_error::VortexResult;

use super::dictionary_encoded;
use super::numeric_candidate::encode_numeric_dict_unconstrained;
use super::numeric_candidate::numeric_dictionary_estimate;
use crate::builtins::IntDictScheme;
use crate::scheme::ChildSelection;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DescendantExclusion;
use crate::scheme::Encoded;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

/// Dictionary encoding for low-cardinality decimal values.
///
/// The dictionary holds each distinct decimal once, so a wide decimal that the decimal scheme
/// would split into several parts gets one codes array instead of one per part.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DecimalDictScheme;

impl Scheme for DecimalDictScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.decimal.dict"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Decimal(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn stats_options(&self) -> GenerateStatsOptions {
        GenerateStatsOptions {
            count_distinct_values: false,
        }
    }

    /// Children: values=0, codes=1.
    fn num_children(&self) -> usize {
        2
    }

    /// Decimal dict codes (child 1) are compact unsigned integers that should not be
    /// dict-encoded again.
    ///
    /// The values (child 0) keep integer dictionaries: distinct decimals that byte parts split
    /// into several parts can share a most significant part.
    ///
    /// Pull rules in `vortex-btrblocks` also keep `SequenceScheme`, `FoRScheme`, `ZigZagScheme` and
    /// `DeltaScheme` off the codes (child 1), and `RunEndScheme` and the RLE schemes off the values
    /// (child 0).
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(1),
        }]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        numeric_dictionary_estimate(&DecimalDictScheme)
    }

    /// Children: values=0, codes=1. The codes carry the validity.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let dict = encode_numeric_dict_unconstrained(data.array(), exec_ctx)?;
        Ok(dictionary_encoded(self, &dict))
    }
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::DecimalDictScheme;
    use crate::CascadingCompressor;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn decimal(values: impl IntoIterator<Item = i128>, validity: Validity) -> DecimalArray {
        DecimalArray::new(
            values.into_iter().collect::<Buffer<i128>>(),
            DecimalDType::new(38, 2),
            validity,
            &mut SESSION.create_execution_ctx(),
        )
    }

    #[rstest]
    #[case::non_nullable(Validity::NonNullable)]
    #[case::nullable(Validity::from_iter((0..1024).map(|i| i % 5 != 0)))]
    fn compresses_low_cardinality_decimals_to_dict(#[case] validity: Validity) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let distinct = [1i128 << 100, -(1i128 << 90), 7];
        let array = decimal((0..1024).map(|i| distinct[i % 3]), validity).into_array();

        let compressed =
            CascadingCompressor::new(vec![&DecimalDictScheme]).compress(&array, &mut ctx)?;

        assert!(compressed.is::<Dict>(), "{}", compressed.display_tree());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn orders_decimal_dictionary_codes_by_frequency() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut raw = Vec::with_capacity(76);
        raw.push(9999i128);
        raw.extend(iter::repeat_n(-500i128, 5));
        raw.extend(iter::repeat_n(250i128, 20));
        raw.extend(iter::repeat_n(1000i128, 50));
        let array = decimal(raw, Validity::NonNullable).into_array();

        let compressed =
            CascadingCompressor::new(vec![&DecimalDictScheme]).compress(&array, &mut ctx)?;
        let dict = compressed.as_opt::<Dict>().expect("expected Dict");
        assert_arrays_eq!(
            dict.values(),
            decimal([1000, 250, -500, 9999], Validity::NonNullable),
            &mut ctx
        );
        let codes = dict.codes().as_::<Primitive>();
        let slice = codes.as_slice::<u8>();
        assert_eq!(slice[0], 3);
        assert!(slice[1..6].iter().all(|&c| c == 2));
        assert!(slice[6..26].iter().all(|&c| c == 1));
        assert!(slice[26..76].iter().all(|&c| c == 0));
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn skips_high_cardinality_decimals() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = decimal((0..1024).map(|i| i * 17), Validity::NonNullable).into_array();

        let compressed =
            CascadingCompressor::new(vec![&DecimalDictScheme]).compress(&array, &mut ctx)?;

        assert!(!compressed.is::<Dict>(), "{}", compressed.display_tree());
        Ok(())
    }
}
