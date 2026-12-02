// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decimal compression scheme using byte-part decomposition.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::dtype::DecimalType;
pub use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_compressor::scheme::SchemeExt;
use vortex_decimal_byte_parts::DecimalByteParts;
use vortex_decimal_byte_parts::decimal_byte_parts_v1_id;
use vortex_decimal_byte_parts::decimal_byte_parts_v2_id;
use vortex_decimal_byte_parts::lower_part_count;
use vortex_decimal_byte_parts::max_lower_parts;
use vortex_decimal_byte_parts::split_decimal;
use vortex_error::VortexResult;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::schemes::integer::IntDictScheme;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DecimalSchemeMode {
    V1,
    V2,
}

/// Cascade child index for single-part MSP (with `IntDict` excluded when `DecimalDict` is a peer).
const SINGLE_PART_MSP_CHILD: usize = 0;

/// Cascade child index for unrestricted MSP (multi-part decimals or when `DecimalDict` is absent).
const UNRESTRICTED_MSP_CHILD: usize = 1;

/// Starting cascade child index for lower parts (`2..=4`).
const LOWER_PARTS_CHILD_OFFSET: usize = 2;

/// The decimal scheme that only produces v1-compatible DBP arrays (does not compress wide
/// decimals).
pub(crate) static DECIMAL_V1: DecimalScheme = DecimalScheme::v1();

/// The decimal scheme that produces both v1 and v2 compatible DBP arrays (compresses wide
/// decimals).
pub(crate) static DECIMAL_V2: DecimalScheme = DecimalScheme::v2();

/// Compression scheme for decimal arrays via byte-part decomposition.
///
/// Uses the [part layout](vortex_decimal_byte_parts) and wraps each MSP whose valid values fit a
/// narrower integer in an integer [`WidenArray`], including MSPs next to lower parts.
///
/// The v1 mode leaves an array canonical when a valid value needs lower parts. Single-part
/// arrays serialize as v1 in either mode, while arrays with lower parts serialize as v2.
///
/// The default uses v1. [`refine`](Scheme::refine) picks v2 when the v2 ID is allowed and v1
/// otherwise.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DecimalScheme {
    mode: DecimalSchemeMode,
}

impl DecimalScheme {
    /// Creates a decimal scheme configured for v1, disallowing splitting of wide decimals.
    ///
    /// Arrays with a valid value wider than `i64` stay canonical.
    pub const fn v1() -> Self {
        Self {
            mode: DecimalSchemeMode::V1,
        }
    }

    /// Creates a decimal scheme configured for v2, allowing splitting of wide decimals.
    pub const fn v2() -> Self {
        Self {
            mode: DecimalSchemeMode::V2,
        }
    }
}

impl Default for DecimalScheme {
    fn default() -> Self {
        Self::v1()
    }
}

impl Scheme for DecimalScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.decimal.byte_parts"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Decimal(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        match self.mode {
            DecimalSchemeMode::V1 => vec![decimal_byte_parts_v1_id()],
            DecimalSchemeMode::V2 => {
                vec![decimal_byte_parts_v1_id(), decimal_byte_parts_v2_id()]
            }
        }
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&decimal_byte_parts_v2_id()) {
            &DECIMAL_V2
        } else {
            &DECIMAL_V1
        }
    }

    /// Children: single-part msp=0 (with `IntDict` excluded when `DecimalDict` is a peer) and
    /// unrestricted msp=1 in v1; slots 0..=1 plus up to three lower parts (2..=4) in v2.
    fn num_children(&self) -> usize {
        match self.mode {
            DecimalSchemeMode::V1 => 2,
            DecimalSchemeMode::V2 => 5,
        }
    }

    /// On single-part decimals (child 0, used only when `DecimalDictScheme` is an eligible peer),
    /// `DecimalByteParts` is bijective with the input decimal, so excluding `IntDictScheme` keeps
    /// low-cardinality decimals as root `Dict` rather than `DecimalByteParts(IntDict)`. When
    /// `DecimalDictScheme` is unavailable or on multi-part wide decimals (child 1), `IntDictScheme`
    /// remains enabled.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(SINGLE_PART_MSP_CHILD),
        }]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // v1 leaves the array canonical when a valid value needs lower parts. The sample can miss
        // such a value, so check the full array. Then a scheme that can encode the array, such as
        // `DecimalDictScheme`, does not lose to a sample estimate that v1 cannot keep.
        //
        // An error here causes no skip, because `compress` gets the same error and returns it.
        if self.mode == DecimalSchemeMode::V1
            && data.array_as_decimal().values_type() > DecimalType::I64
            && matches!(needs_lower_parts(data, exec_ctx), Ok(true))
        {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // Decimal compression is almost always beneficial (MSP narrowing + primitive compression).
        // As the default for decimals, it still competes with `DecimalDictScheme` when the
        // dictionary has an estimate.
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    /// Children: msp=0 (single-part when `DecimalDictScheme` is an eligible peer) or msp=1
    /// (multi-part or when `DecimalDictScheme` is unavailable), carrying the validity, then the
    /// lower parts from slot 2 on, most significant first.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let decimal = data.array().clone().execute::<DecimalArray>(exec_ctx)?;
        let mask = decimal.validity()?.execute_mask(decimal.len(), exec_ctx)?;
        let lower_part_count = lower_part_count(&decimal, &mask)?;

        // v1 cannot carry lower parts. Returning the input leaves it canonical, because the cascade
        // keeps its input when the output is not smaller.
        if self.mode == DecimalSchemeMode::V1 && lower_part_count > 0 {
            // Only a valid value outside the precision needs more lower parts than the precision
            // allows. `split_decimal` rejects that count, but v1 returns before the split.
            let decimal_dtype = decimal.decimal_dtype();
            debug_assert!(
                lower_part_count <= max_lower_parts(decimal_dtype),
                "{decimal_dtype} allows at most {} lower parts, got {lower_part_count}",
                max_lower_parts(decimal_dtype),
            );

            return Ok(Encoded::leaf(data.array().clone()));
        }

        let parts = split_decimal(&decimal, &mask, lower_part_count)?;

        let canonical_msp = parts.msp.execute::<PrimitiveArray>(exec_ctx)?;
        let msp = WidenArray::encode(canonical_msp, exec_ctx)?;

        // NB: Register the narrow stored integer and wrap it again in the constructor. The
        // compressor executes each child to canonical form, which would undo the `Widen`.
        let logical_dtype = msp.dtype().clone();
        let stored_msp = WidenArray::to_stored_integer(&msp);
        let num_lower_parts = parts.lower_parts.len();
        let exclude_int_dict =
            num_lower_parts == 0 && compress_ctx.has_peer_scheme(DecimalDictScheme.id());
        let msp_child = if exclude_int_dict {
            SINGLE_PART_MSP_CHILD
        } else {
            UNRESTRICTED_MSP_CHILD
        };
        let mut children = Vec::with_capacity(1 + num_lower_parts);
        children.push(Child::new(self, msp_child, stored_msp));
        children.extend(
            (LOWER_PARTS_CHILD_OFFSET..)
                .zip(parts.lower_parts)
                .map(|(child_idx, part)| Child::new(self, child_idx, part)),
        );

        let decimal_dtype = decimal.decimal_dtype();
        Ok(Encoded::new(children, Vec::new(), move |children, _| {
            let [msp] = children.compressed()?;
            let msp = WidenArray::from_stored_integer(msp, logical_dtype)?;
            // `compressed` takes a fixed count, so take the lower parts one at a time.
            let lower_parts = (0..num_lower_parts)
                .map(|_| children.compressed::<1>().map(|[part]| part))
                .collect::<VortexResult<Vec<_>>>()?;
            DecimalByteParts::try_new_with_lower_parts(msp, lower_parts, decimal_dtype)
                .map(IntoArray::into_array)
        }))
    }
}

/// Returns `true` if a valid value of the full array is wider than `i64`.
fn needs_lower_parts(data: &ArrayAndStats, exec_ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    let decimal = data.array().clone().execute::<DecimalArray>(exec_ctx)?;
    let mask = decimal.validity()?.execute_mask(decimal.len(), exec_ctx)?;

    Ok(lower_part_count(&decimal, &mask)? > 0)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayId;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::Dict;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_decimal_byte_parts::decimal_byte_parts_v1_id;
    use vortex_decimal_byte_parts::decimal_byte_parts_v2_id;
    use vortex_error::VortexResult;

    use super::DECIMAL_V1;
    use super::DECIMAL_V2;
    use super::DecimalDictScheme;
    use crate::SESSION;
    use crate::Scheme;
    use crate::SchemeExt;
    use crate::schemes::integer::BITPACKING_V1;

    /// A value wider than 64 bits that the sample does not hold must not let v1 byte parts win.
    ///
    /// The sample holds only 0 and 1, which byte parts pack at one bit per value. On the full
    /// array, v1 byte parts cannot encode the wide value and returns the array unchanged. The
    /// dictionary holds the wide value, so it must compress the array.
    #[test]
    fn v1_unsampled_wide_value_uses_dict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // The deterministic sample does not include the last row.
        let len = 8192;
        let values = (0..len)
            .map(|i| {
                if i == len - 1 {
                    1i128 << 100
                } else {
                    (i % 2) as i128
                }
            })
            .collect::<Buffer<i128>>();
        let array = DecimalArray::new(
            values,
            DecimalDType::new(38, 0),
            Validity::NonNullable,
            &mut ctx,
        )
        .into_array();

        let compressor =
            CascadingCompressor::new(vec![&DecimalDictScheme, &DECIMAL_V1, &BITPACKING_V1]);
        let compressed = compressor.compress(&array, &mut ctx)?;

        assert!(compressed.is::<Dict>(), "{}", compressed.display_tree());
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    /// Both variants refine to v2 exactly when the v2 ID is allowed.
    #[rstest]
    #[case::neither(false, false, false)]
    #[case::v1(true, false, false)]
    #[case::v2_only(false, true, true)]
    #[case::both(true, true, true)]
    fn refine_picks_v2_when_v2_id_is_allowed(
        #[case] allow_v1: bool,
        #[case] allow_v2: bool,
        #[case] expect_v2: bool,
        #[values(&DECIMAL_V1, &DECIMAL_V2)] scheme: &'static dyn Scheme,
    ) {
        let allowed = |id: &ArrayId| {
            (allow_v1 && *id == decimal_byte_parts_v1_id())
                || (allow_v2 && *id == decimal_byte_parts_v2_id())
        };
        let refined = scheme.refine(&allowed);
        assert_eq!(refined.id(), scheme.id());
        let expected = if expect_v2 {
            vec![decimal_byte_parts_v1_id(), decimal_byte_parts_v2_id()]
        } else {
            vec![decimal_byte_parts_v1_id()]
        };
        assert_eq!(refined.produced_encodings(), expected);
    }
}
