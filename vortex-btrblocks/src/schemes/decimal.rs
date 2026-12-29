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
use vortex_bit_split::BitSplit;
use vortex_bit_split::bit_split_id;
pub use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_decimal_byte_parts::DecimalByteParts;
use vortex_decimal_byte_parts::DecimalBytePartsSlots;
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

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DecimalSchemeMode {
    V1,
    V2,
    BitSplit,
}

/// The decimal scheme that only produces v1-compatible DBP arrays (does not compress wide
/// decimals).
pub(crate) static DECIMAL_V1: DecimalScheme = DecimalScheme::v1();

/// The decimal scheme that produces both v1 and v2 compatible DBP arrays (compresses wide
/// decimals).
pub(crate) static DECIMAL_V2: DecimalScheme = DecimalScheme::v2();

/// The decimal scheme that produces v1 DBP arrays for single-part decimals and `vortex.bit_split`
/// arrays for wide decimals.
pub(crate) static DECIMAL_BIT_SPLIT: DecimalScheme = DecimalScheme::bit_split();

/// Compression scheme for decimal arrays via byte-part decomposition.
///
/// Uses the [part layout](vortex_decimal_byte_parts) and wraps each MSP whose valid values fit a
/// narrower integer in an integer [`WidenArray`], including MSPs next to lower parts.
///
/// The v1 mode leaves an array canonical when a valid value needs lower parts. Single-part
/// arrays serialize as v1 in every mode. Multi-part wide decimals serialize as `vortex.bit_split`
/// in bit-split mode and as `vortex.decimal_byte_parts.v2` in v2 mode.
///
/// The default uses v1. [`refine`](Scheme::refine) picks `vortex.bit_split` when that ID is
/// allowed, v2 when the v2 ID is allowed, and v1 otherwise.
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

    /// Creates a decimal scheme configured for v2, allowing splitting of wide decimals under
    /// `vortex.decimal_byte_parts.v2`.
    pub const fn v2() -> Self {
        Self {
            mode: DecimalSchemeMode::V2,
        }
    }

    /// Creates a decimal scheme configured to emit `vortex.bit_split` for wide decimals and
    /// `vortex.decimal_byte_parts` (v1) for single-part decimals.
    pub const fn bit_split() -> Self {
        Self {
            mode: DecimalSchemeMode::BitSplit,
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
            DecimalSchemeMode::BitSplit => vec![decimal_byte_parts_v1_id(), bit_split_id()],
        }
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&bit_split_id()) {
            &DECIMAL_BIT_SPLIT
        } else if allowed(&decimal_byte_parts_v2_id()) {
            &DECIMAL_V2
        } else {
            &DECIMAL_V1
        }
    }

    /// Children: msp=0, then up to three lower parts in multi-part modes.
    fn num_children(&self) -> usize {
        match self.mode {
            DecimalSchemeMode::V1 => 1,
            DecimalSchemeMode::V2 | DecimalSchemeMode::BitSplit => 4,
        }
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

    /// Children: msp=0, which carries the validity, then the lower parts from 1 on, most
    /// significant first.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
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
        let mut children = Vec::with_capacity(1 + num_lower_parts);
        children.push(Child::new(self, DecimalBytePartsSlots::MSP, stored_msp));
        children.extend(
            (DecimalBytePartsSlots::LOWER_PARTS_OFFSET..)
                .zip(parts.lower_parts)
                .map(|(slot, part)| Child::new(self, slot, part)),
        );

        let decimal_dtype = decimal.decimal_dtype();
        let mode = self.mode;
        Ok(Encoded::new(children, Vec::new(), move |children, _| {
            let [msp] = children.compressed()?;
            let msp = WidenArray::from_stored_integer(msp, logical_dtype)?;
            // `compressed` takes a fixed count, so take the lower parts one at a time.
            let lower_parts = (0..num_lower_parts)
                .map(|_| children.compressed::<1>().map(|[part]| part))
                .collect::<VortexResult<Vec<_>>>()?;
            if !lower_parts.is_empty() && mode == DecimalSchemeMode::BitSplit {
                BitSplit::try_new_decimal(msp, lower_parts, decimal_dtype)
                    .map(IntoArray::into_array)
            } else {
                DecimalByteParts::try_new_with_lower_parts(msp, lower_parts, decimal_dtype)
                    .map(IntoArray::into_array)
            }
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
    use vortex_bit_split::bit_split_id;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_decimal_byte_parts::decimal_byte_parts_v1_id;
    use vortex_decimal_byte_parts::decimal_byte_parts_v2_id;
    use vortex_error::VortexResult;

    use super::DECIMAL_BIT_SPLIT;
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

    /// All variants refine to `bit_split` when `bit_split` is allowed, else `v2` when `v2` is
    /// allowed, else `v1`.
    #[rstest]
    #[case::neither(false, false, false, vec![decimal_byte_parts_v1_id()])]
    #[case::v1(true, false, false, vec![decimal_byte_parts_v1_id()])]
    #[case::v2_only(false, true, false, vec![decimal_byte_parts_v1_id(), decimal_byte_parts_v2_id()])]
    #[case::v1_and_v2(true, true, false, vec![decimal_byte_parts_v1_id(), decimal_byte_parts_v2_id()])]
    #[case::bit_split(true, false, true, vec![decimal_byte_parts_v1_id(), bit_split_id()])]
    #[case::all(true, true, true, vec![decimal_byte_parts_v1_id(), bit_split_id()])]
    fn refine_picks_widest_allowed_mode(
        #[case] allow_v1: bool,
        #[case] allow_v2: bool,
        #[case] allow_bit_split: bool,
        #[case] expected: Vec<ArrayId>,
        #[values(&DECIMAL_V1, &DECIMAL_V2, &DECIMAL_BIT_SPLIT)] scheme: &'static dyn Scheme,
    ) {
        let allowed = |id: &ArrayId| {
            (allow_v1 && *id == decimal_byte_parts_v1_id())
                || (allow_v2 && *id == decimal_byte_parts_v2_id())
                || (allow_bit_split && *id == bit_split_id())
        };
        let refined = scheme.refine(&allowed);
        assert_eq!(refined.id(), scheme.id());
        assert_eq!(refined.produced_encodings(), expected);
    }
}
