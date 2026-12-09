// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! BitPacking integer encoding.

use itertools::Itertools;
use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::integer_patches_id;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArray;
use vortex_fastlanes::BitPackedArrayExt;
use vortex_fastlanes::BitPackedDataParts;
use vortex_fastlanes::BitWidths;
use vortex_fastlanes::bitpack_compress::bit_width_histogram;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_fastlanes::bitpack_compress::bitpack_encode_blocked;
use vortex_fastlanes::bitpack_compress::find_best_bit_width;
use vortex_fastlanes::bitpack_compress::find_best_bit_widths;
use vortex_fastlanes::bitpacked_v1_id;
use vortex_fastlanes::bitpacked_v2_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::schemes::patches::KeptPatches;
use crate::schemes::patches::patch_position_exclusions;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum BitPackingSchemeMode {
    V1,
    V2,
}

/// The BitPacking scheme that only produces arrays with one bit width.
pub(crate) static BITPACKING_V1: BitPackingScheme = BitPackingScheme::v1();

/// The BitPacking scheme that may give each 1024-element block its own bit width.
#[cfg(test)]
pub(crate) static BITPACKING_V2: BitPackingScheme = BitPackingScheme::v2();

/// BitPacking encoding for non-negative integers.
///
/// The v1 mode packs every value at one bit width, and serializes as `fastlanes.bitpacked`. The v2
/// mode chooses a width for each 1024-element block. Uniform widths use the v1 format; varying
/// widths serialize as `fastlanes.bitpacked.v2`.
///
/// Values that do not fit the bit width become patches. They are stored inside the bit-packed
/// array, or, with [`with_patched_array`](Self::with_patched_array), in a
/// `vortex.patched.integer` array that wraps it.
///
/// The default uses v1 with interior patches. [`refine`](Scheme::refine) picks v2 when the v2 ID
/// is allowed, and a `Patched` array when `vortex.patched.integer` is allowed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BitPackingScheme {
    mode: BitPackingSchemeMode,
    patched: bool,
}

impl BitPackingScheme {
    /// Creates a BitPacking scheme configured for v1, which uses one bit width.
    pub const fn v1() -> Self {
        Self {
            mode: BitPackingSchemeMode::V1,
            patched: false,
        }
    }

    /// Creates a BitPacking scheme configured for v2, which may use one bit width per block.
    pub const fn v2() -> Self {
        Self {
            mode: BitPackingSchemeMode::V2,
            patched: false,
        }
    }

    /// Stores patches in a `Patched` array around the bit-packed array instead of inside it.
    pub const fn with_patched_array(self) -> Self {
        Self {
            patched: true,
            ..self
        }
    }
}

impl Default for BitPackingScheme {
    fn default() -> Self {
        Self::v1()
    }
}

impl BitPackingScheme {
    /// Bit-packs `primitive_array`, or returns `None` when it is empty or its best bit width does
    /// not save at least [`MIN_BITS_SAVED`] bits.
    pub(super) fn compress_array(
        &self,
        primitive_array: &PrimitiveArray,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<BitPackedArray>> {
        match self.mode {
            BitPackingSchemeMode::V1 => compress_global(primitive_array, exec_ctx),
            BitPackingSchemeMode::V2 => compress_blocked(primitive_array, exec_ctx),
        }
    }

    /// Bit-packs `data`, or returns `None` when it is empty or its best bit width is its native
    /// width.
    pub(super) fn try_encode(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        let primitive_array = data.array().clone().execute::<PrimitiveArray>(exec_ctx)?;
        let Some(packed) = self.compress_array(&primitive_array, exec_ctx)? else {
            return Ok(None);
        };

        // A `Patched` array whose patches replace most rows only moves the values into its
        // compressed patch children, where another scheme on the input does better.
        if self.patched
            && packed
                .patches()
                .is_some_and(|patches| patches.num_patches() * 2 > packed.len())
        {
            return Ok(None);
        }

        let packed_stats = packed.statistics().to_owned();
        let ptype = packed.dtype().as_ptype();
        let BitPackedDataParts {
            offset,
            bit_widths,
            len,
            packed,
            patches,
            validity,
        } = BitPacked::into_parts(packed);

        let (mut compress, bit_width) = match bit_widths {
            BitWidths::Global(bw) => (Vec::new(), Some(bw)),
            BitWidths::Blocked(block_offsets) => (vec![Child::new(self, 0, block_offsets)], None),
        };
        let (patches, children) =
            KeptPatches::new(self, 1, data.array(), patches, self.patched, exec_ctx)?;
        compress.extend(children.compress);
        let keep = children.keep;

        Ok(Some(
            Encoded::new(compress, keep, move |children, _| {
                let validity = children.validity()?;
                let bit_widths = match bit_width {
                    Some(bw) => BitWidths::Global(bw),
                    None => {
                        let [block_offsets] = children.compressed()?;
                        BitWidths::Blocked(block_offsets)
                    }
                };
                let array = patches.build(children, |patches| {
                    let array = match bit_widths {
                        BitWidths::Global(bw) => {
                            BitPacked::try_new(packed, ptype, validity, patches, bw, len, offset)?
                        }
                        BitWidths::Blocked(block_offsets) => BitPacked::try_new_with_block_offsets(
                            packed,
                            ptype,
                            validity,
                            patches,
                            block_offsets,
                            len,
                            offset,
                        )?,
                    };
                    Ok(array.into_array())
                })?;
                array.statistics().set_all(packed_stats);
                Ok(array)
            })
            .with_validity(validity),
        ))
    }
}

impl Scheme for BitPackingScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.bitpacking"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        // Global-width arrays serialize under the frozen v1 ID.
        let mut encodings = match self.mode {
            BitPackingSchemeMode::V1 => vec![bitpacked_v1_id()],
            BitPackingSchemeMode::V2 => vec![bitpacked_v1_id(), bitpacked_v2_id()],
        };
        if self.patched {
            encodings.push(integer_patches_id());
        } else {
            // `compress_patches` stores constant patch values as a Constant array.
            encodings.push(Constant.id());
        }
        encodings
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        match (allowed(&bitpacked_v2_id()), allowed(&integer_patches_id())) {
            (false, false) => &BITPACKING_V1,
            (false, true) => &const { Self::v1().with_patched_array() },
            (true, false) => &const { Self::v2() },
            (true, true) => &const { Self::v2().with_patched_array() },
        }
    }

    /// Children: block offsets=0 in v2 mode; with a `Patched` array, patch values=1 and patch
    /// positions=2.
    fn num_children(&self) -> usize {
        let block_offsets = match self.mode {
            BitPackingSchemeMode::V1 => 0,
            BitPackingSchemeMode::V2 => 1,
        };
        if self.patched { 3 } else { block_offsets }
    }

    /// Patch positions (child 2) are strictly increasing within each 1024-row chunk.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        patch_position_exclusions(2)
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let stats = data.integer_stats(exec_ctx);

        // BitPacking only works for non-negative values.
        if stats.erased().min_is_negative() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Children: block offsets=0 in v2 mode; patches from 1 on.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Ok(self
            .try_encode(data, exec_ctx)?
            .unwrap_or_else(|| Encoded::leaf(data.array().clone())))
    }
}

/// The fewest bits per value that packing must save.
const MIN_BITS_SAVED: usize = 2;

fn should_pack(ptype: PType, bit_width: u8) -> bool {
    ptype.bit_width() - usize::from(bit_width) >= MIN_BITS_SAVED
}

/// Returns `None` when compressing is not beneficial.
fn compress_global(
    primitive_array: &PrimitiveArray,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BitPackedArray>> {
    let histogram = bit_width_histogram(primitive_array.as_view(), exec_ctx)?;
    let bw = find_best_bit_width(primitive_array.ptype(), &histogram)?;
    if !should_pack(primitive_array.ptype(), bw) {
        return Ok(None);
    }
    bitpack_encode(primitive_array, bw, Some(&histogram), exec_ctx).map(Some)
}

/// Uses global packing for uniform widths. Returns `None` for empty input or when compressing is
/// not beneficial.
fn compress_blocked(
    primitive_array: &PrimitiveArray,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BitPackedArray>> {
    let (bit_widths, num_exceptions) = find_best_bit_widths(primitive_array, exec_ctx)?;
    if !bit_widths
        .iter()
        .any(|&bw| should_pack(primitive_array.ptype(), bw))
    {
        return Ok(None);
    }

    match bit_widths.iter().copied().all_equal_value() {
        Ok(bw) => bitpack_encode(primitive_array, bw, None, exec_ctx).map(Some),
        Err(_) => {
            bitpack_encode_blocked(primitive_array, &bit_widths, Some(num_exceptions), exec_ctx)
                .map(Some)
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayId;
    use vortex_fastlanes::bitpacked_v1_id;
    use vortex_fastlanes::bitpacked_v2_id;

    use super::BITPACKING_V1;
    use super::BITPACKING_V2;
    use crate::Scheme;
    use crate::SchemeExt;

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
        #[values(&BITPACKING_V1, &BITPACKING_V2)] scheme: &'static dyn Scheme,
    ) {
        let allowed = |id: &ArrayId| {
            (allow_v1 && *id == bitpacked_v1_id()) || (allow_v2 && *id == bitpacked_v2_id())
        };
        let refined = scheme.refine(&allowed);
        assert_eq!(refined.id(), scheme.id());
        let expected: &dyn Scheme = if expect_v2 {
            &BITPACKING_V2
        } else {
            &BITPACKING_V1
        };
        assert_eq!(refined.produced_encodings(), expected.produced_encodings());
    }
}
