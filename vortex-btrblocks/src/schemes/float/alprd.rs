// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! ALPRD (ALP with Real Double) encoding variant.

use vortex_alp::ALPRDArrayExt;
use vortex_alp::ALPRDArrayOwnedExt;
use vortex_alp::ALPRDBitSplitParts;
use vortex_alp::ALPRDDataParts;
use vortex_alp::alp_rd_encode;
use vortex_alp::alp_rd_encode_bit_split_parts;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::integer_patches_id;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_bit_split::BitSplit;
use vortex_bit_split::bit_split_id;
use vortex_bit_split::part_ptype;
use vortex_buffer::Buffer;
use vortex_compressor::scheme::AncestorExclusion;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedSlots;
use vortex_fastlanes::bitpacked_v1_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::float::NullDominatedSparseScheme;
use crate::schemes::patches::KeptPatches;

/// ALPRD (ALP with Real Double) encoding variant.
///
/// Writes the frozen `vortex.alprd` wire format under core editions, and refines to
/// `vortex.bit_split` (with `Dict` + optional `Patched` left parts and bit-packed right parts)
/// when `vortex.bit_split`, `vortex.dict`, and `vortex.patched.integer` are allowed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ALPRDScheme;

#[derive(Debug)]
struct BitSplitALPRDScheme;

impl Scheme for ALPRDScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.alprd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        // ALP-RD bit-packs both children with the v1 encoding, and `compress_patches` stores
        // constant patch values as a Constant array.
        vec![vortex_alp::ALPRD.id(), bitpacked_v1_id(), Constant.id()]
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&bit_split_id()) && allowed(&Dict.id()) && allowed(&integer_patches_id()) {
            &BitSplitALPRDScheme
        } else {
            self
        }
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // We don't support ALPRD for f16.
        if data.array_as_primitive().ptype() == PType::F16 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Patches, kept, from 0 on. The left parts store the input's validity, which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let alp_rd = alp_rd_encode(data.array_as_primitive(), exec_ctx)?;
        let dtype = alp_rd.dtype().clone();
        let right_bit_width = alp_rd.right_bit_width();
        let ALPRDDataParts {
            left_parts,
            left_parts_patches,
            left_parts_dictionary,
            right_parts,
        } = ALPRDArrayOwnedExt::into_data_parts(alp_rd);
        vortex_ensure!(
            left_parts.is::<BitPacked>(),
            "ALP-RD left parts are {}, not bit-packed",
            left_parts.encoding_id()
        );
        let validity = left_parts.validity()?;

        // The patches are of the left parts, not of the input, so they stay inside ALP-RD.
        let (patches, keep) = KeptPatches::interior(self, 0, left_parts_patches, exec_ctx)?;
        Ok(Encoded::new(Vec::new(), keep, move |children, _| {
            let left_parts = with_compressed_validity(left_parts, children.validity()?)?;
            patches.build(children, |patches| {
                Ok(vortex_alp::ALPRD::try_new(
                    dtype,
                    left_parts,
                    left_parts_dictionary,
                    right_parts,
                    right_bit_width,
                    patches,
                )?
                .into_array())
            })
        })
        .with_validity(validity))
    }
}

impl Scheme for BitSplitALPRDScheme {
    fn scheme_name(&self) -> &'static str {
        ALPRDScheme.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        ALPRDScheme.matches(canonical)
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        ALPRDScheme.refine(allowed)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![
            bit_split_id(),
            Dict.id(),
            bitpacked_v1_id(),
            integer_patches_id(),
        ]
    }

    /// Children: optional patch values=0 when large or constant.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        ALPRDScheme.expected_compression_ratio(data, ctx, exec_ctx)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let ALPRDBitSplitParts {
            dtype,
            left_codes: left_parts,
            left_dictionary: left_parts_dictionary,
            left_patches: left_parts_patches,
            right_parts,
            right_bit_width,
        } = alp_rd_encode_bit_split_parts(data.array_as_primitive(), exec_ctx)?;
        vortex_ensure!(
            left_parts.is::<BitPacked>(),
            "ALP-RD left parts are {}, not bit-packed",
            left_parts.encoding_id()
        );
        let validity = left_parts.validity()?;

        let float_bits = match dtype.as_ptype() {
            PType::F32 => 32u8,
            PType::F64 => 64u8,
            other => vortex_bail!("ALP-RD can only encode f32 and f64, got {other}"),
        };
        let left_bit_width = float_bits - right_bit_width;
        let left_ptype = part_ptype(left_bit_width)?;
        let right_ptype = part_ptype(right_bit_width)?;
        vortex_ensure_eq!(
            right_parts.dtype().as_ptype(),
            right_ptype,
            "ALP-RD bit-split right_parts ptype must match part_ptype({right_bit_width})"
        );

        let dict_values = match left_ptype {
            PType::U8 => {
                let narrowed: Buffer<u8> = left_parts_dictionary
                    .iter()
                    .map(|&entry| {
                        u8::try_from(entry).vortex_expect("ALP-RD left dictionary entry fits in u8")
                    })
                    .collect();
                PrimitiveArray::new(narrowed, Validity::NonNullable).into_array()
            }
            PType::U16 => {
                PrimitiveArray::new(left_parts_dictionary, Validity::NonNullable).into_array()
            }
            other => {
                vortex_bail!("ALP-RD left width {left_bit_width} mapped to unexpected {other}")
            }
        };

        let left_dict_placeholder =
            DictArray::try_new(left_parts.clone(), dict_values.clone())?.into_array();

        let patch_validity = if dtype.is_nullable() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        // `alp_rd_encode_bit_split_parts` emits patches only on valid rows, with every value
        // `< 2^left_bit_width`. Matching `left_dict`'s nullability prevents `Patched` from
        // wrapping small kept patch values in an unserializable lazy `Cast` node.
        let narrowed_patches = left_parts_patches
            .map(|patches| {
                if left_ptype == PType::U16 && !dtype.is_nullable() {
                    Ok(patches)
                } else {
                    let values = patches
                        .values()
                        .clone()
                        .execute::<PrimitiveArray>(exec_ctx)?;
                    let array = match left_ptype {
                        PType::U8 => {
                            let narrowed: Buffer<u8> = values
                                .as_slice::<u16>()
                                .iter()
                                .map(|&val| {
                                    u8::try_from(val)
                                        .vortex_expect("ALP-RD left patch value fits in u8")
                                })
                                .collect();
                            PrimitiveArray::new(narrowed, patch_validity.clone()).into_array()
                        }
                        PType::U16 => {
                            PrimitiveArray::new(values.to_buffer::<u16>(), patch_validity.clone())
                                .into_array()
                        }
                        other => vortex_bail!(
                            "ALP-RD left width {left_bit_width} mapped to unexpected {other}"
                        ),
                    };
                    patches.map_values(|_| Ok(array))
                }
            })
            .transpose()?;

        let (patches, patch_children) = KeptPatches::new(
            self,
            0,
            &left_dict_placeholder,
            narrowed_patches,
            true,
            exec_ctx,
        )?;

        let mut keep = Vec::with_capacity(2 + patch_children.keep.len());
        keep.push(Child::new(self, 3, dict_values));
        let right_encoded = if right_parts.is_canonical() {
            keep.push(Child::new(self, 4, right_parts));
            None
        } else {
            Some(right_parts)
        };
        keep.extend(patch_children.keep);

        Ok(
            Encoded::new(patch_children.compress, keep, move |children, _| {
                let [dict_values] = children.kept()?;
                let right_part = match right_encoded {
                    Some(part) => part,
                    None => {
                        let [part] = children.kept()?;
                        part
                    }
                };
                let left_codes = with_compressed_validity(left_parts, children.validity()?)?;
                let left_dict = DictArray::try_new(left_codes, dict_values)?.into_array();
                let left_part = patches.build(children, |_| Ok(left_dict))?;
                BitSplit::try_new(
                    dtype,
                    0,
                    [left_bit_width, right_bit_width],
                    vec![left_part, right_part],
                )
                .map(IntoArray::into_array)
            })
            .with_validity(validity),
        )
    }
}

/// CUDA can fuse dense ALP-RD, but decoding sparse patch values needs a separate
/// pass over both bit-packed children and any ALP-RD exceptions before scatter.
#[derive(Debug)]
pub(crate) struct CudaALPRDScheme;

impl Scheme for CudaALPRDScheme {
    fn scheme_name(&self) -> &'static str {
        ALPRDScheme.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        ALPRDScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        ALPRDScheme.produced_encodings()
    }

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![AncestorExclusion::direct_parent(
            NullDominatedSparseScheme.id(),
            ChildSelection::One(0),
        )]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        ALPRDScheme.expected_compression_ratio(data, ctx, exec_ctx)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        ALPRDScheme.encode(data, ctx, exec_ctx)
    }
}

/// Puts `validity`, the compressed form of the validity of the bit-packed `left_parts`, in place of
/// their own.
fn with_compressed_validity(left_parts: ArrayRef, validity: Validity) -> VortexResult<ArrayRef> {
    if left_parts.slots()[BitPackedSlots::VALIDITY_CHILD].is_none() {
        // An all-valid or non-nullable validity has no bitmap, so compression leaves it as it is.
        return Ok(left_parts);
    }
    let bitmap = validity.to_array(left_parts.len());
    // SAFETY: the bitmap is a compressed form of the one it replaces, which holds the same values.
    unsafe { left_parts.with_slot(BitPackedSlots::VALIDITY_CHILD, bitmap) }
}

#[cfg(test)]
mod tests {
    use vortex_alp::ALPRD;
    use vortex_alp::ALPRDArrayExt;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::serde::SerializeOptions;
    use vortex_array::serde::SerializedArray;
    use vortex_array::session::ArraySessionExt;
    use vortex_array::validity::Validity;
    use vortex_bit_split::BitSplit;
    use vortex_bit_split::BitSplitArraySlotsExt;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::BitSplitALPRDScheme;
    use crate::schemes::float::ALPRDScheme;

    fn strict_serialize_roundtrip(
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        let ctx = ArrayContext::empty();
        let buffers = array.serialize(&ctx, session, &SerializeOptions::default())?;
        let mut bytes = ByteBufferMut::empty();
        for buf in buffers {
            bytes.extend_from_slice(buf.as_ref());
        }
        let serialized = SerializedArray::try_from(bytes.freeze())?;
        serialized.decode(
            array.dtype(),
            array.len(),
            &ReadContext::new(ctx.to_ids()),
            session,
        )
    }

    #[test]
    fn test_alprd_scheme_ignores_dirty_nulls() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_alp::initialize(&session);
        vortex_fastlanes::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let (raw, is_valid): (Vec<f64>, Vec<bool>) = (0..4096)
            .map(|row| {
                if row % 10 == 0 {
                    let prefix = (row % 16) as u64;
                    (
                        f64::from_bits((0x2000 + prefix * 0x0333) << 48 | 0x1234_5678_9abc),
                        false,
                    )
                } else {
                    (1.0 + (row % 64) as f64 * 1e-6, true)
                }
            })
            .unzip();
        let array = PrimitiveArray::new(Buffer::from(raw), Validity::from_iter(is_valid));

        let compressed = CascadingCompressor::new(vec![&ALPRDScheme])
            .compress(&array.clone().into_array(), &mut ctx)?;
        let alprd = compressed.as_opt::<ALPRD>().expect("expected ALPRD");
        assert!(alprd.left_parts_patches().is_none());
        assert_arrays_eq!(compressed, array, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_bit_split_alprd_scheme_roundtrips_with_and_without_patches() -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrays().register(Patched);
        vortex_alp::initialize(&session);
        vortex_bit_split::initialize(&session);
        vortex_fastlanes::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // Clean nullable f64 without outliers -> BitSplit(Dict, BitPacked).
        let clean = PrimitiveArray::from_option_iter(
            (0..4096usize)
                .map(|row| (row % 11 != 0).then_some(1.0_f64 + ((row % 64) as f64) * 1e-6)),
        );
        let compressed_clean = CascadingCompressor::new(vec![&BitSplitALPRDScheme])
            .compress(&clean.clone().into_array(), &mut ctx)?;
        let split_clean = compressed_clean
            .as_opt::<BitSplit>()
            .expect("expected BitSplit");
        assert!(split_clean.first_part().is::<Dict>());
        assert_arrays_eq!(compressed_clean, clean, &mut ctx);

        // Nullable f32 with >8 distinct rare outlier prefixes -> BitSplit(Patched(Dict), ...).
        let with_outliers = PrimitiveArray::from_option_iter((0..4096u32).map(|row| {
            if row % 17 == 0 {
                None
            } else if row % 199 == 0 {
                let exp = i32::try_from((row / 199) % 12).expect("mod 12 fits in i32");
                Some(10.0_f32.powi(3 * exp + 1))
            } else {
                Some(0.1_f32 + ((row % 16) as f32) * 1e-5)
            }
        }));
        let compressed_patched = CascadingCompressor::new(vec![&BitSplitALPRDScheme])
            .compress(&with_outliers.clone().into_array(), &mut ctx)?;
        let split_patched = compressed_patched
            .as_opt::<BitSplit>()
            .expect("expected BitSplit");
        assert!(split_patched.first_part().is::<Patched>());
        assert_arrays_eq!(compressed_patched, with_outliers, &mut ctx);

        // Strict recursive serialization must succeed without fallback, including nullable inputs
        // with small non-constant patches (both `f32` and `f64`).
        let small_patched_f64 = PrimitiveArray::from_option_iter((0..1024u32).map(|row| {
            if row % 13 == 0 {
                None
            } else if matches!(row, 5 | 25 | 75 | 200 | 400 | 600 | 800 | 900 | 950 | 1000) {
                Some(10.0_f64.powi(i32::try_from((row % 11) + 2).expect("small")) + 0.123_456)
            } else {
                Some(1.0_f64 + ((row % 16) as f64) * 1e-6)
            }
        }));
        let compressed_f64 = CascadingCompressor::new(vec![&BitSplitALPRDScheme])
            .compress(&small_patched_f64.clone().into_array(), &mut ctx)?;
        for (compressed, expected) in [
            (&compressed_clean, &clean),
            (&compressed_patched, &with_outliers),
            (&compressed_f64, &small_patched_f64),
        ] {
            let roundtripped = strict_serialize_roundtrip(compressed, &session)?;
            assert!(roundtripped.is::<BitSplit>());
            assert_arrays_eq!(roundtripped, expected, &mut ctx);
        }
        Ok(())
    }
}
