// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use ::alp::ENCODE_CHUNK_SIZE;
use fearless_simd::Simd;
use fearless_simd::dispatch;
use fearless_simd_macros::simd;
use num_traits::Zero;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::patches::Patches;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferView;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::simd_level;
use vortex_compute::lane_kernels::for_each_mask_word;
use vortex_compute::lane_kernels::low_bits_mask;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;

use crate::ALP;
use crate::Exponents;
use crate::alp::ALPArray;
use crate::alp::ALPFloat;
use crate::sample_valid_values;

/// Matches the `alp` crate's exponent search sample budget and run length.
const ALP_SAMPLE_SIZE: usize = 64;
const ALP_SAMPLE_BLOCK: usize = 8;

#[macro_export]
macro_rules! match_each_alp_float_ptype {
    ($self:expr, | $enc:ident | $body:block) => {{
        use vortex_array::dtype::PType;
        use vortex_error::vortex_panic;
        let ptype = $self;
        match ptype {
            PType::F32 => {
                type $enc = f32;
                $body
            }
            PType::F64 => {
                type $enc = f64;
                $body
            }
            _ => vortex_panic!("ALP can only encode f32 and f64, got {}", ptype),
        }
    }};
}

pub fn alp_encode(
    parray: ArrayView<'_, Primitive>,
    exponents: Option<Exponents>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    let (exponents, encoded, patches) = match parray.ptype() {
        PType::F32 => alp_encode_components_typed::<f32>(parray, exponents, ctx)?,
        PType::F64 => alp_encode_components_typed::<f64>(parray, exponents, ctx)?,
        _ => vortex_bail!("ALP can only encode f32 and f64"),
    };

    // SAFETY: alp_encode_components_typed must return well-formed components
    unsafe { Ok(ALP::new_unchecked(encoded, exponents, patches)) }
}

/// Runs the `alp` encoder compiled for the best SIMD level the CPU supports.
fn encode_into<T: ALPFloat>(
    values: &[T],
    exponents: Option<Exponents>,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
) -> Exponents {
    dispatch!(simd_level(), simd => encode_into_simd(
        simd,
        values,
        exponents,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
    ))
}

/// The `alp` encoder is generic, so it is instantiated in this crate; whatever of it LLVM inlines
/// here is compiled with the target features of `S`.
#[simd]
fn encode_into_simd<S: Simd, T: ALPFloat>(
    _: S,
    values: &[T],
    exponents: Option<Exponents>,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
) -> Exponents {
    ::alp::encode_into(
        values,
        exponents,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
    )
}

/// Finds the best ALP exponents for a sample, compiled for the best SIMD level the CPU supports.
fn find_best_exponents<T: ALPFloat>(values: &[T]) -> Exponents {
    dispatch!(simd_level(), simd => find_best_exponents_simd(simd, values))
}

#[simd]
fn find_best_exponents_simd<S: Simd, T: ALPFloat>(_: S, values: &[T]) -> Exponents {
    ::alp::find_best_exponents(values)
}

/// Encodes `values` directly with a validity mask, skipping exception emission on null lanes and
/// writing `fill_value` into null and patched slots without copying the input buffer.
#[expect(
    clippy::too_many_arguments,
    reason = "SIMD kernel passes pre-allocated output buffers directly"
)]
fn encode_masked_into<T: ALPFloat>(
    values: &[T],
    mask: BitBufferView<'_>,
    exp: Exponents,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
    fill_value: Option<T::ALPInt>,
) {
    dispatch!(simd_level(), simd => encode_masked_into_simd(
        simd,
        values,
        mask,
        exp,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
        fill_value,
    ));
}

#[simd]
#[expect(
    clippy::too_many_arguments,
    reason = "SIMD kernel passes pre-allocated output buffers directly"
)]
fn encode_masked_into_simd<S: Simd, T: ALPFloat>(
    _: S,
    values: &[T],
    mask: BitBufferView<'_>,
    exp: Exponents,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
    mut fill_value: Option<T::ALPInt>,
) {
    assert_eq!(encoded.len(), values.len());
    assert_eq!(mask.len(), values.len());

    let initially_had_fill = fill_value.is_some();

    for (chunk_idx, chunk_values) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
        let chunk_base = chunk_idx * ENCODE_CHUNK_SIZE;
        let chunk_len = chunk_values.len();
        chunk_offsets.push(patch_indices.len() as u64);

        let chunk_mask = mask.slice(chunk_base..chunk_base + chunk_len);
        let chunk_out = &mut encoded[chunk_base..chunk_base + chunk_len];

        // Pass 1: encode the whole 1024-element chunk branchlessly so LLVM vectorizes it the same
        // way as the non-nullable `alp::encode_into` loop.
        let mut chunk_patch_count = 0usize;
        for (out, &v) in chunk_out.iter_mut().zip(chunk_values) {
            let enc = T::encode_single_unchecked(v, exp);
            let dec = T::decode_single(enc, exp);
            chunk_patch_count += usize::from(!dec.is_eq(v));
            out.write(enc);
        }

        // SAFETY: Pass 1 initialized every element of `chunk_out`.
        let chunk_encoded: &mut [T::ALPInt] = unsafe {
            std::slice::from_raw_parts_mut(chunk_out.as_mut_ptr().cast::<T::ALPInt>(), chunk_len)
        };

        if chunk_patch_count == 0 {
            for_each_mask_word(chunk_mask, |valid_word, word_start, word_len| {
                if fill_value.is_none() && valid_word != 0 {
                    let ok_idx = word_start + valid_word.trailing_zeros() as usize;
                    fill_value = Some(chunk_encoded[ok_idx]);
                }
                if let Some(fill) = fill_value {
                    let mut nulls = !valid_word & low_bits_mask(word_len);
                    while nulls != 0 {
                        let bit = nulls.trailing_zeros() as usize;
                        chunk_encoded[word_start + bit] = fill;
                        nulls &= nulls - 1;
                    }
                }
            });
            continue;
        }

        // Pass 2: compute per-lane exception flags in a separate branchless SIMD loop, then mask
        // against the validity words so null lanes never emit patches.
        let mut is_exc = [0u8; ENCODE_CHUNK_SIZE];
        for ((&enc, &v), flag) in chunk_encoded.iter().zip(chunk_values).zip(&mut is_exc) {
            *flag = u8::from(!T::decode_single(enc, exp).is_eq(v));
        }

        for_each_mask_word(chunk_mask, |valid_word, word_start, word_len| {
            let mut fail_bits = 0u64;
            let word_flags = &is_exc[word_start..word_start + word_len];
            let (blocks, rem) = word_flags.as_chunks::<8>();
            for (block_idx, &bytes) in blocks.iter().enumerate() {
                let mut flags = u64::from_le_bytes(bytes);
                while flags != 0 {
                    let lane = block_idx * 8 + flags.trailing_zeros() as usize / 8;
                    fail_bits |= 1u64 << lane;
                    flags &= flags - 1;
                }
            }
            let rem_base = blocks.len() * 8;
            for (offset, &flag) in rem.iter().enumerate() {
                fail_bits |= u64::from(flag) << (rem_base + offset);
            }

            let valid_failures = fail_bits & valid_word;
            if fill_value.is_none() {
                let valid_successes = valid_word & !valid_failures;
                if valid_successes != 0 {
                    let ok_idx = word_start + valid_successes.trailing_zeros() as usize;
                    fill_value = Some(chunk_encoded[ok_idx]);
                }
            }

            let mut failures = valid_failures;
            while failures != 0 {
                let bit = failures.trailing_zeros() as usize;
                let local_idx = word_start + bit;
                patch_indices.push((chunk_base + local_idx) as u64);
                patch_values.push(chunk_values[local_idx]);
                failures &= failures - 1;
            }

            if let Some(fill) = fill_value {
                let mut to_fill = (!valid_word & low_bits_mask(word_len)) | valid_failures;
                while to_fill != 0 {
                    let bit = to_fill.trailing_zeros() as usize;
                    chunk_encoded[word_start + bit] = fill;
                    to_fill &= to_fill - 1;
                }
            }
        });
    }

    if !initially_had_fill {
        let fill = fill_value.unwrap_or_else(T::ALPInt::zero);
        for &idx in patch_indices.iter() {
            #[expect(clippy::cast_possible_truncation)]
            encoded[idx as usize].write(fill);
        }
        for_each_mask_word(mask, |valid_word, word_start, word_len| {
            let mut nulls = !valid_word & low_bits_mask(word_len);
            while nulls != 0 {
                let bit = nulls.trailing_zeros() as usize;
                // SAFETY: `word_start + bit < encoded.len()`.
                unsafe { encoded.get_unchecked_mut(word_start + bit).write(fill) };
                nulls &= nulls - 1;
            }
        });
    }
}

fn alp_encode_components_typed<T>(
    values: ArrayView<'_, Primitive>,
    exponents: Option<Exponents>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(Exponents, ArrayRef, Option<Patches>)>
where
    T: ALPFloat + NativePType,
    T::ALPInt: NativePType,
{
    let values_slice = values.as_slice::<T>();
    let len = values_slice.len();
    let validity = values.validity()?;
    let validity_mask = validity.execute_mask(len, ctx)?;

    if matches!(validity_mask, Mask::AllFalse(_)) {
        let exponents = exponents.unwrap_or(Exponents { e: 0, f: 0 });
        let encoded_array =
            PrimitiveArray::new(Buffer::<T::ALPInt>::zeroed(len), validity).into_array();
        return Ok((exponents, encoded_array, None));
    }

    // Encode straight into a Vortex buffer, so that the encoded array owns its values rather than
    // adopting a `Vec` allocated by the encoder.
    let mut encoded = BufferMut::<T::ALPInt>::with_capacity(len);

    // Estimate capacity to be one patch per 32 values.
    let mut exceptional_positions = Vec::with_capacity(len / 32);
    let mut exceptional_values = Vec::with_capacity(len / 32);

    // There's exactly one offset per chunk.
    let mut chunk_offsets = Vec::with_capacity(len.div_ceil(ENCODE_CHUNK_SIZE));

    let exponents = match validity_mask {
        Mask::AllFalse(_) => unreachable!("handled above"),
        Mask::AllTrue(_) => encode_into::<T>(
            values_slice,
            exponents,
            &mut encoded.spare_capacity_mut()[..len],
            &mut exceptional_positions,
            &mut exceptional_values,
            &mut chunk_offsets,
        ),
        Mask::Values(mask_values) => {
            // Sample only valid values so dirty garbage bits in null slots cannot corrupt exponent
            // selection, then encode directly with the validity mask so null indices never emit
            // patches or widen the encoded integer range.
            let sample = sample_valid_values(
                values_slice,
                &mask_values,
                ALP_SAMPLE_SIZE,
                ALP_SAMPLE_BLOCK,
            );
            let exp = exponents.unwrap_or_else(|| find_best_exponents::<T>(&sample));
            let fill_value = sample
                .iter()
                .copied()
                .find_map(|value| T::encode_single(value, exp));

            encode_masked_into::<T>(
                values_slice,
                mask_values.bit_buffer().into(),
                exp,
                &mut encoded.spare_capacity_mut()[..len],
                &mut exceptional_positions,
                &mut exceptional_values,
                &mut chunk_offsets,
                fill_value,
            );
            exp
        }
    };
    // SAFETY: `encode_into` initializes exactly one element per value.
    unsafe { encoded.set_len(len) };

    let encoded_array = PrimitiveArray::new(encoded.freeze(), validity).into_array();

    let patches = if exceptional_positions.is_empty() {
        None
    } else {
        let patches_validity = if values.dtype().is_nullable() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        let patch_values =
            PrimitiveArray::new(Buffer::from(exceptional_values), patches_validity).into_array();

        Some(Patches::new(
            len,
            0,
            Buffer::from(exceptional_positions).into_array(),
            patch_values,
            Some(Buffer::from(chunk_offsets).into_array()),
            ctx,
        )?)
    };
    Ok((exponents, encoded_array, patches))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI as PI_F32;
    use std::f64::consts::E;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::alp::array::ALPArrayExt;
    use crate::alp::array::ALPArraySlotsExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    #[expect(clippy::approx_constant)] // Clippy objects to 2.718, an approximation of e, the base of the natural logarithm.
    fn test_compress_ignores_invalid_exceptional_values() {
        let values = buffer![1.234f64, 2.718, PI, 4.0];
        let array = PrimitiveArray::new(values, Validity::from_iter([true, true, false, true]));
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        assert!(encoded.patches().is_none());
        let expected_encoded =
            PrimitiveArray::from_option_iter(buffer![Some(1234i64), Some(2718), None, Some(4000)]);
        assert_arrays_eq!(
            encoded.encoded(),
            expected_encoded,
            &mut SESSION.create_execution_ctx()
        );
        assert_eq!(encoded.exponents(), Exponents { e: 16, f: 13 });

        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_chunk_offsets() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values = vec![1.0f64; 3072];

        values[1023] = PI;
        values[1024] = E;
        values[1025] = PI;

        let array = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(array.as_view(), None, &mut ctx).unwrap();
        let patches = encoded.patches().unwrap();

        let chunk_offsets = patches.chunk_offsets().clone().unwrap();
        let expected_offsets = PrimitiveArray::from_iter(vec![0u64, 1, 3]);
        assert_arrays_eq!(chunk_offsets, expected_offsets, &mut ctx);

        let patch_indices = patches.indices().clone();
        let expected_indices = PrimitiveArray::from_iter(vec![1023u64, 1024, 1025]);
        assert_arrays_eq!(patch_indices, expected_indices, &mut ctx);

        let patch_values = patches.values().clone();
        let expected_values = PrimitiveArray::from_iter(vec![PI, E, PI]);
        assert_arrays_eq!(patch_values, expected_values, &mut ctx);
    }

    #[test]
    fn test_chunk_offsets_no_patches_in_middle() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values = vec![1.0f64; 3072];
        values[0] = PI;
        values[2048] = E;

        let array = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(array.as_view(), None, &mut ctx).unwrap();
        let patches = encoded.patches().unwrap();

        let chunk_offsets = patches.chunk_offsets().clone().unwrap();
        let expected_offsets = PrimitiveArray::from_iter(vec![0u64, 1, 1]);
        assert_arrays_eq!(chunk_offsets, expected_offsets, &mut ctx);

        let patch_indices = patches.indices().clone();
        let expected_indices = PrimitiveArray::from_iter(vec![0u64, 2048]);
        assert_arrays_eq!(patch_indices, expected_indices, &mut ctx);

        let patch_values = patches.values().clone();
        let expected_values = PrimitiveArray::from_iter(vec![PI, E]);
        assert_arrays_eq!(patch_values, expected_values, &mut ctx);
    }

    #[test]
    fn test_chunk_offsets_trailing_empty_chunks() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values = vec![1.0f64; 3072];
        values[0] = PI;

        let array = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(array.as_view(), None, &mut ctx).unwrap();
        let patches = encoded.patches().unwrap();

        let chunk_offsets = patches.chunk_offsets().clone().unwrap();
        let expected_offsets = PrimitiveArray::from_iter(vec![0u64, 1, 1]);
        assert_arrays_eq!(chunk_offsets, expected_offsets, &mut ctx);

        let patch_indices = patches.indices().clone();
        let expected_indices = PrimitiveArray::from_iter(vec![0u64]);
        assert_arrays_eq!(patch_indices, expected_indices, &mut ctx);

        let patch_values = patches.values().clone();
        let expected_values = PrimitiveArray::from_iter(vec![PI]);
        assert_arrays_eq!(patch_values, expected_values, &mut ctx);
    }

    #[test]
    fn test_chunk_offsets_single_chunk() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values = vec![1.0f64; 512];
        values[0] = PI;
        values[100] = E;

        let array = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(array.as_view(), None, &mut ctx).unwrap();
        let patches = encoded.patches().unwrap();

        let chunk_offsets = patches.chunk_offsets().clone().unwrap();
        let expected_offsets = PrimitiveArray::from_iter(vec![0u64]);
        assert_arrays_eq!(chunk_offsets, expected_offsets, &mut ctx);

        let patch_indices = patches.indices().clone();
        let expected_indices = PrimitiveArray::from_iter(vec![0u64, 100]);
        assert_arrays_eq!(patch_indices, expected_indices, &mut ctx);

        let patch_values = patches.values().clone();
        let expected_values = PrimitiveArray::from_iter(vec![PI, E]);
        assert_arrays_eq!(patch_values, expected_values, &mut ctx);
    }

    /// Regression test for patch_chunk index-out-of-bounds when slicing a multi-chunk
    /// ALP array mid-chunk with patches in the trailing chunk.
    #[test]
    fn test_slice_mid_chunk_with_patches_in_trailing_chunk() {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values = vec![1.0f64; 3072];
        values[100] = PI;
        values[500] = E;
        values[1100] = PI;
        values[1500] = E;
        values[1900] = PI;
        values[2100] = PI;
        values[2500] = E;
        values[2900] = PI;

        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(original.as_view(), None, &mut ctx).unwrap();
        assert!(encoded.patches().is_some());

        for range in [0..2500, 500..2500, 1023..1025] {
            assert_arrays_eq!(
                encoded.slice(range.clone()).unwrap(),
                original.slice(range).unwrap(),
                &mut ctx
            );
        }
    }

    #[test]
    fn test_chunk_offsets_nullable_sliced() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let offset = 3;
        let len = 3072;
        let mut values = vec![1.0f64; offset + len];
        let mut valid = vec![true; offset + len];

        // Valid exceptions across chunk boundaries after slicing off the first 3 rows.
        values[offset + 1023] = PI;
        values[offset + 1024] = E;
        values[offset + 2050] = PI;

        // Dirty null payloads in every chunk must produce no patches and leave chunk offsets clean.
        for null_idx in [
            offset,
            offset + 500,
            offset + 1022,
            offset + 1500,
            offset + 2048,
        ] {
            valid[null_idx] = false;
            values[null_idx] = f64::NAN;
        }

        let full = PrimitiveArray::new(Buffer::from(values), Validity::from_iter(valid));
        let sliced = full.slice(offset..offset + len)?;
        let sliced_prim = sliced.execute::<PrimitiveArray>(&mut ctx)?;
        let encoded = alp_encode(sliced_prim.as_view(), None, &mut ctx)?;

        assert_arrays_eq!(encoded, sliced_prim, &mut ctx);

        let patches = encoded
            .patches()
            .expect("expected patches for valid exceptions");
        let chunk_offsets = patches
            .chunk_offsets()
            .clone()
            .expect("expected chunk offsets");
        let expected_offsets = PrimitiveArray::from_iter(vec![0u64, 1, 2]);
        assert_arrays_eq!(chunk_offsets, expected_offsets, &mut ctx);

        let patch_indices = patches.indices().clone();
        let expected_indices = PrimitiveArray::from_iter(vec![1023u64, 1024, 2050]);
        assert_arrays_eq!(patch_indices, expected_indices, &mut ctx);

        let patch_values = patches.values().clone();
        let expected_values =
            PrimitiveArray::new(Buffer::from(vec![PI, E, PI]), Validity::AllValid);
        assert_arrays_eq!(patch_values, expected_values, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_slice_half_chunk_f32_roundtrip() {
        let mut ctx = SESSION.create_execution_ctx();
        let values = vec![1.234f32; 1024];
        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(original.as_view(), None, &mut ctx).unwrap();

        let sliced_alp = encoded.slice(512..1024).unwrap();
        let expected_slice = original.slice(512..1024).unwrap();
        assert_arrays_eq!(sliced_alp, expected_slice, &mut ctx);
    }

    #[test]
    fn test_slice_half_chunk_nullable_roundtrip() {
        let mut ctx = SESSION.create_execution_ctx();
        let values = (0..1024)
            .map(|i| if i % 3 == 0 { None } else { Some(2.5f32) })
            .collect::<Vec<_>>();

        let original = PrimitiveArray::from_option_iter(values);
        let encoded = alp_encode(original.as_view(), None, &mut ctx).unwrap();

        let sliced_alp = encoded.slice(512..1024).unwrap();
        let expected_slice = original.slice(512..1024).unwrap();
        assert_arrays_eq!(sliced_alp, expected_slice, &mut ctx);
    }

    #[rstest]
    #[case::f32(
        &[1.25_f32, 2.50, 3.75, 4.00],
        crate::dirty_null_values_f32(),
        PI_F32,
        f32::INFINITY,
    )]
    #[case::f64(
        &[1.25_f64, 2.50, 3.75, 4.00],
        crate::dirty_null_values_f64(),
        PI,
        f64::INFINITY,
    )]
    fn test_dirty_nulls_alp<T>(
        #[case] clean_values: &[T],
        #[case] dirty_values: Vec<T>,
        #[case] valid_exception: T,
        #[case] unencodable: T,
    ) -> VortexResult<()>
    where
        T: ALPFloat + NativePType,
    {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 4096;
        let mut raw = Vec::with_capacity(len);
        let mut valid_only = Vec::with_capacity(len);
        let mut is_valid = Vec::with_capacity(len);

        for row in 0..len {
            if row < 16 || row % 10 == 0 {
                raw.push(dirty_values[row % dirty_values.len()]);
                is_valid.push(false);
            } else {
                let value = clean_values[row % clean_values.len()];
                raw.push(value);
                valid_only.push(value);
                is_valid.push(true);
            }
        }

        let array = PrimitiveArray::new(Buffer::from(raw), Validity::from_iter(is_valid));
        let clean = PrimitiveArray::new(Buffer::from(valid_only), Validity::NonNullable);
        let encoded = alp_encode(array.as_view(), None, &mut ctx)?;
        assert_eq!(
            encoded.exponents(),
            alp_encode(clean.as_view(), None, &mut ctx)?.exponents()
        );
        assert!(encoded.patches().is_none());
        assert_arrays_eq!(encoded, array, &mut ctx);

        // Mix valid exceptions with dirty nulls: only valid exceptions produce patches.
        let mut expected_patches = 0usize;
        let (mixed_raw, mixed_valid): (Vec<T>, Vec<bool>) = (0..2048)
            .map(|row| {
                if row % 5 == 0 {
                    (dirty_values[row % dirty_values.len()], false)
                } else if row % 17 == 0 {
                    expected_patches += 1;
                    (valid_exception, true)
                } else {
                    (clean_values[row % clean_values.len()], true)
                }
            })
            .unzip();
        let mixed = PrimitiveArray::new(Buffer::from(mixed_raw), Validity::from_iter(mixed_valid));
        let mixed_encoded = alp_encode(mixed.as_view(), None, &mut ctx)?;
        assert_eq!(
            mixed_encoded.patches().unwrap().num_patches(),
            expected_patches
        );
        assert_arrays_eq!(mixed_encoded, mixed, &mut ctx);

        // Edge cases: all-null, single valid, and all-valid-exceptions with dirty nulls.
        let dirty_buf: Vec<T> = (0..1024)
            .map(|row| dirty_values[row % dirty_values.len()])
            .collect();
        let all_null = PrimitiveArray::new(Buffer::from(dirty_buf.clone()), Validity::AllInvalid);
        let all_null_enc = alp_encode(all_null.as_view(), None, &mut ctx)?;
        assert!(all_null_enc.patches().is_none());
        assert_arrays_eq!(all_null_enc, all_null, &mut ctx);

        let mut one_raw = dirty_buf;
        let mut one_mask = vec![false; 1024];
        one_raw[777] = clean_values[0];
        one_mask[777] = true;
        let one_valid = PrimitiveArray::new(Buffer::from(one_raw), Validity::from_iter(one_mask));
        let one_enc = alp_encode(one_valid.as_view(), None, &mut ctx)?;
        assert!(one_enc.patches().is_none());
        assert_arrays_eq!(one_enc, one_valid, &mut ctx);

        let (exc_raw, exc_valid): (Vec<T>, Vec<bool>) = (0..256)
            .map(|row| {
                if row % 4 == 0 {
                    (unencodable, true)
                } else {
                    (dirty_values[row % dirty_values.len()], false)
                }
            })
            .unzip();
        let all_exc = PrimitiveArray::new(Buffer::from(exc_raw), Validity::from_iter(exc_valid));
        let all_exc_enc = alp_encode(all_exc.as_view(), None, &mut ctx)?;
        assert_eq!(all_exc_enc.patches().unwrap().num_patches(), 64);
        assert_arrays_eq!(all_exc_enc, all_exc, &mut ctx);

        Ok(())
    }
}
