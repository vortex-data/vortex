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
use crate::ALPScale;
use crate::Exponents;
use crate::alp::ALPArray;
use crate::alp::ALPFloat;
use crate::alp::multiplier::ALPMultiplier;
use crate::alp::multiplier::best_multiplier;
use crate::alp::multiplier::sample_values;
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

/// Encodes using classic ALP, choosing decimal exponents if none are supplied.
pub fn alp_encode(
    parray: ArrayView<'_, Primitive>,
    exponents: Option<Exponents>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    encode(parray, Selection::Classic(exponents), ctx)
}

/// Encodes with a finite, nonzero multiplier. Values that fail to round-trip are patched.
pub fn alp_encode_multiplier(
    parray: ArrayView<'_, Primitive>,
    multiplier: f64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    encode(parray, Selection::Multiplier(multiplier), ctx)
}

/// Chooses between classic ALP and an arbitrary multiplier on a shared sample of valid rows.
/// Only the winning scale is applied to the full array.
pub fn alp_encode_adaptive(
    parray: ArrayView<'_, Primitive>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    encode(parray, Selection::Adaptive, ctx)
}

enum Selection {
    Classic(Option<Exponents>),
    Multiplier(f64),
    Adaptive,
}

fn encode(
    parray: ArrayView<'_, Primitive>,
    selection: Selection,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    let (scale, encoded, patches) = match parray.ptype() {
        PType::F32 => alp_encode_components_typed::<f32>(parray, selection, ctx)?,
        PType::F64 => alp_encode_components_typed::<f64>(parray, selection, ctx)?,
        _ => vortex_bail!("ALP can only encode f32 and f64"),
    };

    // SAFETY: The typed encoder validates the scale and constructs matching integers and patches.
    unsafe { Ok(ALP::new_with_scale_unchecked(encoded, scale, patches)) }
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

fn choose_scale<T: ALPMultiplier>(sample: &[T]) -> ALPScale {
    if sample.is_empty() {
        return ALPScale::Exponents(Exponents { e: 0, f: 0 });
    }

    let exp = find_best_exponents(sample);
    // Keep decimal ALP unless the integer span and patch cost improve by more than 5%.
    let classic_bytes = T::estimate_encoded_size_for_exponents(sample, exp);
    let budget = 0.95 * (classic_bytes * 8) as f64 / sample.len() as f64;
    match best_multiplier(sample, budget) {
        Some(m) => ALPScale::Multiplier(m.to_scale_bits()),
        None => ALPScale::Exponents(exp),
    }
}

#[derive(Clone, Copy)]
enum EncodeScale<T> {
    Exponents(Exponents),
    Multiplier(T),
}

/// Encodes nullable ALP and arbitrary multipliers, sharing null and patch handling.
#[expect(
    clippy::too_many_arguments,
    reason = "SIMD kernel passes pre-allocated output buffers directly"
)]
fn encode_chunks<T: ALPMultiplier>(
    values: &[T],
    mask: Option<BitBufferView<'_>>,
    scale: EncodeScale<T>,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
    fill_value: Option<T::ALPInt>,
) {
    dispatch!(simd_level(), simd => encode_chunks_simd(
        simd,
        values,
        mask,
        scale,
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
fn encode_chunks_simd<S: Simd, T: ALPMultiplier>(
    _: S,
    values: &[T],
    mask: Option<BitBufferView<'_>>,
    scale: EncodeScale<T>,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
    mut fill_value: Option<T::ALPInt>,
) {
    assert_eq!(encoded.len(), values.len());
    debug_assert!(mask.is_none_or(|m| m.len() == values.len()));

    let initially_had_fill = fill_value.is_some();

    for (chunk_idx, chunk_values) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
        let chunk_base = chunk_idx * ENCODE_CHUNK_SIZE;
        let chunk_len = chunk_values.len();
        chunk_offsets.push(patch_indices.len() as u64);

        let chunk_mask = mask.map(|m| m.slice(chunk_base..chunk_base + chunk_len));
        let chunk_out = &mut encoded[chunk_base..chunk_base + chunk_len];
        let mut is_exc = [0u8; ENCODE_CHUNK_SIZE];
        let flags = &mut is_exc[..chunk_len];
        let mut chunk_patch_count = 0usize;
        let lanes = chunk_out.iter_mut().zip(chunk_values).zip(flags.iter_mut());
        match scale {
            EncodeScale::Exponents(exp) => {
                for ((out, &v), flag) in lanes {
                    let enc = T::encode_single_unchecked(v, exp);
                    out.write(enc);
                    *flag = u8::from(!ALPFloat::is_eq(T::decode_single(enc, exp), v));
                    chunk_patch_count += usize::from(*flag);
                }
            }
            EncodeScale::Multiplier(m) => {
                let inverse = T::inv_multiplier(m);
                for ((out, &v), flag) in lanes {
                    let (q, ok) = T::encode_multiplier_fast(v, m, inverse);
                    out.write(q);
                    *flag = u8::from(!ok);
                    chunk_patch_count += usize::from(*flag);
                }
            }
        }

        // SAFETY: Both loops initialized every element of `chunk_out`.
        let chunk_encoded: &mut [T::ALPInt] = unsafe {
            std::slice::from_raw_parts_mut(chunk_out.as_mut_ptr().cast::<T::ALPInt>(), chunk_len)
        };
        if chunk_patch_count == 0 && chunk_mask.is_none() {
            fill_value.get_or_insert(chunk_encoded[0]);
            continue;
        }

        let mut process_word = |valid_word: u64, word_start: usize, word_len: usize| {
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

            let mut valid_failures = fail_bits & valid_word;
            // Multiplication by the reciprocal can round differently from exact division.
            if let EncodeScale::Multiplier(m) = scale {
                let mut retry = valid_failures;
                while retry != 0 {
                    let bit = retry.trailing_zeros() as usize;
                    let i = word_start + bit;
                    if let Some(q) = T::encode_multiplier(chunk_values[i], m) {
                        chunk_encoded[i] = q;
                        valid_failures &= !(1 << bit);
                    }
                    retry &= retry - 1;
                }
            }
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
        };
        if let Some(mask) = chunk_mask {
            for_each_mask_word(mask, process_word);
        } else {
            for start in (0..chunk_len).step_by(64) {
                let len = (chunk_len - start).min(64);
                process_word(low_bits_mask(len), start, len);
            }
        }
    }

    if !initially_had_fill {
        let fill = fill_value.unwrap_or_else(T::ALPInt::zero);
        for &idx in patch_indices.iter() {
            #[expect(clippy::cast_possible_truncation)]
            encoded[idx as usize].write(fill);
        }
        let Some(mask) = mask else { return };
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
    selection: Selection,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ALPScale, ArrayRef, Option<Patches>)>
where
    T: ALPMultiplier,
    T::ALPInt: NativePType,
{
    let values_slice = values.as_slice::<T>();
    let len = values_slice.len();
    let validity = values.validity()?;
    let validity_mask = validity.execute_mask(len, ctx)?;

    let mut sample = Vec::new();
    let scale = match selection {
        Selection::Classic(exponents) => {
            if let Mask::Values(mask) = &validity_mask {
                sample = sample_valid_values(values_slice, mask, ALP_SAMPLE_SIZE, ALP_SAMPLE_BLOCK);
            }
            let exp = exponents.unwrap_or_else(|| match &validity_mask {
                Mask::AllTrue(_) => find_best_exponents(values_slice),
                Mask::Values(_) => find_best_exponents(&sample),
                Mask::AllFalse(_) => Exponents { e: 0, f: 0 },
            });
            ALPScale::Exponents(exp)
        }
        Selection::Multiplier(value) => {
            ALPScale::Multiplier(T::from_f64_multiplier(value)?.to_scale_bits())
        }
        Selection::Adaptive => {
            sample = sample_values(values_slice, &validity_mask);
            choose_scale(&sample)
        }
    };

    if matches!(validity_mask, Mask::AllFalse(_)) {
        let encoded_array =
            PrimitiveArray::new(Buffer::<T::ALPInt>::zeroed(len), validity).into_array();
        return Ok((scale, encoded_array, None));
    }

    // Encode straight into a Vortex buffer, so that the encoded array owns its values rather than
    // adopting a `Vec` allocated by the encoder.
    let mut encoded = BufferMut::<T::ALPInt>::with_capacity(len);

    // Estimate capacity to be one patch per 32 values.
    let mut exceptional_positions = Vec::with_capacity(len / 32);
    let mut exceptional_values = Vec::with_capacity(len / 32);

    // There's exactly one offset per chunk.
    let mut chunk_offsets = Vec::with_capacity(len.div_ceil(ENCODE_CHUNK_SIZE));

    let output = &mut encoded.spare_capacity_mut()[..len];
    if let (ALPScale::Exponents(exp), Mask::AllTrue(_)) = (scale, &validity_mask) {
        encode_into::<T>(
            values_slice,
            Some(exp),
            output,
            &mut exceptional_positions,
            &mut exceptional_values,
            &mut chunk_offsets,
        );
    } else {
        let mask = match &validity_mask {
            Mask::Values(mask) => Some(mask.bit_buffer().into()),
            _ => None,
        };
        let scale = match scale {
            ALPScale::Exponents(exp) => EncodeScale::Exponents(exp),
            ALPScale::Multiplier(bits) => EncodeScale::Multiplier(T::from_scale_bits(bits)?),
        };
        let fill_value = sample.iter().find_map(|&v| match scale {
            EncodeScale::Exponents(exp) => T::encode_single(v, exp),
            EncodeScale::Multiplier(m) => T::encode_multiplier(v, m),
        });
        encode_chunks(
            values_slice,
            mask,
            scale,
            output,
            &mut exceptional_positions,
            &mut exceptional_values,
            &mut chunk_offsets,
            fill_value,
        );
    }
    // SAFETY: Both encoder paths initialize exactly one element per value.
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
    Ok((scale, encoded_array, patches))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::E as E_F32;
    use std::f32::consts::PI as PI_F32;
    use std::f64::consts::E;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::NativePType;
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
    fn adaptive_keeps_decimal_scale_for_a_wider_multiplier() -> VortexResult<()> {
        // The divisor 2^-10 encodes every value but costs ten more bits per integer.
        // Patching one value in sixteen costs five bits per row instead.
        let input = PrimitiveArray::from_iter((1..=256).map(|i| {
            if i % 16 == 2 {
                2.0_f64.powi(-10)
            } else {
                f64::from(i)
            }
        }));
        let mut ctx = SESSION.create_execution_ctx();
        let multiplier = crate::estimate_multiplier(input.as_view(), &mut ctx)?;
        assert_eq!(multiplier, Some(2.0_f64.powi(-10)));
        let encoded = alp_encode_adaptive(input.as_view(), &mut ctx)?;
        assert!(matches!(encoded.scale(), ALPScale::Exponents(_)));
        assert_arrays_eq!(encoded, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn adaptive_finds_a_multiplier_between_zeros() -> VortexResult<()> {
        let scale = 1.0_f64 / 53.0;
        let input = PrimitiveArray::from_iter((1..=128).flat_map(|i| [0.0, f64::from(i) * scale]));
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = alp_encode_adaptive(input.as_view(), &mut ctx)?;
        assert_eq!(encoded.scale(), ALPScale::Multiplier(scale.to_bits()));
        assert!(encoded.patches().is_none());
        assert_arrays_eq!(encoded, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn adaptive_multiplier_with_nulls_and_outliers() -> VortexResult<()> {
        let input = PrimitiveArray::from_option_iter((0..4097).map(|i| match i % 97 {
            0 => None,
            1 => Some(f64::INFINITY),
            2 => Some(-0.0),
            _ => Some(f64::from(i) * (1.0 / 53.0)),
        }));
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = alp_encode_adaptive(input.as_view(), &mut ctx)?;
        assert!(matches!(encoded.scale(), ALPScale::Multiplier(_)));
        assert_arrays_eq!(encoded, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_compress() {
        let array = PrimitiveArray::new(buffer![1.234f32; 1025], Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        assert!(encoded.patches().is_none());
        let expected_encoded = PrimitiveArray::from_iter(vec![1234i32; 1025]);
        assert_arrays_eq!(
            encoded.encoded(),
            expected_encoded,
            &mut SESSION.create_execution_ctx()
        );
        assert_eq!(encoded.exponents(), Exponents { e: 9, f: 6 });

        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_nullable_compress() {
        let array = PrimitiveArray::from_option_iter([None, Some(1.234f32), None]);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        assert!(encoded.patches().is_none());
        let expected_encoded = PrimitiveArray::from_option_iter([None, Some(1234i32), None]);
        assert_arrays_eq!(
            encoded.encoded(),
            expected_encoded,
            &mut SESSION.create_execution_ctx()
        );
        assert_eq!(encoded.exponents(), Exponents { e: 9, f: 6 });

        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        let expected = PrimitiveArray::from_option_iter(vec![None, Some(1.234f32), None]);
        assert_arrays_eq!(decoded, expected, &mut SESSION.create_execution_ctx());
    }

    #[test]
    #[expect(clippy::approx_constant)] // Clippy objects to 2.718, an approximation of e, the base of the natural logarithm.
    fn test_patched_compress() {
        let values = buffer![1.234f64, 2.718, PI, 4.0];
        let array = PrimitiveArray::new(values.clone(), Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        assert!(encoded.patches().is_some());
        let expected_encoded = PrimitiveArray::from_iter(vec![1234i64, 2718, 1234, 4000]);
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
        let expected_decoded = PrimitiveArray::new(values, Validity::NonNullable);
        assert_arrays_eq!(
            decoded,
            expected_decoded,
            &mut SESSION.create_execution_ctx()
        );
    }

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
    #[expect(clippy::approx_constant)] // ALP doesn't like E
    fn test_nullable_patched_scalar_at() {
        let array = PrimitiveArray::from_option_iter([
            Some(1.234f64),
            Some(2.718),
            Some(PI),
            Some(4.0),
            None,
        ]);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        assert!(encoded.patches().is_some());

        assert_eq!(encoded.exponents(), Exponents { e: 16, f: 13 });

        assert_arrays_eq!(encoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn roundtrips_close_fractional() {
        let original = PrimitiveArray::from_iter([195.26274f32, 195.27837, -48.815685]);
        let alp_arr = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();
        assert_arrays_eq!(alp_arr, original, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn roundtrips_all_null() {
        let mut ctx = SESSION.create_execution_ctx();
        let original =
            PrimitiveArray::new(buffer![195.26274f64, PI, -48.815685], Validity::AllInvalid);
        let alp_arr = alp_encode(original.as_view(), None, &mut ctx).unwrap();

        assert_arrays_eq!(alp_arr, original, &mut ctx);
    }

    #[test]
    fn non_finite_numbers() {
        let mut ctx = SESSION.create_execution_ctx();
        let original = PrimitiveArray::new(
            buffer![0.0f32, -0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
            Validity::NonNullable,
        );
        let encoded = alp_encode(original.as_view(), None, &mut ctx).unwrap();
        let decoded = encoded
            .as_array()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        for idx in 0..original.len() {
            let decoded_val = decoded.as_slice::<f32>()[idx];
            let original_val = original.as_slice::<f32>()[idx];
            assert!(
                NativePType::is_eq(decoded_val, original_val),
                "Expected {original_val} but got {decoded_val}"
            );
        }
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
        // Create 1024 elements, encode, slice to first 512, then decode
        let values = vec![1.234f32; 1024];
        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();

        let sliced_alp = encoded.slice(512..1024).unwrap();

        let expected_slice = original.slice(512..1024).unwrap();
        assert_arrays_eq!(
            sliced_alp,
            expected_slice,
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_slice_half_chunk_f64_roundtrip() {
        let values = vec![5.678f64; 1024];
        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();

        let sliced_alp = encoded.slice(512..1024).unwrap();

        let expected_slice = original.slice(512..1024).unwrap();
        assert_arrays_eq!(
            sliced_alp,
            expected_slice,
            &mut SESSION.create_execution_ctx()
        );
    }

    #[test]
    fn test_slice_half_chunk_with_patches_roundtrip() {
        let mut values = vec![1.0f64; 1024];
        values[100] = PI;
        values[200] = E;
        values[600] = 42.42;

        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();

        let sliced_alp = encoded.slice(512..1024).unwrap();

        let expected_slice = original.slice(512..1024).unwrap();
        assert_arrays_eq!(
            sliced_alp,
            expected_slice,
            &mut SESSION.create_execution_ctx()
        );
        assert!(encoded.patches().is_some());
    }

    #[test]
    fn test_slice_across_chunks_with_patches_roundtrip() {
        let mut values = vec![1.0f64; 2048];
        values[100] = PI;
        values[200] = E;
        values[600] = 42.42;
        values[800] = 42.42;
        values[1000] = 42.42;
        values[1023] = 42.42;

        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();

        let sliced_alp = encoded.slice(1023..1025).unwrap();

        let expected_slice = original.slice(1023..1025).unwrap();
        assert_arrays_eq!(
            sliced_alp,
            expected_slice,
            &mut SESSION.create_execution_ctx()
        );
        assert!(encoded.patches().is_some());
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

    #[test]
    fn test_large_f32_array_uniform_values() {
        let size = 10_000;
        let array = PrimitiveArray::new(buffer![42.125f32; size], Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();

        assert!(encoded.patches().is_none());
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_large_f64_array_uniform_values() {
        let size = 50_000;
        let array = PrimitiveArray::new(buffer![123.456789f64; size], Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();

        assert!(encoded.patches().is_none());
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_large_f32_array_with_patches() {
        let size = 5_000;
        let mut values = vec![1.5f32; size];
        values[100] = PI_F32;
        values[1500] = E_F32;
        values[3000] = f32::NEG_INFINITY;
        values[4500] = f32::INFINITY;

        let array = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();

        assert!(encoded.patches().is_some());
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();
        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_large_f64_array_with_patches() {
        let size = 8_000;
        let mut values = vec![2.2184f64; size];
        values[0] = PI;
        values[1000] = E;
        values[2000] = f64::NAN;
        values[3000] = f64::INFINITY;
        values[4000] = f64::NEG_INFINITY;
        values[5000] = 0.0;
        values[6000] = -0.0;
        values[7000] = 999.999999999;

        let array = PrimitiveArray::new(Buffer::from(values.clone()), Validity::NonNullable);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();

        assert!(encoded.patches().is_some());
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        for idx in 0..size {
            let decoded_val = decoded.as_slice::<f64>()[idx];
            let original_val = values[idx];
            assert!(
                NativePType::is_eq(decoded_val, original_val),
                "At index {idx}: Expected {original_val} but got {decoded_val}"
            );
        }
    }

    #[test]
    fn test_large_nullable_array() {
        let size = 12_000;
        let values: Vec<Option<f32>> = (0..size)
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some((i as f32) * 0.1)
                }
            })
            .collect();

        let array = PrimitiveArray::from_option_iter(values);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_large_mixed_validity_with_patches() {
        let size = 6_000;
        let mut values = vec![10.125f64; size];

        values[500] = PI;
        values[1500] = E;
        values[2500] = f64::INFINITY;
        values[3500] = f64::NEG_INFINITY;
        values[4500] = f64::NAN;

        let validity = Validity::from_iter((0..size).map(|i| !matches!(i, 500 | 2500)));

        let array = PrimitiveArray::new(Buffer::from(values), validity);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();
        let decoded = encoded
            .into_array()
            .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
            .unwrap();

        assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());
    }

    /// Regression test for patch_chunk index-out-of-bounds when slicing a multi-chunk
    /// ALP array mid-chunk with patches in the trailing chunk.
    ///
    /// The bug: chunk_offsets are sliced at chunk granularity (1024-row boundaries)
    /// but patches indices/values are sliced at element granularity. When a slice ends
    /// mid-chunk, patches_end_idx could exceed patches_indices.len(), causing OOB panic
    /// during decompression.
    #[test]
    fn test_slice_mid_chunk_with_patches_in_trailing_chunk() {
        // 3 chunks (3072 elements), patches scattered across all chunks.
        let mut values = vec![1.0f64; 3072];
        // Chunk 0 patches (indices 0..1024)
        values[100] = PI;
        values[500] = E;
        // Chunk 1 patches (indices 1024..2048)
        values[1100] = PI;
        values[1500] = E;
        values[1900] = PI;
        // Chunk 2 patches (indices 2048..3072)
        values[2100] = PI;
        values[2500] = E;
        values[2900] = PI;

        let original = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);
        let encoded = alp_encode(
            original.as_view(),
            None,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap();
        assert!(encoded.patches().is_some());

        // Slice ending mid-chunk-2 (element 2500 is inside chunk 2 = 2048..3072).
        // This creates a mismatch: chunk_offsets includes the full chunk 2 offset,
        // but patches_indices only includes patches up to element 2500.
        let sliced_alp = encoded.slice(0..2500).unwrap();
        let expected = original.slice(0..2500).unwrap();
        assert_arrays_eq!(sliced_alp, expected, &mut SESSION.create_execution_ctx());

        // Also test slicing that starts mid-chunk (both start and end mid-chunk).
        let sliced_alp = encoded.slice(500..2500).unwrap();
        let expected = original.slice(500..2500).unwrap();
        assert_arrays_eq!(sliced_alp, expected, &mut SESSION.create_execution_ctx());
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
        T: ALPMultiplier,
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
