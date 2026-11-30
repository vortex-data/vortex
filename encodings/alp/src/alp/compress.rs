// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use ::alp::ENCODE_CHUNK_SIZE;
use fearless_simd::Level;
use fearless_simd::Simd;
use fearless_simd::dispatch;
use fearless_simd_macros::simd;
use itertools::Itertools;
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
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;

use crate::ALP;
use crate::Exponents;
use crate::alp::ALPArray;
use crate::alp::ALPFloat;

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
    dispatch!(Level::new(), simd => encode_into_simd(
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

#[expect(
    clippy::cast_possible_truncation,
    reason = "u64 index cast to usize is safe for reasonable array sizes"
)]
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

    // Encode straight into a Vortex buffer, so that the encoded array owns its values rather than
    // adopting a `Vec` allocated by the encoder.
    let mut encoded = BufferMut::<T::ALPInt>::with_capacity(values_slice.len());

    // Estimate capacity to be one patch per 32 values.
    let mut exceptional_positions = Vec::with_capacity(values_slice.len() / 32);
    let mut exceptional_values = Vec::with_capacity(values_slice.len() / 32);

    // There's exactly one offset per chunk.
    let mut chunk_offsets = Vec::with_capacity(values_slice.len().div_ceil(ENCODE_CHUNK_SIZE));
    let exponents = encode_into::<T>(
        values_slice,
        exponents,
        &mut encoded.spare_capacity_mut()[..values_slice.len()],
        &mut exceptional_positions,
        &mut exceptional_values,
        &mut chunk_offsets,
    );
    // SAFETY: `encode_into` initializes exactly one element per value.
    unsafe { encoded.set_len(values_slice.len()) };

    let encoded_array = PrimitiveArray::new(encoded.freeze(), values.validity()?).into_array();

    let validity = values
        .array()
        .validity()?
        .execute_mask(values.array().len(), ctx)?;
    // exceptional_positions may contain exceptions at invalid positions (which contain garbage
    // data). We remove null exceptions in order to keep the Patches small.
    let (valid_exceptional_positions, valid_exceptional_values): (Vec<u64>, Vec<T>) = match validity
    {
        Mask::AllTrue(_) => (exceptional_positions, exceptional_values),
        Mask::AllFalse(_) => {
            // no valid positions, ergo nothing worth patching
            (Vec::new(), Vec::new())
        }
        Mask::Values(is_valid) => exceptional_positions
            .into_iter()
            .zip_eq(exceptional_values)
            .filter(|(index, _)| {
                let is_valid = is_valid.value(*index as usize);
                if !is_valid {
                    let patch_chunk = *index as usize / ENCODE_CHUNK_SIZE;
                    for chunk_idx in (patch_chunk + 1)..chunk_offsets.len() {
                        chunk_offsets[chunk_idx] -= 1;
                    }
                }
                is_valid
            })
            .unzip(),
    };
    let patches = if valid_exceptional_positions.is_empty() {
        None
    } else {
        let patches_validity = if values.dtype().is_nullable() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        let valid_exceptional_values =
            PrimitiveArray::new(Buffer::from(valid_exceptional_values), patches_validity)
                .into_array();

        Some(Patches::new(
            values_slice.len(),
            0,
            Buffer::from(valid_exceptional_positions).into_array(),
            valid_exceptional_values,
            Some(Buffer::from(chunk_offsets).into_array()),
            ctx,
        )?)
    };
    Ok((exponents, encoded_array, patches))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::E;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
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
}
