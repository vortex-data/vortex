// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex array support for classic ALP and arbitrary float multipliers.

pub use ::alp::ALPFloat;
pub use ::alp::Exponents;
pub use array::*;
pub use compress::alp_encode;
pub use compress::alp_encode_adaptive;
pub use compress::alp_encode_multiplier;
pub use multiplier::estimate_multiplier;
use vortex_session::VortexSession;

mod array;
mod block;
mod compress;
pub(crate) mod compute;
mod decompress;
pub(crate) mod multiplier;
mod ops;
#[cfg(test)]
mod prop_tests;
mod rules;

pub(crate) fn initialize(session: &VortexSession) {
    rules::initialize(session);
    rules::register_parent_rules(session);
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use prost::Message;
    use rstest::rstest;
    use vortex_array::ArrayDeserialization;
    use vortex_array::ArrayPlugin;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::slice::SliceKernel;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::patches::PatchesMetadata;
    use vortex_array::test_harness::check_metadata;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ALP;
    use crate::ALPArrayExt;
    use crate::ALPScale;
    use crate::Exponents;
    use crate::FloatMultMetadata;
    use crate::alp::array::ALPMetadata;
    use crate::alp_encode;
    use crate::alp_encode_multiplier;
    use crate::estimate_multiplier;
    use crate::float_mult_id;

    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_alp_metadata() {
        check_metadata(
            "alp.metadata",
            &ALPMetadata {
                patches: Some(PatchesMetadata::new(
                    usize::MAX,
                    usize::MAX,
                    PType::U64,
                    None,
                    None,
                    None,
                )),
                exp_e: u32::MAX,
                exp_f: u32::MAX,
            }
            .encode_to_vec(),
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_float_mult_metadata() {
        check_metadata(
            "float_mult.metadata",
            &FloatMultMetadata {
                multiplier_bits: u64::MAX,
                patches: Some(PatchesMetadata::new(
                    usize::MAX,
                    usize::MAX,
                    PType::U64,
                    None,
                    None,
                    None,
                )),
            }
            .encode_to_vec(),
        );
    }

    #[rstest]
    fn serde_roundtrip_sliced_chunked_patches(
        #[values(500, 1500)] start: usize,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let values =
            PrimitiveArray::from_iter((0..4096).map(|i| if i % 7 == 0 { PI } else { 1.0 }));
        let encoded = alp_encode(values.as_view(), Some(Exponents { e: 0, f: 0 }), &mut ctx)?;
        let sliced = <ALP as SliceKernel>::slice(encoded.as_view(), start..4096, &mut ctx)?
            .expect("ALP slices");
        let serialization =
            ArrayPlugin::serialize(&ALP, &sliced, &session)?.expect("ALP serializes");
        let read = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                serialization.serialized_id,
                sliced.dtype(),
                sliced.len(),
                &serialization.metadata,
                &[],
                &serialization.children,
            ),
            &session,
        )?;
        let expected = values.into_array().slice(start..4096)?;

        let patch_index = ((start / 1024 + 1) * 1024).next_multiple_of(7) - start;
        assert_eq!(
            read.execute_scalar(patch_index, &mut ctx)?,
            expected.execute_scalar(patch_index, &mut ctx)?
        );
        assert_arrays_eq!(read, expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::div_53(53.0)]
    #[case::div_60(60.0)]
    #[case::div_3(3.0)]
    #[case::div_255(255.0)]
    #[case::div_64(64.0)]
    fn float_mult_roundtrip_f64_and_f32(#[case] denom: f64) -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let mult = 1.0 / denom;

        // f64 with and without patches (outliers, NaN, Inf, -0.0)
        let values_f64: Vec<f64> = (0..2500)
            .map(|i| match i % 250 {
                17 => f64::NAN,
                37 => f64::INFINITY,
                57 => f64::NEG_INFINITY,
                77 => -0.0,
                97 => PI * (i as f64 + 1.0),
                _ => ((i as i64 - 1250) as f64) * mult,
            })
            .collect();
        let prim_f64 = PrimitiveArray::from_iter(values_f64);
        let est_f64 = estimate_multiplier(prim_f64.as_view(), &mut ctx)?
            .expect("should estimate f64 multiplier");
        let enc_f64 = alp_encode_multiplier(prim_f64.as_view(), est_f64, &mut ctx)?;
        assert!(matches!(enc_f64.scale(), ALPScale::Multiplier(_)));
        assert!(enc_f64.patches().is_some());
        assert_eq!(
            ArrayPlugin::serialized_id(&ALP, enc_f64.as_array(), &session)?,
            Some(float_mult_id())
        );

        // Full decode + probe_scalar + serde roundtrip
        let ser = ArrayPlugin::serialize(&ALP, enc_f64.as_array(), &session)?
            .expect("float_mult serializes");
        assert_eq!(ser.serialized_id, float_mult_id());
        assert!(ser.buffers.is_empty());
        let read = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                ser.serialized_id,
                enc_f64.dtype(),
                enc_f64.len(),
                &ser.metadata,
                &[],
                &ser.children,
            ),
            &session,
        )?;
        assert_arrays_eq!(read.clone(), prim_f64, &mut ctx);
        for probe_idx in [0, 17, 37, 57, 77, 97, 1024, 2499] {
            let actual = read.execute_scalar(probe_idx, &mut ctx)?;
            let expected = prim_f64.execute_scalar(probe_idx, &mut ctx)?;
            assert_eq!(actual, expected);
        }

        // Sliced roundtrip
        let sliced = read.slice(500..2100)?;
        let expected_slice = prim_f64.into_array().slice(500..2100)?;
        assert_arrays_eq!(sliced, expected_slice, &mut ctx);

        // f32 without patches (clean multiples)
        #[expect(clippy::cast_possible_truncation)]
        let mult_f32 = (1.0 / denom) as f32;
        let values_f32: Vec<f32> = (0..2500_i32)
            .map(|i| ((i - 1250) as f32) * mult_f32)
            .collect();
        let prim_f32 = PrimitiveArray::from_iter(values_f32);
        let est_f32 = estimate_multiplier(prim_f32.as_view(), &mut ctx)?
            .expect("should estimate f32 multiplier");
        let enc_f32 = alp_encode_multiplier(prim_f32.as_view(), est_f32, &mut ctx)?;
        assert!(matches!(enc_f32.scale(), ALPScale::Multiplier(_)));
        assert_arrays_eq!(enc_f32, prim_f32, &mut ctx);

        // Serde roundtrip without patches
        let ser_f32 = ArrayPlugin::serialize(&ALP, enc_f32.as_array(), &session)?
            .expect("float_mult f32 serializes");
        assert_eq!(ser_f32.serialized_id, float_mult_id());
        assert!(ser_f32.buffers.is_empty());
        let read_f32 = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                ser_f32.serialized_id,
                enc_f32.dtype(),
                enc_f32.len(),
                &ser_f32.metadata,
                &[],
                &ser_f32.children,
            ),
            &session,
        )?;
        assert_arrays_eq!(read_f32, prim_f32, &mut ctx);
        Ok(())
    }

    #[test]
    fn float_mult_nullable_and_compute_kernels() -> VortexResult<()> {
        use vortex_array::arrays::ConstantArray;
        use vortex_array::builtins::ArrayBuiltins;
        use vortex_array::dtype::DType;
        use vortex_array::dtype::Nullability;
        use vortex_array::scalar_fn::builtin::operators::CompareMode;
        use vortex_array::scalar_fn::builtin::operators::CompareOperator;
        use vortex_functions::between::BetweenOptions;
        use vortex_functions::between::StrictComparison;
        use vortex_functions::builtins::ArrayFunctions;
        use vortex_mask::Mask;

        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let mult = 1.0_f64 / 53.0;
        let values: Vec<Option<f64>> = (0..1200)
            .map(|i| match i % 15 {
                0 => None,
                7 => Some(PI),
                11 => Some(f64::NAN),
                _ => Some((i as f64) * mult),
            })
            .collect();
        let prim = PrimitiveArray::from_option_iter(values);
        let enc = alp_encode_multiplier(prim.as_view(), mult, &mut ctx)?.into_array();

        assert_arrays_eq!(enc, prim, &mut ctx);

        // Compare
        let rhs = ConstantArray::new(10.0_f64, prim.len()).into_array();
        assert_arrays_eq!(
            enc.compare(rhs.clone(), CompareOperator::Gt, CompareMode::TOTAL_ORDER)?,
            prim.clone().into_array().compare(
                rhs,
                CompareOperator::Gt,
                CompareMode::TOTAL_ORDER
            )?,
            &mut ctx
        );

        // Between
        let lo = ConstantArray::new(5.0_f64, prim.len()).into_array();
        let hi = ConstantArray::new(15.0_f64, prim.len()).into_array();
        let opts = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::Strict,
        };
        assert_arrays_eq!(
            enc.clone().between(lo.clone(), hi.clone(), opts.clone())?,
            prim.clone().into_array().between(lo, hi, opts)?,
            &mut ctx
        );

        // Filter
        let mask = Mask::from_iter((0..prim.len()).map(|i| i % 3 == 0));
        assert_arrays_eq!(
            enc.filter(mask.clone())?,
            prim.clone().into_array().filter(mask)?,
            &mut ctx
        );

        // Take
        let indices = PrimitiveArray::from_iter([0u32, 7, 11, 15, 500, 1199]).into_array();
        assert_arrays_eq!(
            enc.take(indices.clone())?,
            prim.clone().into_array().take(indices)?,
            &mut ctx
        );

        // Cast
        let f32_dtype = DType::Primitive(PType::F32, Nullability::Nullable);
        assert_arrays_eq!(
            enc.cast(f32_dtype.clone())?,
            prim.into_array().cast(f32_dtype)?,
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn float_mult_ignores_trailing_extra_child() -> VortexResult<()> {
        let session = VortexSession::empty();
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let mult = 1.0_f64 / 53.0;
        let prim = PrimitiveArray::from_iter((0..128).map(|i| (i as f64) * mult));
        let enc = alp_encode_multiplier(prim.as_view(), mult, &mut ctx)?;
        let ser =
            ArrayPlugin::serialize(&ALP, enc.as_array(), &session)?.expect("float_mult serializes");

        let mut children = ser.children;
        children.push(PrimitiveArray::from_iter([1u8, 2, 3]).into_array());

        let read = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                ser.serialized_id,
                enc.dtype(),
                enc.len(),
                &ser.metadata,
                &[],
                &children,
            ),
            &session,
        )?;
        assert_arrays_eq!(read, prim, &mut ctx);
        Ok(())
    }

    #[test]
    fn float_mult_deserialize_validation_errors() -> VortexResult<()> {
        use vortex_array::buffer::BufferHandle;
        use vortex_array::dtype::DType;
        use vortex_array::dtype::Nullability;
        use vortex_buffer::ByteBuffer;

        let session = VortexSession::empty();
        crate::initialize(&session);

        let f64_dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
        let f32_dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
        let i32_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let encoded_i64 = vec![PrimitiveArray::from_iter([1i64, 2, 3, 4]).into_array()];
        let encoded_i32 = vec![PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array()];

        let valid_meta = FloatMultMetadata {
            multiplier_bits: (1.0_f64 / 53.0).to_bits(),
            patches: None,
        }
        .encode_to_vec();

        // 1. Non-empty buffers rejected.
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                float_mult_id(),
                &f64_dtype,
                4,
                &valid_meta,
                &[BufferHandle::new_host(ByteBuffer::from(vec![0u8; 8]))],
                &encoded_i64,
            ),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("0 buffers"), "{err}");

        // 2. Non-float dtype rejected.
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                float_mult_id(),
                &i32_dtype,
                4,
                &valid_meta,
                &[],
                &encoded_i32,
            ),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("f32 or f64"), "{err}");

        // 3. Invalid f64 multiplier bits (0.0, -0.0, NaN, +Inf, -Inf) rejected.
        for bad in [0.0_f64, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let meta = FloatMultMetadata {
                multiplier_bits: bad.to_bits(),
                patches: None,
            }
            .encode_to_vec();
            let err = ArrayPlugin::deserialize(
                &ALP,
                ArrayDeserialization::new(float_mult_id(), &f64_dtype, 4, &meta, &[], &encoded_i64),
                &session,
            )
            .unwrap_err();
            assert!(err.to_string().contains("finite and nonzero"), "{err}");
        }

        // 4. f32 multiplier_bits > u32::MAX rejected.
        let meta = FloatMultMetadata {
            multiplier_bits: u64::from(u32::MAX) + 1,
            patches: None,
        }
        .encode_to_vec();
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(float_mult_id(), &f32_dtype, 4, &meta, &[], &encoded_i32),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("u32 range"), "{err}");

        // 5. Missing required children rejected.
        let empty_children: Vec<vortex_array::ArrayRef> = Vec::new();
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                float_mult_id(),
                &f64_dtype,
                4,
                &valid_meta,
                &[],
                &empty_children,
            ),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("at least 1 children"), "{err}");

        // 6. Patches declared with missing children rejected.
        let meta_with_patches = FloatMultMetadata {
            multiplier_bits: (1.0_f64 / 53.0).to_bits(),
            patches: Some(PatchesMetadata::new(1, 0, PType::U32, None, None, None)),
        }
        .encode_to_vec();
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                float_mult_id(),
                &f64_dtype,
                4,
                &meta_with_patches,
                &[],
                &encoded_i64,
            ),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("at least 3 children"), "{err}");

        // 7. Invalid patch count (> len) rejected.
        let meta_bad_patch_len = FloatMultMetadata {
            multiplier_bits: (1.0_f64 / 53.0).to_bits(),
            patches: Some(PatchesMetadata::new(10, 0, PType::U32, None, None, None)),
        }
        .encode_to_vec();
        let err = ArrayPlugin::deserialize(
            &ALP,
            ArrayDeserialization::new(
                float_mult_id(),
                &f64_dtype,
                4,
                &meta_bad_patch_len,
                &[],
                &encoded_i64,
            ),
            &session,
        )
        .unwrap_err();
        assert!(err.to_string().contains("patch count"), "{err}");

        Ok(())
    }
}
