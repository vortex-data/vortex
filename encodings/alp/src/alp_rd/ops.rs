// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::ProbeState;
use vortex_array::dtype::PType;
use vortex_array::patches::PatchesProbeState;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::ALPRD;
use crate::ALPRDArrayExt;
use crate::ALPRDArraySlotsExt;
use crate::alp_rd::array::ALPRDSlots;
use crate::alp_rd::array::LP_PATCH_SLOTS;
use crate::alp_rd::code_not_in_dictionary;

impl OperationsVTable<ALPRD> for ALPRD {
    type ProbeState = PatchesProbeState;

    fn probe_is_valid(
        state: &mut ProbeState<'_, ALPRD>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let slot = ALPRDSlots::LEFT_PARTS;
        state
            .slot(slot)?
            .ok_or_else(|| vortex_err!("ALPRD slot {slot} is missing"))?
            .execute_is_valid(index, ctx)
    }

    fn probe_scalar(
        state: &mut ProbeState<'_, ALPRD>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        if !state.is_valid(index, ctx)? {
            return Ok(Scalar::null(state.array().dtype().clone()));
        }
        read_valid(state, index, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, ALPRD>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        read_valid(&mut ProbeState::once(array), index, ctx)
    }
}

/// Read the valid row at `index`, joining its left part, patched or from the dictionary, with
/// its right part.
fn read_valid(
    state: &mut ProbeState<'_, ALPRD>,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let array = state.array();
    // The left value can either be a direct value, or an exception.
    // The exceptions array represents exception positions with non-null values.
    let maybe_patched_value = match array.left_parts_patches() {
        Some(patches) => patches.probe_patched(state, LP_PATCH_SLOTS, index, ctx)?,
        None => None,
    };
    let left = match maybe_patched_value {
        Some(patched_value) => patched_value
            .as_primitive()
            .as_::<u16>()
            .vortex_expect("patched values must be non-null"),
        _ => {
            let left_code: u16 = array
                .left_parts()
                .execute_scalar(index, ctx)?
                .as_primitive()
                .as_::<u16>()
                .vortex_expect("left_code must be non-null");
            let dictionary = array.left_parts_dictionary();
            *dictionary
                .get(usize::from(left_code))
                .ok_or_else(|| code_not_in_dictionary(left_code, dictionary.len()))?
        }
    };

    // combine left and right values
    Ok(if array.dtype().as_ptype() == PType::F32 {
        let right: u32 = array
            .right_parts()
            .execute_scalar(index, ctx)?
            .as_primitive()
            .as_::<u32>()
            .vortex_expect("non-null");
        let packed = f32::from_bits((left as u32) << array.right_bit_width() | right);
        Scalar::primitive(packed, array.dtype().nullability())
    } else {
        let right: u64 = array
            .right_parts()
            .execute_scalar(index, ctx)?
            .as_primitive()
            .as_::<u64>()
            .vortex_expect("non-null");
        let packed = f64::from_bits(((left as u64) << array.right_bit_width()) | right);
        Scalar::primitive(packed, array.dtype().nullability())
    })
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::NativePType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ALPRD;
    use crate::ALPRDArrayExt;
    use crate::ALPRDFloat;
    use crate::RDEncoder;
    use crate::RDEncoderExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case(0.1f32, 0.2f32, 3e25f32)]
    #[case(0.1f64, 0.2f64, 3e100f64)]
    fn test_slice<T: ALPRDFloat + NativePType>(#[case] a: T, #[case] b: T, #[case] outlier: T) {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::from_iter([a, b, outlier]);
        let encoded = RDEncoder::new(&[a, b]).encode(array.as_view());

        assert!(encoded.left_parts_patches().is_some());
        let sliced = encoded.slice(1..3).unwrap();
        assert_arrays_eq!(sliced, PrimitiveArray::from_iter([b, outlier]), &mut ctx);
    }

    /// Long enough for the SIMD combine kernels, with patches before, inside and after the slice.
    #[rstest]
    #[case(0.1f32, 0.2f32, 3e25f32)]
    #[case(0.1f64, 0.2f64, 3e100f64)]
    fn test_slice_patched_simd_lengths<T: ALPRDFloat + NativePType>(
        #[case] a: T,
        #[case] b: T,
        #[case] outlier: T,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values: Vec<T> = (0..2051)
            .map(|i| match i {
                _ if i % 37 == 0 => outlier,
                _ if i % 2 == 0 => a,
                _ => b,
            })
            .collect();
        let array = PrimitiveArray::from_iter(values.iter().copied());
        let encoded = RDEncoder::new(&[a, b]).encode(array.as_view());
        assert!(encoded.left_parts_patches().is_some());

        assert_arrays_eq!(
            encoded.clone().into_array(),
            PrimitiveArray::from_iter(values.iter().copied()),
            &mut ctx
        );
        let sliced = encoded.slice(5..2040)?;
        assert_arrays_eq!(
            sliced,
            PrimitiveArray::from_iter(values[5..2040].iter().copied()),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case(0.1f32, 0.2f32, 3e25f32)]
    #[case(0.1f64, 0.2f64, 3e100f64)]
    fn test_scalar_at<T: ALPRDFloat + NativePType + Into<Scalar>>(
        #[case] a: T,
        #[case] b: T,
        #[case] outlier: T,
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::from_iter([a, b, outlier]);
        let encoded = RDEncoder::new(&[a, b]).encode(array.as_view());
        assert!(encoded.left_parts_patches().is_some());
        assert_arrays_eq!(encoded, array, &mut ctx);
        for (index, value) in [a, b, outlier].into_iter().enumerate() {
            let expected: Scalar = value.into();
            let actual = encoded.execute_scalar(index, &mut ctx).unwrap();
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn nullable_scalar_at() {
        let mut ctx = SESSION.create_execution_ctx();
        let a = 0.1f64;
        let b = 0.2f64;
        let outlier = 3e100f64;
        let array = PrimitiveArray::from_option_iter([Some(a), Some(b), Some(outlier)]);
        let encoded = RDEncoder::new(&[a, b]).encode(array.as_view());
        assert!(encoded.left_parts_patches().is_some());
        assert_arrays_eq!(
            encoded,
            PrimitiveArray::from_option_iter([Some(a), Some(b), Some(outlier)]),
            &mut ctx
        );
        for (index, value) in [a, b, outlier].into_iter().enumerate() {
            let expected = Scalar::primitive(value, Nullability::Nullable);
            let actual = encoded.execute_scalar(index, &mut ctx).unwrap();
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(actual, expected);
        }
    }

    /// Left-parts codes are untrusted, and both decode paths index (or mask into) the
    /// dictionary with each code, so a code outside the dictionary must be rejected by the
    /// first operation that decodes it, rather than panicking or decoding garbage (#10756).
    #[test]
    fn test_out_of_dictionary_code_rejected_on_first_use() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let corrupt = ALPRD::try_new(
            DType::Primitive(PType::F32, Nullability::NonNullable),
            buffer![7u16].into_array(),
            buffer![0u16, 1],
            buffer![0u32].into_array(),
            16,
            None,
        )?;

        assert!(
            corrupt
                .clone()
                .into_array()
                .execute::<PrimitiveArray>(&mut ctx)
                .is_err()
        );
        assert!(corrupt.execute_scalar(0, &mut ctx).is_err());
        Ok(())
    }

    #[rstest]
    #[case::unpatched(false)]
    #[case::patched(true)]
    fn test_out_of_dictionary_code_in_null_slot_decodes(#[case] patched: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let left_parts = PrimitiveArray::new(
            buffer![1u16, 7, 0],
            Validity::from_iter([true, false, true]),
        );
        let patches = patched
            .then(|| {
                Patches::new(
                    3,
                    0,
                    buffer![2u32].into_array(),
                    buffer![30u16].into_array(),
                    None,
                    &mut ctx,
                )
            })
            .transpose()?;
        let array = ALPRD::try_new(
            DType::Primitive(PType::F32, Nullability::Nullable),
            left_parts.into_array(),
            buffer![10u16, 20],
            buffer![0u32, 0, 0].into_array(),
            16,
            patches,
        )?;

        let last_left: u32 = if patched { 30 } else { 10 };
        let expected = PrimitiveArray::from_option_iter([
            Some(f32::from_bits(20 << 16)),
            None,
            Some(f32::from_bits(last_left << 16)),
        ]);
        assert_arrays_eq!(array, expected, &mut ctx);
        Ok(())
    }
}
