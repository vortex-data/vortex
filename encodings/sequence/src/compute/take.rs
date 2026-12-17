// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_compute::lane_kernels::IndexedSourceExt;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Sequence;
use crate::eval;
use crate::eval::SequenceValue;

#[cold]
fn out_of_bounds_error(raw_index: u64, ptype: PType, len: usize) -> VortexError {
    let bytes = raw_index.to_le_bytes();
    let index: i128 = match ptype {
        PType::I8 => i8::from_le_bytes([bytes[0]]).into(),
        PType::I16 => i16::from_le_bytes([bytes[0], bytes[1]]).into(),
        PType::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).into(),
        PType::I64 => i64::from_le_bytes(bytes).into(),
        _ => raw_index.into(),
    };
    vortex_err!("index {index} out of bounds from 0 to {len}")
}

/// Evaluates the sequence at every index.
///
/// `T` and `O` are unsigned to keep 4x4 instantiations, because wrapping arithmetic produces the
/// same bits in either signedness.
fn take_inner<T: UnsignedPType + Into<u64>, O: SequenceValue + UnsignedPType>(
    array: ArrayView<'_, Sequence>,
    indices: &[T],
    indices_ptype: PType,
    valid_bits: Option<&BitBuffer>,
    result_nullability: Nullability,
    allocator: BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    let (base, multiplier) = array.wrapping_parts::<O>()?;
    let ptype = array.dtype().as_ptype();
    let len = array.len();
    // Reinterpreted negative signed indices have their sign bit set, so capping the unsigned
    // upper bound at `I::MAX + 1` rejects them even when `len > I::MAX`. Comparing in `u64`
    // also avoids truncating `u64` indices on 32-bit targets.
    let limit = if indices_ptype.is_signed_int() {
        (len as u64).min(indices_ptype.max_value_as_u64() + 1)
    } else {
        len as u64
    };
    let value_at = |index: T| {
        (index.into() < limit).then(|| eval::wrapping_value(base, multiplier, index.as_()))
    };

    let mut buffer = BufferMut::<O>::with_capacity_in(indices.len(), allocator);
    let out = &mut buffer.spare_capacity_mut()[..indices.len()];
    let validity = match valid_bits {
        None => {
            indices
                .try_map_into(out, value_at)
                .map_err(|pos| out_of_bounds_error(indices[pos].into(), indices_ptype, len))?;
            Validity::from(result_nullability)
        }
        Some(bits) => {
            indices
                .try_map_masked_into(bits, out, value_at)
                .map_err(|pos| out_of_bounds_error(indices[pos].into(), indices_ptype, len))?;
            Validity::from(bits.clone())
        }
    };
    // SAFETY: the lane kernel wrote every lane before returning `Ok`.
    unsafe { buffer.set_len(indices.len()) };

    Ok(PrimitiveArray::new(buffer.freeze(), validity)
        .reinterpret_cast(ptype)
        .into_array())
}

fn take_sequence(
    array: ArrayView<'_, Sequence>,
    indices: &PrimitiveArray,
    valid_bits: Option<&BitBuffer>,
    result_nullability: Nullability,
    allocator: BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    let indices_ptype = indices.ptype();
    let indices = indices.reinterpret_cast(indices_ptype.to_unsigned());
    match_each_unsigned_integer_ptype!(indices.ptype(), |T| {
        match_each_unsigned_integer_ptype!(array.dtype().as_ptype().to_unsigned(), |O| {
            take_inner::<T, O>(
                array,
                indices.as_slice::<T>(),
                indices_ptype,
                valid_bits,
                result_nullability,
                allocator,
            )
        })
    })
}

impl TakeExecute for Sequence {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let mask = indices.validity()?.execute_mask(indices.len(), ctx)?;
        let valid_bits = match &mask {
            Mask::AllTrue(_) => None,
            Mask::AllFalse(_) => {
                return Ok(Some(
                    ConstantArray::new(Scalar::null(array.dtype().as_nullable()), indices.len())
                        .into_array(),
                ));
            }
            Mask::Values(values) => Some(values.bit_buffer()),
        };

        let indices = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let result_nullability = array.dtype().nullability() | indices.dtype().nullability();

        take_sequence(
            array,
            &indices,
            valid_bits,
            result_nullability,
            ctx.allocator().clone(),
        )
        .map(Some)
    }
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::RecursiveCanonical;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::compute::conformance::hegel::draw_validity;
    use vortex_array::compute::conformance::take::test_take_conformance;
    use vortex_array::dtype::IntegerPType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::match_each_integer_ptype;
    use vortex_array::scalar::PValue;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Sequence;
    use crate::SequenceArray;
    use crate::model_tests::draw_sequence;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case::basic_sequence(Sequence::try_new_typed(
        0i32,
        1i32,
        Nullability::NonNullable,
        10
    ).unwrap())]
    #[case::sequence_with_multiplier(Sequence::try_new_typed(
        10i32,
        5i32,
        Nullability::Nullable,
        20
    ).unwrap())]
    #[case::sequence_i64(Sequence::try_new_typed(
        100i64,
        10i64,
        Nullability::NonNullable,
        50
    ).unwrap())]
    #[case::sequence_u32(Sequence::try_new_typed(
        0u32,
        2u32,
        Nullability::NonNullable,
        100
    ).unwrap())]
    #[case::sequence_negative_step(Sequence::try_new_typed(
        1000i32,
        -10i32,
        Nullability::Nullable,
        30
    ).unwrap())]
    #[case::sequence_constant(Sequence::try_new_typed(
        42i32,
        0i32,  // multiplier of 0 means all values are the same
        Nullability::Nullable,
        15
    ).unwrap())]
    #[case::sequence_i16(Sequence::try_new_typed(
        -100i16,
        3i16,
        Nullability::NonNullable,
        25
    ).unwrap())]
    #[case::sequence_large(Sequence::try_new_typed(
        0i64,
        1i64,
        Nullability::Nullable,
        1000
    ).unwrap())]
    #[case::sequence_descending_u8(Sequence::try_new(
        PValue::from(200i32),
        PValue::from(-3i32),
        PType::U8,
        Nullability::NonNullable,
        60
    ).unwrap())]
    #[case::sequence_past_i64_max(Sequence::try_new(
        PValue::from(0i64),
        PValue::from(1i64 << 62),
        PType::U64,
        Nullability::NonNullable,
        4
    ).unwrap())]
    #[case::sequence_constant_longer_than_u8(Sequence::try_new(
        PValue::from(7u8),
        PValue::from(0i32),
        PType::U8,
        Nullability::NonNullable,
        500
    ).unwrap())]
    fn sequence_take_conformance(#[case] sequence: SequenceArray) {
        test_take_conformance(&sequence.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_bounds_check() -> VortexResult<()> {
        let array = Sequence::try_new_typed(0i32, 1i32, Nullability::NonNullable, 10)?;
        let indices = PrimitiveArray::from_iter([0i32, 20]);
        let error = array
            .take(indices.into_array())?
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .err()
            .vortex_expect("out-of-bounds index must fail");
        assert!(error.to_string().contains("out of bounds"), "{error}");
        Ok(())
    }

    #[test]
    fn test_negative_index_out_of_bounds() -> VortexResult<()> {
        let array = Sequence::try_new_typed(0i32, 1i32, Nullability::NonNullable, 10)?;
        let indices = PrimitiveArray::from_iter([0i32, -1]);
        let error = array
            .take(indices.into_array())?
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .err()
            .vortex_expect("negative index must fail");
        assert!(
            error
                .to_string()
                .contains("index -1 out of bounds from 0 to 10"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn test_negative_i8_index_long_sequence_out_of_bounds() -> VortexResult<()> {
        let array = Sequence::try_new_typed(0i32, 1i32, Nullability::NonNullable, 300)?;
        let indices = PrimitiveArray::from_iter([0i8, -1i8]);
        let error = array
            .take(indices.into_array())?
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .err()
            .vortex_expect("negative i8 index must fail even when array len exceeds i8::MAX");
        assert!(
            error
                .to_string()
                .contains("index -1 out of bounds from 0 to 300"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn test_nullable_valid_lane_out_of_bounds() -> VortexResult<()> {
        let array = Sequence::try_new_typed(0i32, 1i32, Nullability::NonNullable, 10)?;
        let indices = PrimitiveArray::new(
            buffer![0i32, 20, 15],
            Validity::from_iter([true, false, true]),
        );
        let error = array
            .take(indices.into_array())?
            .execute::<Canonical>(&mut SESSION.create_execution_ctx())
            .err()
            .vortex_expect("out-of-bounds index at valid lane must fail");
        assert!(
            error
                .to_string()
                .contains("index 15 out of bounds from 0 to 10"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn test_null_negative_index_ignored() -> VortexResult<()> {
        let array = Sequence::try_new_typed(-5i32, 2i32, Nullability::NonNullable, 10)?;
        let indices = PrimitiveArray::new(
            buffer![3i32, -1, 0],
            Validity::from_iter([true, false, true]),
        );
        let taken = array.take(indices.into_array())?;
        assert_arrays_eq!(
            taken,
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(-5)]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    /// A corrupted file can hold dictionary codes past the end of its values. Decoding the
    /// dictionary must report them as an error rather than panic.
    #[test]
    fn dict_code_out_of_bounds_is_error() -> VortexResult<()> {
        let values = Sequence::try_new_typed(0u32, 1u32, Nullability::NonNullable, 4)?;
        let dict = DictArray::try_new(
            PrimitiveArray::from_iter([0u8, 1, 146, 3]).into_array(),
            values.into_array(),
        )?;
        let error = dict
            .into_array()
            .execute::<RecursiveCanonical>(&mut SESSION.create_execution_ctx())
            .err()
            .vortex_expect("out-of-bounds dictionary code must fail");
        assert!(
            error
                .to_string()
                .contains("index 146 out of bounds from 0 to 4"),
            "{error}"
        );
        Ok(())
    }

    const INDEX_PTYPES: [PType; 8] = [
        PType::I8,
        PType::I16,
        PType::I32,
        PType::I64,
        PType::U8,
        PType::U16,
        PType::U32,
        PType::U64,
    ];

    /// Taking from any generated sequence across all 8 integer index types (both nullable and
    /// non-nullable) matches taking from its exact canonical values without rejecting draws.
    #[vortex_hegel::test(test_cases = 100, print_blob = true)]
    fn take_matches_canonical(tc: TestCase) {
        check_take(&tc).vortex_expect("sequence take");
    }

    fn check_take(tc: &TestCase) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let (sequence, canonical) = draw_sequence(tc)?;
        let len = sequence.len();

        let indices: Vec<u8> = tc.draw(gs::vecs(
            gs::integers::<u8>().max_value(u8::try_from(len - 1)?),
        ));
        let index_validity = if tc.draw(gs::booleans()) {
            Validity::NonNullable
        } else {
            draw_validity(tc, indices.len())
        };
        let index_ptype = tc.draw(gs::sampled_from(&INDEX_PTYPES));
        let indices = match_each_integer_ptype!(index_ptype, |I| {
            build_take_indices::<I>(&indices, index_validity)
        });

        let expected = canonical.into_array().take(indices.clone())?;
        let taken = sequence.into_array().take(indices)?;
        assert_arrays_eq!(taken, expected, &mut ctx);
        Ok(())
    }

    fn build_take_indices<I: IntegerPType>(indices: &[u8], validity: Validity) -> ArrayRef {
        let buffer = Buffer::<I>::from_iter(
            indices
                .iter()
                .map(|&index| num_traits::cast::<u8, I>(index).vortex_expect("index fits")),
        );
        PrimitiveArray::new(buffer, validity).into_array()
    }
}
