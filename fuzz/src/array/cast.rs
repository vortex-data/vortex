// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;

pub fn cast_canonical_array(
    array: &ArrayRef,
    target: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    // TODO(joe): support more casting options
    let is_int_to_int = target.is_int() && array.dtype().is_int();
    let is_float_to_float = target.is_float() && array.dtype().is_float();

    if !is_int_to_int && !is_float_to_float {
        return Ok(None);
    }
    // TODO(joe): handle fallible casts.
    if allowed_casting(array.dtype(), target) != Some(CastOutcome::Infallible) {
        return Ok(None);
    }

    if is_int_to_int {
        Ok(Some(match_each_integer_ptype!(
            array.dtype().as_ptype(),
            |In| {
                match_each_integer_ptype!(target.as_ptype(), |Out| {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                        PrimitiveArray::new(
                            prim.as_slice::<In>()
                                .iter()
                                .map(|v| *v as Out)
                                .collect::<Buffer<Out>>(),
                            Validity::from_mask(
                                array.validity()?.execute_mask(array.len(), ctx)?,
                                target.nullability(),
                            ),
                        )
                        .into_array()
                    }
                })
            }
        )))
    } else {
        // Float to float casting (F32 <-> F64 only, skip F16 for now)
        use vortex_array::dtype::PType;
        let from_ptype = array.dtype().as_ptype();
        let to_ptype = target.as_ptype();

        // Skip F16 casts for now as they require special handling
        if from_ptype == PType::F16 || to_ptype == PType::F16 {
            return Ok(None);
        }

        match (from_ptype, to_ptype) {
            (PType::F32, PType::F64) => {
                let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                Ok(Some(
                    PrimitiveArray::new(
                        prim.as_slice::<f32>()
                            .iter()
                            .map(|v| *v as f64)
                            .collect::<Buffer<f64>>(),
                        Validity::from_mask(
                            array.validity()?.execute_mask(array.len(), ctx)?,
                            target.nullability(),
                        ),
                    )
                    .into_array(),
                ))
            }
            (PType::F64, PType::F32) => {
                let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                #[expect(clippy::cast_possible_truncation)]
                Ok(Some(
                    PrimitiveArray::new(
                        prim.as_slice::<f64>()
                            .iter()
                            .map(|v| *v as f32)
                            .collect::<Buffer<f32>>(),
                        Validity::from_mask(
                            array.validity()?.execute_mask(array.len(), ctx)?,
                            target.nullability(),
                        ),
                    )
                    .into_array(),
                ))
            }
            _ => Ok(None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastOutcome {
    Fallible,
    Infallible,
}

pub fn allowed_casting(from: &DType, to: &DType) -> Option<CastOutcome> {
    if from.is_nullable() && !to.is_nullable() {
        return Some(CastOutcome::Fallible);
    }
    // Can cast to include nullability
    if &from.with_nullability(Nullable) == to {
        return Some(CastOutcome::Infallible);
    }
    match (from, to) {
        (DType::Primitive(from_ptype, _), DType::Primitive(to_ptype, _)) => {
            allowed_casting_ptype(*from_ptype, *to_ptype)
        }
        _ => None,
    }
}

pub fn allowed_casting_ptype(from: PType, to: PType) -> Option<CastOutcome> {
    use CastOutcome::*;
    use PType::*;

    match (from, to) {
        // Identity casts
        (a, b) if a == b => Some(Infallible),

        // Integer widening (always infallible)
        (U8, U16 | U32 | U64)
        | (U16, U32 | U64)
        | (U32, U64)
        | (I8, I16 | I32 | I64)
        | (I16, I32 | I64)
        | (I32, I64) => Some(Infallible),

        // Integer narrowing (may truncate)
        (U16 | U32 | U64, U8)
        | (U32 | U64, U16)
        | (U64, U32)
        | (I16 | I32 | I64, I8)
        | (I32 | I64, I16)
        | (I64, I32) => Some(Fallible),

        // Between signed and unsigned (fallible if negative or too big)
        (I8 | I16 | I32 | I64, U8 | U16 | U32 | U64)
        | (U8 | U16 | U32 | U64, I8 | I16 | I32 | I64) => Some(Fallible),

        // TODO(joe): shall we allow float/int casting?
        // Integer -> Float
        // (U8 | U16 | U32 | U64 | I8 | I16 | I32 | I64, F16 | F32 | F64) => Some(Fallible),

        // Float -> Integer (truncates, overflows possible)
        // (F16 | F32 | F64, U8 | U16 | U32 | U64 | I8 | I16 | I32 | I64) => Some(Fallible),

        // Float widening (safe)
        (F16, F32 | F64) | (F32, F64) => Some(Infallible),

        // Float narrowing (lossy)
        (F64, F32 | F16) | (F32, F16) => Some(Fallible),

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use arbitrary::Unstructured;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;

    use crate::Action;
    use crate::ExpectedValue;
    use crate::FuzzArrayAction;
    use crate::SESSION;
    use crate::run_fuzz_action;

    #[test]
    fn generated_casts_update_following_oracles() {
        // U8 [7, 9], then cast to U16, cast to U32, and read row 1.
        let array = PrimitiveArray::from_iter([7u8, 9]).into_array();
        let seed = [2, 7, 1, 1, 0, 7, 1, 2, 0, 1, 0, 1];
        let fuzz = FuzzArrayAction::with_random_actions(array, &mut Unstructured::new(&seed))
            .expect("infallible cast actions must be generated");
        let [
            (Action::Cast(first_dtype), ExpectedValue::Array(first)),
            (Action::Cast(second_dtype), ExpectedValue::Array(second)),
            (Action::ScalarAt(indices), ExpectedValue::ScalarVec(scalars)),
        ] = fuzz.actions.as_slice()
        else {
            panic!("seed must generate two casts followed by scalar lookup");
        };
        assert_eq!(
            *first_dtype,
            DType::Primitive(PType::U16, Nullability::NonNullable)
        );
        assert_eq!(
            *second_dtype,
            DType::Primitive(PType::U32, Nullability::NonNullable)
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(first, PrimitiveArray::from_iter([7u16, 9]), &mut ctx);
        assert_arrays_eq!(second, PrimitiveArray::from_iter([7u32, 9]), &mut ctx);
        assert_eq!(indices, &[1]);
        assert_eq!(scalars, &[Scalar::from(9u32)]);
        assert_eq!(scalars[0].dtype(), second_dtype);
        assert!(run_fuzz_action(fuzz).expect("generated cast sequence must execute"));
    }

    #[test]
    fn nullable_cast_removal_is_rejected_by_generator() {
        // Nullable U8 [null, null], then cast to nonnullable U16.
        let array = PrimitiveArray::from_option_iter([None::<u8>, None]).into_array();
        let seed = [0, 7, 1, 1, 0];
        assert!(matches!(
            FuzzArrayAction::with_random_actions(array, &mut Unstructured::new(&seed)),
            Err(arbitrary::Error::EmptyChoose)
        ));
    }
}
