// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use zigzag::ZigZag as ZigZagCodec;

use crate::ZigZag;
use crate::array::ZigZagArraySlotsExt;

/// ZigZag-specific `Sum` kernel.
///
/// Decodes each zigzag-encoded integer in registers and accumulates directly into `i64`
/// without allocating a decoded signed `PrimitiveArray`.
#[derive(Debug)]
pub(crate) struct ZigZagSumKernel;

impl DynAggregateKernel for ZigZagSumKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<Sum>() {
            return Ok(None);
        }
        let Some(zz) = batch.as_opt::<ZigZag>() else {
            return Ok(None);
        };

        let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
        if validity.all_false() {
            return Ok(Some(Scalar::primitive(0i64, Nullability::Nullable)));
        }

        let encoded = zz.encoded().clone().execute::<PrimitiveArray>(ctx)?;
        let res = match batch.dtype().as_ptype() {
            PType::I8 => sum_zz::<u8, i8>(encoded.as_slice(), &validity),
            PType::I16 => sum_zz::<u16, i16>(encoded.as_slice(), &validity),
            PType::I32 => sum_zz::<u32, i32>(encoded.as_slice(), &validity),
            PType::I64 => sum_zz::<u64, i64>(encoded.as_slice(), &validity),
            _ => return Ok(None),
        };
        Ok(Some(res))
    }
}

fn sum_zz<U, S>(encoded: &[U], validity: &Mask) -> Scalar
where
    U: Copy,
    S: ZigZagCodec<UInt = U> + Into<i64>,
{
    let mut acc: i64 = 0;
    match validity {
        Mask::AllTrue(_) => {
            for &u in encoded {
                let s: i64 = S::decode(u).into();
                match acc.checked_add(s) {
                    Some(next) => acc = next,
                    None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            for &idx in vals.indices() {
                let s: i64 = S::decode(encoded[idx]).into();
                match acc.checked_add(s) {
                    Some(next) => acc = next,
                    None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }
            }
        }
    }
    Scalar::primitive(acc, Nullability::Nullable)
}
