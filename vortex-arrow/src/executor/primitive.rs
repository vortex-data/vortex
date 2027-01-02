// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::ArrowPrimitiveType;
use arrow_array::PrimitiveArray as ArrowPrimitiveArray;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_integer_ptype;
use vortex_error::VortexResult;

use crate::executor::fused_dict::flatten_non_empty_leaves;
use crate::executor::fused_dict::gather_unchecked;
use crate::executor::fused_dict::is_host_all_valid_int_codes;
use crate::executor::fused_dict::is_trivially_all_valid;
use crate::executor::fused_dict::validate_dict_codes;
use crate::null_buffer::to_null_buffer;

/// Convert a canonical PrimitiveArray directly to Arrow.
pub fn canonical_primitive_to_arrow<T: ArrowPrimitiveType>(
    array: PrimitiveArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef>
where
    T::Native: NativePType,
{
    let validity = array
        .as_ref()
        .validity()?
        .execute_mask(array.as_ref().len(), ctx)?;
    let null_buffer = to_null_buffer(validity);
    let buffer = array.into_buffer::<T::Native>().into_arrow_scalar_buffer();
    Ok(Arc::new(ArrowPrimitiveArray::<T>::new(buffer, null_buffer)))
}

pub(super) fn to_arrow_primitive<T: ArrowPrimitiveType>(
    array: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef>
where
    T::Native: NativePType,
{
    if matches!(array.dtype(), DType::Primitive(p, _) if *p == T::Native::PTYPE)
        && (array.is::<Dict>() || array.is::<Chunked>())
        && let Some(exported) = try_fused_primitive_to_arrow::<T>(&array, ctx)?
    {
        return Ok(exported);
    }

    // Arrow exports validity separately, so no nullability change is needed.
    let dtype = DType::Primitive(T::Native::PTYPE, array.dtype().nullability());
    let array = array.cast(dtype)?;
    let primitive = array.execute::<PrimitiveArray>(ctx)?;
    canonical_primitive_to_arrow::<T>(primitive, ctx)
}

enum PrimitiveLeaf {
    Plain(PrimitiveArray),
    Dict {
        codes: PrimitiveArray,
        values: PrimitiveArray,
    },
}

fn try_fused_primitive_to_arrow<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>>
where
    T::Native: NativePType,
{
    let leaves = flatten_non_empty_leaves(array);
    let mut parsed = Vec::with_capacity(leaves.len());

    for leaf in leaves {
        if let Some(prim) = leaf.as_opt::<Primitive>() {
            if prim.ptype() != T::Native::PTYPE
                || !prim.buffer_handle().is_on_host()
                || !is_trivially_all_valid(prim.array())?
            {
                return Ok(None);
            }
            parsed.push(PrimitiveLeaf::Plain(prim.into_owned()));
        } else if let Some(dict) = leaf.as_opt::<Dict>() {
            let Some(codes) = dict.codes().as_opt::<Primitive>() else {
                return Ok(None);
            };
            let Some(values) = dict.values().as_opt::<Primitive>() else {
                return Ok(None);
            };
            if !is_host_all_valid_int_codes(codes)?
                || values.ptype() != T::Native::PTYPE
                || !values.buffer_handle().is_on_host()
                || !is_trivially_all_valid(values.array())?
            {
                return Ok(None);
            }
            parsed.push(PrimitiveLeaf::Dict {
                codes: codes.into_owned(),
                values: values.into_owned(),
            });
        } else {
            return Ok(None);
        }
    }

    let mut out = ctx.allocator().with_capacity::<T::Native>(array.len());
    for leaf in parsed {
        match leaf {
            PrimitiveLeaf::Plain(prim) => {
                out.extend_from_slice(prim.as_slice::<T::Native>());
            }
            PrimitiveLeaf::Dict { codes, values } => {
                validate_dict_codes(&codes, values.len())?;
                let entries = values.as_slice::<T::Native>();
                match_each_integer_ptype!(codes.ptype(), |C| {
                    // SAFETY: `validate_dict_codes` verified every code is in `0..entries.len()`.
                    unsafe { gather_unchecked(codes.as_slice::<C>(), entries, &mut out) };
                });
            }
        }
    }

    Ok(Some(Arc::new(ArrowPrimitiveArray::<T>::new(
        out.freeze().into_arrow_scalar_buffer(),
        None,
    ))))
}
