// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Casts of child arrays inside nested values.
//!
//! A projection may read just one child of a canonical result. Finish each conversion before
//! returning the parent so a projection cannot hide an error in a sibling.

use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ConstantArray;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar::Scalar;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::cast::Cast;

fn check_child_cast(source: &DType, target: &DType, ctx: &ExecutionCtx) -> VortexResult<()> {
    let cast = Cast.bind(target.clone());
    vortex_ensure!(
        ctx.session()
            .kernels()
            .supports(&cast, std::slice::from_ref(source)),
        "Cannot cast {source} to {target}"
    );
    Ok(())
}

/// Casts a child whose rows are all reachable.
pub(super) fn cast_child(
    child: &ArrayRef,
    target: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if child.dtype() == target {
        return Ok(child.clone());
    }
    if child.is_empty() {
        check_child_cast(child.dtype(), target, ctx)?;
        return Ok(Canonical::try_empty(target)?.into_array());
    }

    let cast = child.cast(target.clone())?;
    let cast = if target.is_nullable() {
        cast
    } else {
        cast.assert_not_null()?
    };
    Ok(cast.execute::<Canonical>(ctx)?.into_array())
}

/// Casts the visible rows of a struct field or fixed-size list's elements, keeping the
/// original length and the exact child nullability even under a null parent.
pub(super) fn cast_valid_rows(
    child: &ArrayRef,
    target: &DType,
    visible: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if child.dtype() == target || child.is_empty() {
        return cast_child(child, target, ctx);
    }

    match visible {
        Mask::AllTrue(_) => cast_child(child, target, ctx),
        Mask::AllFalse(_) => {
            // A required child still needs physical slots, but no parent can expose their values.
            check_child_cast(child.dtype(), target, ctx)?;
            let fill = Scalar::try_default_value(target)
                .ok_or_else(|| vortex_err!("No default value for hidden {target} rows"))?;
            Ok(ConstantArray::new(fill, child.len()).into_array())
        }
        Mask::Values(mask) => {
            let selected = child.filter(visible.clone())?;
            let cast = cast_child(&selected, target, ctx)?;

            // Mixed masks select at least one row. Point hidden slots at that first result
            // so the take needs no null indices, even for a required field.
            let mut indices = BufferMut::<u64>::zeroed_in(child.len(), ctx.allocator().clone());
            for (rank, row) in mask.bit_buffer().set_indices().enumerate() {
                indices[row] = rank as u64;
            }
            cast.take(indices.into_array())
        }
    }
}
