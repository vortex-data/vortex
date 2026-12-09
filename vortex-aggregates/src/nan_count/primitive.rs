// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_float_ptype;
use vortex_compute::lane_kernels::IndexedFoldExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;

pub(super) fn accumulate_primitive(
    count: &mut u64,
    p: &PrimitiveArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let added = match_each_float_ptype!(p.ptype(), |F| { count_primitive_nans::<F>(p, ctx) })?;
    *count += added as u64;
    Ok(())
}

fn count_primitive_nans<T: NativePType>(
    array: &PrimitiveArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    let values = array.as_slice::<T>();
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;

    Ok(match validity {
        Mask::AllTrue(_) => values.iter().filter(|v| v.is_nan()).count(),
        Mask::AllFalse(_) => 0,
        // Null lanes read as zero, which is not NaN.
        Mask::Values(v) => values.fold_masked(v.bit_buffer(), T::zero(), 0, |count, v| {
            count + usize::from(v.is_nan())
        }),
    })
}

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::nan_count::nan_count;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn primitive_nan_count() -> VortexResult<()> {
        let p = PrimitiveArray::new(
            buffer![
                -f32::NAN,
                f32::NAN,
                0.1,
                1.1,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY
            ],
            Validity::NonNullable,
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(nan_count(&p.into_array(), &mut ctx)?, 2);
        Ok(())
    }

    #[test]
    fn primitive_nan_count_with_nulls() -> VortexResult<()> {
        let p = PrimitiveArray::new(
            buffer![f64::NAN, f64::NAN, f64::NAN, 1.0],
            Validity::from_iter([true, false, true, true]),
        );
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(nan_count(&p.into_array(), &mut ctx)?, 2);
        Ok(())
    }

    #[test]
    fn primitive_nan_count_all_valid_no_nans() -> VortexResult<()> {
        let p = PrimitiveArray::new(buffer![1.0f64, 2.0, 3.0], Validity::NonNullable);
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(nan_count(&p.into_array(), &mut ctx)?, 0);
        Ok(())
    }
}
