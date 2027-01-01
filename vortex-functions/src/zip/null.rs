// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Null;
use vortex_array::builtins::ArrayBuiltins;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::zip::ZipKernel;

impl ZipKernel for Null {
    fn zip(
        array: ArrayView<'_, Null>,
        _if_false: &ArrayRef,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Both branches have the null dtype, so every selected row is null. The mask still
        // executes, as it does for every other encoding, because it can fail.
        mask.clone().fill_null(false)?.execute::<Mask>(ctx)?;
        Ok(Some(array.array().clone()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Null;
    use vortex_array::arrays::NullArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::builtins::ArrayFunctions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    });

    #[test]
    fn zip_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let result = Mask::from_iter([true, false, true, false, false])
            .into_array()
            .zip(
                NullArray::new(5).into_array(),
                NullArray::new(5).into_array(),
            )?
            .execute::<ArrayRef>(&mut ctx)?;

        assert!(result.is::<Null>());
        assert_arrays_eq!(result, NullArray::new(5), &mut ctx);
        Ok(())
    }

    /// Null branches select no values, but the mask still executes, as it does for a zip of any
    /// other encoding, so an error in the mask is not hidden.
    #[test]
    fn zip_nulls_executes_mask() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // The validity is an array, so the cast fails when it executes, not when it is optimized.
        let validity = Validity::Array(BoolArray::from_iter([false]).into_array());
        let failing_mask = BoolArray::new(BitBuffer::from_iter([true]), validity)
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;

        let result = failing_mask
            .zip(
                NullArray::new(1).into_array(),
                NullArray::new(1).into_array(),
            )?
            .execute::<ArrayRef>(&mut ctx);

        assert!(result.is_err(), "expected the failing mask to fail the zip");
        Ok(())
    }
}
