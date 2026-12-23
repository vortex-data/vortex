// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::dict::DictArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexResult;

use super::Dict;
use crate::like::Like;
use crate::like::LikeKernel;
use crate::like::LikeOptions;
use crate::like::LikeReduce;

impl LikeReduce for Dict {
    fn like(
        array: ArrayView<'_, Dict>,
        pattern: &ArrayRef,
        options: LikeOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        // If we have more values than codes, it is faster to canonicalize first.
        if array.values().len() > array.codes().len() {
            return Ok(None);
        }
        if let Some(pattern) = pattern.as_constant() {
            let pattern = ConstantArray::new(pattern.clone(), array.values().len()).into_array();

            let values = Like::try_new(array.values().clone(), pattern, options)?.into_array();

            // SAFETY: LIKE preserves the len of the values, so codes are still pointing at
            //  valid positions.
            // Preserve all_values_referenced since codes are unchanged.
            unsafe {
                Ok(Some(
                    DictArray::new_unchecked(array.codes().clone(), values)
                        .set_all_values_referenced(array.has_all_values_referenced())
                        .into_array(),
                ))
            }
        } else {
            Ok(None)
        }
    }
}

impl LikeKernel for Dict {
    fn like(
        array: ArrayView<'_, Dict>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.values().len() <= array.codes().len() || pattern.as_constant().is_none() {
            return Ok(None);
        }

        let values = array.values();
        let kernels = ctx.session().kernels();
        if !kernels.has_execute_parent(Dict.id(), values.encoding_id())
            || !kernels.has_execute_parent(Like.id(), values.encoding_id())
        {
            return Ok(None);
        }

        // Step `Dict` once (or twice when values are wrapped in a pass-through encoding like
        // `Shared`) so encoded string values (e.g. `OnPair` / `FSST`) run their compressed `Take`
        // kernel and stay encoded for `Like` instead of canonicalizing straight to `VarBinView`.
        let mut taken = array.array().clone();
        for _ in 0..2 {
            if !taken.is::<Dict>() {
                break;
            }
            taken = taken.execute::<ArrayRef>(ctx)?;
        }
        if taken.is::<Dict>() {
            return Ok(None);
        }

        Ok(Some(
            Like::try_new(taken, pattern.clone(), options)?.into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::like::Like;
    use crate::like::LikeOptions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();

        vortex_array::initialize(&session);

        crate::initialize(&session);

        session
    });

    #[test]
    fn like_reduce_dict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            buffer![0u8, 1, 0, 2].into_array(),
            VarBinArray::from(vec!["hello", "world", "help"]).into_array(),
        )?
        .into_array();

        let pattern = ConstantArray::new("hello%", 4).into_array();
        let result = Like::try_new(dict, pattern, LikeOptions::default())?.into_array();

        assert_arrays_eq!(
            result,
            BoolArray::from_iter([true, false, true, false]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn like_sparse_dict_more_values_than_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            buffer![3u8, 0].into_array(),
            VarBinArray::from(vec!["alpha", "beta", "gamma", "hello_world", "delta"]).into_array(),
        )?
        .into_array();

        let pattern = ConstantArray::new("%world%", 2).into_array();
        let result = Like::try_new(dict, pattern, LikeOptions::default())?.into_array();

        assert_arrays_eq!(result, BoolArray::from_iter([true, false]), &mut ctx);
        Ok(())
    }
}
