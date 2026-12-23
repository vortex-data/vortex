// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::ArrayRef;
use crate::array::ArrayView;
use crate::arrays::ListView;
use crate::arrays::map::Map;
use crate::arrays::map::MapArrayExt;
use crate::arrays::map::MapArraySlotsExt;
use crate::arrays::map::compute::rebuild_map_from_array;
use crate::dtype::DType;
use crate::dtype::MapDType;
use crate::executor::ExecutionCtx;
use crate::kernel::SupportsFn;
use crate::scalar_fn::builtin::cast::CastKernel;
use crate::scalar_fn::builtin::cast::CastReduce;
use crate::scalar_fn::builtin::cast::cast_supported;

fn prepare_map_cast_target(dtype: &DType) -> Option<(MapDType, DType)> {
    let target_map_dtype = dtype.as_map_opt()?;
    let target_entries_dtype = DType::List(
        Arc::new(target_map_dtype.entries_dtype()),
        dtype.nullability(),
    );
    Some((target_map_dtype.clone(), target_entries_dtype))
}

impl CastReduce for Map {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        let Some((target_map_dtype, target_entries_dtype)) = prepare_map_cast_target(dtype) else {
            return Ok(None);
        };
        if target_map_dtype.keys_sorted() && !array.keys_sorted() {
            // Defer error to execution so dead branches do not fail optimization.
            return Ok(None);
        }

        let Some(entries) = <ListView as CastReduce>::cast(
            array.entries().as_::<ListView>(),
            &target_entries_dtype,
        )?
        else {
            return Ok(None);
        };

        rebuild_map_from_array(target_map_dtype, entries).map(Some)
    }
}

impl CastKernel for Map {
    fn supports(supports: SupportsFn<'_>, source: &DType, target: &DType) -> bool {
        match (source, target) {
            // Map keys cannot be asserted sorted by a cast, and the entries cast as a struct.
            (DType::Map(source, _), DType::Map(target, _)) => {
                (source.keys_sorted() || !target.keys_sorted())
                    && cast_supported(supports, &source.entries_dtype(), &target.entries_dtype())
            }
            _ => false,
        }
    }

    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some((target_map_dtype, target_entries_dtype)) = prepare_map_cast_target(dtype) else {
            return Ok(None);
        };
        if target_map_dtype.keys_sorted() && !array.keys_sorted() {
            vortex_bail!(
                "Cannot cast {} to {dtype}: source does not assert sorted map keys",
                array.dtype()
            );
        }

        let Some(entries) = <ListView as CastKernel>::cast(
            array.entries().as_::<ListView>(),
            &target_entries_dtype,
            ctx,
        )?
        else {
            return Ok(None);
        };

        rebuild_map_from_array(target_map_dtype, entries).map(Some)
    }
}
