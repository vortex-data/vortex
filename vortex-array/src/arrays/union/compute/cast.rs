// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::PrimitiveArray;
use crate::arrays::Union;
use crate::arrays::UnionArray;
use crate::arrays::union::UnionArrayExt;
use crate::arrays::union::UnionArraySlotsExt;
use crate::arrays::union::union_type_ids_dtype;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::scalar_fn::builtin::cast::CastKernel;

/// Changes the outer nullability of a union whose variants stay the same.
///
/// The type IDs carry the union's validity, so casting them changes the outer nullability and
/// fails if a cast to non-nullable meets a null row.
impl CastKernel for Union {
    fn cast(
        array: ArrayView<'_, Union>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let DType::Union(variants, nullability) = dtype else {
            return Ok(None);
        };
        if variants != array.variants() {
            return Ok(None);
        }

        let type_ids = array
            .type_ids()
            .cast(union_type_ids_dtype(*nullability))?
            .execute::<PrimitiveArray>(ctx)?
            .into_array();
        UnionArray::try_new(type_ids, variants.clone(), array.iter_children().cloned())
            .map(|union| Some(union.into_array()))
    }
}
