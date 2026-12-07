// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::nullable_union_array;
use super::union_array;
use super::variants;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::PrimitiveArray;
use crate::arrays::UnionArray;
use crate::builtins::ArrayBuiltins;
use crate::dtype::Nullability;
use crate::scalar::Scalar;
use crate::session::ArraySession;

static SESSION: LazyLock<VortexSession> =
    LazyLock::new(|| VortexSession::empty().with::<ArraySession>());

#[test]
fn take_filtered_union_with_nullable_indices() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let union = union_array()?
        .into_array()
        .filter(Mask::from_iter([true, false, true]))?
        .take(PrimitiveArray::from_option_iter([Some(0u64)]).into_array())?
        .execute::<UnionArray>(&mut ctx)?;

    assert_eq!(
        union.execute_scalar(0, &mut ctx)?,
        Scalar::union(variants()?, 5, 10i32.into(), Nullability::Nullable)?
    );
    Ok(())
}

#[test]
fn cast_nullable_union_with_null_to_non_nullable_fails() -> VortexResult<()> {
    let array = nullable_union_array()?.into_array();
    let target = array.dtype().as_nonnullable();
    assert!(
        array
            .cast(target)?
            .execute::<UnionArray>(&mut SESSION.create_execution_ctx())
            .is_err()
    );
    Ok(())
}
