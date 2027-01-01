// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

#[test]
fn shared_array_caches_on_canonicalize() -> VortexResult<()> {
    let array = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable).into_array();
    let shared = Shared::new(array);

    let mut ctx = SESSION.create_execution_ctx();

    let first = shared.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

    // Second call should return cached without invoking the closure.
    let second = shared.get_or_compute(|_| panic!("should not execute twice"))?;

    assert!(ArrayRef::ptr_eq(&first, &second));
    assert_arrays_eq!(first, PrimitiveArray::from_iter([1i32, 2, 3]), &mut ctx);

    Ok(())
}

#[test]
fn optimize_field_of_sliced_or_filtered_shared_struct() -> VortexResult<()> {
    let field = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
    let shared = Shared::new(StructArray::from_fields(&[("a", field)])?.into_array()).into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let sliced = shared.slice(1..3)?.get_item("a")?.optimize_ctx(&SESSION)?;
    assert_arrays_eq!(sliced, PrimitiveArray::from_iter([2i32, 3]), &mut ctx);

    let mask = Mask::from_iter([true, false, true]);
    let filtered = shared.filter(mask)?.get_item("a")?.optimize_ctx(&SESSION)?;
    assert_arrays_eq!(filtered, PrimitiveArray::from_iter([1i32, 3]), &mut ctx);

    Ok(())
}
