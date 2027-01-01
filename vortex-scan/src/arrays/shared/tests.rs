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
use vortex_array::dtype::FieldNames;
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
fn optimize_slice_and_filter_with_get_item_over_shared_terminates() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let inner = StructArray::try_new(
        FieldNames::from(["b"]),
        vec![PrimitiveArray::from_iter([10i32, 20, 30, 40]).into_array()],
        4,
        Validity::NonNullable,
    )?
    .into_array();
    let outer = StructArray::try_new(
        FieldNames::from(["a"]),
        vec![inner],
        4,
        Validity::NonNullable,
    )?
    .into_array();
    let shared = Shared::new(outer).into_array();
    let mask = Mask::from_iter([true, false, true, false]);

    // Direct and nested GetItem under Slice and Filter must reach a fixpoint without cycling.
    let sliced = shared.get_item("a")?.slice(1..3)?.optimize_ctx(&*SESSION)?;
    let nested_sliced = shared
        .get_item("a")?
        .get_item("b")?
        .slice(1..3)?
        .optimize_ctx(&*SESSION)?;
    let get_item_of_sliced = shared
        .slice(1..3)?
        .get_item("a")?
        .get_item("b")?
        .optimize_ctx(&*SESSION)?;

    let filtered = shared
        .get_item("a")?
        .filter(mask.clone())?
        .optimize_ctx(&*SESSION)?;
    let nested_filtered = shared
        .get_item("a")?
        .get_item("b")?
        .filter(mask.clone())?
        .optimize_ctx(&*SESSION)?;
    let get_item_of_filtered = shared
        .filter(mask)?
        .get_item("a")?
        .get_item("b")?
        .optimize_ctx(&*SESSION)?;

    assert_arrays_eq!(
        sliced.get_item("b")?,
        PrimitiveArray::from_iter([20i32, 30]),
        &mut ctx
    );
    assert_arrays_eq!(
        nested_sliced,
        PrimitiveArray::from_iter([20i32, 30]),
        &mut ctx
    );
    assert_arrays_eq!(
        get_item_of_sliced,
        PrimitiveArray::from_iter([20i32, 30]),
        &mut ctx
    );
    assert_arrays_eq!(
        filtered.get_item("b")?,
        PrimitiveArray::from_iter([10i32, 30]),
        &mut ctx
    );
    assert_arrays_eq!(
        nested_filtered,
        PrimitiveArray::from_iter([10i32, 30]),
        &mut ctx
    );
    assert_arrays_eq!(
        get_item_of_filtered,
        PrimitiveArray::from_iter([10i32, 30]),
        &mut ctx
    );
    Ok(())
}
