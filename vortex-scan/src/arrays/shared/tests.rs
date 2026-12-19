// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Filter;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_functions::zip::Zip;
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

fn shared_struct() -> VortexResult<ArrayRef> {
    let fields = StructArray::from_fields(&[
        (
            "a",
            PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]).into_array(),
        ),
        (
            "b",
            PrimitiveArray::from_iter([6i32, 7, 8, 9, 10]).into_array(),
        ),
    ])?;
    Ok(Shared::new(fields.into_array()).into_array())
}

#[test]
fn optimize_get_item_of_sliced_shared_struct() -> VortexResult<()> {
    let array = shared_struct()?.slice(1..4)?.get_item("b")?;

    let optimized = array.optimize_ctx(&*SESSION)?;

    assert_arrays_eq!(
        optimized,
        PrimitiveArray::from_iter([7i32, 8, 9]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn optimize_get_item_of_filtered_shared_struct() -> VortexResult<()> {
    let mask = Mask::from_iter([true, false, true, false, true]);
    let array = shared_struct()?.filter(mask)?.get_item("b")?;

    let optimized = array.optimize_ctx(&*SESSION)?;

    assert_arrays_eq!(
        optimized,
        PrimitiveArray::from_iter([6i32, 8, 10]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

fn zipped_shared_struct() -> VortexResult<ArrayRef> {
    let other = StructArray::from_fields(&[
        (
            "a",
            PrimitiveArray::from_iter([11i32, 12, 13, 14, 15]).into_array(),
        ),
        (
            "b",
            PrimitiveArray::from_iter([16i32, 17, 18, 19, 20]).into_array(),
        ),
    ])?;
    let mask = BoolArray::from_iter([true, false, true, false, true]).into_array();
    Ok(Zip::try_new(shared_struct()?, other.into_array(), mask)?.into_array())
}

#[test]
fn optimize_slice_of_get_item_of_struct_scalar_fn_pushes_slice_down() -> VortexResult<()> {
    let array = zipped_shared_struct()?.get_item("b")?.slice(1..4)?;

    let optimized = array.optimize_ctx(&*SESSION)?;

    assert!(!optimized.is::<Slice>(), "{}", optimized.display_tree());
    assert_arrays_eq!(
        optimized,
        PrimitiveArray::from_iter([17i32, 8, 19]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn optimize_filter_of_get_item_of_struct_scalar_fn_pushes_filter_down() -> VortexResult<()> {
    let mask = Mask::from_iter([false, true, true, false, true]);
    let array = zipped_shared_struct()?.get_item("b")?.filter(mask)?;

    let optimized = array.optimize_ctx(&*SESSION)?;

    assert!(!optimized.is::<Filter>(), "{}", optimized.display_tree());
    assert_arrays_eq!(
        optimized,
        PrimitiveArray::from_iter([17i32, 8, 10]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}
