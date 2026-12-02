// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;
use crate::arrays::shared::SharedArraySlotsExt;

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

fn scan_session() -> VortexSession {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
}

/// `Widen` has a compare kernel for a constant, so the comparison runs over the shared source
/// without computing the shared value.
#[test]
fn scalar_fn_runs_source_kernel_without_computing_shared() -> VortexResult<()> {
    let session = scan_session();
    let mut ctx = session.create_execution_ctx();
    let source = WidenArray::encode(PrimitiveArray::from_iter([1i64, 2, 3]), &mut ctx)?;
    let shared = Shared::new(source);

    let result = shared
        .clone()
        .into_array()
        .compare(
            ConstantArray::new(2i64, 3).into_array(),
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
        )?
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert_arrays_eq!(result, BoolArray::from_iter([false, false, true]), &mut ctx);
    assert!(!shared.is_computed());
    assert!(ArrayRef::ptr_eq(
        shared.current_array_ref(),
        shared.source()
    ));
    Ok(())
}

/// No kernel compares `Widen` with a non-constant array, so the shared value is computed.
#[test]
fn scalar_fn_without_source_kernel_computes_shared() -> VortexResult<()> {
    let session = scan_session();
    let mut ctx = session.create_execution_ctx();
    let source = WidenArray::encode(PrimitiveArray::from_iter([1i64, 2, 3]), &mut ctx)?;
    let shared = Shared::new(source);

    let result = shared
        .clone()
        .into_array()
        .compare(
            PrimitiveArray::from_iter([2i64, 2, 2]).into_array(),
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
        )?
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert_arrays_eq!(result, BoolArray::from_iter([false, false, true]), &mut ctx);
    assert!(shared.is_computed());
    Ok(())
}
