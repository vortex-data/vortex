// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks that the executor runs an encoding's `execute` from the session's registry.

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ArrayVTable;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::PrimitiveArray;
use crate::dtype::DType;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::PType;
use crate::executor::ExecutionResult;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::KernelSession;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::cast::Cast;

fn chunked() -> VortexResult<ArrayRef> {
    let chunk = || PrimitiveArray::from_iter([1i32, 2]).into_array();
    Ok(ChunkedArray::try_new(
        [chunk(), chunk()],
        DType::Primitive(PType::I32, NonNullable),
    )?
    .into_array())
}

/// A stand-in `execute` that only reports that the registry ran it.
fn from_registry(_array: ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
    vortex_bail!("executed from the registry")
}

#[test]
fn built_in_encodings_and_functions_register_their_execute() {
    let session = VortexSession::empty().with::<KernelSession>();
    let kernels = session.kernels();
    assert!(kernels.has_execute(Chunked.id()));
    assert!(kernels.has_execute(Cast.id()));
}

#[test]
fn execute_runs_from_the_registry() -> VortexResult<()> {
    let session = VortexSession::empty().with::<KernelSession>();
    session
        .kernels()
        .register_execute_fn(Chunked.id(), from_registry);

    let error = chunked()?
        .execute::<Canonical>(&mut session.create_execution_ctx())
        .err()
        .map(|error| error.to_string());
    assert!(error.is_some_and(|error| error.contains("executed from the registry")));
    Ok(())
}

#[test]
fn an_unregistered_encoding_runs_its_own_execute() -> VortexResult<()> {
    // No `execute` is registered in an empty kernel session, so the vtable's own runs.
    let session = VortexSession::empty().with_some(KernelSession::empty());
    let canonical = chunked()?.execute::<Canonical>(&mut session.create_execution_ctx())?;
    assert_eq!(canonical.into_array().len(), 4);
    Ok(())
}
