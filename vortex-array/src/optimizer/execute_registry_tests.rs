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
use crate::arrays::scalar_fn::ScalarFnValidity;
use crate::dtype::DType;
use crate::dtype::Nullability::NonNullable;
use crate::dtype::PType;
use crate::executor::ExecutionResult;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::KernelSession;
use crate::scalar_fn::session::ScalarFnSession;
use crate::scalar_fn::session::ScalarFnSessionExt;
use crate::session::ArraySession;
use crate::session::ArraySessionExt;

fn chunked() -> VortexResult<ArrayRef> {
    let chunk = || PrimitiveArray::from_iter([1i32, 2]).into_array();
    Ok(ChunkedArray::try_new(
        [chunk(), chunk()],
        DType::Primitive(PType::I32, NonNullable),
    )?
    .into_array())
}

/// Every encoding and scalar function this crate registers for serde also registers its
/// `execute`, as does the array a `ScalarFnArray` exposes as its validity, so none relies on the
/// vtable fallback.
#[test]
fn every_built_in_encoding_and_function_registers_its_execute() {
    let session = VortexSession::empty()
        .with::<ArraySession>()
        .with::<ScalarFnSession>()
        .with::<KernelSession>();
    let kernels = session.kernels();
    let arrays = session
        .arrays()
        .registry()
        .read(|map| map.values().map(|plugin| plugin.id()).collect::<Vec<_>>());
    let scalar_fns = session
        .scalar_fns()
        .registry()
        .read(|map| map.keys().copied().collect::<Vec<_>>());
    let missing: Vec<_> = arrays
        .into_iter()
        .chain(scalar_fns)
        .chain([ScalarFnValidity.id()])
        .filter(|id| !kernels.has_execute(*id))
        .map(|id| id.as_str().to_string())
        .collect();
    assert!(missing.is_empty(), "no execute registered for {missing:?}");
}

/// A stand-in `execute` that only reports that the registry ran it.
fn from_registry(_array: ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
    vortex_bail!("executed from the registry")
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
