// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Regenerate UNION and VARIANT root fixtures (no GPU needed):
//! ```sh
//! cargo run -p vortex-ffi --example union_root_fixture -- vortex-ffi/test/data/union-root.vortex vortex-ffi/test/data/variant-root.vortex
//! ```
//! Arrow union array imports are unimplemented, so C++ cannot write the UNION at test runtime.
//! Omit file statistics because UNION and VARIANT statistics builders are unimplemented.

use std::sync::Arc;

use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::UnionArray;
use vortex::array::stream::ArrayStreamExt;
use vortex::buffer::ByteBufferMut;
use vortex::dtype::Nullability;
use vortex::dtype::UnionVariants;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::scalar::Scalar;
use vortex::session::VortexSession;
use vortex_ffi::ffi_runtime;

fn main() -> VortexResult<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| vortex_err!("expected an output path"))?;
    let session = VortexSession::default().with_handle(ffi_runtime().handle());
    let number = PrimitiveArray::from_iter([10i32, 0, 30]).into_array();
    let flag = BoolArray::from_iter([false, true, false]).into_array();
    let union = UnionArray::try_new(
        PrimitiveArray::from_iter([5u8, 9, 5]).into_array(),
        UnionVariants::try_new(
            ["number", "flag"].into(),
            vec![number.dtype().clone(), flag.dtype().clone()],
            vec![5, 9],
        )?,
        vec![number, flag],
    )?
    .into_array();
    write_fixture(&session, union, path)?;
    if let Some(path) = std::env::args_os().nth(2) {
        let variant = ConstantArray::new(
            Scalar::variant(Scalar::primitive(7i32, Nullability::NonNullable)),
            1,
        )
        .into_array();
        write_fixture(&session, variant, path)?;
    }
    Ok(())
}

fn write_fixture(
    session: &VortexSession,
    array: ArrayRef,
    path: impl AsRef<std::path::Path>,
) -> VortexResult<()> {
    let mut bytes = ByteBufferMut::empty();
    ffi_runtime().block_on(
        session
            .write_options()
            .disable_editions()
            .with_file_statistics(vec![])
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .write(&mut bytes, array.to_array_stream()),
    )?;
    let bytes = bytes.freeze();
    let file = session.open_options().open_buffer(bytes.clone())?;
    let scanned = ffi_runtime().block_on(file.scan()?.into_array_stream()?.read_all())?;
    vortex_ensure!(
        scanned.dtype() == array.dtype(),
        "fixture dtype must round-trip"
    );
    std::fs::write(path, bytes)?;
    Ok(())
}
