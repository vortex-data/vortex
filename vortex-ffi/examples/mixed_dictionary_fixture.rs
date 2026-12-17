// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Write an uncompressed dict/plain fixture for the C++ partition regression (no GPU needed).
//!
//! Regenerate from the repository root:
//! ```sh
//! cargo run -p vortex-ffi --example mixed_dictionary_fixture -- vortex-ffi/test/data/mixed-dictionary.vortex
//! cargo run -p vortex-ffi --example mixed_dictionary_fixture -- vortex-ffi/test/data/mixed-dictionary-strings.vortex --strings
//! ```
//! Add `--struct` to write the struct-root cuDF fixtures `mixed-dictionary-struct.vortex`
//! and `mixed-dictionary-strings-struct.vortex`, respectively.

use std::sync::Arc;

use futures::TryStreamExt;
use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinView;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::stream::ArrayStreamAdapter;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::session::VortexSession;
use vortex_ffi::ffi_runtime;

#[path = "../tests/support/mixed_dictionary.rs"]
mod mixed_dictionary;

fn main() -> VortexResult<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| vortex_err!("expected an output path"))?;
    let session = VortexSession::default().with_handle(ffi_runtime().handle());
    let strings = std::env::args_os().skip(2).any(|arg| arg == "--strings");
    let struct_root = std::env::args_os().skip(2).any(|arg| arg == "--struct");
    let [dictionary, plain] = if strings {
        mixed_dictionary::string_fixture_arrays()?
    } else {
        mixed_dictionary::fixture_arrays()?
    };
    let [dictionary, plain] = if struct_root {
        [
            StructArray::from_fields(&[("value", dictionary)])?.into_array(),
            StructArray::from_fields(&[("value", plain)])?.into_array(),
        ]
    } else {
        [dictionary, plain]
    };
    let stream = ArrayStreamAdapter::new(
        plain.dtype().clone(),
        futures::stream::iter([Ok(dictionary), Ok(plain)]),
    );
    let mut bytes = ByteBufferMut::empty();
    ffi_runtime().block_on(
        session
            .write_options()
            .with_strategy(Arc::new(ChunkedLayoutStrategy::new(
                FlatLayoutStrategy::default(),
            )))
            .write(&mut bytes, stream),
    )?;
    let bytes = bytes.freeze();
    let file = session.open_options().open_buffer(bytes.clone())?;
    let chunks: Vec<_> = ffi_runtime().block_on(file.scan()?.into_array_stream()?.try_collect())?;
    let chunks = if struct_root {
        chunks
            .into_iter()
            .map(|chunk| {
                chunk
                    .execute::<StructArray>(&mut session.create_execution_ctx())?
                    .unmasked_field_opt(0)
                    .cloned()
                    .ok_or_else(|| vortex_err!("fixture field missing"))
            })
            .collect::<VortexResult<Vec<_>>>()?
    } else {
        chunks
    };
    vortex_ensure!(
        chunks.len() == 2
            && chunks[0].is::<Dict>()
            && if strings {
                chunks[1].is::<VarBinView>()
            } else {
                chunks[1].is::<Primitive>()
            },
        "fixture must contain a dictionary chunk followed by a plain chunk"
    );
    std::fs::write(path, bytes)?;
    Ok(())
}
