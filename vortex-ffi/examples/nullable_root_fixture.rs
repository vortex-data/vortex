// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Regenerate the nullable-root cuDF regression fixture (no GPU needed):
//! ```sh
//! cargo run -p vortex-ffi --example nullable_root_fixture -- vortex-ffi/test/data/nullable-root.vortex
//! ```
//! The regular file writer rejects nullable top-level structs in FileStatsAccumulator.
//! Serialize a canonical array into a flat layout and footer to exercise the reader without
//! changing that writer policy or adding a product-code test seam.

use vortex::VortexSessionDefault;
use vortex::array::ArrayContext;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::array::serde::SerializeOptions;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::validity::Validity;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBuffer;
use vortex::buffer::buffer;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::Footer;
use vortex::file::MAGIC_BYTES;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::SegmentSpec;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::layouts::flat::FlatLayout;
use vortex::layout::segments::SegmentId;
use vortex::session::VortexSession;
use vortex::session::registry::ReadContext;
use vortex_ffi::ffi_runtime;

fn main() -> VortexResult<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| vortex_err!("expected an output path"))?;
    let session = VortexSession::default().with_handle(ffi_runtime().handle());
    let validity = Validity::Array(BoolArray::from_iter([true, false, true, true]).into_array());
    let array = StructArray::try_new(
        ["key"].into(),
        vec![PrimitiveArray::new(buffer![10i32, 20, 30, 40], Validity::NonNullable).into_array()],
        4,
        validity,
    )?
    .into_array();
    let ctx = ArrayContext::default();
    let buffers = array.serialize(&ctx, &session, &SerializeOptions::default())?;
    let mut bytes = MAGIC_BYTES.to_vec();
    bytes.resize(64, 0);
    let offset = bytes.len() as u64;
    for buffer in buffers {
        bytes.extend_from_slice(&buffer);
    }
    let segment = SegmentSpec {
        offset,
        length: u32::try_from(bytes.len() as u64 - offset)?,
        alignment: Alignment::new(64),
    };
    let read_ctx = ReadContext::new(ctx.to_ids());
    let layout = FlatLayout::new(
        4,
        array.dtype().clone(),
        SegmentId::from(0),
        read_ctx.clone(),
    );
    let footer = Footer::new(layout.into_layout(), [segment].into(), None, read_ctx);
    for buffer in footer
        .into_serializer(&session)
        .with_offset(bytes.len() as u64)
        .serialize()?
    {
        bytes.extend_from_slice(&buffer);
    }
    let file = session
        .open_options()
        .open_buffer(ByteBuffer::copy_from(&bytes))?;
    let scanned = ffi_runtime().block_on(file.scan()?.into_array_stream()?.read_all())?;
    vortex_ensure!(
        scanned.dtype() == array.dtype(),
        "fixture dtype must round-trip"
    );
    std::fs::write(path, bytes)?;
    Ok(())
}
