// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Generate a legacy file with i128 buffers for decimal precisions 15 and 9.
//! Current writers use canonical widths for both precisions.

use vortex::VortexSessionDefault;
use vortex::array::ArrayContext;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::StructArray;
use vortex::array::serde::SerializeOptions;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::validity::Validity;
use vortex::buffer::Alignment;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DecimalDType;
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
    let columns = |p15, p9| -> VortexResult<_> {
        StructArray::try_new(
            ["d15", "d9"].into(),
            vec![
                DecimalArray::from_option_iter(
                    [
                        Some(0i128),
                        Some(999_999_999_999_999),
                        Some(-999_999_999_999_999),
                        None,
                    ],
                    DecimalDType::new(p15, 2),
                )
                .into_array(),
                DecimalArray::from_option_iter(
                    [Some(0i128), Some(999_999_999), Some(-999_999_999), None],
                    DecimalDType::new(p9, 2),
                )
                .into_array(),
            ],
            4,
            Validity::NonNullable,
        )
    };
    // Decimal node metadata records the physical width. The flat layout supplies the logical dtype.
    let physical = columns(38, 38)?.into_array();
    let expected = columns(15, 9)?.into_array();
    let ctx = ArrayContext::default();
    let buffers = physical.serialize(&ctx, &session, &SerializeOptions::default())?;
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
        expected.dtype().clone(),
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
        scanned.dtype() == expected.dtype() && scanned.len() == expected.len(),
        "fixture schema or row count changed"
    );
    let mut ctx = session.create_execution_ctx();
    for row in 0..expected.len() {
        vortex_ensure!(
            scanned.execute_scalar(row, &mut ctx)? == expected.execute_scalar(row, &mut ctx)?,
            "fixture row {row} did not round-trip"
        );
    }
    std::fs::write(path, bytes)?;
    Ok(())
}
