// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Regression test for [issue #12570]: a dictionary layout whose values child declares more rows
//! than its codes type can address must fail to read with a [`vortex_error::VortexError`]. The
//! reader decodes every value, so before the fix a constant values array with a corrupted row
//! count of about 1.2 billion was canonicalized in full and ran out of memory.
//!
//! [issue #12570]: https://github.com/vortex-data/vortex/issues/12570

use std::sync::LazyLock;

use flatbuffers::root;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::PType;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_file::EOF_SIZE;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::POSTSCRIPT_LEN_BYTES;
use vortex_file::VERSION_BYTES;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_file::flatbuffers::footer as fb_footer;
use vortex_io::session::RuntimeSession;
use vortex_layout::LayoutRef;
use vortex_layout::flatbuffers::layout as fb_layout;
use vortex_layout::layouts::dict::Dict;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

use crate::common::enable_all_registered_array_encodings;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    vortex_file::register_default_encodings(&session);
    enable_all_registered_array_encodings(&session);

    session
});

/// Returns the child indices from `layout` to the first dictionary layout with a single value,
/// and the type of its codes.
fn single_value_dict(layout: &LayoutRef) -> VortexResult<Option<(Vec<usize>, PType)>> {
    if layout.is::<Dict>() {
        let children = layout.children()?;
        if children[0].row_count() == 1 {
            return Ok(Some((vec![], PType::try_from(children[1].dtype())?)));
        }
    }
    for (idx, child) in layout.children()?.iter().enumerate() {
        if let Some((mut path, codes_ptype)) = single_value_dict(child)? {
            path.insert(0, idx);
            return Ok(Some((path, codes_ptype)));
        }
    }
    Ok(None)
}

/// Overwrites the row count of the values child of the dictionary layout at `path`.
fn set_dict_values_row_count(bytes: &mut [u8], path: &[usize], row_count: u64) -> VortexResult<()> {
    let eof = bytes.len() - EOF_SIZE;
    let mut postscript_len = [0u8; POSTSCRIPT_LEN_BYTES];
    postscript_len.copy_from_slice(&bytes[eof + VERSION_BYTES..][..POSTSCRIPT_LEN_BYTES]);
    let postscript_len = usize::from(u16::from_le_bytes(postscript_len));
    let postscript = root::<fb_footer::Postscript>(&bytes[eof - postscript_len..eof])?;
    let segment = postscript
        .layout()
        .ok_or_else(|| vortex_err!("postscript has no layout segment"))?;
    let layout_start = usize::try_from(segment.offset())?;
    let layout_end = layout_start + usize::try_from(segment.length())?;

    let mut layout = root::<fb_layout::Layout>(&bytes[layout_start..layout_end])?;
    // Child 0 of a dictionary layout is its values.
    for &idx in path.iter().chain([0].iter()) {
        layout = layout
            .children()
            .ok_or_else(|| vortex_err!("layout has no children"))?
            .get(idx);
    }
    let field = usize::from(layout._tab.vtable().get(fb_layout::Layout::VT_ROW_COUNT));
    assert_ne!(
        field, 0,
        "the values row count must be stored in the layout"
    );
    let position = layout_start + layout._tab.loc() + field;
    bytes[position..position + size_of::<u64>()].copy_from_slice(&row_count.to_le_bytes());
    Ok(())
}

async fn read_all(bytes: Vec<u8>) -> VortexResult<()> {
    SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(bytes))?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    Ok(())
}

#[tokio::test]
async fn scan_rejects_dict_values_that_codes_cannot_address() -> VortexResult<()> {
    // A one-byte dictionary limit starts a new dictionary for each value. A dictionary with one
    // value writes it as a constant array, which decodes to whatever row count its layout declares.
    let array = VarBinViewArray::from_iter_str(["a", "a", "b", "b"]).into_array();
    let strategy = WriteStrategyBuilder::from_session(&SESSION)
        .with_dict_max_bytes(1)
        .build();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(strategy)
        .write(&mut buf, array.to_array_stream())
        .await?;
    let valid = ByteBuffer::from(buf).as_slice().to_vec();
    read_all(valid.clone()).await?;

    let file = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(valid.clone()))?;
    let (path, codes_ptype) = single_value_dict(file.footer().layout())?
        .ok_or_else(|| vortex_err!("the file must have a dictionary layout with one value"))?;

    // One value more than the codes can address.
    let row_count = codes_ptype.max_value_as_u64() + 2;
    let mut corrupted = valid;
    set_dict_values_row_count(&mut corrupted, &path, row_count)?;

    let err = read_all(corrupted)
        .await
        .expect_err("a dictionary with more values than its codes can address must be rejected");
    assert!(
        err.to_string().contains(&format!(
            "{row_count} values, more than {codes_ptype} codes"
        )),
        "unexpected error: {err}"
    );
    Ok(())
}
