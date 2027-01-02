// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_buffer::Alignment;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::ArrayContext;
use crate::ArrayDeserialization;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::VarBinView;
use crate::arrays::VarBinViewArray;
use crate::arrays::varbinview::BinaryView;
use crate::arrays::varbinview::VarBinViewData;
use crate::assert_arrays_eq;
use crate::buffer::BufferHandle;
use crate::builders::VarBinViewBuilder;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::scalar::Scalar;
use crate::serde::SerializeOptions;
use crate::serde::SerializedArray;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

#[test]
#[should_panic(expected = "Utf8 values must be valid UTF-8")]
fn test_from_iter_rejects_invalid_utf8() {
    VarBinViewArray::from_iter([Some([0xf0])], DType::Utf8(Nullability::NonNullable));
}

#[test]
fn test_from_iter_preserves_non_utf8_binary() {
    let array = VarBinViewArray::from_iter([Some([0xf0])], DType::Binary(Nullability::NonNullable));
    assert_eq!(array.bytes_at(0).as_slice(), &[0xf0]);
}

#[test]
pub fn varbin_view() {
    let mut ctx = SESSION.create_execution_ctx();
    let binary_arr =
        VarBinViewArray::from_iter_str(["hello world", "hello world this is a long string"]);
    assert_eq!(binary_arr.dtype(), &DType::Utf8(Nullability::NonNullable));
    assert_eq!(binary_arr.len(), 2);
    for (index, value) in ["hello world", "hello world this is a long string"]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            binary_arr.execute_scalar(index, &mut ctx).unwrap(),
            Scalar::from(value)
        );
    }
    assert_arrays_eq!(
        binary_arr,
        VarBinViewArray::from_iter_str(["hello world", "hello world this is a long string"]),
        &mut ctx
    );
}

#[test]
pub fn slice_array() {
    let mut ctx = SESSION.create_execution_ctx();
    let binary_arr =
        VarBinViewArray::from_iter_str(["hello world", "hello world this is a long string"])
            .slice(1..2)
            .unwrap();
    assert_eq!(
        binary_arr.execute_scalar(0, &mut ctx).unwrap(),
        Scalar::from("hello world this is a long string")
    );
    assert_arrays_eq!(
        binary_arr,
        VarBinViewArray::from_iter_str(["hello world this is a long string"]),
        &mut ctx
    );
}

#[test]
pub fn binary_view_size_and_alignment() {
    assert_eq!(size_of::<BinaryView>(), 16);
    assert_eq!(align_of::<BinaryView>(), 16);
}

#[test]
pub fn validate_replaces_null_views() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let views = Buffer::<BinaryView>::copy_from(vec![
        BinaryView::new_inlined(b"ololo"),
        BinaryView::new_ref(13, *b"AAAA", 0xDEAD_BEEF, 0xF000_0000),
    ]);
    let buffers: Arc<[ByteBuffer]> = Arc::new([]);
    let dtype = DType::Utf8(Nullability::Nullable);
    let buffer = BitBuffer::from_iter([true, false]);
    let validity = Validity::from_bit_buffer(buffer, Nullability::Nullable);

    let replaced =
        VarBinViewData::validate_and_fix(views.clone(), &buffers, &dtype, &validity, &mut ctx)?;
    assert_eq!(replaced[0], views[0]);
    assert_eq!(replaced[1], BinaryView::empty_view());

    let replaced =
        VarBinViewData::validate_and_fix(views, &buffers, &dtype, &Validity::AllInvalid, &mut ctx)?;
    assert!(
        replaced
            .iter()
            .all(|view| *view == BinaryView::empty_view())
    );
    Ok(())
}

#[test]
pub fn deserialize_null_views() -> VortexResult<()> {
    let views = Buffer::<BinaryView>::copy_from(vec![
        BinaryView::new_ref(14, *b"hell", 0, 0),
        BinaryView::new_ref(13, *b"AAAA", 0xDEAD_BEEF, 0xF000_0000),
    ]);
    let buffers = Arc::new([ByteBuffer::from(b"hello world ololo".to_vec())]);
    let dtype = DType::Utf8(Nullability::Nullable);
    let buffer = BitBuffer::from_iter([true, false]);
    let validity = Validity::from_bit_buffer(buffer, Nullability::Nullable);
    let session = VortexSession::empty();
    let array = VarBinViewArray::try_new(
        views.clone(),
        buffers,
        dtype.clone(),
        validity,
        &mut session.create_execution_ctx(),
    )?;

    let array_ctx = ArrayContext::empty();
    let serialized =
        array
            .clone()
            .into_array()
            .serialize(&array_ctx, &session, &SerializeOptions::default())?;

    let mut concat = ByteBufferMut::empty();
    for buf in serialized {
        concat.extend_from_slice(buf.as_ref());
    }
    let parts = SerializedArray::try_from(concat.freeze())?;
    let decoded = parts.decode(
        &dtype,
        array.len(),
        &ReadContext::new(array_ctx.to_ids()),
        &session,
    )?;

    let decoded = decoded
        .as_opt::<VarBinView>()
        .ok_or_else(|| vortex_err!("expected VarBinView"))?;
    assert_eq!(decoded.views()[0], views[0]);
    assert_eq!(decoded.views()[1], BinaryView::empty_view());
    assert_arrays_eq!(
        decoded.array(),
        VarBinViewArray::from_iter_nullable_str([Some("hello world ol"), None]),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

/// The views buffer alignment comes from untrusted wire metadata and must be checked before the
/// buffer is reinterpreted as [`BinaryView`]s.
#[test]
pub fn deserialize_rejects_underaligned_views() -> VortexResult<()> {
    let views = ByteBuffer::copy_from_aligned([0u8; 17], Alignment::of::<BinaryView>())
        .slice_unaligned(1..17);
    let buffers = [BufferHandle::new_host(views)];
    let children: [ArrayRef; 0] = [];
    let Err(error) = VarBinView.deserialize(
        ArrayDeserialization::new(
            ArrayPlugin::id(&VarBinView),
            &DType::Utf8(Nullability::NonNullable),
            1,
            &[],
            &buffers,
            &children,
        ),
        &SESSION,
    ) else {
        vortex_bail!("expected VarBinView::deserialize to reject underaligned views buffer");
    };
    assert!(
        error.to_string().contains("must be aligned to 16"),
        "{error}"
    );
    Ok(())
}

/// Validates `views` into a single data buffer as nullable UTF-8.
fn validate_utf8_views(
    buffer: &[u8],
    views: Vec<BinaryView>,
    validity: Validity,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let buffers: Arc<[ByteBuffer]> = Arc::new([ByteBuffer::from(buffer.to_vec())]);
    let views = Buffer::copy_from(views);
    let dtype = DType::Utf8(Nullability::Nullable);

    VarBinViewData::validate(&views, &buffers, &dtype, &validity, &mut ctx)
}

/// Makes a view of `buffer[start..end]` at buffer index 0.
fn view_of(buffer: &[u8], start: usize, end: usize) -> BinaryView {
    BinaryView::make_view(&buffer[start..end], 0, u32::try_from(start).unwrap())
}

#[test]
fn execute_scalar_from_overaligned_data_buffer() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let first = "https://vortex.dev/items/000000";
    let second = "https://vortex.dev/items/000001";
    let data = [first, second].concat();
    let bytes = ByteBuffer::copy_from_aligned(data.as_bytes(), Alignment::HOST_COPY);
    let views = Buffer::copy_from([
        view_of(&bytes, 0, first.len()),
        view_of(&bytes, first.len(), bytes.len()),
    ]);
    let array = VarBinViewArray::try_new(
        views,
        Arc::new([bytes]),
        DType::Utf8(Nullability::NonNullable),
        Validity::NonNullable,
        &mut ctx,
    )?;

    assert_eq!(array.execute_scalar(1, &mut ctx)?, Scalar::from(second));
    Ok(())
}

/// A compacting builder slices a partly referenced data buffer down to the referenced range,
/// which can start at any byte offset, whatever alignment the buffer carries.
#[test]
fn compaction_slices_overaligned_data_buffer() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let value = "a long value referencing the buffer";
    let data = format!("_{value}_");
    let bytes = ByteBuffer::copy_from_aligned(data.as_bytes(), Alignment::new(16));
    let views = Buffer::copy_from([view_of(&bytes, 1, 1 + value.len())]);
    let array = VarBinViewArray::try_new(
        views,
        Arc::new([bytes]),
        DType::Utf8(Nullability::NonNullable),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();

    let mut builder = VarBinViewBuilder::with_compaction_in(
        array.dtype().clone(),
        1,
        1.0,
        BufferAllocatorRef::statically_allocated(),
    );
    array.append_to_builder(&mut builder, &mut ctx)?;
    let compacted = builder.finish_into_varbinview();

    assert_eq!(compacted.data_buffers()[0].len(), value.len());
    assert_arrays_eq!(compacted, VarBinViewArray::from_iter_str([value]), &mut ctx);
    Ok(())
}

#[test]
pub fn validate_multibyte_utf8_views() -> VortexResult<()> {
    let first = "zażółć gęślą jaźń";
    let buffer = format!("{first}łódź pod mostem");
    let buffer = buffer.as_bytes();

    let views = vec![
        view_of(buffer, 0, first.len()),
        view_of(buffer, first.len(), buffer.len()),
        BinaryView::new_inlined("żółw".as_bytes()),
    ];

    validate_utf8_views(buffer, views, Validity::AllValid)
}

#[rstest]
#[case::whole(0, 18, true)]
#[case::ascii_middle(2, 16, true)]
#[case::starts_inside_char(1, 18, false)]
#[case::ends_inside_char(0, 17, false)]
pub fn validate_view_char_boundaries(
    #[case] start: usize,
    #[case] end: usize,
    #[case] valid: bool,
) {
    // "ż" is two bytes, so the buffer is 18 bytes. The first view covers the whole buffer, so the
    // second view is checked against a buffer range that is valid UTF-8 as a whole.
    let buffer = "żaaaaaaaaaaaaaaż".as_bytes();
    let views = vec![
        view_of(buffer, 0, buffer.len()),
        view_of(buffer, start, end),
    ];

    assert_eq!(
        validate_utf8_views(buffer, views, Validity::AllValid).is_ok(),
        valid
    );
}

#[test]
pub fn validate_ignores_invalid_utf8_outside_valid_views() -> VortexResult<()> {
    let buffer = b"valid string one\xffvalid string two\xff\xfe\xfd garbage bytes";

    let views = vec![
        view_of(buffer, 0, 16),
        view_of(buffer, 17, 33),
        view_of(buffer, 33, buffer.len()),
    ];
    let validity = Validity::from_bit_buffer(
        BitBuffer::from_iter([true, true, false]),
        Nullability::Nullable,
    );

    validate_utf8_views(buffer, views, validity)
}

#[test]
pub fn validate_rejects_invalid_utf8_in_valid_views() {
    let buffer = b"valid string\xffmore bytes";
    let views = vec![view_of(buffer, 0, buffer.len())];
    assert!(validate_utf8_views(buffer, views, Validity::AllValid).is_err());

    let views = vec![BinaryView::new_inlined(b"ab\xff")];
    assert!(validate_utf8_views(buffer, views, Validity::AllValid).is_err());
}
