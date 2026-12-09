// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use futures::TryStreamExt;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::MapDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::session::RuntimeSession;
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

async fn round_trip_file(chunks: Vec<ArrayRef>, dtype: DType) -> VortexResult<(usize, ArrayRef)> {
    let expected = ChunkedArray::try_new(chunks, dtype)?.into_array();
    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .write(&mut bytes, expected.to_array_stream())
        .await?;
    let file_size = bytes.len();

    let file = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(bytes))?;
    let actual_chunks: Vec<ArrayRef> = file.scan()?.into_array_stream()?.try_collect().await?;
    let actual = ChunkedArray::try_new(actual_chunks, expected.dtype().clone())?.into_array();

    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok((file_size, actual))
}

#[tokio::test]
async fn constant_wide_fixed_size_list_of_nulls() -> VortexResult<()> {
    let width = 100_000u32;
    let chunk = || -> VortexResult<ArrayRef> {
        let fsl = FixedSizeListArray::try_new(
            NullArray::new(2 * width as usize).into_array(),
            width,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        Ok(StructArray::from_fields(&[("nulls", fsl)])?.into_array())
    };
    let dtype = chunk()?.dtype().clone();

    let (file_size, _) = round_trip_file(vec![chunk()?, chunk()?], dtype).await?;
    assert!(
        file_size < 4_096,
        "expected compact file for constant FSL<Null>, got {file_size} bytes"
    );
    Ok(())
}

#[tokio::test]
async fn constant_fixed_size_list_of_u32_compresses_via_compressor() -> VortexResult<()> {
    let width = 16_384u32;
    let chunk = || -> VortexResult<ArrayRef> {
        let elems: Vec<u32> = (0..width).chain(0..width).collect();
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(elems).into_array(),
            width,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        Ok(StructArray::from_fields(&[("vec", fsl)])?.into_array())
    };
    let dtype = chunk()?.dtype().clone();

    let (file_size, _) = round_trip_file(vec![chunk()?, chunk()?, chunk()?], dtype).await?;
    assert!(
        file_size < 4_096,
        "expected sequence-compressed constant FSL<u32>, got {file_size} bytes"
    );
    Ok(())
}

#[tokio::test]
async fn non_constant_fixed_size_list_replays_constant_prefix_compactly() -> VortexResult<()> {
    let width = 4_096u32;
    let constant_chunk = || -> VortexResult<ArrayRef> {
        let elems: Vec<u32> = (0..width).chain(0..width).collect();
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(elems).into_array(),
            width,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        Ok(StructArray::from_fields(&[("vec", fsl)])?.into_array())
    };
    let different_chunk = {
        let elems: Vec<u32> = (1..=width).collect();
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(elems).into_array(),
            width,
            Validity::NonNullable,
            1,
        )?
        .into_array();
        StructArray::from_fields(&[("vec", fsl)])?.into_array()
    };
    let dtype = different_chunk.dtype().clone();

    let (file_size, _) = round_trip_file(
        vec![constant_chunk()?, constant_chunk()?, different_chunk],
        dtype,
    )
    .await?;
    assert!(
        file_size < 8_192,
        "expected compact file for constant prefix + differing chunk, got {file_size} bytes"
    );
    Ok(())
}

#[tokio::test]
async fn constant_list_view_trims_unreferenced_elements() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk = |ctx: &mut vortex_array::ExecutionCtx| -> VortexResult<ArrayRef> {
        let elements = PrimitiveArray::from_iter(0u32..32_768).into_array();
        let offsets = PrimitiveArray::from_iter([32u32; 4]).into_array();
        let sizes = PrimitiveArray::from_iter([8_192u32; 4]).into_array();
        let list = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, ctx)?
            .into_array();
        // Wrap in a FixedSizeList so TableStrategy routes the column through ConstantStrategy
        // rather than splitting top-level List into ListLayout.
        let wrapped = FixedSizeListArray::try_new(list, 1, Validity::NonNullable, 4)?.into_array();
        Ok(StructArray::from_fields(&[("items", wrapped)])?.into_array())
    };
    let c0 = chunk(&mut ctx)?;
    let c1 = chunk(&mut ctx)?;
    let dtype = c0.dtype().clone();

    let (file_size, _) = round_trip_file(vec![c0, c1], dtype).await?;
    assert!(
        file_size < 4_096,
        "expected compact trimmed ListView file, got {file_size} bytes"
    );
    Ok(())
}

#[tokio::test]
async fn constant_map_round_trips_across_chunks() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let map_dtype = MapDType::try_new(
        DType::Utf8(Nullability::NonNullable),
        DType::Primitive(PType::I32, Nullability::NonNullable),
        false,
    )?;
    let chunk = |ctx: &mut vortex_array::ExecutionCtx| -> VortexResult<ArrayRef> {
        let keys = VarBinViewArray::from_iter_str(["a", "b", "a", "b"]).into_array();
        let values = PrimitiveArray::from_iter([1i32, 2, 1, 2]).into_array();
        let entries_struct = StructArray::try_new(
            FieldNames::from(["key", "value"]),
            vec![keys, values],
            4,
            Validity::NonNullable,
        )?
        .into_array();
        let entries = ListViewArray::try_new(
            entries_struct,
            PrimitiveArray::from_iter([0u32, 2]).into_array(),
            PrimitiveArray::from_iter([2u32, 2]).into_array(),
            Validity::NonNullable,
            ctx,
        )?;
        let map = MapArray::try_new(map_dtype.clone(), entries)?.into_array();
        Ok(StructArray::from_fields(&[("m", map)])?.into_array())
    };
    let c0 = chunk(&mut ctx)?;
    let c1 = chunk(&mut ctx)?;
    let dtype = c0.dtype().clone();

    round_trip_file(vec![c0, c1], dtype).await?;
    Ok(())
}
