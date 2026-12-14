// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! File round-trip and size-bound tests for constant nested columns.
//!
//! Covers cross-chunk constant detection, constant prefix replay, and compressor size bounds
//! through the default `vortex-file` write strategy.

use std::sync::LazyLock;

use futures::TryStreamExt;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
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

/// Returns deterministic pseudo-random `u32` values so incompressible data cannot hide retained
/// buffers behind integer compression.
fn pseudorandom_u32s(mut state: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        })
        .collect()
}

/// Writes `chunks` to an in-memory Vortex file, reads it back, verifies equality, and returns the
/// serialized file size in bytes.
async fn round_trip_file_bytes(chunks: Vec<ArrayRef>, dtype: DType) -> VortexResult<usize> {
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

    Ok(file_size)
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

    let file_size = round_trip_file_bytes(vec![chunk()?, chunk()?], dtype).await?;

    assert!(
        file_size < 4_096,
        "expected file size < 4096 bytes for constant FSL<Null>, got {file_size}"
    );

    Ok(())
}

#[tokio::test]
async fn constant_fixed_size_list_of_u32_compresses_via_compressor() -> VortexResult<()> {
    let width = 16_384u32;
    let chunk = || -> VortexResult<ArrayRef> {
        let elements: Vec<u32> = (0..width).chain(0..width).collect();
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(elements).into_array(),
            width,
            Validity::NonNullable,
            2,
        )?
        .into_array();

        Ok(StructArray::from_fields(&[("vec", fsl)])?.into_array())
    };
    let dtype = chunk()?.dtype().clone();

    let file_size = round_trip_file_bytes(vec![chunk()?, chunk()?, chunk()?], dtype).await?;

    assert!(
        file_size < 4_096,
        "expected file size < 4096 bytes for sequence-compressed constant FSL<u32>, got {file_size}"
    );

    Ok(())
}

#[tokio::test]
async fn non_constant_fixed_size_list_replays_constant_prefix() -> VortexResult<()> {
    let width = 4_096u32;
    let constant_chunk = || -> VortexResult<ArrayRef> {
        let elements: Vec<u32> = (0..width).chain(0..width).collect();
        let fsl = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(elements).into_array(),
            width,
            Validity::NonNullable,
            2,
        )?
        .into_array();

        Ok(StructArray::from_fields(&[("vec", fsl)])?.into_array())
    };
    let different_elements: Vec<u32> = (100..100 + width).collect();
    let different_fsl = FixedSizeListArray::try_new(
        PrimitiveArray::from_iter(different_elements).into_array(),
        width,
        Validity::NonNullable,
        1,
    )?
    .into_array();
    let different_chunk = StructArray::from_fields(&[("vec", different_fsl)])?.into_array();
    let dtype = different_chunk.dtype().clone();

    round_trip_file_bytes(
        vec![constant_chunk()?, constant_chunk()?, different_chunk],
        dtype,
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn constant_list_view_trims_unreferenced_elements() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let chunk = |ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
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
    let first_chunk = chunk(&mut ctx)?;
    let second_chunk = chunk(&mut ctx)?;
    let dtype = first_chunk.dtype().clone();

    let file_size = round_trip_file_bytes(vec![first_chunk, second_chunk], dtype).await?;

    assert!(
        file_size < 4_096,
        "expected file size < 4096 bytes for trimmed constant ListView, got {file_size}"
    );

    Ok(())
}

#[tokio::test]
async fn constant_gapped_list_view_drops_interior_elements() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let gap_len = 100_000u32;
    let elements_data = pseudorandom_u32s(0x1234_5678, gap_len as usize);

    let chunk = |ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
        let elements = PrimitiveArray::from_iter(elements_data.iter().copied()).into_array();
        let last = gap_len - 1;
        let offsets = PrimitiveArray::from_iter([0u32, last, 0, last]).into_array();
        let sizes = PrimitiveArray::from_iter([1u32, 1, 1, 1]).into_array();
        let list = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, ctx)?
            .into_array();
        let wrapped = FixedSizeListArray::try_new(list, 2, Validity::NonNullable, 2)?.into_array();

        Ok(StructArray::from_fields(&[("items", wrapped)])?.into_array())
    };
    let first_chunk = chunk(&mut ctx)?;
    let second_chunk = chunk(&mut ctx)?;
    let dtype = first_chunk.dtype().clone();

    let file_size = round_trip_file_bytes(vec![first_chunk, second_chunk], dtype).await?;

    assert!(
        file_size < 4_096,
        "expected file size < 4096 bytes after dropping 400 KiB interior ListView gap, got {file_size}"
    );

    Ok(())
}

#[tokio::test]
async fn non_constant_fixed_size_list_prefix_crossing_block_boundary() -> VortexResult<()> {
    let width = 32u32;
    let prefix_rows = 8_192usize;
    let row = pseudorandom_u32s(0x9e37_79b9, width as usize);
    let prefix_elements: Vec<u32> = std::iter::repeat_n(&row, prefix_rows)
        .flat_map(|r| r.iter().copied())
        .collect();
    let prefix_fsl = FixedSizeListArray::try_new(
        PrimitiveArray::from_iter(prefix_elements).into_array(),
        width,
        Validity::NonNullable,
        prefix_rows,
    )?
    .into_array();
    let prefix_chunk = StructArray::from_fields(&[("vec", prefix_fsl)])?.into_array();

    let different_row: Vec<u32> = row.iter().map(|v| v ^ 0xffff_ffff).collect();
    let different_fsl = FixedSizeListArray::try_new(
        PrimitiveArray::from_iter(different_row).into_array(),
        width,
        Validity::NonNullable,
        1,
    )?
    .into_array();
    let different_chunk = StructArray::from_fields(&[("vec", different_fsl)])?.into_array();
    let dtype = prefix_chunk.dtype().clone();

    let file_size = round_trip_file_bytes(vec![prefix_chunk, different_chunk], dtype).await?;

    assert!(
        file_size < 8_192,
        "expected file size < 8192 bytes for 8192-row constant FSL prefix + 1 differing row, got {file_size}"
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
    let chunk = |ctx: &mut ExecutionCtx| -> VortexResult<ArrayRef> {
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
    let first_chunk = chunk(&mut ctx)?;
    let second_chunk = chunk(&mut ctx)?;
    let dtype = first_chunk.dtype().clone();

    round_trip_file_bytes(vec![first_chunk, second_chunk], dtype).await?;

    Ok(())
}
