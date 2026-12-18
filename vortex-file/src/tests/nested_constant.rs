// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Round trips for nested columns that start with a constant run.
//!
//! Size limits apply to the entire file, including metadata. The wide list tests count scalar
//! reads before comparing the results so the assertions themselves cannot affect the count.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::test_harness::FixedSizeListProbes;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EditionId;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2025_05_0;
use vortex_edition::declarations::core::CORE_2025_10_0;
use vortex_error::VortexResult;
use vortex_io::session::RuntimeSession;
use vortex_layout::session::LayoutSession;
use vortex_session::SessionExt;
use vortex_session::VortexSession;

use super::SESSION;
use crate::OpenOptionsSessionExt;
use crate::WriteOptionsSessionExt;
use crate::WriteStrategyBuilder;

fn chunks(chunks: Vec<ArrayRef>) -> VortexResult<ArrayRef> {
    let dtype = chunks[0].dtype().clone();
    Ok(ChunkedArray::try_new(chunks, dtype)?.into_array())
}

fn lists(elements: ArrayRef, width: u32) -> VortexResult<ArrayRef> {
    let len = elements.len() / width as usize;
    Ok(FixedSizeListArray::try_new(elements, width, Validity::NonNullable, len)?.into_array())
}

async fn round_trip(
    session: &VortexSession,
    input: &ArrayRef,
    expected: &ArrayRef,
    max_bytes: usize,
) -> VortexResult<()> {
    let actual = write_and_read(session, input, max_bytes).await?;
    assert_arrays_eq!(&actual, expected, &mut session.create_execution_ctx());
    Ok(())
}

async fn write_and_read(
    session: &VortexSession,
    input: &ArrayRef,
    max_bytes: usize,
) -> VortexResult<ArrayRef> {
    let mut bytes = ByteBufferMut::empty();
    session
        .write_options()
        .write(&mut bytes, input.to_array_stream())
        .await?;
    assert!(bytes.len() < max_bytes, "file was {} bytes", bytes.len());

    let file = session.open_options().open_buffer(bytes)?;
    file.scan()?.into_array_stream()?.read_all().await
}

fn session_with_edition(edition: EditionId) -> VortexResult<VortexSession> {
    let session = VortexSession::empty()
        .with::<EditionSession>()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    for declaration in EDITION_DECLARATIONS {
        session.register_edition(declaration)?;
    }
    session.enable_edition(edition)?;

    Ok(session)
}

#[rstest]
#[case::packed(CORE_2025_05_0)]
#[case::views(CORE_2025_10_0)]
#[tokio::test]
async fn overlapping_inner_lists_follow_the_write_edition(
    #[case] edition: EditionId,
) -> VortexResult<()> {
    let session = session_with_edition(edition)?;
    let mut ctx = session.create_execution_ctx();

    // The two inner lists, [1] and [1, 2], share the first element.
    let inner = ListViewArray::try_new(
        buffer![1i32, 2].into_array(),
        buffer![0u32, 0].into_array(),
        buffer![1u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?;
    let row = ListViewArray::try_new(
        inner.into_array(),
        buffer![0u32].into_array(),
        buffer![2u32].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let input = chunks(vec![row.clone(), row])?;

    round_trip(&session, &input, &input, usize::MAX).await
}

#[tokio::test]
async fn wide_u32_lists_use_core_2025_10_encodings() -> VortexResult<()> {
    // The edition restricts which encodings the writer can use. The current reader reads the file.
    let session = session_with_edition(CORE_2025_10_0)?;

    let elements = PrimitiveArray::from_iter((0..16_384u32).cycle().take(4 * 16_384));
    let batch = lists(elements.into_array(), 16_384)?;
    let input = chunks(vec![batch.clone(), batch])?;

    let row_bytes = 16_384 * size_of::<u32>();
    let probes = session.get::<FixedSizeListProbes>();
    let actual = write_and_read(&session, &input, row_bytes).await?;
    assert_eq!(probes.count(), 0);

    let rewritten = write_and_read(&session, &actual, row_bytes).await?;
    assert_eq!(probes.count(), 0);

    let mut ctx = session.create_execution_ctx();
    assert_arrays_eq!(&actual, &input, &mut ctx);
    assert_arrays_eq!(&rewritten, &input, &mut ctx);
    Ok(())
}

#[tokio::test]
async fn wide_mismatched_lists_replay_without_scalar_probes() -> VortexResult<()> {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    crate::enable_all_registered_array_encodings(&session);
    let probes = session.get::<FixedSizeListProbes>();
    let elements = PrimitiveArray::from_iter((0..16_384u32).cycle().take(2 * 16_384));
    let batch = lists(elements.into_array(), 16_384)?;
    let different = lists(
        PrimitiveArray::from_iter(1..=16_384u32).into_array(),
        16_384,
    )?;
    let input = chunks(vec![batch.clone(), batch.clone(), different, batch])?;

    let raw_bytes = input.len() * 16_384 * size_of::<u32>();
    let actual = write_and_read(&session, &input, raw_bytes).await?;
    assert_eq!(probes.count(), 0);
    assert_arrays_eq!(&actual, &input, &mut session.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn wide_lists_of_nulls_have_no_element_payload() -> VortexResult<()> {
    let batch = lists(NullArray::new(200_000).into_array(), 100_000)?;
    let input = chunks(vec![batch.clone(), batch])?;

    round_trip(&SESSION, &input, &input, 4096).await
}

#[tokio::test]
async fn fixed_size_binary_lists_use_the_current_edition() -> VortexResult<()> {
    let values = (0..8u8).cycle().take(8 * 128).map(|i| [i; 16]);
    let batch = lists(FixedSizeBinaryArray::from_iter(values, 16).into_array(), 8)?;
    let input = chunks(vec![batch.clone(), batch])?;

    round_trip(&SESSION, &input, &input, 4096).await
}

#[tokio::test]
async fn list_views_drop_interior_gaps() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let views = ListViewArray::try_new(
        PrimitiveArray::from_iter(0..65_536u32).into_array(),
        buffer![0u32, 65_534].into_array(),
        buffer![2u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?;
    let row = lists(views.into_array(), 2)?;
    let input = chunks(vec![row.clone(), row])?;

    round_trip(&SESSION, &input, &input, 4096).await
}

#[tokio::test]
async fn null_structs_hide_failing_casts() -> VortexResult<()> {
    let batch = |field| {
        let structs = StructArray::try_new(
            ["a"].into(),
            vec![field],
            6,
            Validity::from_iter([true, false, true, true, false, true]),
        )?;
        lists(structs.into_array(), 3)
    };
    let field = buffer![1i32, -1, 3, 1, -2, 3]
        .into_array()
        .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
    let lazy = batch(field)?;
    let input = chunks(vec![lazy.clone(), lazy])?;
    let expected = batch(buffer![1u8, 0, 3, 1, 0, 3].into_array())?;
    let expected = chunks(vec![expected.clone(), expected])?;

    round_trip(&SESSION, &input, &expected, 4096).await
}

#[tokio::test]
async fn different_row_after_a_block_replays_the_entire_prefix() -> VortexResult<()> {
    let batch = lists(
        PrimitiveArray::from_iter((0..4u32).cycle().take(4 * 4097)).into_array(),
        4,
    )?;
    let different = lists(buffer![0u32, 1, 2, 9].into_array(), 4)?;
    let input = chunks(vec![batch.clone(), batch, different])?;

    round_trip(&SESSION, &input, &input, 64 * 1024).await
}

#[tokio::test]
async fn configured_compressor_receives_one_row_at_eof() -> VortexResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let strategy = WriteStrategyBuilder::from_session(&SESSION)
        .with_compressor(move |chunk: &ArrayRef, _: &mut ExecutionCtx| {
            assert_eq!(chunk.len(), 1);
            count.fetch_add(1, Ordering::Relaxed);
            Ok(chunk.clone())
        })
        .build();
    let batch = lists(buffer![1u32, 2, 1, 2].into_array(), 2)?;
    let input = chunks(vec![batch.clone(), batch])?;
    let mut bytes = ByteBufferMut::empty();

    SESSION
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, input.to_array_stream())
        .await?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}
