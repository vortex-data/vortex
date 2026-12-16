// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Regression tests for [issue #13270]: V1 scans must generate split boundaries and construct
//! split tasks lazily so files declaring huge row counts do not OOM before yielding the first
//! batch or reaching a decode error.
//!
//! [issue #13270]: https://github.com/vortex-data/vortex/issues/13270

use std::sync::Arc;
use std::sync::LazyLock;

use async_trait::async_trait;
use futures::StreamExt;
use futures::TryStreamExt;
use vortex_array::IntoArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::session::RuntimeSession;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::layouts::flat::Flat;
use vortex_layout::layouts::flat::FlatLayout;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::struct_::StructLayout;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequencePointer;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

use crate::common::enable_all_registered_array_encodings;

const HUGE_ROW_COUNT: u64 = 850_000_000_000;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    vortex_file::register_default_encodings(&session);
    enable_all_registered_array_encodings(&session);

    session
});

/// Writes a valid zero-field non-nullable struct layout declaring `row_count` rows.
struct HugeZeroFieldStructStrategy {
    row_count: u64,
}

#[async_trait]
impl LayoutStrategy for HugeZeroFieldStructStrategy {
    async fn write_stream(
        &self,
        _ctx: LayoutWriterContext,
        _segment_sink: SegmentSinkRef,
        mut stream: SendableSequentialStream,
        _eof: SequencePointer,
        _session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        while stream.try_next().await?.is_some() {}
        Ok(StructLayout::new(
            self.row_count,
            DType::Struct(StructFields::empty(), Nullability::NonNullable),
            vec![],
        )
        .into_layout())
    }
}

/// Writes a real small flat segment, then inflates its declared `FlatLayout` row count.
struct InflatedFlatStrategy {
    inflated_row_count: u64,
}

#[async_trait]
impl LayoutStrategy for InflatedFlatStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let layout = FlatLayoutStrategy::default()
            .write_stream(ctx, segment_sink, stream, eof, session)
            .await?;
        let flat = layout
            .as_opt::<Flat>()
            .vortex_expect("FlatLayoutStrategy must return a FlatLayout");
        Ok(FlatLayout::new_with_metadata(
            self.inflated_row_count,
            flat.dtype().clone(),
            flat.segment_id(),
            flat.array_ctx().clone(),
            flat.array_tree().cloned(),
        )
        .into_layout())
    }
}

#[tokio::test]
async fn v1_scan_huge_zero_field_struct_streams_lazily() -> VortexResult<()> {
    let seed =
        StructArray::try_new_with_dtype(vec![], StructFields::empty(), 1, Validity::NonNullable)?
            .into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(HugeZeroFieldStructStrategy {
            row_count: HUGE_ROW_COUNT,
        }))
        .write(&mut buf, seed.to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(ByteBuffer::from(buf))?;
    assert_eq!(file.row_count(), HUGE_ROW_COUNT);

    // Default SplitBy::LayoutSubSplitting with unbounded limit, taking first 3 batches.
    let batches: Vec<_> = file.scan()?.into_stream()?.take(3).try_collect().await?;
    let lens: Vec<_> = batches.iter().map(|array| array.len()).collect();
    assert_eq!(lens, vec![100_000, 100_000, 100_000]);

    // SplitBy::RowCount with unbounded limit, taking first 3 batches.
    let batches: Vec<_> = file
        .scan()?
        .with_split_by(SplitBy::RowCount(64_000))
        .into_stream()?
        .take(3)
        .try_collect()
        .await?;
    let lens: Vec<_> = batches.iter().map(|array| array.len()).collect();
    assert_eq!(lens, vec![64_000, 64_000, 64_000]);

    // Filterless limit across multiple splits.
    let batches: Vec<_> = file
        .scan()?
        .with_limit(250_000)
        .into_stream()?
        .try_collect()
        .await?;
    let lens: Vec<_> = batches.iter().map(|array| array.len()).collect();
    assert_eq!(lens, vec![100_000, 100_000, 50_000]);

    Ok(())
}

#[tokio::test]
async fn v1_scan_inflated_flat_row_count_reaches_decode_error() -> VortexResult<()> {
    let array = Buffer::from((0i32..16).collect::<Vec<i32>>()).into_array();

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(InflatedFlatStrategy {
            inflated_row_count: HUGE_ROW_COUNT,
        }))
        .write(&mut buf, array.to_array_stream())
        .await?;

    let file = SESSION.open_options().open_buffer(ByteBuffer::from(buf))?;
    assert_eq!(file.row_count(), HUGE_ROW_COUNT);

    let stream = file.scan()?.into_stream()?;
    futures::pin_mut!(stream);
    let err = stream
        .next()
        .await
        .expect("expected flat decode error")
        .expect_err("inflated row count must fail decoding");
    assert!(
        err.to_string().contains("Buffer length"),
        "expected primitive buffer length decode error, got: {err}"
    );
    assert!(stream.next().await.is_none());

    Ok(())
}
