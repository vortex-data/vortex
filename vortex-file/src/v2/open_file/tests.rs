// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::FutureExt;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_io::VortexReadAt;
use vortex_io::request::ObjectIdentity;
use vortex_io::request::ObjectSpec;
use vortex_io::request::ReadResult;
use vortex_io::runtime::IoStream;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::session::IoSchedulerSessionExt;
use vortex_io::session::RuntimeSession;
use vortex_layout::scan::v2::ScanBuilder;
use vortex_layout::session::LayoutSession;
use vortex_scan::DataSourceScan;
use vortex_scan::PlanScan;
use vortex_scan::execution::parts_range;
use vortex_scan::planning::planner::OpenPlanner;
use vortex_scan::planning::planner::Planner;
use vortex_scan::planning::planner::PlannerOutput;
use vortex_scan::planning::planner::WorkScope;
use vortex_scan::planning::unit::UnitPlan;
use vortex_scan::planning::unit::WorkRange;
use vortex_session::VortexSession;

use super::*;
use crate::OpenOptionsSessionExt;
use crate::WriteOptionsSessionExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    crate::enable_all_registered_array_encodings(&session);
    session
});

/// A file of `x` = 0..rows.
async fn file(rows: u64) -> VortexResult<(ByteBuffer, ArrayRef)> {
    let array =
        StructArray::from_fields(&[("x", PrimitiveArray::from_iter(0..rows).into_array())])?
            .into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array.clone().to_array_stream())
        .await?;
    Ok((buf.freeze(), array))
}

/// What the scan asked of a file's bytes.
#[derive(Default)]
struct Calls {
    sizes: usize,
    suffixes: Vec<u32>,
    ranges: Vec<Range<u64>>,
}

/// A file that records every call made of it.
struct Recording {
    bytes: ByteBuffer,
    calls: Arc<Mutex<Calls>>,
}

impl VortexReadAt for Recording {
    fn concurrency(&self) -> usize {
        4
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.calls.lock().sizes += 1;
        self.bytes.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.calls
            .lock()
            .ranges
            .push(offset..offset + length as u64);
        self.bytes.read_at(offset, length, alignment)
    }

    fn read_suffix(self: Arc<Self>, len: u32) -> BoxFuture<'static, VortexResult<ReadResult>> {
        self.calls.lock().suffixes.push(len);
        let size = self.bytes.len() as u64;
        let start = usize::try_from(size.saturating_sub(u64::from(len))).unwrap_or(0);
        let bytes = self.bytes.slice(start..self.bytes.len());
        async move {
            Ok(ReadResult {
                bytes: BufferHandle::new_host(bytes),
                object_len: Some(size),
            })
        }
        .boxed()
    }
}

/// One unit: the file, opened and continued into its parts.
struct OneFile {
    spec: ObjectSpec,
    tail: Option<u32>,
}

impl UnitPlan for OneFile {
    fn planner(&self, _unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
        let next: OpenedFile = Box::new(|_footer, file| {
            let scan = ScanBuilder::new(SESSION.clone(), file).prepare()?;
            Ok(PlannerOutput::Expand(parts_range(Arc::new(scan))?))
        });
        let open = OpenFilePlanner::new(&SESSION, self.spec.clone(), self.tail, next);
        let scope = WorkScope {
            file_ordinal: 0,
            rows: 0..0,
        };
        Some((
            scope,
            Box::new(OpenPlanner::new(open.object(), Box::new(open))),
        ))
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        u64::from(units.end - units.start)
    }

    fn expands(&self) -> bool {
        true
    }
}

/// Scans the file through an [`OpenFilePlanner`], returning its rows and the calls made of it.
async fn scan(
    bytes: ByteBuffer,
    dtype: &DType,
    known_len: bool,
    tail: Option<u32>,
) -> VortexResult<(ArrayRef, Calls)> {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let len = bytes.len() as u64;
    let read: Arc<dyn VortexReadAt> = Arc::new(Recording {
        bytes,
        calls: Arc::clone(&calls),
    });
    let mut spec = ObjectSpec::read_at(ObjectIdentity::unique("opened"), read);
    spec.len = known_len.then_some(len);
    let root = WorkRange::new(None, Arc::new(OneFile { spec, tail }), 0..1);
    let scheduler = SESSION.io_scheduler();
    let exec =
        Box::new(PlanScan::new(dtype.clone(), root, Arc::clone(&scheduler)).with_ordered(true))
            .open()?;
    let chunks: Vec<ArrayRef> = IoStream::new(exec.stream(), scheduler, TokioRuntime::current())
        .try_collect()
        .await?;
    let rows = ChunkedArray::try_new(chunks, dtype.clone())?.into_array();
    let calls = std::mem::take(&mut *calls.lock());
    Ok((rows, calls))
}

/// A cold footer is one read: a suffix when the file's length is unknown, which reports the
/// length, and a range of the same bytes when it is known. A small file's tail holds all of it,
/// so nothing else is read.
#[rstest]
#[case::unknown_length(false)]
#[case::known_length(true)]
#[tokio::test]
async fn a_cold_footer_is_one_read(#[case] known_len: bool) -> VortexResult<()> {
    let (bytes, expected) = file(1000).await?;
    let len = bytes.len() as u64;
    let (rows, calls) = scan(bytes, expected.dtype(), known_len, None).await?;
    assert_arrays_eq!(rows, expected, &mut SESSION.create_execution_ctx());
    assert_eq!(calls.sizes, 0);
    if known_len {
        assert!(calls.suffixes.is_empty());
        assert_eq!(calls.ranges, vec![0..len]);
    } else {
        assert_eq!(calls.suffixes.len(), 1);
        assert!(calls.ranges.is_empty());
    }
    Ok(())
}

/// A tail too short for the footer is followed by exactly one more read, of the rest of the
/// footer.
#[tokio::test]
async fn a_short_tail_reads_the_rest_of_the_footer_once() -> VortexResult<()> {
    let (bytes, expected) = file(100_000).await?;
    let len = bytes.len() as u64;
    let footer_start = SESSION
        .open_options()
        .open_buffer(bytes.clone())?
        .footer()
        .segments_end()
        .ok_or_else(|| vortex_err!("no footer start"))?;
    let tail = u32::try_from(len - footer_start - 1)?;
    let (rows, calls) = scan(bytes, expected.dtype(), true, Some(tail)).await?;
    assert_arrays_eq!(rows, expected, &mut SESSION.create_execution_ctx());
    let footer_reads: Vec<_> = calls
        .ranges
        .iter()
        .filter(|range| range.end > footer_start)
        .cloned()
        .collect();
    assert_eq!(
        footer_reads,
        vec![
            len - u64::from(tail)..len,
            footer_start..len - u64::from(tail)
        ]
    );
    Ok(())
}
