// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_io::request::ByteRead;
use vortex_io::request::IoIntent;
use vortex_io::request::IoRequestId;
use vortex_mask::Mask;
use vortex_utils::aliases::hash_map::HashMap;

use super::*;
use crate::execution::SegmentLocation;
use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Split;
use crate::execution::pipeline::synthetic::RowSource;
use crate::execution::pipeline::synthetic::SyntheticPlan;
use crate::execution::pipeline::synthetic::empty_segment;
use crate::execution::retain::RetainedSegments;
use crate::plan::ConcatPlan;
use crate::test::SESSION;
use crate::test::Store;

fn locations(entries: &[(u64, u32, usize)]) -> Arc<ScanSegments> {
    segments(
        entries
            .iter()
            .map(|&(offset, length, align)| SegmentLocation {
                offset,
                length,
                alignment: Alignment::new(align),
            })
            .collect(),
        HashMap::default(),
    )
}

fn segments(
    locations: Arc<[SegmentLocation]>,
    resident: HashMap<SegmentId, ByteBuffer>,
) -> Arc<ScanSegments> {
    Arc::new(ScanSegments::new(
        locations,
        Arc::new(resident),
        Arc::new(RetainedSegments::new(0)),
    ))
}

#[test]
fn empty_scan_yields_and_transitions_to_done() -> VortexResult<()> {
    let plan = RowSource::plan(4, vec![4], None, false);
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..4,
            mask: Mask::new_false(4),
        }],
    )?;
    let mut adaptor = ScanAdaptor::new(scan, locations(&[]));

    assert_eq!(adaptor.state(), State::NeedsCompute);
    assert!(matches!(adaptor.compute()?, AdaptorStep::Yield));
    assert_eq!(adaptor.state(), State::Done);
    Ok(())
}

#[test]
fn multi_piece_scan_numbers_pieces_sequentially() -> VortexResult<()> {
    let plan = RowSource::plan(5, vec![2, 2, 1], None, false);
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..5,
            mask: Mask::new_true(5),
        }],
    )?;
    let mut adaptor = ScanAdaptor::new(scan, locations(&[]));

    let mut pieces = Vec::new();
    while adaptor.state() != State::Done {
        match adaptor.compute()? {
            AdaptorStep::Piece(piece) => pieces.push(piece),
            AdaptorStep::Yield => {}
            AdaptorStep::NeedsIO(_) => vortex_bail!("in-memory scan must not request IO"),
        }
    }

    assert_eq!(
        pieces
            .iter()
            .map(|piece| piece.rows.clone())
            .collect::<Vec<_>>(),
        vec![0..1, 1..2, 2..3]
    );
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(
        pieces[0].array,
        Buffer::from(vec![0u64, 1]).into_array(),
        &mut ctx
    );
    assert_arrays_eq!(
        pieces[1].array,
        Buffer::from(vec![2u64, 3]).into_array(),
        &mut ctx
    );
    assert_arrays_eq!(
        pieces[2].array,
        Buffer::from(vec![4u64]).into_array(),
        &mut ctx
    );
    Ok(())
}

#[test]
fn batches_consecutive_reads_and_retains_pending_output() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let store = Arc::new(Store::default());
    let first_values = Buffer::from(vec![10u64, 11]).into_array();
    let second_values = Buffer::from(vec![20u64, 21]).into_array();
    // Chunk 0 reads segment 0, chunk 1 reads segment 1, chunk 2 emits without IO.
    let plan = ConcatPlan::try_new(
        dtype,
        vec![
            store.flat(&first_values)?,
            store.flat(&second_values)?,
            RowSource::plan(2, vec![2], None, false),
        ],
    )?
    .into_plan();
    let mut locs_vec = store.input(plan.clone()).locations.to_vec();
    // Give the two segments distinct alignments, as a file's segments may have.
    locs_vec[0].alignment = Alignment::new(8);
    locs_vec[1].alignment = Alignment::new(64);
    let locs: Arc<[SegmentLocation]> = Arc::from(locs_vec);
    // Split 0 hits the in-memory chunk; split 1 needs segments 0 and 1. Because Scan runs
    // active splits LIFO, split 1 issues both reads first and split 0 immediately emits an
    // output that ScanAdaptor retains in `pending` alongside the NeedsIO batch.
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![
            Split {
                rows: 4..6,
                mask: Mask::new_true(2),
            },
            Split {
                rows: 0..4,
                mask: Mask::new_true(4),
            },
        ],
    )?
    .with_max_active(2);
    let mut adaptor = ScanAdaptor::new(scan, segments(Arc::clone(&locs), HashMap::default()));

    // First compute coalesces both reads into one NeedsIO batch and retains split 0's output.
    let AdaptorStep::NeedsIO(batch) = adaptor.compute()? else {
        vortex_bail!("expected batched IO requests");
    };
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|req| req.intent == IoIntent::Fetch));
    assert_ne!(batch[0].request, batch[1].request);
    let segment_of = |read: &ByteRead| {
        let index = locs
            .iter()
            .position(|location| {
                *read == ByteRead::range(location.offset, location.length, location.alignment)
            })
            .expect("a read of a known segment");
        SegmentId::from(u32::try_from(index).expect("few segments"))
    };
    let mut read: Vec<_> = batch.iter().map(|req| segment_of(&req.read)).collect();
    read.sort();
    assert_eq!(read, vec![SegmentId::from(0), SegmentId::from(1)]);
    // Split 0's output is buffered in `pending`, so the adaptor stays NeedsCompute before IO.
    assert_eq!(adaptor.state(), State::NeedsCompute);
    let AdaptorStep::Piece(in_memory_piece) = adaptor.compute()? else {
        vortex_bail!("expected pending output piece before reads complete");
    };
    assert_eq!(in_memory_piece.rows, 0..1);
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(
        in_memory_piece.array,
        Buffer::from(vec![0u64, 1]).into_array(),
        &mut ctx
    );

    // Now nothing is runnable until segments 0 and 1 arrive.
    assert!(matches!(adaptor.compute()?, AdaptorStep::Yield));
    assert_eq!(adaptor.state(), State::Waiting);

    // Deliver the two reads in reverse order, choosing bytes from each request's read so a
    // swapped request-to-read mapping would decode the wrong array.
    let bytes_for = |read: &ByteRead| store.read(segment_of(read));
    adaptor.set_io_result(batch[1].request, bytes_for(&batch[1].read));
    assert_eq!(adaptor.state(), State::NeedsCompute);
    adaptor.set_io_result(batch[0].request, bytes_for(&batch[0].read));

    let mut remaining = Vec::new();
    while adaptor.state() != State::Done {
        match adaptor.compute()? {
            AdaptorStep::Piece(piece) => remaining.push(piece),
            AdaptorStep::Yield => {}
            AdaptorStep::NeedsIO(_) => vortex_bail!("no further IO expected"),
        }
    }
    assert_eq!(remaining.len(), 2);
    assert_eq!(remaining[0].rows, 1..2);
    assert_arrays_eq!(remaining[0].array, first_values, &mut ctx);
    assert_eq!(remaining[1].rows, 2..3);
    assert_arrays_eq!(remaining[1].array, second_values, &mut ctx);
    Ok(())
}

#[test]
fn set_io_result_aligns_delivered_buffer_to_segment_alignment() -> VortexResult<()> {
    struct AlignmentCheckSource {
        requested: bool,
        aligned_ok: Arc<AtomicBool>,
        done: bool,
    }

    impl Source for AlignmentCheckSource {
        fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
            if !self.requested {
                self.requested = true;
                cx.request_read(SegmentId::from(0));
                return Ok(SourceReady::Blocked(SourceBlocked::Io));
            }
            Ok(if self.done || cx.has_bytes() {
                SourceReady::Ready
            } else {
                SourceReady::Blocked(SourceBlocked::Io)
            })
        }
    }

    impl Operator for AlignmentCheckSource {
        fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
            if self.done {
                return Ok(Step::End);
            }
            let (_, bytes) = cx
                .take_segment()
                .ok_or_else(|| vortex_err!("missing segment"))?;
            let host = bytes.try_into_host_sync()?;
            self.aligned_ok.store(
                host.as_ptr().addr().is_multiple_of(64) && host.as_ref() == [1, 2, 3, 4],
                Ordering::SeqCst,
            );
            self.done = true;
            Ok(Step::Final(Buffer::from(vec![0u64]).into_array()))
        }
    }

    let aligned_ok = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&aligned_ok);
    let plan = SyntheticPlan::new(
        DType::Primitive(PType::U64, Nullability::NonNullable),
        1,
        Vec::new(),
        move |_, _, _| {
            Ok(Some(Chain::new(AlignmentCheckSource {
                requested: false,
                aligned_ok: Arc::clone(&flag),
                done: false,
            })))
        },
    )
    .into_plan();
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..1,
            mask: Mask::new_true(1),
        }],
    )?;
    let mut adaptor = ScanAdaptor::new(scan, locations(&[(0, 4, 64)]));

    let AdaptorStep::NeedsIO(batch) = adaptor.compute()? else {
        vortex_bail!("expected IO request");
    };
    assert_eq!(adaptor.state(), State::Waiting);

    // Slice at offset 1 so the buffer is intentionally unaligned for 64-byte alignment.
    let unaligned = ByteBuffer::from(vec![99u8, 1, 2, 3, 4]).slice(1..5);
    assert!(!unaligned.as_ptr().addr().is_multiple_of(64));
    adaptor.set_io_result(batch[0].request, BufferHandle::new_host(unaligned));

    assert!(matches!(adaptor.compute()?, AdaptorStep::Piece(_)));
    assert!(aligned_ok.load(Ordering::SeqCst));
    Ok(())
}

/// A segment the scan holds is handed to it at once: no request is published for it.
#[test]
fn held_segment_is_delivered_without_io() -> VortexResult<()> {
    let store = Arc::new(Store::default());
    let values = Buffer::from(vec![1i32, 2]).into_array();
    let plan = store.flat(&values)?;
    let locs = store.input(plan.clone()).locations;
    let bytes = store.read(SegmentId::from(0)).try_into_host_sync()?;
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..2,
            mask: Mask::new_true(2),
        }],
    )?;
    let resident = HashMap::from_iter([(SegmentId::from(0), bytes)]);
    let mut adaptor = ScanAdaptor::new(scan, segments(locs, resident));

    let mut pieces = Vec::new();
    while adaptor.state() != State::Done {
        match adaptor.compute()? {
            AdaptorStep::Piece(piece) => pieces.push(piece.array),
            AdaptorStep::Yield => {}
            AdaptorStep::NeedsIO(_) => vortex_bail!("a held segment must not be requested"),
        }
    }
    assert_eq!(pieces.len(), 1);
    assert_arrays_eq!(pieces[0], values, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn unknown_segment_id_errors_with_context() -> VortexResult<()> {
    let plan = RowSource::plan(2, vec![2], Some(SegmentId::from(5)), false);
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..2,
            mask: Mask::new_true(2),
        }],
    )?;
    let mut adaptor = ScanAdaptor::new(scan, locations(&[(0, 4, 1)]));

    let err = adaptor
        .compute()
        .err()
        .ok_or_else(|| vortex_err!("missing segment location must fail"))?;
    assert!(
        err.to_string()
            .contains("segment SegmentId(5) has no known location"),
        "{err}"
    );
    Ok(())
}

#[test]
fn corrupt_delivered_segment_errors_on_next_compute() -> VortexResult<()> {
    let store = Store::default();
    let plan = store.flat(&Buffer::from(vec![1i32, 2]).into_array())?;
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..2,
            mask: Mask::new_true(2),
        }],
    )?;
    let mut adaptor = ScanAdaptor::new(scan, locations(&[(0, 4, 64)]));

    let AdaptorStep::NeedsIO(batch) = adaptor.compute()? else {
        vortex_bail!("expected IO request");
    };
    adaptor.set_io_result(
        batch[0].request,
        BufferHandle::new_host(ByteBuffer::from(vec![0u8; 2])),
    );
    assert_eq!(adaptor.state(), State::NeedsCompute);
    let err = adaptor
        .compute()
        .err()
        .ok_or_else(|| vortex_err!("corrupt segment payload must fail on compute"))?;
    assert!(
        err.to_string()
            .contains("SerializedArray buffer is too short"),
        "{err}"
    );
    Ok(())
}

#[test]
#[should_panic(expected = "which is not outstanding")]
fn set_io_result_panics_on_unknown_request_id() {
    let plan = RowSource::plan(1, vec![1], None, false);
    let scan = Scan::try_new(
        SESSION.clone(),
        plan,
        vec![Split {
            rows: 0..1,
            mask: Mask::new_true(1),
        }],
    )
    .expect("scan");
    let mut adaptor = ScanAdaptor::new(scan, locations(&[]));
    adaptor.set_io_result(IoRequestId(99), empty_segment());
}
