// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use futures::TryStreamExt;
use tempfile::NamedTempFile;
use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::StructFields;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::file::Footer;
use vortex::file::VortexFile;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::layout::layouts::list::ListLayout;
use vortex::layout::layouts::struct_::StructLayout;
use vortex::layout::layouts::table::TableStrategy;
use vortex::session::VortexSession;
use vortex::session::registry::ReadContext;

use super::*;
use crate::RUNTIME;
use crate::data_source::host_read_source::vx_data_source_new_read_source;
use crate::data_source::host_read_source::vx_host_read_range;
use crate::data_source::host_read_source::vx_host_read_source;
use crate::data_source::vx_data_source_clone;
use crate::data_source::vx_data_source_free;
use crate::data_source::vx_data_source_new;
use crate::data_source::vx_data_source_new_buffer;
use crate::data_source::vx_data_source_options;
use crate::error::vx_error_free;
use crate::error::vx_error_message;
use crate::session::vx_session;
use crate::session::vx_session_free;
use crate::string::vx_view;

struct State {
    file: File,
    calls: AtomicUsize,
    bytes: AtomicUsize,
    releases: AtomicUsize,
}
unsafe extern "C" fn release(context: *mut c_void) {
    // SAFETY: descriptor owns this Box once.
    let state = unsafe { Box::from_raw(context.cast::<Arc<State>>()) };
    state.releases.fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn read(
    context: *mut c_void,
    ranges: *mut vx_host_read_range,
    count: usize,
    _: *mut c_char,
    _: usize,
) -> i32 {
    // SAFETY: retained descriptor owns context; callback borrows initialized ranges/destinations.
    let state = unsafe { &*context.cast::<Arc<State>>() };
    let ranges = unsafe { slice::from_raw_parts_mut(ranges, count) };
    state.calls.fetch_add(1, Ordering::SeqCst);
    for range in ranges {
        let target = unsafe { slice::from_raw_parts_mut(range.destination, range.length) };
        if state.file.read_exact_at(target, range.offset).is_err() {
            return 1;
        }
        range.bytes_read = range.length;
        state.bytes.fetch_add(range.length, Ordering::SeqCst);
    }
    0
}
struct Fixture {
    source: *const vx_data_source,
    state: Arc<State>,
    path: NamedTempFile,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe { vx_data_source_free(self.source) };
    }
}
fn fixture() -> VortexResult<Fixture> {
    let session = VortexSession::default().with_handle(RUNTIME.handle());
    let make = |start| {
        StructArray::from_fields(&[
            (
                "a.b",
                PrimitiveArray::from_iter((start..start + 10_000).map(|i| (i % 251) as u8))
                    .into_array(),
            ),
            (
                "large",
                PrimitiveArray::from_iter(start..start + 10_000u64).into_array(),
            ),
        ])
        .map(IntoArray::into_array)
    };
    let first = make(0)?;
    let mut bytes = Vec::new();
    RUNTIME.block_on(async {
        let strategy = TableStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
        );
        let mut writer = session
            .write_options()
            .with_strategy(Arc::new(strategy))
            .writer(&mut bytes, first.dtype().clone());
        writer.push(first).await?;
        writer.push(make(10_000)?).await?;
        writer.finish().await?;
        VortexResult::Ok(())
    })?;
    let path = NamedTempFile::new()?;
    std::fs::write(path.path(), bytes)?;
    let file = File::open(path.path())?;
    let size = file.metadata()?.len();
    let state = Arc::new(State {
        file,
        calls: AtomicUsize::new(0),
        bytes: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
    });
    let descriptor = vx_host_read_source {
        context: Box::into_raw(Box::new(Arc::clone(&state))).cast(),
        release: Some(release),
        read_ranges: Some(read),
        size,
        max_batch_ranges: 64,
        max_read_bytes: 1 << 20,
        max_concurrent_reads: 4,
        max_inflight_bytes: 4 << 20,
    };
    let session = vx_session::new(session);
    let mut error = ptr::null_mut();
    let source =
        unsafe { vx_data_source_new_read_source(session, &raw const descriptor, &raw mut error) };
    unsafe { vx_session_free(session) };
    assert!(
        error.is_null(),
        "{}",
        if error.is_null() {
            ""
        } else {
            unsafe {
                vx_error_message(error)
                    .as_str()
                    .unwrap_or("invalid error diagnostic")
            }
        }
    );
    Ok(Fixture {
        source,
        state,
        path,
    })
}
fn limits() -> vx_segment_hint_limits {
    vx_segment_hint_limits {
        max_fields: 8,
        max_field_depth: 1,
        max_visits: 64,
        max_child_slots: 64,
        max_depth: 16,
        max_segments: 8,
        max_bytes: 1 << 20,
        max_field_name_bytes: 100,
    }
}
fn field(name: &str) -> vx_segment_hint_field {
    vx_segment_hint_field {
        ptr: name.as_ptr().cast(),
        len: name.len() as u64,
    }
}
fn plan(
    ds: *const vx_data_source,
    fields: &[vx_segment_hint_field],
    begin: u64,
    end: u64,
    limits: vx_segment_hint_limits,
) -> *const vx_segment_hint_plan {
    let mut error = ptr::null_mut();
    let result = unsafe {
        vx_data_source_segment_hints(
            ds,
            fields.as_ptr(),
            fields.len() as u64,
            begin,
            end,
            &raw const limits,
            &raw mut error,
        )
    };
    assert!(
        error.is_null(),
        "{}",
        if error.is_null() {
            ""
        } else {
            unsafe {
                vx_error_message(error)
                    .as_str()
                    .unwrap_or("invalid error diagnostic")
            }
        }
    );
    assert!(!result.is_null());
    result
}
fn outcome(
    ds: *const vx_data_source,
    fields: &[vx_segment_hint_field],
    begin: u64,
    end: u64,
    limits: vx_segment_hint_limits,
) -> (vx_segment_hint_status, Vec<vx_segment_hint_range>) {
    let result = plan(ds, fields, begin, end, limits);
    unsafe {
        let status = vx_segment_hint_plan_status(result);
        let ranges = slice::from_raw_parts(
            vx_segment_hint_plan_ranges(result),
            usize::try_from(vx_segment_hint_plan_len(result)).expect("small fixture result"),
        )
        .to_vec();
        vx_segment_hint_plan_free(result);
        (status, ranges)
    }
}

#[test]
fn segment_hints_retained_generation_exact_ranges_no_reads_and_lifetime() -> VortexResult<()> {
    let fixture = fixture()?;
    let handle = vx_data_source::as_ref(fixture.source);
    let file = handle.retained_file.as_ref().unwrap();
    // Independently resolve the first chunk of the first column through footer metadata.
    let columns = file.footer().layout().children()?;
    let chunks = columns[0].children()?;
    assert_eq!(chunks.len(), 2);
    let ids = chunks[0].segment_ids();
    assert_eq!(ids.len(), 1);
    let spec = file.footer().segment_map()[*ids[0] as usize];
    let expected = vec![vx_segment_hint_range {
        offset: spec.offset,
        length: u64::from(spec.length),
        alignment_bytes: usize::from(spec.alignment) as u64,
    }];
    let counters = (
        fixture.state.calls.load(Ordering::SeqCst),
        fixture.state.bytes.load(Ordering::SeqCst),
    );
    // Atomic replacement and deletion of the name cannot affect the retained descriptor/footer.
    let replacement = NamedTempFile::new()?;
    std::fs::write(replacement.path(), b"not a vortex generation")?;
    std::fs::rename(replacement.path(), fixture.path.path())?;
    std::fs::remove_file(fixture.path.path())?;
    let clone = unsafe { vx_data_source_clone(fixture.source) };
    let result = plan(clone, &[field("a.b"), field("a.b")], 20, 30, limits());
    assert_eq!(
        (
            fixture.state.calls.load(Ordering::SeqCst),
            fixture.state.bytes.load(Ordering::SeqCst)
        ),
        counters
    );
    let source = vx_data_source::as_ref(clone);
    let file = source.retained_file.as_ref().unwrap();
    let arrays = RUNTIME.block_on(
        file.scan()?
            .with_projection(get_item("a.b", root()).bind(file.dtype())?)
            .with_row_range(20..30)
            .into_array_stream()?
            .try_collect::<Vec<_>>(),
    )?;
    let mut ctx = VortexSession::default().create_execution_ctx();
    let values: Vec<_> = arrays
        .into_iter()
        .map(|a| {
            a.execute::<PrimitiveArray>(&mut ctx)
                .map(|a| a.into_buffer::<u8>().to_vec())
        })
        .collect::<VortexResult<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(values, (20..30).collect::<Vec<u8>>());
    unsafe { vx_data_source_free(clone) };
    drop(fixture);
    unsafe {
        assert_eq!(
            vx_segment_hint_plan_status(result),
            vx_segment_hint_status::VX_SEGMENT_HINT_READY
        );
        assert_eq!(
            slice::from_raw_parts(
                vx_segment_hint_plan_ranges(result),
                usize::try_from(vx_segment_hint_plan_len(result))?
            ),
            expected
        );
        vx_segment_hint_plan_free(result);
    }
    Ok(())
}

#[test]
fn segment_hints_budget_boundaries_and_recovery() -> VortexResult<()> {
    let fixture = fixture()?;
    let source = fixture.source;
    let (_, ranges) = outcome(source, &[field("a.b")], 20, 30, limits());
    assert_eq!(ranges.len(), 1);
    let exact = vx_segment_hint_limits {
        max_fields: 1,
        max_segments: 1,
        max_bytes: ranges[0].length,
        max_field_name_bytes: 3,
        ..limits()
    };
    assert_eq!(
        outcome(source, &[field("a.b")], 20, 30, exact).0,
        vx_segment_hint_status::VX_SEGMENT_HINT_READY
    );
    for limited in [
        vx_segment_hint_limits {
            max_fields: 0,
            ..exact
        },
        vx_segment_hint_limits {
            max_field_name_bytes: 2,
            ..exact
        },
        vx_segment_hint_limits {
            max_field_depth: 0,
            ..exact
        },
        vx_segment_hint_limits {
            max_segments: 0,
            ..exact
        },
        vx_segment_hint_limits {
            max_bytes: ranges[0].length - 1,
            ..exact
        },
        vx_segment_hint_limits {
            max_visits: 0,
            ..exact
        },
        vx_segment_hint_limits {
            max_depth: 0,
            ..exact
        },
        vx_segment_hint_limits {
            max_child_slots: 0,
            ..exact
        },
    ] {
        assert_eq!(
            outcome(source, &[field("a.b")], 20, 30, limited),
            (
                vx_segment_hint_status::VX_SEGMENT_HINT_BUDGET_EXCEEDED,
                vec![]
            )
        );
    }
    assert_eq!(
        outcome(source, &[], 0, 20_000, limits()),
        (vx_segment_hint_status::VX_SEGMENT_HINT_READY, vec![])
    );
    assert_eq!(
        outcome(
            source,
            &[],
            0,
            0,
            vx_segment_hint_limits {
                max_fields: 0,
                max_field_name_bytes: 0,
                max_visits: 0,
                max_segments: 0,
                max_bytes: 0,
                ..limits()
            }
        ),
        (vx_segment_hint_status::VX_SEGMENT_HINT_READY, vec![])
    );
    assert_eq!(outcome(source, &[field("a.b")], 20, 30, exact).1, ranges);
    Ok(())
}

#[test]
fn segment_hints_invalid_inputs_and_overflow() -> VortexResult<()> {
    let fixture = fixture()?;
    let fields = [field("a.b")];
    let invalid_utf8 = [vx_segment_hint_field {
        ptr: b"\xff".as_ptr().cast(),
        len: 1,
    }];
    let null_name = [vx_segment_hint_field {
        ptr: ptr::null(),
        len: 1,
    }];
    let huge_name = [vx_segment_hint_field {
        ptr: b"x".as_ptr().cast(),
        len: u64::MAX,
    }];
    let unknown = [field("missing")];
    for (source, fields, count, begin, end, bounds) in [
        (ptr::null(), fields.as_ptr(), 1, 0, 1, limits()),
        (fixture.source, ptr::null(), 1, 0, 1, limits()),
        (fixture.source, fields.as_ptr(), u64::MAX, 0, 1, limits()),
        (fixture.source, huge_name.as_ptr(), 1, 0, 1, limits()),
        (fixture.source, null_name.as_ptr(), 1, 0, 1, limits()),
        (fixture.source, invalid_utf8.as_ptr(), 1, 0, 1, limits()),
        (fixture.source, unknown.as_ptr(), 1, 0, 1, limits()),
        (fixture.source, fields.as_ptr(), 1, 2, 1, limits()),
        (fixture.source, fields.as_ptr(), 1, 0, 20_001, limits()),
        (
            fixture.source,
            fields.as_ptr(),
            1,
            0,
            1,
            vx_segment_hint_limits {
                max_segments: u64::MAX,
                ..limits()
            },
        ),
    ] {
        let mut error = ptr::null_mut();
        let result = unsafe {
            vx_data_source_segment_hints(
                source,
                fields,
                count,
                begin,
                end,
                &raw const bounds,
                &raw mut error,
            )
        };
        assert!(result.is_null());
        assert!(!error.is_null());
        unsafe { vx_error_free(error) };
    }
    let mut error = ptr::null_mut();
    assert!(
        unsafe {
            vx_data_source_segment_hints(
                fixture.source,
                ptr::null(),
                0,
                0,
                0,
                ptr::null(),
                &raw mut error,
            )
        }
        .is_null()
    );
    assert!(!error.is_null());
    unsafe { vx_error_free(error) };
    // The count is refused without dereferencing entries (the pointer is never used).
    let over_count = limits().max_fields + 1;
    let result = unsafe {
        vx_data_source_segment_hints(
            fixture.source,
            fields.as_ptr(),
            over_count,
            0,
            1,
            &limits(),
            &raw mut error,
        )
    };
    assert!(error.is_null());
    unsafe {
        assert_eq!(
            vx_segment_hint_plan_status(result),
            vx_segment_hint_status::VX_SEGMENT_HINT_BUDGET_EXCEEDED
        );
        vx_segment_hint_plan_free(result);
    }
    assert_eq!(
        outcome(fixture.source, &fields, 0, 1, limits()).0,
        vx_segment_hint_status::VX_SEGMENT_HINT_READY
    );
    Ok(())
}

#[test]
fn segment_hints_unsupported_source_and_layout_no_reads() -> VortexResult<()> {
    let fixture = fixture()?;
    let counters = fixture.state.calls.load(Ordering::SeqCst);
    let mut handle = vx_data_source::as_ref(fixture.source).clone();
    let file = handle.retained_file.take().unwrap();
    let unsupported_source = vx_data_source::new(handle.clone());
    assert_eq!(
        outcome(unsupported_source, &[field("a.b")], 0, 10, limits()),
        (
            vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
            vec![]
        )
    );
    unsafe { vx_data_source_free(unsupported_source) };
    let columns = file.footer().layout().children()?;
    let leaves = columns[0].children()?;
    let offsets = columns[1].children()?;
    let list_dtype = DType::List(
        Arc::new(leaves[0].dtype().clone()),
        Nullability::NonNullable,
    );
    let list = ListLayout::new(
        list_dtype.clone(),
        Arc::clone(&leaves[0]),
        Arc::clone(&offsets[0]),
        None,
    )
    .into_layout();
    let dtype = DType::Struct(
        StructFields::from_iter([("a.b", list_dtype)]),
        Nullability::NonNullable,
    );
    let layout = StructLayout::new(9_999, dtype, vec![list]).into_layout();
    handle.retained_file = Some(VortexFile::new(
        Footer::new(
            layout,
            Arc::clone(file.footer().segment_map()),
            None,
            ReadContext::new([]),
        ),
        file.segment_source(),
        VortexSession::default().with_handle(RUNTIME.handle()),
    ));
    let unsupported_layout = vx_data_source::new(handle);
    assert_eq!(
        outcome(unsupported_layout, &[field("a.b")], 0, 10, limits()),
        (
            vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_LAYOUT,
            vec![]
        )
    );
    unsafe { vx_data_source_free(unsupported_layout) };
    assert_eq!(fixture.state.calls.load(Ordering::SeqCst), counters);
    Ok(())
}

#[test]
fn segment_hints_path_and_buffer_constructors_are_unsupported() -> VortexResult<()> {
    let fixture = fixture()?;
    let bytes = std::fs::read(fixture.path.path())?;
    let session = vx_session::new(VortexSession::default().with_handle(RUNTIME.handle()));
    let path = vx_view::from_str(
        fixture
            .path
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("non-UTF-8 temp path"))?,
    );
    let options = vx_data_source_options {
        paths: &raw const path,
        paths_len: 1,
    };
    let mut error = ptr::null_mut();
    let path_source = unsafe { vx_data_source_new(session, &raw const options, &raw mut error) };
    assert!(error.is_null());
    let buffer_source = unsafe {
        vx_data_source_new_buffer(session, bytes.as_ptr().cast(), bytes.len(), &raw mut error)
    };
    assert!(error.is_null());
    std::fs::remove_file(fixture.path.path())?;
    for source in [path_source, buffer_source] {
        assert_eq!(
            outcome(source, &[field("a.b")], 0, 10, limits()),
            (
                vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
                vec![]
            )
        );
        unsafe { vx_data_source_free(source) };
    }
    unsafe { vx_session_free(session) };
    Ok(())
}

#[test]
fn segment_hints_corrupt_segment_is_error_not_refusal() -> VortexResult<()> {
    let fixture = fixture()?;
    let mut handle = vx_data_source::as_ref(fixture.source).clone();
    let file = handle.retained_file.take().unwrap();
    let mut segments = file.footer().segment_map().to_vec();
    let columns = file.footer().layout().children()?;
    let chunks = columns[0].children()?;
    let id = chunks[0].segment_ids()[0];
    segments[*id as usize].offset = u64::MAX;
    handle.retained_file = Some(VortexFile::new(
        Footer::new(
            Arc::clone(file.footer().layout()),
            segments.into(),
            None,
            ReadContext::new([]),
        ),
        file.segment_source(),
        VortexSession::default().with_handle(RUNTIME.handle()),
    ));
    let corrupt = vx_data_source::new(handle);
    let fields = [field("a.b")];
    let mut error = ptr::null_mut();
    let result = unsafe {
        vx_data_source_segment_hints(corrupt, fields.as_ptr(), 1, 0, 1, &limits(), &raw mut error)
    };
    assert!(result.is_null());
    assert!(!error.is_null());
    unsafe {
        vx_error_free(error);
        vx_data_source_free(corrupt);
    }
    assert_eq!(
        outcome(fixture.source, &fields, 0, 1, limits()).0,
        vx_segment_hint_status::VX_SEGMENT_HINT_READY
    );
    Ok(())
}
