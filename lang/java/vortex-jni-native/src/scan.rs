// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JNI bindings mirroring `vortex-ffi`'s scan/partition API.
//!
//! The scan lifecycle is:
//! 1. `Java_dev_vortex_jni_NativeScan_create` → returns a [`NativeScan`] pointer.
//! 2. `Java_dev_vortex_jni_NativeScan_nextPartition` → repeatedly pulls partitions out
//!    of the scan stream. Returns `0` when exhausted.
//! 3. `Java_dev_vortex_jni_NativePartition_scanArrow` → consumes a partition into an
//!    `FFI_ArrowArrayStream` that Java imports via Arrow's C Data Interface.

use std::io::Cursor;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_schema::ArrowError;
use arrow_schema::Field;
use futures::StreamExt;
use jni::EnvUnowned;
use jni::objects::JByteArray;
use jni::objects::JClass;
use jni::objects::JLongArray;
use jni::sys::jboolean;
use jni::sys::jint;
use jni::sys::jlong;
use vortex::array::VortexSessionExecute;
use vortex::array::stream::SendableArrayStream;
use vortex::buffer::Buffer;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_err;
use vortex::expr::root;
use vortex::expr::stats::Precision;
use vortex::file::FieldIds;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::scan::arrow::RecordBatchIteratorAdapter;
use vortex::scan::DataSourceScan;
use vortex::scan::PartitionRef;
use vortex::scan::PartitionStream;
use vortex::scan::ScanRequest;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

use crate::POOL;
use crate::RUNTIME;
use crate::arrow_compat::rebase_offsets;
use crate::data_source::NativeDataSource;
use crate::errors::is_invalid_handle;
use crate::errors::try_or_throw;
use crate::expression::expr_ref;
use crate::session::session_ref;

/// Opaque scan handle. Holds a three-state machine: either the scan is pending (not yet
/// realized as a stream), actively streaming partitions, or finished.
///
/// The scan's `split_concurrency`, if set, also bounds how many of each partition's arrays are
/// converted to Arrow ahead of Java, so the conversion stays within the scan's bound.
#[allow(dead_code)]
pub(crate) enum NativeScan {
    Pending(
        Box<dyn DataSourceScan>,
        Option<NonZeroUsize>,
        Option<Arc<FieldIds>>,
    ),
    Started(PartitionStream, Option<NonZeroUsize>, Option<Arc<FieldIds>>),
    Finished,
}

/// Opaque partition handle with the same three-state machine shape, carrying its scan's
/// `split_concurrency`.
#[allow(dead_code)]
pub(crate) enum NativePartition {
    Pending(PartitionRef, Option<NonZeroUsize>, Option<Arc<FieldIds>>),
    Started(SendableArrayStream),
    Finished,
}

#[allow(clippy::too_many_arguments)]
fn build_scan_request(
    projection_ptr: jlong,
    filter_ptr: jlong,
    has_row_range_begin: jboolean,
    row_range_begin: jlong,
    has_row_range_end: jboolean,
    row_range_end: jlong,
    selection_idx: &[u64],
    selection_roaring_bitmap: &[u8],
    selection_include: u8,
    has_limit: jboolean,
    limit: jlong,
    ordered: jboolean,
    split_concurrency: jint,
) -> VortexResult<ScanRequest> {
    let projection = if projection_ptr == 0 {
        root()
    } else {
        unsafe { expr_ref(projection_ptr) }?.clone()
    };

    let filter = if filter_ptr == 0 {
        None
    } else {
        Some(unsafe { expr_ref(filter_ptr) }?.clone())
    };

    let selection = match selection_include {
        0 => Selection::All,
        1 => Selection::IncludeByIndex(StrictSortedBuffer::try_new(Buffer::copy_from(
            selection_idx,
        ))?),
        2 => Selection::ExcludeByIndex(StrictSortedBuffer::try_new(Buffer::copy_from(
            selection_idx,
        ))?),
        3 => Selection::IncludeRoaring(deserialize_roaring_selection(selection_roaring_bitmap)?),
        4 => Selection::ExcludeRoaring(deserialize_roaring_selection(selection_roaring_bitmap)?),
        other => vortex_bail!("unknown selection include code: {other}"),
    };

    let row_range_begin = has_row_range_begin
        .then(|| {
            u64::try_from(row_range_begin).map_err(|_| {
                vortex_err!("row range begin must not be negative, got {row_range_begin}")
            })
        })
        .transpose()?;
    let row_range_end = has_row_range_end
        .then(|| {
            u64::try_from(row_range_end)
                .map_err(|_| vortex_err!("row range end must not be negative, got {row_range_end}"))
        })
        .transpose()?;
    let row_range = match (row_range_begin, row_range_end) {
        (None, None) => None,
        (Some(start), Some(end)) => Some(Range { start, end }),
        (Some(start), None) => Some(Range {
            start,
            end: u64::MAX,
        }),
        (None, Some(end)) => Some(Range { start: 0, end }),
    };

    let limit = has_limit
        .then(|| {
            u64::try_from(limit).map_err(|_| vortex_err!("limit must not be negative, got {limit}"))
        })
        .transpose()?;
    let split_concurrency =
        NonZeroUsize::new(usize::try_from(split_concurrency).map_err(|_| {
            vortex_err!("split concurrency must not be negative, got {split_concurrency}")
        })?);

    Ok(ScanRequest {
        projection,
        filter,
        row_range,
        selection,
        ordered,
        limit,
        partition_selection: Selection::All,
        partition_range: None,
        split_concurrency,
    })
}

fn deserialize_roaring_selection(bytes: &[u8]) -> VortexResult<roaring::RoaringTreemap> {
    if bytes.is_empty() {
        vortex_bail!("serialized roaring row selection must not be empty");
    }
    let cursor = Cursor::new(bytes);
    Ok(roaring::RoaringTreemap::deserialize_from(cursor)?)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeScan_create(
    mut env: EnvUnowned,
    _class: JClass,
    data_source_ptr: jlong,
    projection_ptr: jlong,
    filter_ptr: jlong,
    has_row_range_begin: jboolean,
    row_range_begin: jlong,
    has_row_range_end: jboolean,
    row_range_end: jlong,
    selection_indices: JLongArray,
    selection_roaring_bitmap: JByteArray,
    selection_include: jni::sys::jbyte,
    has_limit: jboolean,
    limit: jlong,
    ordered: jboolean,
    split_concurrency: jint,
) -> jlong {
    try_or_throw(&mut env, |env| {
        let ds = unsafe { NativeDataSource::from_ptr(data_source_ptr) }?;

        let selection_idx: Vec<u64> = if selection_indices.is_null() {
            Vec::new()
        } else {
            let elements = unsafe {
                selection_indices.get_elements(env, jni::objects::ReleaseMode::NoCopyBack)
            }?;
            let mut out: Vec<u64> = Vec::with_capacity(elements.len());
            for v in elements.iter() {
                if *v < 0 {
                    throw_runtime!("row selection index must be non-negative");
                }
                out.push(*v as u64);
            }
            out
        };

        let selection_roaring_bitmap: Vec<u8> = if selection_roaring_bitmap.is_null() {
            Vec::new()
        } else {
            env.convert_byte_array(&selection_roaring_bitmap)?
        };

        let request = build_scan_request(
            projection_ptr,
            filter_ptr,
            has_row_range_begin,
            row_range_begin,
            has_row_range_end,
            row_range_end,
            &selection_idx,
            &selection_roaring_bitmap,
            selection_include as u8,
            has_limit,
            limit,
            ordered,
            split_concurrency,
        )?;

        let split_concurrency = request.split_concurrency;
        let field_ids = if request.projection == root() {
            ds.scan_field_ids()
        } else {
            None
        };
        let scan = RUNTIME.block_on(async { ds.inner().scan(request).await })?;
        Ok(Box::into_raw(Box::new(NativeScan::Pending(
            scan,
            split_concurrency,
            field_ids,
        ))) as jlong)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeScan_free(
    _env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    if is_invalid_handle(pointer) {
        return;
    }
    drop(unsafe { Box::from_raw(pointer as *mut NativeScan) });
}

/// Write the scan's DType as an Arrow schema to the FFI struct at `schema_addr`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeScan_arrowSchema(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    pointer: jlong,
    schema_addr: jlong,
) {
    try_or_throw(&mut env, |_| {
        let session = unsafe { session_ref(session_ptr) }?;
        if is_invalid_handle(pointer) {
            throw_runtime!("invalid scan pointer");
        }
        if schema_addr == 0 {
            throw_runtime!("null arrow schema address");
        }
        let scan = unsafe { &*(pointer as *const NativeScan) };
        let NativeScan::Pending(scan, _, field_ids) = scan else {
            throw_runtime!("schema unavailable: scan already started");
        };
        let mut arrow_schema = session.arrow().to_arrow_schema(scan.dtype())?;
        if let Some(field_ids) = field_ids {
            arrow_schema = field_ids.apply_to_arrow_schema(&arrow_schema)?;
        }
        let ffi_schema = FFI_ArrowSchema::try_from(&arrow_schema)?;
        unsafe {
            ptr::write(schema_addr as *mut FFI_ArrowSchema, ffi_schema);
        }
        Ok(())
    });
}

/// Get the estimated partition count. Writes `[rows, cardinality]` into `out`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeScan_partitionCount(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    out: JLongArray,
) {
    try_or_throw(&mut env, |env| {
        if is_invalid_handle(pointer) {
            throw_runtime!("invalid scan pointer");
        }
        let scan = unsafe { &*(pointer as *const NativeScan) };
        let NativeScan::Pending(scan, ..) = scan else {
            throw_runtime!("partition count unavailable: scan already started");
        };
        let (rows, cardinality) = match scan.partition_count() {
            Precision::Exact(v) => (v as jlong, 2),
            Precision::Inexact(v) => (v as jlong, 1),
            Precision::Absent => (0, 0),
        };
        out.set_region(env, 0, &[rows, cardinality])?;
        Ok(())
    });
}

/// Advance the scan to its next partition. Returns `0` when exhausted.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeScan_nextPartition(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) -> jlong {
    try_or_throw(&mut env, |_| unsafe {
        if is_invalid_handle(pointer) {
            throw_runtime!("invalid scan pointer");
        }
        let slot = pointer as *mut NativeScan;
        let owned = ptr::read(slot);

        // `owned` has been `ptr::read`-copied out of `slot`; the bit pattern at `slot`
        // must be overwritten with a valid value on every path, including errors, or
        // `NativeScan::free` will double-drop. Park `slot` as `Finished` upfront and
        // only rewrite it on the happy path where we want to keep streaming.
        ptr::write(slot, NativeScan::Finished);

        let (mut stream, split_concurrency, field_ids) = match owned {
            NativeScan::Pending(scan, split_concurrency, field_ids) => {
                (scan.partitions(), split_concurrency, field_ids)
            }
            NativeScan::Started(stream, split_concurrency, field_ids) => {
                (stream, split_concurrency, field_ids)
            }
            NativeScan::Finished => return Ok(0),
        };

        match RUNTIME.block_on(stream.next()) {
            Some(partition) => {
                let partition = partition?;
                let handle = Box::into_raw(Box::new(NativePartition::Pending(
                    partition,
                    split_concurrency,
                    field_ids.as_ref().map(Arc::clone),
                ))) as jlong;
                ptr::write(
                    slot,
                    NativeScan::Started(stream, split_concurrency, field_ids),
                );
                Ok(handle)
            }
            None => Ok(0),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativePartition_free(
    _env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    if is_invalid_handle(pointer) {
        return;
    }
    drop(unsafe { Box::from_raw(pointer as *mut NativePartition) });
}

/// Write partition's estimated row count `[rows, cardinality]` into `out`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativePartition_rowCount(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    out: JLongArray,
) {
    try_or_throw(&mut env, |env| {
        if is_invalid_handle(pointer) {
            throw_runtime!("invalid partition pointer");
        }
        let partition = unsafe { &*(pointer as *const NativePartition) };
        let NativePartition::Pending(partition, ..) = partition else {
            throw_runtime!("row count unavailable: partition already started");
        };
        let (rows, cardinality) = match partition.row_count() {
            Precision::Exact(v) => (v as jlong, 2),
            Precision::Inexact(v) => (v as jlong, 1),
            Precision::Absent => (0, 0),
        };
        out.set_region(env, 0, &[rows, cardinality])?;
        Ok(())
    });
}

/// Consume a partition into the `FFI_ArrowArrayStream` pointed to by `stream_addr`. The
/// partition pointer is invalidated by this call; Java must not `free` it afterwards.
///
/// Ownership of `partition_ptr` is unconditionally transferred into this function — it
/// is boxed up front so that any subsequent error still drops the partition.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativePartition_scanArrow(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    partition_ptr: jlong,
    stream_addr: jlong,
) {
    if is_invalid_handle(partition_ptr) {
        try_or_throw::<_, ()>(&mut env, |_| throw_runtime!("invalid partition pointer"));
        return;
    }
    // Take ownership first, so the partition is dropped even if later validation throws.
    let partition = *unsafe { Box::from_raw(partition_ptr as *mut NativePartition) };

    try_or_throw(&mut env, |_| {
        let session = unsafe { session_ref(session_ptr) }?.clone();
        if stream_addr == 0 {
            throw_runtime!("null arrow stream address");
        }

        let (partition, split_concurrency, field_ids) = match partition {
            NativePartition::Pending(p, split_concurrency, field_ids) => {
                (p, split_concurrency, field_ids)
            }
            _ => throw_runtime!("partition already consumed"),
        };
        let lookahead = split_concurrency
            .map_or(usize::MAX, NonZeroUsize::get)
            .min(POOL.worker_count().max(1));

        let array_stream = partition.execute()?;
        let dtype = array_stream.dtype().clone();

        let mut arrow_schema = session.arrow().to_arrow_schema(&dtype)?;
        if let Some(field_ids) = &field_ids {
            arrow_schema = field_ids.apply_to_arrow_schema(&arrow_schema)?;
        }
        let schema = Arc::new(arrow_schema);
        let target = Arc::new(Field::new_struct("", schema.fields().clone(), false));

        let handle = RUNTIME.handle();
        let batches = array_stream
            .map(move |chunk| {
                let session = session.clone();
                let target = Arc::clone(&target);
                handle.spawn(async move {
                    let chunk = chunk?;
                    let mut ctx = session.create_execution_ctx();
                    let arrow = chunk.execute_arrow(Some(target.as_ref()), &mut ctx)?;
                    rebase_offsets(RecordBatch::from(arrow.as_struct().clone()))
                })
            })
            .buffered(lookahead);

        // Each JNI stream has a single consumer, so keep only one completed batch ahead of Java
        // rather than the per-core queue of `block_on_stream_thread_safe`.
        let iter =
            RUNTIME
                .block_on_stream_prefetch(batches)
                .map(|result: VortexResult<RecordBatch>| {
                    result.map_err(|e| ArrowError::ExternalError(Box::new(e)))
                });

        let reader = RecordBatchIteratorAdapter::new(iter, schema);
        let arrow_stream = FFI_ArrowArrayStream::new(Box::new(reader));
        unsafe {
            ptr::write(stream_addr as *mut FFI_ArrowArrayStream, arrow_stream);
        }
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::StreamExt;
    use futures::stream;
    use rstest::rstest;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::runtime::current::CurrentThreadRuntime;

    #[rstest]
    #[case(1)]
    #[case(2)]
    fn split_concurrency_bounds_completed_batches_ahead_of_the_consumer(#[case] max: usize) {
        let runtime = CurrentThreadRuntime::new();
        let pool = runtime.new_pool();
        pool.set_workers(2);
        let completed = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&completed);
        let handle = runtime.handle();
        let batches = stream::iter(0..16)
            .map(move |value| {
                let counter = Arc::clone(&counter);
                handle.spawn(async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    value
                })
            })
            .buffered(max);
        let mut iter = runtime.block_on_stream_prefetch(batches);
        assert_eq!(iter.next(), Some(0));

        // Let background work finish while the consumer keeps its first batch open.
        runtime.block_on(async {
            for _ in 0..64 {
                runtime.handle().spawn(async {}).await;
            }
        });
        assert!(
            completed.load(Ordering::SeqCst) <= max + 1,
            "completed batches escaped the conversion lookahead bound"
        );

        assert_eq!(iter.collect::<Vec<_>>(), (1..16).collect::<Vec<_>>());
    }

    #[rstest]
    #[case(None, None, Some(0), None, Some(0))]
    #[case(None, Some(0), None, Some(0..0), None)]
    #[case(Some(0), None, None, Some(0..u64::MAX), None)]
    #[case(Some(1), None, None, Some(1..u64::MAX), None)]
    fn build_scan_request_preserves_option_presence(
        #[case] begin: Option<i64>,
        #[case] end: Option<i64>,
        #[case] limit: Option<i64>,
        #[case] expected_range: Option<std::ops::Range<u64>>,
        #[case] expected_limit: Option<u64>,
    ) -> vortex::error::VortexResult<()> {
        let request = super::build_scan_request(
            0,
            0,
            begin.is_some(),
            begin.unwrap_or(99),
            end.is_some(),
            end.unwrap_or(99),
            &[],
            &[],
            0,
            limit.is_some(),
            limit.unwrap_or(99),
            false,
            0,
        )?;
        assert_eq!(request.row_range, expected_range);
        assert_eq!(request.limit, expected_limit);
        Ok(())
    }

    #[test]
    fn build_scan_request_rejects_sentinel_expression_pointers() {
        assert!(
            super::build_scan_request(-1, 0, false, 0, false, 0, &[], &[], 0, false, 0, false, 0)
                .is_err()
        );
        assert!(
            super::build_scan_request(0, -1, false, 0, false, 0, &[], &[], 0, false, 0, false, 0)
                .is_err()
        );
    }
}
