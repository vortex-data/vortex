// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::slice;
use std::ffi::c_int;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_schema::ArrowError;
use arrow_schema::Field;
use futures::StreamExt;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::VortexSessionExecute;
use vortex::array::stats::Precision;
use vortex::array::stream::SendableArrayStream;
use vortex::buffer::Buffer;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::expr::root;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::scan::arrow::RecordBatchIteratorAdapter;
use vortex::scan::DataSource;
use vortex::scan::DataSourceScan;
use vortex::scan::OutputBatchingPolicy;
use vortex::scan::Partition;
use vortex::scan::PartitionStream;
use vortex::scan::ScanRequest;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

use crate::RUNTIME;
use crate::array::vx_array;
use crate::box_wrapper;
use crate::data_source::vx_data_source;
use crate::dtype::vx_dtype;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::expression::vx_expression;
use crate::session::vx_session;

pub enum VxScan {
    Pending(Box<dyn DataSourceScan>),
    Started(PartitionStream),
    Finished,
}
box_wrapper!(
    /// A vx_scan is a single traversal of a vx_data_source with projections and
    /// filters. A vx_scan can be consumed only once.
    VxScan,
    vx_scan
);

pub enum VxPartitionScan {
    Pending(Box<dyn Partition>),
    Started(SendableArrayStream),
    Finished,
}
box_wrapper!(
    /// A vx_partition is an independent unit of work. Call vx_partition_next
    /// repeatedly to retrieve arrays, then free the partition with
    /// vx_partition_free.
    VxPartitionScan,
    vx_partition
);

/// Wrap a Rust partition in an owned FFI handle for layered FFI crates.
///
/// Consume the returned handle with a partition scan entry point or free it with
/// `vx_partition_free`.
pub fn vx_partition_new(partition: Box<dyn Partition>) -> *mut vx_partition {
    vx_partition::new(VxPartitionScan::Pending(partition))
}

/// Consume an owned partition pointer for layered FFI crates and return its Vortex array stream.
///
/// # Safety
///
/// `partition` must be a non-null owned partition handle created by `vortex-ffi`. This function
/// consumes the handle; callers must not use or free it after calling this function.
pub unsafe fn vx_partition_into_array_stream(
    partition: *mut vx_partition,
) -> VortexResult<SendableArrayStream> {
    vortex_ensure!(!partition.is_null(), "null vx_partition");
    match *vx_partition::into_box(partition) {
        VxPartitionScan::Pending(partition) => partition.execute(),
        _ => vortex_bail!("partition already being consumed"),
    }
}

// We parse Selection from vx_scan_selection[_include], so we don't need
// to instantiate VX_SELECTION_* items directly.
#[repr(C)]
#[allow(dead_code)]
#[cfg_attr(test, derive(Default))]
pub enum vx_scan_selection_include {
    #[cfg_attr(test, default)]
    VX_SELECTION_INCLUDE_ALL = 0,
    /// Include rows at the indices in vx_scan_selection.idx.
    VX_SELECTION_INCLUDE_RANGE = 1,
    /// Exclude rows at the indices in vx_scan_selection.idx.
    VX_SELECTION_EXCLUDE_RANGE = 2,
}

/// Scan row selection.
/// "idx" is copied while calling vx_data_source_scan and can be freed after.
#[repr(C)]
#[cfg_attr(test, derive(Default))]
pub struct vx_scan_selection {
    /// Used only when "include" is not VX_SELECTION_INCLUDE_ALL.
    /// If set, must point to an array of len "idx_len" row_indices.
    /// May be NULL when idx_len is 0.
    pub idx: *const u64,
    /// Used only when "include" is not VX_SELECTION_INCLUDE_ALL
    pub idx_len: usize,
    pub include: vx_scan_selection_include,
}

/// Scan options. All fields are optional. To return everything,
/// zero-initialize this struct.
#[repr(C)]
#[cfg_attr(test, derive(Default))]
pub struct vx_scan_options {
    /// What columns to return. NULL means all columns.
    pub projection: *const vx_expression,
    /// Predicate expression. NULL means no filter.
    pub filter: *const vx_expression,
    /// Row range [begin, end). Setting row_range_begin and row_range_end to 0
    /// means no limit.
    pub row_range_begin: u64,
    pub row_range_end: u64,
    /// Row-index filter applied after row_range.
    pub selection: vx_scan_selection,
    /// Maximum number of rows to return. 0 means no limit.
    pub limit: u64,
    /// If true, return in storage order.
    pub ordered: bool,
}

#[repr(C)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq, Default))]
pub enum vx_estimate_type {
    /// No estimate is available.
    #[cfg_attr(test, default)]
    VX_ESTIMATE_UNKNOWN = 0,
    /// The value in vx_estimate.estimate is exact.
    VX_ESTIMATE_EXACT = 1,
    /// The value in vx_estimate.estimate is an upper bound.
    VX_ESTIMATE_INEXACT = 2,
}

/// Used for estimating number of partitions in a data source or number of rows
/// in a partition.
#[repr(C)]
#[cfg_attr(test, derive(Default))]
pub struct vx_estimate {
    pub r#type: vx_estimate_type,
    /// Set only when "type" is not VX_ESTIMATE_UNKNOWN.
    pub estimate: u64,
}

fn selection_indices(selection: &vx_scan_selection) -> VortexResult<StrictSortedBuffer<u64>> {
    if selection.idx_len == 0 {
        return StrictSortedBuffer::try_new(Buffer::empty());
    }
    vortex_ensure!(!selection.idx.is_null());
    let buf = unsafe { slice::from_raw_parts(selection.idx, selection.idx_len) };
    StrictSortedBuffer::try_new(Buffer::copy_from(buf))
}

fn scan_request(opts: *const vx_scan_options) -> VortexResult<ScanRequest> {
    if opts.is_null() {
        return Ok(ScanRequest::default());
    }
    let opts = unsafe { &*opts };

    let projection = if opts.projection.is_null() {
        root()
    } else {
        vx_expression::as_ref(opts.projection).clone()
    };

    let filter = if opts.filter.is_null() {
        None
    } else {
        Some(vx_expression::as_ref(opts.filter).clone())
    };

    let selection = &opts.selection;
    let selection = match selection.include {
        vx_scan_selection_include::VX_SELECTION_INCLUDE_ALL => Selection::All,
        vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE => {
            Selection::IncludeByIndex(selection_indices(selection)?)
        }
        vx_scan_selection_include::VX_SELECTION_EXCLUDE_RANGE => {
            Selection::ExcludeByIndex(selection_indices(selection)?)
        }
    };

    let ordered = opts.ordered;

    let start = opts.row_range_begin;
    let end = opts.row_range_end;
    let row_range = (start > 0 || end > 0).then_some(Range { start, end });

    let limit = (opts.limit != 0).then_some(opts.limit);

    Ok(ScanRequest {
        projection,
        filter,
        row_range,
        selection,
        ordered,
        limit,
        partition_selection: Selection::All,
        partition_range: None,
        split_concurrency: None,
        output_batching_policy: OutputBatchingPolicy::default(),
    })
}

fn write_estimate<T: Into<u64>>(estimate: Precision<T>, out: &mut vx_estimate) {
    match estimate {
        Precision::Exact(value) => {
            out.r#type = vx_estimate_type::VX_ESTIMATE_EXACT;
            out.estimate = value.into();
        }
        Precision::Inexact(value) => {
            out.r#type = vx_estimate_type::VX_ESTIMATE_INEXACT;
            out.estimate = value.into();
        }
        Precision::Absent => {
            out.r#type = vx_estimate_type::VX_ESTIMATE_UNKNOWN;
        }
    }
}

/// Scan a data source.
///
/// A scan may be consumed only once.
/// "options" and "estimate" may be NULL.
///
/// If "options" is NULL, all rows and columns are returned.
/// If "estimate" is not NULL, the estimated partition count is written to
/// *estimate before returning.
///
/// Returns NULL and writes an error to "*err" on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_scan(
    data_source: *const vx_data_source,
    options: *const vx_scan_options,
    estimate: *mut vx_estimate,
    err: *mut *mut vx_error,
) -> *mut vx_scan {
    // SAFETY: This forwards the identical borrowed handles and output pointers.
    unsafe { vx_data_source_scan_with_output_policy(data_source, options, 0, estimate, err) }
}

/// Scan a data source with a request-scoped output batching policy.
///
/// `output_policy` is 0 for the existing default, or 1 for natural boundaries.
/// Natural boundaries are supported by layout-backed sources and do not disable sparse
/// selection optimizations. Unknown policy values return an error before scanning.
/// Options, ownership and error handling are identical to `vx_data_source_scan`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_scan_with_output_policy(
    data_source: *const vx_data_source,
    options: *const vx_scan_options,
    output_policy: u32,
    estimate: *mut vx_estimate,
    err: *mut *mut vx_error,
) -> *mut vx_scan {
    try_or(err, ptr::null_mut(), || {
        let output_batching_policy = match output_policy {
            0 => OutputBatchingPolicy::Default,
            1 => OutputBatchingPolicy::NaturalBoundaries,
            _ => vortex_bail!("unknown output batching policy: {output_policy}"),
        };
        let mut request = scan_request(options)?;
        request.output_batching_policy = output_batching_policy;
        let handle = vx_data_source::try_as_ref(data_source)?;
        if handle.device_placed && !handle.device_filters {
            let trivial_selection = match &request.selection {
                Selection::All => true,
                Selection::ExcludeByIndex(indices) => indices.is_empty(),
                _ => false,
            };
            vortex_ensure!(
                request.filter.is_none() && trivial_selection,
                External: invalid_argument("device-placed sources support projection and row ranges only; \
                    apply filters and selections on the GPU after export"));
        }
        RUNTIME.block_on(async {
            let scan = handle.source.scan(request).await?;
            if !estimate.is_null() {
                write_estimate(scan.partition_count().map(|v| v as u64), unsafe {
                    &mut *estimate
                });
            }
            Ok(vx_scan::new(VxScan::Pending(scan)))
        })
    })
}

/// Return scan's dtype.
/// This function will fail if called after vx_scan_next_partition.
/// On error returns NULL and sets "err".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_scan_dtype(
    scan: *const vx_scan,
    err: *mut *mut vx_error,
) -> *const vx_dtype {
    try_or(err, ptr::null(), || {
        let scan = vx_scan::try_as_ref(scan)?;
        let VxScan::Pending(scan) = scan else {
            vortex_bail!("dtype unavailable: scan already started");
        };
        Ok(vx_dtype::new(scan.dtype().clone()))
    })
}

/// Return an partition from a scan.
///
/// On success returns a partition.
/// On exhaustion (no more partitions in scan) returns NULL but doesn't set
/// "err".
/// On error returns NULL and sets "err".
///
/// This function is thread-unsafe. Callers running a multi-threaded pipeline
/// should synchronise on calls to this function and dispatch each produced
/// partition to a dedicated worker thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_scan_next_partition(
    scan: *mut vx_scan,
    err: *mut *mut vx_error,
) -> *mut vx_partition {
    try_or_default(err, || {
        let scan = vx_scan::try_as_mut(scan)?;
        let owned = std::mem::replace(scan, VxScan::Finished);
        let mut next = |mut stream: PartitionStream| -> VortexResult<*mut vx_partition> {
            match RUNTIME.block_on(stream.next()) {
                Some(partition) => {
                    let partition = vx_partition_new(partition?);
                    *scan = VxScan::Started(stream);
                    Ok(partition)
                }
                None => Ok(ptr::null_mut()),
            }
        };
        match owned {
            VxScan::Pending(pending) => next(pending.partitions()),
            VxScan::Started(stream) => next(stream),
            VxScan::Finished => Ok(ptr::null_mut()),
        }
    })
}

/// Get partition's estimated row count.
/// Must be called before the first call to vx_partition_next.
///
/// On success, returns 0.
/// On error, return 1 and sets "error".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_partition_row_count(
    partition: *const vx_partition,
    count: *mut vx_estimate,
    err: *mut *mut vx_error,
) -> c_int {
    try_or(err, 1, || {
        vortex_ensure!(!count.is_null(), "null count");
        let partition = vx_partition::try_as_ref(partition)?;
        let VxPartitionScan::Pending(partition) = partition else {
            vortex_bail!("row count unavailable: partition already started");
        };
        write_estimate(partition.row_count(), unsafe { &mut *count });
        Ok(0)
    })
}

/// Export a partition as an Arrow C Data Interface `ArrowArrayStream`.
///
/// Consumes `partition` unconditionally: subsequent calls to `vx_partition_scan_arrow` or
/// `vx_partition_next` are undefined behaviour, and the caller must not free `partition` after
/// calling this function.
///
/// The returned stream iterates lazily and retains its own handle to `session`, so the caller may
/// free `session` after this function returns.
///
/// On success, writes `stream` and returns 0.
/// On error, sets `err` and returns 1, freeing `partition`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_partition_scan_arrow(
    session: *const vx_session,
    partition: *mut vx_partition,
    stream: *mut FFI_ArrowArrayStream,
    err: *mut *mut vx_error,
) -> c_int {
    try_or(err, 1, || {
        let partition = match *vx_partition::try_into_box(partition)? {
            VxPartitionScan::Pending(partition) => partition,
            _ => vortex_bail!(
                "Can't consume partition into ArrowArrayStream: partition already being consumed"
            ),
        };
        vortex_ensure!(!stream.is_null(), "null arrow stream");
        let session = vx_session::try_as_ref(session)?.clone();
        let array_stream = partition.execute()?;
        let dtype = array_stream.dtype();

        let schema = session.arrow().to_arrow_schema(dtype)?;
        let schema = Arc::new(schema);
        let target = Field::new_struct("", schema.fields().clone(), false);

        let on_chunk = move |chunk: VortexResult<ArrayRef>| -> VortexResult<RecordBatch> {
            let chunk: ArrayRef = chunk?;
            let mut ctx: ExecutionCtx = session.create_execution_ctx();
            let arrow = chunk.execute_arrow(Some(&target), &mut ctx)?;
            Ok(RecordBatch::from(arrow.as_struct().clone()))
        };

        let iter = RUNTIME
            .block_on_stream(array_stream)
            .map(on_chunk)
            .map(|result| result.map_err(|e| ArrowError::ExternalError(Box::new(e))));

        let reader = RecordBatchIteratorAdapter::new(iter, schema);
        let arrow_stream = FFI_ArrowArrayStream::new(Box::new(reader));
        unsafe {
            ptr::write(stream, arrow_stream);
        };
        Ok(0)
    })
}

/// Return an array from a partition.
///
/// On success returns an array.
/// On exhaustion (no more arrays in partition) returns NULL but doesn't set
/// "err".
/// On error return NULL and sets "err".
///
/// This function is not thread-safe: call from one thread per partition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_partition_next(
    partition: *mut vx_partition,
    err: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(err, || {
        let partition = vx_partition::try_as_mut(partition)?;
        let owned = std::mem::replace(partition, VxPartitionScan::Finished);
        let mut next = |mut stream: SendableArrayStream| -> VortexResult<*const vx_array> {
            match RUNTIME.block_on(stream.next()) {
                Some(array) => {
                    let array = vx_array::new(array?);
                    *partition = VxPartitionScan::Started(stream);
                    Ok(array)
                }
                None => Ok(ptr::null()),
            }
        };
        match owned {
            VxPartitionScan::Pending(pending) => next(pending.execute()?),
            VxPartitionScan::Started(stream) => next(stream),
            VxPartitionScan::Finished => Ok(ptr::null()),
        }
    })
}

// Object store error: Generic LocalFileSystem error: Unable to convert
// URL "file:///C:%255CWindows%255CSystemTemp%255C.tmpRXzX38" to filesystem path
// https://github.com/servo/rust-url/issues/1077
#[cfg(not(windows))]
#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use arrow_array::ffi_stream::FFI_ArrowArrayStream;
    use rstest::rstest;
    use tempfile::NamedTempFile;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinView;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex::scalar::Scalar;
    use vortex::scan::selection::Selection;
    use vortex::session::SessionExt;
    use vortex::session::SessionVar;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;

    use crate::RUNTIME;
    use crate::array::vx_array;
    use crate::array::vx_array_free;
    use crate::array::vx_array_get_field;
    use crate::data_source::vx_data_source;
    use crate::data_source::vx_data_source_free;
    use crate::data_source::vx_data_source_new;
    use crate::data_source::vx_data_source_new_buffer;
    use crate::data_source::vx_data_source_options;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::expression::vx_binary_operator;
    use crate::expression::vx_expression_binary;
    use crate::expression::vx_expression_free;
    use crate::expression::vx_expression_get_item;
    use crate::expression::vx_expression_in_list;
    use crate::expression::vx_expression_is_not_null;
    use crate::expression::vx_expression_literal;
    use crate::expression::vx_expression_not;
    use crate::expression::vx_expression_root;
    use crate::scalar::vx_scalar;
    use crate::scalar::vx_scalar_free;
    use crate::scalar::vx_scalar_new_u64;
    use crate::scan::vx_data_source_scan;
    use crate::scan::vx_data_source_scan_with_output_policy;
    use crate::scan::vx_estimate;
    use crate::scan::vx_estimate_type;
    use crate::scan::vx_partition_free;
    use crate::scan::vx_partition_next;
    use crate::scan::vx_partition_row_count;
    use crate::scan::vx_partition_scan_arrow;
    use crate::scan::vx_scan_free;
    use crate::scan::vx_scan_next_partition;
    use crate::scan::vx_scan_options;
    use crate::scan::vx_scan_selection;
    use crate::scan::vx_scan_selection_include;
    use crate::session::vx_session;
    use crate::session::vx_session_free;
    use crate::session::vx_session_new;
    use crate::session::vx_session_new_with;
    use crate::sink::vx_array_sink_close;
    use crate::sink::vx_array_sink_open_file;
    use crate::sink::vx_array_sink_push;
    use crate::string::vx_view;
    use crate::tests::SAMPLE_ROWS;
    use crate::tests::assert_no_error;
    use crate::tests::write_sample;
    use crate::vx_error_free;
    use crate::vx_error_message;

    #[rstest]
    #[case::in_with_null(Some(vec![Some(2), None]), false, Some(vec![Some(2)]))]
    #[case::in_without_null(Some(vec![Some(2)]), false, Some(vec![Some(2)]))]
    #[case::empty_in(Some(vec![]), false, Some(vec![]))]
    #[case::not_in_with_null(Some(vec![Some(2), None]), true, Some(vec![]))]
    #[case::not_in_without_null(Some(vec![Some(2)]), true, Some(vec![Some(1)]))]
    // NOT IN(empty) drops the null row, so callers must decline or fold this pushdown.
    #[case::empty_not_in(Some(vec![]), true, Some(vec![Some(1), Some(2)]))]
    #[case::is_not_null(None, false, Some(vec![Some(1), Some(2)]))]
    #[case::dtype_mismatch(Some(vec![Some(2)]), false, None)]
    #[cfg_attr(miri, ignore)]
    fn test_nullable_scan_filters(
        #[case] list: Option<Vec<Option<i32>>>,
        #[case] negate: bool,
        #[case] expected: Option<Vec<Option<i32>>>,
        #[values(false, true)] zoned: bool,
    ) -> VortexResult<()> {
        // SAFETY: The new session handle is owned by this test and freed below.
        let session = unsafe { vx_session_new() };
        let repetitions = if zoned { 20_000 } else { 1 };
        let rows = 3 * repetitions;
        let values = PrimitiveArray::from_option_iter(
            [Some(1i32), Some(2), None].into_iter().cycle().take(rows),
        );
        let input = StructArray::try_new(
            ["value"].into(),
            vec![values.into_array()],
            rows,
            Validity::NonNullable,
        )?
        .into_array();
        let mut bytes = ByteBufferMut::empty();
        let mut write_options = vx_session::as_ref(session).write_options();
        if !zoned {
            write_options = write_options.with_strategy(Arc::new(FlatLayoutStrategy::default()));
        }
        RUNTIME.block_on(write_options.write(&mut bytes, input.to_array_stream()))?;
        let bytes = bytes.freeze();
        let mut error = ptr::null_mut();
        // SAFETY: Handles and borrowed file bytes remain live until cleanup below.
        unsafe {
            let source = vx_data_source_new_buffer(
                session,
                bytes.as_ptr().cast(),
                bytes.len(),
                &raw mut error,
            );
            assert_no_error(error);
            assert!(!source.is_null());
            let root = vx_expression_root();
            let needle = vx_expression_get_item(vx_view::from_str("value"), root);
            let literal = if let Some(list) = list {
                let scalar = if expected.is_none() {
                    Scalar::list(
                        Arc::new(DType::Primitive(PType::I64, Nullability::Nullable)),
                        list.into_iter()
                            .map(|v| {
                                v.map_or_else(Scalar::null_native::<i64>, |v| {
                                    Scalar::primitive(i64::from(v), Nullability::Nullable)
                                })
                            })
                            .collect(),
                        Nullability::NonNullable,
                    )
                } else {
                    Scalar::list(
                        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
                        list.into_iter()
                            .map(|v| {
                                v.map_or_else(Scalar::null_native::<i32>, |v| {
                                    Scalar::primitive(v, Nullability::Nullable)
                                })
                            })
                            .collect(),
                        Nullability::NonNullable,
                    )
                };
                let scalar = vx_scalar::new(scalar);
                let literal = vx_expression_literal(scalar, &raw mut error);
                vx_scalar_free(scalar);
                assert_no_error(error);
                literal
            } else {
                ptr::null_mut()
            };
            let predicate = if literal.is_null() {
                vx_expression_is_not_null(needle, &raw mut error)
            } else {
                vx_expression_in_list(needle, literal, &raw mut error)
            };
            assert_no_error(error);
            assert!(!predicate.is_null());
            let filter = if negate {
                vx_expression_not(predicate)
            } else {
                predicate
            };
            let options = vx_scan_options {
                filter,
                projection: needle,
                ordered: true,
                ..Default::default()
            };
            let scan =
                vx_data_source_scan(source, &raw const options, ptr::null_mut(), &raw mut error);
            // Even an incompatible IN list is accepted here: filters bind lazily.
            assert_no_error(error);
            assert!(!scan.is_null());
            let mut chunks = Vec::new();
            let mut partitions = 0;
            loop {
                let partition = vx_scan_next_partition(scan, &raw mut error);
                assert_no_error(error);
                if partition.is_null() {
                    break;
                }
                partitions += 1;
                loop {
                    let array = vx_partition_next(partition, &raw mut error);
                    if expected.is_none() {
                        assert!(array.is_null());
                        assert!(
                            !error.is_null(),
                            "mismatch must surface at partition execution"
                        );
                        let message = vx_error_message(error);
                        assert!(message.as_str()?.contains("does not match search value"));
                        vx_error_free(error);
                        error = ptr::null_mut();
                        break;
                    }
                    assert_no_error(error);
                    if array.is_null() {
                        break;
                    }
                    chunks.push(vx_array::as_ref(array).clone());
                    vx_array_free(array);
                }
                vx_partition_free(partition);
            }
            if let Some(expected) = expected {
                let expected = PrimitiveArray::from_option_iter(
                    expected
                        .iter()
                        .copied()
                        .cycle()
                        .take(expected.len() * repetitions),
                );
                let actual = ChunkedArray::try_new(chunks, expected.dtype().clone())?;
                let mut ctx = vx_session::as_ref(session).create_execution_ctx();
                assert_arrays_eq!(actual, expected, &mut ctx);
            } else {
                assert!(partitions > 0, "mismatch must reach partition execution");
            }
            vx_scan_free(scan);
            vx_data_source_free(source);
            if negate {
                vx_expression_free(filter);
            }
            vx_expression_free(predicate);
            if !literal.is_null() {
                vx_expression_free(literal);
            }
            vx_expression_free(needle);
            vx_expression_free(root);
            vx_session_free(session);
        }
        Ok(())
    }

    #[rstest]
    #[case::full(0, 0, vec![83_334, 83_334, 83_332], vec![250_000])]
    #[case::interior(25_000, 225_000, vec![100_000, 100_000], vec![200_000])]
    #[cfg_attr(miri, ignore)]
    fn test_output_policy_c_entry_points(
        #[case] begin: u64,
        #[case] end: u64,
        #[case] default_lengths: Vec<usize>,
        #[case] natural_lengths: Vec<usize>,
    ) -> VortexResult<()> {
        // SAFETY: All borrowed handles and file bytes remain live through scan consumption.
        unsafe {
            let session = vx_session_new();
            let input = PrimitiveArray::from_iter(0..250_000i32).into_array();
            let mut bytes = ByteBufferMut::empty();
            RUNTIME.block_on(
                vx_session::as_ref(session)
                    .write_options()
                    .with_strategy(Arc::new(FlatLayoutStrategy::default()))
                    .write(&mut bytes, input.to_array_stream()),
            )?;
            let bytes = bytes.freeze();
            let mut error = ptr::null_mut();
            let source = vx_data_source_new_buffer(
                session,
                bytes.as_ptr().cast(),
                bytes.len(),
                &raw mut error,
            );
            assert_no_error(error);
            let options = vx_scan_options {
                row_range_begin: begin,
                row_range_end: end,
                ordered: true,
                ..Default::default()
            };
            let mut ctx = vx_session::as_ref(session).create_execution_ctx();
            let mut previous_estimate: Option<vx_estimate> = None;
            for policy in [None, Some(0), Some(1)] {
                let mut estimate = vx_estimate::default();
                let scan = match policy {
                    None => vx_data_source_scan(
                        source,
                        &raw const options,
                        &raw mut estimate,
                        &raw mut error,
                    ),
                    Some(policy) => vx_data_source_scan_with_output_policy(
                        source,
                        &raw const options,
                        policy,
                        &raw mut estimate,
                        &raw mut error,
                    ),
                };
                assert_no_error(error);
                assert!(!scan.is_null());
                if let Some(previous) = previous_estimate.as_ref() {
                    assert_eq!(&estimate.r#type, &previous.r#type);
                    assert_eq!(estimate.estimate, previous.estimate);
                }
                previous_estimate = Some(estimate);
                let mut chunks = Vec::new();
                loop {
                    let partition = vx_scan_next_partition(scan, &raw mut error);
                    assert_no_error(error);
                    if partition.is_null() {
                        break;
                    }
                    loop {
                        let array = vx_partition_next(partition, &raw mut error);
                        assert_no_error(error);
                        if array.is_null() {
                            break;
                        }
                        chunks.push(vx_array::as_ref(array).clone());
                        vx_array_free(array);
                    }
                    vx_partition_free(partition);
                }
                let lengths = chunks.iter().map(|a| a.len()).collect::<Vec<_>>();
                assert_eq!(
                    lengths,
                    if policy == Some(1) {
                        &natural_lengths
                    } else {
                        &default_lengths
                    }
                    .clone()
                );
                let actual = ChunkedArray::try_new(chunks, input.dtype().clone())?;
                let expected_end = if end == 0 {
                    input.len()
                } else {
                    usize::try_from(end)?
                };
                let expected = input.slice(usize::try_from(begin)?..expected_end)?;
                assert_arrays_eq!(actual, expected, &mut ctx);
                vx_scan_free(scan);
            }
            vx_data_source_free(source);
            vx_session_free(session);
        }
        Ok(())
    }

    #[test]
    fn test_unknown_output_policy_rejected_before_source_access() -> VortexResult<()> {
        let mut error = ptr::null_mut();
        let mut estimate = vx_estimate {
            r#type: vx_estimate_type::VX_ESTIMATE_EXACT,
            estimate: 123,
        };
        // SAFETY: Unknown policy must be rejected before dereferencing the deliberately null source.
        unsafe {
            let scan = vx_data_source_scan_with_output_policy(
                ptr::null(),
                ptr::null(),
                2,
                &raw mut estimate,
                &raw mut error,
            );
            assert!(scan.is_null());
            assert!(!error.is_null());
            assert!(
                vx_error_message(error)
                    .as_str()?
                    .contains("unknown output batching policy: 2")
            );
            assert_eq!(estimate.estimate, 123);
            vx_error_free(error);
        }
        Ok(())
    }

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Perform a scan with options over a sample file, return owned read array and
    /// original generated array for the sample file.
    fn scan(options: *const vx_scan_options) -> (*const vx_array, StructArray) {
        unsafe {
            let session = vx_session_new();
            let (sample, struct_array) = write_sample(session);
            let path = vx_view::from_str(sample.path().to_str().unwrap());
            let ds_options = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(session, &raw const ds_options, &raw mut error);
            assert_no_error(error);
            assert!(!ds.is_null());

            let mut error = ptr::null_mut();
            let scan = vx_data_source_scan(ds, options, ptr::null_mut(), &raw mut error);
            assert_no_error(error);
            assert!(!scan.is_null());

            let partition = vx_scan_next_partition(scan, &raw mut error);
            assert_no_error(error);
            assert!(!partition.is_null());

            let array = vx_partition_next(partition, &raw mut error);
            assert_no_error(error);
            assert!(!array.is_null());

            assert!(vx_partition_next(partition, &raw mut error).is_null());
            assert_no_error(error);
            assert!(vx_partition_next(partition, &raw mut error).is_null());
            assert_no_error(error);

            vx_partition_free(partition);
            vx_scan_free(scan);
            vx_data_source_free(ds);
            vx_session_free(session);

            (array, struct_array)
        }
    }

    fn expected_rows(source: &StructArray, indices: &[usize]) -> StructArray {
        let names = source.unmasked_field_by_name("name").unwrap();
        let names = names.as_::<VarBinView>();
        StructArray::try_new(
            ["age", "height", "name"].into(),
            vec![
                PrimitiveArray::from_option_iter(indices.iter().map(|&i| Some(i as u64)))
                    .into_array(),
                PrimitiveArray::from_option_iter(indices.iter().map(|&i| Some(200 * i as u64)))
                    .into_array(),
                VarBinViewArray::from_iter_str(
                    indices
                        .iter()
                        .map(|&i| String::from_utf8(names.bytes_at(i).to_vec()).unwrap()),
                )
                .into_array(),
            ],
            indices.len(),
            Validity::NonNullable,
        )
        .unwrap()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_no_options() {
        let mut ctx = SESSION.create_execution_ctx();
        let (array, struct_array) = scan(ptr::null());
        assert_arrays_eq!(vx_array::as_ref(array), struct_array, &mut ctx);
        unsafe { vx_array_free(array) };
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_project_all() {
        let mut ctx = SESSION.create_execution_ctx();
        let opts = vx_scan_options::default();
        let (array, struct_array) = scan(&raw const opts);
        assert_arrays_eq!(vx_array::as_ref(array), struct_array, &mut ctx);
        unsafe { vx_array_free(array) };
    }

    /// C callers read fields with `vx_array_get_field`, which needs a struct rather than the
    /// lazy pack expression a layout reader builds for the projection.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_scan_returns_struct() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = VarBinViewArray::from_iter_nullable_str([Some("inlined"), Some("y")]);
        let struct_array = StructArray::try_new(
            ["s"].into(),
            vec![strings.clone().into_array()],
            strings.len(),
            Validity::NonNullable,
        )
        .unwrap();
        unsafe {
            let session = vx_session_new();
            let file = NamedTempFile::new().unwrap();
            let path = vx_view::from_str(file.path().to_str().unwrap());
            let dtype = vx_dtype::new(struct_array.dtype().clone());
            let mut error = ptr::null_mut();
            let sink = vx_array_sink_open_file(session, path, dtype, &raw mut error);
            assert_no_error(error);
            let input = vx_array::new(struct_array.into_array());
            vx_array_sink_push(sink, input, &raw mut error);
            assert_no_error(error);
            vx_array_sink_close(sink, &raw mut error);
            assert_no_error(error);
            vx_array_free(input);
            vx_dtype_free(dtype);

            let ds_options = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };
            let ds = vx_data_source_new(session, &raw const ds_options, &raw mut error);
            assert_no_error(error);
            let scan = vx_data_source_scan(ds, ptr::null(), ptr::null_mut(), &raw mut error);
            assert_no_error(error);
            let partition = vx_scan_next_partition(scan, &raw mut error);
            assert_no_error(error);
            let array = vx_partition_next(partition, &raw mut error);
            assert_no_error(error);

            let field = vx_array_get_field(array, 0, &raw mut error);
            assert_no_error(error);
            assert_arrays_eq!(vx_array::as_ref(field), strings, &mut ctx);

            vx_array_free(field);
            vx_array_free(array);
            vx_partition_free(partition);
            vx_scan_free(scan);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_project_single_field() {
        unsafe {
            let mut ctx = SESSION.create_execution_ctx();
            let root = vx_expression_root();
            let mut opts = vx_scan_options::default();

            for field in ["age", "height", "name"] {
                let field_expr = vx_expression_get_item(vx_view::from_str(field), root);
                assert!(!field_expr.is_null());
                opts.projection = field_expr;
                let (array, struct_array) = scan(&raw const opts);
                assert_arrays_eq!(
                    vx_array::as_ref(array),
                    struct_array.unmasked_field_by_name(field).unwrap(),
                    &mut ctx
                );
                vx_array_free(array);
                vx_expression_free(field_expr);
            }
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_project_sum() {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        unsafe {
            let root = vx_expression_root();
            let mut opts = vx_scan_options::default();

            let expr_age = vx_expression_get_item(vx_view::from_str("age"), root);
            let expr_height = vx_expression_get_item(vx_view::from_str("height"), root);
            let expr_sum =
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_ADD, expr_age, expr_height);

            opts.projection = expr_sum;
            let (array, _) = scan(&raw const opts);
            let expected =
                PrimitiveArray::from_option_iter((0..SAMPLE_ROWS as u64).map(|i| Some(201 * i)));
            assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);
            {
                let array = vx_array::as_ref(array);
                let stats = array.statistics();
                assert!(stats.compute_is_sorted(&mut ctx).unwrap());
                assert_eq!(stats.compute_min(&mut ctx), Some(0));
                assert_eq!(
                    stats.compute_max(&mut ctx),
                    Some(200 * (SAMPLE_ROWS - 1) + 199)
                );
            }
            vx_array_free(array);

            vx_expression_free(expr_age);
            vx_expression_free(expr_height);
            vx_expression_free(expr_sum);
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_filter() {
        unsafe {
            let root = vx_expression_root();
            let age_expr = vx_expression_get_item(vx_view::from_str("age"), root);
            let value = vx_scalar_new_u64(100, false);
            let mut error = ptr::null_mut();
            let lit_100 = vx_expression_literal(value, &raw mut error);
            assert_no_error(error);
            vx_scalar_free(value);
            let filter =
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_GTE, age_expr, lit_100);

            let opts = vx_scan_options {
                filter,
                ..Default::default()
            };
            let (array, source) = scan(&raw const opts);
            let mut ctx = SESSION.create_execution_ctx();
            let expected = expected_rows(&source, &(100..200).collect::<Vec<_>>());
            assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);

            vx_array_free(array);
            vx_expression_free(filter);
            vx_expression_free(age_expr);
            vx_expression_free(lit_100);
            vx_expression_free(root);
        }
    }

    #[rstest]
    #[cfg_attr(miri, ignore)]
    fn test_device_placed_sources_reject_filters_and_selections(
        #[values(false, true)] device_filters: bool,
        #[values(false, true)] natural_boundaries: bool,
    ) {
        unsafe {
            let session = vx_session_new();
            let (sample, _) = write_sample(session);
            let vortex_session = vx_session::as_ref(session);
            let bytes = std::fs::read(sample.path()).unwrap();
            let size = bytes.len() as u64;
            let file = vortex::file::OpenOptionsSessionExt::open_options(vortex_session)
                .open_buffer(vortex::buffer::ByteBuffer::from(bytes))
                .unwrap();
            assert!(
                crate::data_source::vx_data_source_from_resident_file(
                    file.clone(),
                    Some(size),
                    vortex_session,
                    true,
                )
                .is_err()
            );
            let ds = crate::data_source::vx_data_source_from_file(
                file,
                Some(size),
                vortex_session,
                true,
            )
            .unwrap();
            // Host data isolates the FFI gate from CUDA execution. The resident opener is the
            // only production constructor that can publish this capability.
            vx_data_source::as_mut(ds.cast_mut()).device_filters = device_filters;
            let root = vx_expression_root();
            let age_expr = vx_expression_get_item(vx_view::from_str("age"), root);
            let value = vx_scalar_new_u64(100, false);
            let mut error = ptr::null_mut();
            let lit_100 = vx_expression_literal(value, &raw mut error);
            assert_no_error(error);
            vx_scalar_free(value);
            let filter =
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_GTE, age_expr, lit_100);
            let indices = [1u64, 3];
            let requests = [
                vx_scan_options {
                    filter,
                    ..Default::default()
                },
                vx_scan_options {
                    selection: vx_scan_selection {
                        idx: indices.as_ptr(),
                        idx_len: indices.len(),
                        include: vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE,
                    },
                    ..Default::default()
                },
            ];
            for (options, expected_rows) in requests.iter().zip([100, indices.len()]) {
                let scan = if natural_boundaries {
                    vx_data_source_scan_with_output_policy(
                        ds,
                        options,
                        1,
                        ptr::null_mut(),
                        &raw mut error,
                    )
                } else {
                    vx_data_source_scan(ds, options, ptr::null_mut(), &raw mut error)
                };
                if !device_filters {
                    assert!(scan.is_null());
                    crate::tests::assert_error(error);
                    error = ptr::null_mut();
                    continue;
                }
                assert_no_error(error);
                assert!(!scan.is_null());
                let mut rows = 0;
                loop {
                    let partition = vx_scan_next_partition(scan, &raw mut error);
                    assert_no_error(error);
                    if partition.is_null() {
                        break;
                    }
                    loop {
                        let array = vx_partition_next(partition, &raw mut error);
                        assert_no_error(error);
                        if array.is_null() {
                            break;
                        }
                        rows += vx_array::as_ref(array).len();
                        vx_array_free(array);
                    }
                    vx_partition_free(partition);
                }
                assert_eq!(rows, expected_rows);
                vx_scan_free(scan);
            }
            // Projection and row ranges still scan.
            let options = vx_scan_options {
                projection: age_expr,
                row_range_begin: 2,
                row_range_end: 10,
                ..Default::default()
            };
            let scan = vx_data_source_scan(ds, &raw const options, ptr::null_mut(), &raw mut error);
            assert_no_error(error);
            assert!(!scan.is_null());
            vx_scan_free(scan);
            vx_expression_free(filter);
            vx_expression_free(age_expr);
            vx_expression_free(lit_100);
            vx_expression_free(root);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_filter_project() {
        unsafe {
            let root = vx_expression_root();
            let age_expr = vx_expression_get_item(vx_view::from_str("age"), root);
            let value = vx_scalar_new_u64(100, false);
            let mut error = ptr::null_mut();
            let lit_100 = vx_expression_literal(value, &raw mut error);
            assert_no_error(error);
            vx_scalar_free(value);
            let filter =
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_GTE, age_expr, lit_100);
            let projection = vx_expression_get_item(vx_view::from_str("age"), root);

            let opts = vx_scan_options {
                projection,
                filter,
                ..Default::default()
            };
            let (array, _) = scan(&raw const opts);
            let mut ctx = SESSION.create_execution_ctx();
            let expected = PrimitiveArray::from_option_iter((100u64..200).map(Some));
            assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);

            vx_array_free(array);
            vx_expression_free(filter);
            vx_expression_free(age_expr);
            vx_expression_free(lit_100);
            vx_expression_free(projection);
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_row_range() {
        let opts = vx_scan_options {
            row_range_begin: 50,
            row_range_end: 100,
            ..Default::default()
        };
        let (array, source) = scan(&raw const opts);
        let mut ctx = SESSION.create_execution_ctx();
        let expected = expected_rows(&source, &(50..100).collect::<Vec<_>>());
        assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);
        unsafe { vx_array_free(array) };
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_selection() {
        let indices = [0u64, 50, 100, 150, 199];
        let opts = vx_scan_options {
            selection: vx_scan_selection {
                idx: indices.as_ptr(),
                idx_len: indices.len(),
                include: vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE,
            },
            ..Default::default()
        };
        let (array, source) = scan(&raw const opts);
        let mut ctx = SESSION.create_execution_ctx();
        let expected = expected_rows(&source, &[0, 50, 100, 150, 199]);
        assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);
        unsafe { vx_array_free(array) };
    }

    #[rstest]
    #[case(vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE, true)]
    #[case(vx_scan_selection_include::VX_SELECTION_EXCLUDE_RANGE, false)]
    fn test_empty_selection_with_null_pointer(
        #[case] include: vx_scan_selection_include,
        #[case] expect_include: bool,
    ) -> VortexResult<()> {
        let opts = vx_scan_options {
            selection: vx_scan_selection {
                idx: ptr::null(),
                idx_len: 0,
                include,
            },
            ..Default::default()
        };
        let request = super::scan_request(&raw const opts)?;
        match (expect_include, request.selection) {
            (true, Selection::IncludeByIndex(indices))
            | (false, Selection::ExcludeByIndex(indices)) => assert!(indices.is_empty()),
            (_, other) => panic!("unexpected selection: {other:?}"),
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_limit() {
        let opts = vx_scan_options {
            limit: 50,
            ..Default::default()
        };
        let (array, _) = scan(&raw const opts);
        assert_eq!(vx_array::as_ref(array).len(), 50);
        unsafe { vx_array_free(array) };
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_ordered() {
        let mut ctx = SESSION.create_execution_ctx();
        let opts = vx_scan_options {
            ordered: true,
            ..Default::default()
        };
        let (array, struct_array) = scan(&raw const opts);
        assert_arrays_eq!(vx_array::as_ref(array), struct_array, &mut ctx);
        unsafe { vx_array_free(array) };
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_row_count() {
        unsafe {
            let session = vx_session_new();
            let (sample, _) = write_sample(session);
            let path = vx_view::from_str(sample.path().to_str().unwrap());
            let ds_options = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(session, &raw const ds_options, &raw mut error);
            assert_no_error(error);

            let mut error = ptr::null_mut();
            let scan_ptr = vx_data_source_scan(ds, ptr::null(), ptr::null_mut(), &raw mut error);
            assert_no_error(error);

            let mut error = ptr::null_mut();
            let partition = vx_scan_next_partition(scan_ptr, &raw mut error);
            assert_no_error(error);
            assert!(!partition.is_null());

            let mut count: vx_estimate = std::mem::zeroed();
            let result = vx_partition_row_count(partition, &raw mut count, &raw mut error);
            assert_no_error(error);
            assert_eq!(result, 0);
            assert!(matches!(count.r#type, vx_estimate_type::VX_ESTIMATE_EXACT));
            assert_eq!(count.estimate, SAMPLE_ROWS as u64);

            vx_partition_free(partition);
            vx_scan_free(scan_ptr);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }

    #[derive(Debug)]
    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Debug, Clone)]
    struct SessionLifetimeGuard(#[allow(dead_code)] Arc<DropCounter>);

    impl SessionVar for SessionLifetimeGuard {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn export_partition_with_tracked_session()
    -> (FFI_ArrowArrayStream, Arc<AtomicUsize>, NamedTempFile) {
        unsafe {
            let source_session = vx_session_new();
            let (sample, _) = write_sample(source_session);
            let path = vx_view::from_str(sample.path().to_str().unwrap());
            let ds_options = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(source_session, &raw const ds_options, &raw mut error);
            assert_no_error(error);

            let scan_ptr = vx_data_source_scan(ds, ptr::null(), ptr::null_mut(), &raw mut error);
            assert_no_error(error);

            let partition = vx_scan_next_partition(scan_ptr, &raw mut error);
            assert_no_error(error);
            assert!(!partition.is_null());

            // Attach the lifetime guard to a separate session used only for Arrow export, so
            // freeing it leaves the exported stream as the sole owner.
            let alive = Arc::new(AtomicUsize::new(1));
            let alive_ref = Arc::clone(&alive);
            let export_session =
                vx_session_new_with(|session| {
                    drop(session.get_or_insert_with(|| {
                        SessionLifetimeGuard(Arc::new(DropCounter(alive_ref)))
                    }));
                    session
                });

            let mut stream = FFI_ArrowArrayStream::empty();
            let rc =
                vx_partition_scan_arrow(export_session, partition, &raw mut stream, &raw mut error);
            assert_no_error(error);
            assert_eq!(rc, 0);

            vx_session_free(export_session);
            vx_scan_free(scan_ptr);
            vx_data_source_free(ds);
            vx_session_free(source_session);

            (stream, alive, sample)
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_partition_scan_arrow_retains_session_until_early_disposal() {
        let (stream, alive, _sample) = export_partition_with_tracked_session();
        assert_eq!(
            alive.load(Ordering::SeqCst),
            1,
            "exported Arrow stream must own a session handle before any poll"
        );
        drop(stream);
        assert_eq!(
            alive.load(Ordering::SeqCst),
            0,
            "disposing the exported Arrow stream must release its session handle"
        );
    }
}
