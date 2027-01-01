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
use roaring::RoaringTreemap;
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
use crate::error::try_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::expression::vx_expression;
use crate::session::vx_session;
use crate::string::vx_view;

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
    /// Include rows in vx_scan_selection.roaring_bitmap.
    VX_SELECTION_INCLUDE_ROARING = 3,
    /// Exclude rows in vx_scan_selection.roaring_bitmap.
    VX_SELECTION_EXCLUDE_ROARING = 4,
}

/// Scan row selection.
/// The caller may free the selection data once vx_data_source_scan returns.
#[repr(C)]
#[cfg_attr(test, derive(Default))]
pub struct vx_scan_selection {
    /// Selection mode. VX_SELECTION_INCLUDE_ALL ignores the remaining fields.
    pub include: vx_scan_selection_include,
    /// Strictly increasing row indices for *_RANGE modes.
    /// May be NULL when idx_len is 0.
    pub idx: *const u64,
    /// Number of row indices in idx for *_RANGE modes.
    pub idx_len: usize,
    /// Portable Roaring64 bytes for *_ROARING modes.
    pub roaring_bitmap: vx_view,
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

fn selection_roaring(selection: &vx_scan_selection) -> VortexResult<RoaringTreemap> {
    // SAFETY: The caller keeps the bitmap bytes alive until vx_data_source_scan returns.
    let bytes = unsafe { selection.roaring_bitmap.as_bytes()? };
    Ok(RoaringTreemap::deserialize_from(bytes)?)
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
        vx_scan_selection_include::VX_SELECTION_INCLUDE_ROARING => {
            Selection::IncludeRoaring(selection_roaring(selection)?)
        }
        vx_scan_selection_include::VX_SELECTION_EXCLUDE_ROARING => {
            Selection::ExcludeRoaring(selection_roaring(selection)?)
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
    try_or(err, ptr::null_mut(), || {
        let data_source = vx_data_source::try_as_ref(data_source)?;
        let request = scan_request(options)?;
        RUNTIME.block_on(async {
            let scan = data_source.scan(request).await?;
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
                    let partition = vx_partition::new(VxPartitionScan::Pending(partition?));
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
    use roaring::RoaringTreemap;
    use rstest::rstest;
    use tempfile::NamedTempFile;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinView;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::validity::Validity;
    use vortex::error::VortexResult;
    use vortex::expr::col;
    use vortex::expr::gt_eq;
    use vortex::expr::lit;
    use vortex::scan::selection::Selection;
    use vortex::session::SessionExt;
    use vortex::session::SessionVar;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;

    use crate::array::vx_array;
    use crate::array::vx_array_free;
    use crate::array::vx_array_get_field;
    use crate::data_source::vx_data_source_free;
    use crate::data_source::vx_data_source_new;
    use crate::data_source::vx_data_source_options;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::expression::vx_binary_operator;
    use crate::expression::vx_expression;
    use crate::expression::vx_expression_binary;
    use crate::expression::vx_expression_free;
    use crate::expression::vx_expression_get_item;
    use crate::expression::vx_expression_literal;
    use crate::expression::vx_expression_merge;
    use crate::expression::vx_expression_pack;
    use crate::expression::vx_expression_root;
    use crate::expression::vx_expression_row_idx;
    use crate::expression::vx_expression_select;
    use crate::scalar::vx_scalar_free;
    use crate::scalar::vx_scalar_new_u64;
    use crate::scan::vx_data_source_scan;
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
    fn test_project_sum() -> VortexResult<()> {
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
                assert_eq!(stats.compute_is_sorted(&mut ctx)?, Some(true));
                assert_eq!(stats.compute_min(&mut ctx)?, Some(0));
                assert_eq!(
                    stats.compute_max(&mut ctx)?,
                    Some(200 * (SAMPLE_ROWS - 1) + 199)
                );
            }
            vx_array_free(array);

            vx_expression_free(expr_age);
            vx_expression_free(expr_height);
            vx_expression_free(expr_sum);
            vx_expression_free(root);
        }
        Ok(())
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
    fn test_row_indices_with_selection_and_filter() -> VortexResult<()> {
        let heights = PrimitiveArray::from_option_iter([Some(20_000u64), Some(30_000)]);
        let positions = PrimitiveArray::from_iter([100u64, 150]);
        let expected = StructArray::from_fields(&[
            ("height", heights.into_array()),
            ("position", positions.into_array()),
        ])?;

        // SAFETY: The names and child handles live through each constructor call.
        let projection = unsafe {
            let root = vx_expression_root();
            let height = vx_view::from_str("height");
            let selected = vx_expression_select(&raw const height, 1, root);
            vx_expression_free(root);

            let name = vx_view::from_str("position");
            let row = vx_expression_row_idx().cast_const();
            let packed = vx_expression_pack(&raw const name, &raw const row, 1, false);
            vx_expression_free(row);

            let children = [selected.cast_const(), packed.cast_const()];
            let projection = vx_expression_merge(children.as_ptr(), children.len());
            vx_expression_free(selected);
            vx_expression_free(packed);
            assert!(!projection.is_null());
            projection
        };
        let filter = vx_expression::new(gt_eq(col("age"), lit(100u64)));
        let indices = [5u64, 100, 150];
        let opts = vx_scan_options {
            projection,
            filter,
            selection: vx_scan_selection {
                include: vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE,
                idx: indices.as_ptr(),
                idx_len: indices.len(),
                ..Default::default()
            },
            ..Default::default()
        };

        let (array, _) = scan(&raw const opts);
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);
        // SAFETY: We own the returned array and both expressions, and the scan has finished.
        unsafe {
            vx_array_free(array);
            vx_expression_free(filter);
            vx_expression_free(projection);
        }
        Ok(())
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
                include: vx_scan_selection_include::VX_SELECTION_INCLUDE_RANGE,
                idx: indices.as_ptr(),
                idx_len: indices.len(),
                ..Default::default()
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
    #[case(vx_scan_selection_include::VX_SELECTION_INCLUDE_ROARING, true)]
    #[case(vx_scan_selection_include::VX_SELECTION_EXCLUDE_ROARING, false)]
    fn test_roaring_selection(
        #[case] include: vx_scan_selection_include,
        #[case] selected: bool,
    ) -> VortexResult<()> {
        let mut bytes = Vec::new();
        RoaringTreemap::from_iter([1, 3, 1 << 32]).serialize_into(&mut bytes)?;
        let opts = vx_scan_options {
            selection: vx_scan_selection {
                include,
                roaring_bitmap: vx_view::from_bytes(&bytes),
                ..Default::default()
            },
            ..Default::default()
        };
        let selection = super::scan_request(&raw const opts)?.selection;
        drop(bytes);
        assert_eq!(selection.contains(1), selected);
        assert_eq!(selection.contains(2), !selected);
        assert_eq!(selection.contains(1 << 32), selected);
        Ok(())
    }

    #[test]
    fn test_truncated_roaring_selection() {
        let opts = vx_scan_options {
            selection: vx_scan_selection {
                include: vx_scan_selection_include::VX_SELECTION_INCLUDE_ROARING,
                roaring_bitmap: vx_view::from_bytes(&[0; 7]),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(super::scan_request(&raw const opts).is_err());
    }

    #[rstest]
    #[case(vx_scan_selection_include::VX_SELECTION_INCLUDE_ROARING, &[10, 13])]
    #[case(vx_scan_selection_include::VX_SELECTION_EXCLUDE_ROARING, &[11, 12, 14])]
    #[cfg_attr(miri, ignore)]
    fn test_scan_with_roaring_selection(
        #[case] include: vx_scan_selection_include,
        #[case] expected_indices: &[usize],
    ) -> VortexResult<()> {
        let mut bytes = Vec::new();
        RoaringTreemap::from_iter([5, 10, 13, 15]).serialize_into(&mut bytes)?;
        let opts = vx_scan_options {
            row_range_begin: 10,
            row_range_end: 15,
            selection: vx_scan_selection {
                include,
                roaring_bitmap: vx_view::from_bytes(&bytes),
                ..Default::default()
            },
            ..Default::default()
        };
        let (array, source) = scan(&raw const opts);
        let expected = expected_rows(&source, expected_indices);
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(vx_array::as_ref(array), expected, &mut ctx);
        // SAFETY: The scan returned an owned array that we no longer use.
        unsafe { vx_array_free(array) };
        Ok(())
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
                include,
                idx: ptr::null(),
                idx_len: 0,
                ..Default::default()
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
