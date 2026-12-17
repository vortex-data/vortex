// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod file_metadata;
pub use file_metadata::vx_file_metadata;
pub use file_metadata::vx_file_metadata_footer;
mod host_read_source;
pub use host_read_source::HostReader;
pub use host_read_source::vx_host_borrowed_range;
pub use host_read_source::vx_host_read_assembly_limits;
pub use host_read_source::vx_host_read_borrowing;
pub use host_read_source::vx_host_read_range;
pub use host_read_source::vx_host_read_source;
pub use host_read_source::vx_host_read_source_reader;
pub use host_read_source::vx_host_read_source_reader_batched;
pub use host_read_source::vx_host_read_source_reader_scheduled;
pub use host_read_source::vx_host_read_source_reader_shared;
mod segment_hints;

use std::ffi::c_void;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::LazyLock;

use bytes::Bytes;
use object_store::registry::ObjectStoreRegistry;
use url::Url;
use vortex::buffer::ByteBuffer;
use vortex::cloud::Registry;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::expr::stats::Precision::Absent;
use vortex::expr::stats::Precision::Exact;
use vortex::expr::stats::Precision::Inexact;
use vortex::expr::stats::Stat;
use vortex::file::FileStatistics;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::multi::MultiFileDataSource;
use vortex::io::compat::Compat;
use vortex::io::filesystem::FileSystemRef;
use vortex::io::object_store::ObjectStoreFileSystem;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutRef;
use vortex::layout::scan::multi::MultiLayoutChild;
use vortex::layout::scan::multi::MultiLayoutDataSource;
use vortex::layout::scan::split_by::block_boundaries;
use vortex::scalar::Scalar;
use vortex::scan::DataSource;
use vortex::session::VortexSession;

use crate::RUNTIME;
use crate::box_wrapper;
use crate::dtype::vx_dtype;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::vx_error;
use crate::scalar::vx_scalar;
use crate::scan::vx_estimate;
use crate::scan::vx_estimate_type;
use crate::session::vx_session;
use crate::string::vx_view;

#[derive(Clone)]
pub(crate) struct DataSourceHandle {
    pub(crate) source: MultiLayoutDataSource,
    statistics: Option<FileStatistics>,
    retained_file: Option<vortex::file::VortexFile>,
    /// Root layout of a single-file source, for metadata-only split discovery.
    root_layout: Option<LayoutRef>,
    /// Data segments are device-resident; CPU predicates cannot read them.
    pub(crate) device_placed: bool,
    /// The resident opener's session explicitly enabled device filtering and selection.
    pub(crate) device_filters: bool,
}

// The data source and statistics share their contents through Arc.
box_wrapper!(
    /// A reference to one or more possibly remote paths.
    ///
    /// Creating vx_data_source opens the first matched path to read the schema.
    /// All other I/O is deferred until a scan is requested. Multiple vx_scan's
    /// may be requested from a single vx_data_source.
    ///
    /// Copying a vx_data_source via vx_data_source_clone is a cheap operation.
    DataSourceHandle,
    vx_data_source
);

box_wrapper!(
    /// Owned file-footer statistics. No data pages are read.
    (FileStatistics, DType),
    vx_file_statistics
);

/// File statistics available through the C API.
#[repr(C)]
#[allow(dead_code)]
pub enum vx_file_stat {
    /// Exact minimum non-null value.
    VX_FILE_STAT_MIN,
    /// Exact maximum non-null value.
    VX_FILE_STAT_MAX,
    /// Exact number of null values.
    VX_FILE_STAT_NULL_COUNT,
    /// Exact number of NaN values in a floating-point column.
    VX_FILE_STAT_NAN_COUNT,
    /// Exact uncompressed size of the whole column (never a per-row bound).
    VX_FILE_STAT_UNCOMPRESSED_SIZE,
}

/// Clone an owned statistics handle.
///
/// # Safety
/// `stats` must be a live, non-NULL statistics handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_file_statistics_clone(
    stats: *const vx_file_statistics,
) -> *const vx_file_statistics {
    let Ok(stats) = vx_file_statistics::try_as_ref(stats) else {
        return ptr::null();
    };
    vx_file_statistics::new(stats.clone())
}

/// Return an owned scalar for an exact statistic, or NULL if unavailable.
/// Field indices refer to top-level fields (index zero for a non-struct file).
/// Extension bounds use the storage dtype.
///
/// # Safety
/// `stats` must be live and `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_file_statistics_get(
    stats: *const vx_file_statistics,
    field: usize,
    stat: vx_file_stat,
    err: *mut *mut vx_error,
) -> *const vx_scalar {
    try_or(err, ptr::null(), || unsafe {
        file_statistic(stats, field, stat, false)
    })
}

/// Return an inclusive lower (MIN) or upper (MAX) bound, or NULL if unavailable.
/// The bound may be inexact. Other statistics return an invalid argument error.
///
/// # Safety
/// `stats` must be live and `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_file_statistics_get_bound(
    stats: *const vx_file_statistics,
    field: usize,
    stat: vx_file_stat,
    err: *mut *mut vx_error,
) -> *const vx_scalar {
    try_or(err, ptr::null(), || {
        if !matches!(
            stat,
            vx_file_stat::VX_FILE_STAT_MIN | vx_file_stat::VX_FILE_STAT_MAX
        ) {
            return Err(invalid_argument("expected MIN or MAX for a file statistic bound").into());
        }
        unsafe { file_statistic(stats, field, stat, true) }
    })
}

unsafe fn file_statistic(
    stats: *const vx_file_statistics,
    field: usize,
    stat: vx_file_stat,
    allow_inexact: bool,
) -> VortexResult<*const vx_scalar> {
    vortex_ensure!(!stats.is_null());
    let (stats, root_dtype) = vx_file_statistics::as_ref(stats);
    let path = if let Some(fields) = root_dtype.as_struct_fields_opt() {
        let name = fields
            .field_name(field)
            .ok_or_else(|| invalid_argument("invalid statistics field index"))?;
        vortex::dtype::FieldPath::from_name(name.clone())
    } else {
        vortex_ensure!(field == 0, "invalid statistics field index");
        vortex::dtype::FieldPath::root()
    };
    let Some((values, dtype)) = stats.get_by_path(&path) else {
        return Ok(ptr::null_mut());
    };
    let (stat, dtype) = match stat {
        vx_file_stat::VX_FILE_STAT_MIN => (Stat::Min, dtype.clone()),
        vx_file_stat::VX_FILE_STAT_MAX => (Stat::Max, dtype.clone()),
        vx_file_stat::VX_FILE_STAT_NULL_COUNT => (
            Stat::NullCount,
            DType::Primitive(PType::U64, Nullability::NonNullable),
        ),
        vx_file_stat::VX_FILE_STAT_UNCOMPRESSED_SIZE => (
            Stat::UncompressedSizeInBytes,
            DType::Primitive(PType::U64, Nullability::NonNullable),
        ),
        vx_file_stat::VX_FILE_STAT_NAN_COUNT => (
            Stat::NaNCount,
            DType::Primitive(PType::U64, Nullability::NonNullable),
        ),
    };
    let value = match values.to_stats_set().get(stat) {
        Exact(value) => value,
        Inexact(value) if allow_inexact => value,
        Absent | Inexact(_) => return Ok(ptr::null_mut()),
    };
    let dtype = match dtype {
        DType::Extension(ext) => ext.storage_dtype().clone(),
        other => other,
    };
    Ok(vx_scalar::new(Scalar::try_new(dtype, Some(value))?))
}

/// Options for creating a data source.
#[repr(C)]
pub struct vx_data_source_options {
    /// Required: paths to files, tables, or layout trees. Each entry may be a
    /// glob pattern like "*.vortex". Must point to an array of size
    /// "paths_len". "paths" bytes are copied.
    pub paths: *const vx_view,
    /// Number of entries in "paths".
    pub paths_len: usize,
}

#[cfg(test)]
impl Default for vx_data_source_options {
    fn default() -> Self {
        vx_data_source_options {
            paths: ptr::null(),
            paths_len: 0,
        }
    }
}

#[cfg(vortex_asan)]
unsafe extern "C" {
    pub fn __lsan_disable();
    pub fn __lsan_enable();
}

/// Parse `glob` as an object-store URL. A parse failure, a `file` scheme, or a
/// single-character scheme (a Windows drive path) is a local path.
fn object_store_url(glob: &str) -> Option<Url> {
    let url = Url::parse(glob).ok()?;
    (url.scheme().len() > 1 && url.scheme() != "file").then_some(url)
}

/// Resolve `url` through the shared [`vortex::cloud::Registry`] into the
/// store-relative path and a filesystem over the store.
fn registry_filesystem(
    url: &Url,
    session: &VortexSession,
) -> VortexResult<(String, FileSystemRef)> {
    static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::default);

    let (store, path) = REGISTRY.resolve(url)?;
    let store = Arc::new(Compat::new(store));
    let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(store, session.handle()));
    Ok((path.to_string(), fs))
}

unsafe fn data_source_new(
    session: *const vx_session,
    opts: *const vx_data_source_options,
) -> VortexResult<*const vx_data_source> {
    vortex_ensure!(!session.is_null());
    vortex_ensure!(!opts.is_null());

    let session = vx_session::as_ref(session);

    let opts = unsafe { &*opts };
    vortex_ensure!(!opts.paths.is_null());
    vortex_ensure!(opts.paths_len > 0, "empty paths");

    let paths = unsafe { slice::from_raw_parts(opts.paths, opts.paths_len) };
    let mut data_source = MultiFileDataSource::new(session.clone());
    for path in paths {
        let glob = unsafe { path.as_str() }?;
        // Object-store URLs get an explicit filesystem; anything else is a local glob.
        data_source = match object_store_url(glob) {
            Some(url) => {
                let (store_path, fs) = registry_filesystem(&url, session)?;
                data_source.with_glob(store_path, Some(fs))
            }
            None => data_source.with_glob(glob, None),
        };
    }

    let data_source = RUNTIME.block_on(async {
        // TODO(myrrc): see https://github.com/vortex-data/vortex/issues/7324
        #[cfg(vortex_asan)]
        unsafe {
            __lsan_disable();
        }
        let data_source = data_source.build_with_single_file_metadata().await;
        #[cfg(vortex_asan)]
        unsafe {
            __lsan_enable();
        }
        data_source
    })?;
    let (source, metadata) = data_source;
    let (statistics, root_layout) = match metadata {
        Some(metadata) => (metadata.statistics, Some(metadata.layout)),
        None => (None, None),
    };
    Ok(vx_data_source::new(DataSourceHandle {
        source,
        statistics,
        retained_file: None,
        root_layout,
        device_placed: false,
        device_filters: false,
    }))
}

/// Return owned footer statistics from the data source's already-open file.
/// Returns NULL without an error if absent or if the source matches multiple files.
/// Does not perform I/O.
///
/// # Safety
/// `ds` must be a live handle or NULL; `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_file_statistics(
    ds: *const vx_data_source,
    err: *mut *mut vx_error,
) -> *const vx_file_statistics {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!ds.is_null());
        Ok(vx_data_source::as_ref(ds)
            .statistics
            .clone()
            .map(|stats| {
                vx_file_statistics::new((stats, vx_data_source::as_ref(ds).source.dtype().clone()))
            })
            .unwrap_or(ptr::null_mut()))
    })
}

/// Create a data source.
/// The first matched file is opened eagerly. to read the schema. All other I/O
/// is deferred until a scan is requested.
///
/// On error, returns NULL and sets "err".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new(
    session: *const vx_session,
    options: *const vx_data_source_options,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || unsafe {
        data_source_new(session, options)
    })
}

/// Create a data source from a single in-memory Vortex file.
///
/// "buffer_len" is the length of "buffer" in bytes.
/// The bytes are borrowed, not copied: the caller must keep "buffer" alive and
/// unmodified until the data source is freed.
///
/// On error, returns NULL and sets "err".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new_buffer(
    session: *const vx_session,
    buffer: *const c_void,
    buffer_len: usize,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!buffer.is_null(), "null buffer");
        let session = vx_session::try_as_ref(session)?;
        let bytes: &'static [u8] =
            unsafe { slice::from_raw_parts(buffer.cast::<u8>(), buffer_len) };
        let buffer = ByteBuffer::from(Bytes::from_static(bytes));
        let file = session.open_options().open_buffer(buffer)?;
        let ds = MultiLayoutDataSource::new_with_first(
            file.layout_reader()?,
            Vec::new(),
            vec![Some(buffer_len as u64)],
            session,
        );

        Ok(vx_data_source::new(DataSourceHandle {
            source: ds,
            statistics: file.file_stats().cloned(),
            retained_file: None,
            root_layout: Some(Arc::clone(file.footer().layout())),
            device_placed: false,
            device_filters: false,
        }))
    })
}

/// Build a single-file data source over an already-open file, retaining it for metadata queries.
///
/// For layered FFI crates whose open path differs from the host readers here, such as
/// device-placed CUDA reads. `file_size` is the on-disk size when known. `device_placed` marks
/// sources whose data segments are device-resident; their scans reject filters and selections.
pub fn vx_data_source_from_file(
    file: vortex::file::VortexFile,
    file_size: Option<u64>,
    session: &VortexSession,
    device_placed: bool,
) -> VortexResult<*const vx_data_source> {
    data_source_from_file(file, file_size, session, device_placed, false)
}

/// Build a resident CUDA source with filter permission from the session that opened the file.
/// `encoded_filters` must be that session's integration option, independent of scan preparation.
/// Ordinary device-placed sources must use [`vx_data_source_from_file`] instead.
pub fn vx_data_source_from_resident_file(
    file: vortex::file::VortexFile,
    file_size: Option<u64>,
    session: &VortexSession,
    encoded_filters: bool,
) -> VortexResult<*const vx_data_source> {
    vortex_ensure!(file.layout_reader()?.is_resident(), External: invalid_argument("expected a resident file"));
    data_source_from_file(file, file_size, session, true, encoded_filters)
}

fn data_source_from_file(
    file: vortex::file::VortexFile,
    file_size: Option<u64>,
    session: &VortexSession,
    device_placed: bool,
    device_filters: bool,
) -> VortexResult<*const vx_data_source> {
    let ds = MultiLayoutDataSource::new_with_first(
        file.layout_reader()?,
        Vec::new(),
        vec![file_size],
        session,
    );
    Ok(vx_data_source::new(DataSourceHandle {
        source: ds,
        statistics: file.file_stats().cloned(),
        root_layout: Some(Arc::clone(file.footer().layout())),
        retained_file: Some(file),
        device_placed,
        device_filters,
    }))
}

/// Write a single-file source's natural layout split boundaries for a projection.
///
/// `fields` names the projected top-level fields (literal UTF-8 names; no dot or wildcard
/// parsing); `nfields == 0` selects every field, or the whole root when it is not a struct. The
/// result holds only boundaries that cut no block a scan of the selected fields reads: every
/// nested child and every struct validity child counts, while unselected columns are ignored.
/// Zone maps, dictionary values and list elements/offsets are not row-aligned, so each list
/// block counts as one block. Differently chunked blocks can share few boundaries (at worst
/// only the endpoints). Boundaries are sorted, unique root row offsets starting at 0 and ending
/// at the row count; adjacent pairs form the splits, and a zero-row source returns `[0]`. Writes at most `capacity` values to `out` and
/// always sets `*len` to the total, so a short buffer can be retried. `out` may be NULL when
/// `capacity` is 0. Metadata only; no data I/O. Sources matching more than one file, unknown field
/// names and non-struct roots with a nonempty field list return an error.
///
/// # Safety
/// `ds` must be live; `fields` must reference `nfields` readable views (NULL allowed when
/// `nfields` is 0); `out` must be writable for `capacity` values; `len` must be writable;
/// `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_layout_splits(
    ds: *const vx_data_source,
    fields: *const vx_view,
    nfields: usize,
    out: *mut u64,
    capacity: usize,
    len: *mut usize,
    err: *mut *mut vx_error,
) -> i32 {
    try_or(err, 1, || {
        vortex_ensure!(!ds.is_null(), External: invalid_argument("missing data source"));
        vortex_ensure!(!len.is_null(), External: invalid_argument("missing split length output"));
        vortex_ensure!(capacity == 0 || !out.is_null(), External: invalid_argument("missing split output"));
        vortex_ensure!(nfields == 0 || !fields.is_null(), External: invalid_argument("missing split fields"));
        let handle = vx_data_source::as_ref(ds);
        let layout = match (handle.source.children(), &handle.root_layout) {
            ([MultiLayoutChild::Opened { .. }], Some(layout)) => layout,
            _ => {
                vortex_bail!(External: invalid_argument("layout splits require a single-file source"))
            }
        };
        let names = if nfields == 0 {
            None
        } else {
            // SAFETY: Checked non-null; the caller guarantees `nfields` readable views.
            let fields = unsafe { slice::from_raw_parts(fields, nfields) };
            // SAFETY: The caller keeps each view's bytes readable for this call.
            let names = fields
                .iter()
                .map(|field| unsafe { field.as_str() })
                .collect::<VortexResult<Vec<_>>>()?;
            Some(names)
        };
        let boundaries = block_boundaries(layout, names.as_deref())?;
        // SAFETY: Checked non-null; the caller guarantees writable storage.
        unsafe { *len = boundaries.len() };
        let n = boundaries.len().min(capacity);
        if n > 0 {
            // SAFETY: The caller guarantees `capacity` writable values at `out`.
            unsafe { ptr::copy_nonoverlapping(boundaries.as_ptr(), out, n) };
        }
        Ok(0)
    })
}

/// Increase reference count on vx_data_source
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_clone(ptr: *const vx_data_source) -> *const vx_data_source {
    let Ok(ds) = vx_data_source::try_as_ref(ptr) else {
        return ptr::null();
    };
    vx_data_source::new(ds.clone())
}

/// Return data source's dtype
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_dtype(ds: *const vx_data_source) -> *const vx_dtype {
    let Ok(ds) = vx_data_source::try_as_ref(ds) else {
        return ptr::null();
    };
    vx_dtype::new(ds.source.dtype().clone())
}

/// Write data source's row count estimate into "row_count".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_get_row_count(
    ds: *const vx_data_source,
    row_count: *mut vx_estimate,
) {
    if row_count.is_null() {
        return;
    }
    let rc = unsafe { &mut *row_count };
    let Ok(ds) = vx_data_source::try_as_ref(ds) else {
        rc.r#type = vx_estimate_type::VX_ESTIMATE_UNKNOWN;
        return;
    };
    match ds.source.row_count() {
        Exact(rows) => {
            rc.r#type = vx_estimate_type::VX_ESTIMATE_EXACT;
            rc.estimate = rows;
        }
        Inexact(rows) => {
            rc.r#type = vx_estimate_type::VX_ESTIMATE_INEXACT;
            rc.estimate = rows;
        }
        Absent => {
            rc.r#type = vx_estimate_type::VX_ESTIMATE_UNKNOWN;
        }
    }
}

// Object store error: Generic LocalFileSystem error: Unable to convert
// URL "file:///C:%255CWindows%255CSystemTemp%255C.tmpRXzX38" to filesystem path
// https://github.com/servo/rust-url/issues/1077
#[cfg(not(windows))]
#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::fs::read;
    use std::ptr;
    use std::sync::Arc;

    use rstest::rstest;
    use vortex::aggregates::stat_aggregate_fn;
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::expr::stats::Precision;
    use vortex::expr::stats::Stat;
    use vortex::file::FileStatistics;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::file::WriteStrategyBuilder;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::layout::layouts::file_stats::AggregateStat;
    use vortex::layout::layouts::file_stats::AggregateStats;
    use vortex::scalar::Scalar;
    use vortex::scalar::ScalarValue;

    use super::vx_file_stat;
    use super::vx_file_statistics;
    use super::vx_file_statistics_free;
    use super::vx_file_statistics_get;
    use super::vx_file_statistics_get_bound;
    use crate::RUNTIME;
    use crate::data_source::vx_data_source_dtype;
    use crate::data_source::vx_data_source_free;
    use crate::data_source::vx_data_source_from_file;
    use crate::data_source::vx_data_source_get_row_count;
    use crate::data_source::vx_data_source_layout_splits;
    use crate::data_source::vx_data_source_new;
    use crate::data_source::vx_data_source_new_buffer;
    use crate::data_source::vx_data_source_options;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::scalar::vx_scalar;
    use crate::scalar::vx_scalar_free;
    use crate::scan::vx_estimate;
    use crate::scan::vx_estimate_type;
    use crate::session::vx_session_free;
    use crate::session::vx_session_new;
    use crate::string::vx_view;
    use crate::tests::SAMPLE_ROWS;
    use crate::tests::assert_error;
    use crate::tests::assert_no_error;
    use crate::tests::write_sample;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_file_statistics_absent() -> vortex::error::VortexResult<()> {
        unsafe {
            let session = vx_session_new();
            let array = PrimitiveArray::from_iter([1i32, 2, 3]);
            let mut bytes = Vec::new();
            RUNTIME.block_on(
                super::vx_session::as_ref(session)
                    .write_options()
                    .with_file_statistics(vec![])
                    .write(&mut bytes, array.into_array().to_array_stream()),
            )?;
            let file = tempfile::NamedTempFile::new()?;
            std::fs::write(file.path(), &bytes)?;
            let path = vx_view::from_str(file.path().to_str().unwrap());
            let mut error = ptr::null_mut();
            let opts = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_no_error(error);
            assert!(super::vx_data_source_file_statistics(ds, &raw mut error).is_null());
            assert_no_error(error);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_data_source_statistics_without_reopen() {
        unsafe {
            let session = vx_session_new();
            let (file, _) = write_sample(session);
            let path = vx_view::from_str(file.path().to_str().unwrap());
            let opts = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };
            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_no_error(error);
            std::fs::remove_file(file.path()).unwrap();
            let stats = super::vx_data_source_file_statistics(ds, &raw mut error);
            assert_no_error(error);
            assert!(!stats.is_null());
            vx_data_source_free(ds);
            let max =
                vx_file_statistics_get(stats, 0, vx_file_stat::VX_FILE_STAT_MAX, &raw mut error);
            assert_no_error(error);
            assert_eq!(
                u64::try_from(vx_scalar::as_ref(max)).unwrap(),
                SAMPLE_ROWS as u64 - 1
            );
            vx_scalar_free(max);
            vx_file_statistics_free(stats);
            assert!(super::vx_data_source_file_statistics(ptr::null(), &raw mut error).is_null());
            assert_error(error);
            vx_session_free(session);
        }
    }

    #[rstest]
    #[case(Precision::Absent, None)]
    #[case(Precision::Inexact(ScalarValue::from(0u64)), None)]
    #[case(Precision::Exact(ScalarValue::from(0u64)), Some(0))]
    #[case(Precision::Exact(ScalarValue::from(3u64)), Some(3))]
    fn test_file_statistics_nan_count(
        #[case] count: Precision<ScalarValue>,
        #[case] expected: Option<u64>,
    ) {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        let aggregate = AggregateStat::from_value(
            stat_aggregate_fn(Stat::NaNCount).unwrap(),
            count.map(|v| {
                Scalar::try_new(
                    DType::Primitive(PType::U64, Nullability::NonNullable),
                    Some(v),
                )
                .unwrap()
            }),
        );
        let stats = vx_file_statistics::new((
            FileStatistics::new_legacy_only(
                Arc::from([AggregateStats::new(vec![aggregate])]),
                &dtype,
            ),
            dtype,
        ));
        unsafe {
            let mut error = ptr::null_mut();
            let value = vx_file_statistics_get(
                stats,
                0,
                vx_file_stat::VX_FILE_STAT_NAN_COUNT,
                &raw mut error,
            );
            assert_no_error(error);
            if let Some(expected) = expected {
                assert!(!value.is_null());
                assert_eq!(u64::try_from(vx_scalar::as_ref(value)).unwrap(), expected);
                vx_scalar_free(value);
            } else {
                assert!(value.is_null());
            }
            vx_file_statistics_free(stats);
        }
    }

    #[test]
    fn test_file_statistics_exactness() {
        let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let min = AggregateStat::from_value(
            stat_aggregate_fn(Stat::Min).unwrap(),
            Precision::Inexact(Scalar::primitive(1i32, Nullability::Nullable)),
        );
        let max = AggregateStat::from_value(
            stat_aggregate_fn(Stat::Max).unwrap(),
            Precision::Exact(Scalar::primitive(9i32, Nullability::Nullable)),
        );
        let stats = vx_file_statistics::new((
            FileStatistics::new_legacy_only(
                Arc::from([AggregateStats::new(vec![min, max])]),
                &dtype,
            ),
            dtype,
        ));
        unsafe {
            let mut error = ptr::null_mut();
            assert!(
                vx_file_statistics_get(stats, 0, vx_file_stat::VX_FILE_STAT_MIN, &raw mut error)
                    .is_null()
            );
            assert_no_error(error);
            assert!(
                vx_file_statistics_get(
                    stats,
                    0,
                    vx_file_stat::VX_FILE_STAT_NULL_COUNT,
                    &raw mut error
                )
                .is_null()
            );
            assert_no_error(error);
            let lower = vx_file_statistics_get_bound(
                stats,
                0,
                vx_file_stat::VX_FILE_STAT_MIN,
                &raw mut error,
            );
            assert_no_error(error);
            assert_eq!(i32::try_from(vx_scalar::as_ref(lower)).unwrap(), 1);
            vx_scalar_free(lower);
            assert!(
                vx_file_statistics_get_bound(
                    stats,
                    0,
                    vx_file_stat::VX_FILE_STAT_NULL_COUNT,
                    &raw mut error
                )
                .is_null()
            );
            assert_error(error);
            let max =
                vx_file_statistics_get(stats, 0, vx_file_stat::VX_FILE_STAT_MAX, &raw mut error);
            assert_no_error(error);
            assert_eq!(i32::try_from(vx_scalar::as_ref(max)).unwrap(), 9);
            vx_scalar_free(max);
            assert!(
                vx_file_statistics_get(stats, 1, vx_file_stat::VX_FILE_STAT_MAX, &raw mut error)
                    .is_null()
            );
            assert_error(error);
            vx_file_statistics_free(stats);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_create_invalid() {
        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();

            let ds = vx_data_source_new(ptr::null_mut(), ptr::null(), &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            let ds = vx_data_source_new(session, ptr::null(), &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            let mut opts = vx_data_source_options::default();
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            let missing = vx_view::from_str("test.vortex");
            opts.paths = &raw const missing;
            opts.paths_len = 1;
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            let missing_glob = vx_view::from_str("definitely-missing-dir/*.vortex");
            opts.paths = &raw const missing_glob;
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_object_store_url_routing() {
        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();

            // A URL scheme must route through the object-store registry, not
            // the local filesystem. The Azure builder deterministically
            // fails without configuration, and that failure can only arise
            // on the registry path.
            let url = vx_view::from_str("az://account/container/missing.vortex");
            let opts = vx_data_source_options {
                paths: &raw const url,
                paths_len: 1,
            };
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert!(ds.is_null());
            assert!(!error.is_null());
            let message = crate::error::vx_error_message(error).as_str().unwrap();
            // Local-path handling would report an unmatched glob pattern;
            // the registry path fails earlier, in the store builder.
            assert!(
                !message.contains("glob"),
                "URL was resolved as a local path: {message}"
            );
            assert_error(error);

            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_row_count() {
        unsafe {
            let session = vx_session_new();
            let (sample, struct_array) = write_sample(session);

            let path = vx_view::from_str(sample.path().to_str().unwrap());
            let opts = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_no_error(error);
            assert!(!ds.is_null());

            let ffi_dtype = vx_data_source_dtype(ds);
            let dtype = vx_dtype::as_ref(ffi_dtype);
            assert_eq!(dtype, struct_array.dtype());

            let mut row_count = vx_estimate::default();
            vx_data_source_get_row_count(ds, &raw mut row_count);
            assert_eq!(row_count.r#type, vx_estimate_type::VX_ESTIMATE_EXACT);
            assert_eq!(row_count.estimate, SAMPLE_ROWS as u64);

            vx_dtype_free(ffi_dtype);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_many_paths() {
        let dir = tempfile::tempdir().unwrap();

        unsafe {
            let session = vx_session_new();
            let (sample, _) = write_sample(session);

            let comma_path = dir.path().join("with,comma.vortex");
            std::fs::copy(sample.path(), &comma_path).unwrap();

            let paths = [
                vx_view::from_str(sample.path().to_str().unwrap()),
                vx_view::from_str(comma_path.to_str().unwrap()),
            ];
            let opts = vx_data_source_options {
                paths: paths.as_ptr(),
                paths_len: paths.len(),
            };

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_no_error(error);
            assert!(!ds.is_null());

            let mut row_count = vx_estimate::default();
            vx_data_source_get_row_count(ds, &raw mut row_count);
            assert_eq!(row_count.estimate, 2 * SAMPLE_ROWS as u64);
            assert!(super::vx_data_source_file_statistics(ds, &raw mut error).is_null());
            assert_no_error(error);

            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_buffer() {
        unsafe {
            let session = vx_session_new();
            let (sample, struct_array) = write_sample(session);

            let mut error = ptr::null_mut();
            let ds = vx_data_source_new_buffer(session, ptr::null(), 0, &raw mut error);
            assert_error(error);
            assert!(ds.is_null());

            let file = read(sample).unwrap();
            let ds = vx_data_source_new_buffer(
                session,
                file.as_ptr() as *const c_void,
                file.len(),
                &raw mut error,
            );
            assert_no_error(error);
            assert!(!ds.is_null());

            let stats = super::vx_data_source_file_statistics(ds, &raw mut error);
            assert_no_error(error);
            assert!(!stats.is_null());
            vx_file_statistics_free(stats);
            let ffi_dtype = vx_data_source_dtype(ds);
            let dtype = vx_dtype::as_ref(ffi_dtype);
            assert_eq!(dtype, struct_array.dtype());

            let mut row_count = vx_estimate::default();
            vx_data_source_get_row_count(ds, &raw mut row_count);
            assert_eq!(row_count.r#type, vx_estimate_type::VX_ESTIMATE_EXACT);
            assert_eq!(row_count.estimate, SAMPLE_ROWS as u64);

            vx_dtype_free(ffi_dtype);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
    }
    #[test]
    fn test_layout_splits() -> vortex::error::VortexResult<()> {
        const ROWS: u64 = 10_000;
        unsafe {
            let session = vx_session_new();
            let vortex_session = crate::session::vx_session::as_ref(session);
            let input = StructArray::from_fields(&[
                ("a", PrimitiveArray::from_iter(0..ROWS as i64).into_array()),
                ("b", PrimitiveArray::from_iter(0..ROWS as i64).into_array()),
                ("c", PrimitiveArray::from_iter(0..ROWS as i64).into_array()),
            ])?
            .into_array();
            // Column b is chunked at half of column a's block size; column c is misaligned.
            let blocks = |rows: usize| {
                WriteStrategyBuilder::from_session(vortex_session)
                    .with_row_block_size(rows)
                    .with_data_block_target_bytes(None)
                    .build()
            };
            let strategy = WriteStrategyBuilder::from_session(vortex_session)
                .with_row_block_size(4096)
                .with_data_block_target_bytes(None)
                .with_field_writer(vortex::dtype::FieldPath::from_name("b"), blocks(2048))
                .with_field_writer(vortex::dtype::FieldPath::from_name("c"), blocks(1000))
                .build();
            let mut bytes = ByteBufferMut::empty();
            RUNTIME.block_on(
                vortex_session
                    .write_options()
                    .with_strategy(strategy)
                    .write(&mut bytes, input.to_array_stream()),
            )?;
            let bytes = bytes.freeze();
            let size = bytes.len() as u64;
            let file = vortex_session.open_options().open_buffer(bytes)?;
            let ds = vx_data_source_from_file(file, Some(size), vortex_session, false)?;

            let mut error = ptr::null_mut();
            let mut len = 0usize;
            assert_eq!(
                vx_data_source_layout_splits(
                    ds,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &raw mut len,
                    &raw mut error
                ),
                0
            );
            assert_no_error(error);
            // All fields share only the endpoints: c's 1000-row blocks never align with a's.
            assert_eq!(len, 2);
            let multiples = |step: usize| (0..ROWS).step_by(step).chain([ROWS]);
            // Projected fields yield the boundaries common to every one of them.
            let split = |ds: *const crate::data_source::vx_data_source,
                         names: &[&str]|
             -> vortex::error::VortexResult<Vec<u64>> {
                let views: Vec<vx_view> =
                    names.iter().map(|name| vx_view::from_str(name)).collect();
                let mut error = ptr::null_mut();
                let mut len = 0usize;
                vx_data_source_layout_splits(
                    ds,
                    views.as_ptr(),
                    views.len(),
                    ptr::null_mut(),
                    0,
                    &raw mut len,
                    &raw mut error,
                );
                if !error.is_null() {
                    crate::error::vx_error_free(error);
                    vortex::error::vortex_bail!("layout splits failed");
                }
                let mut out = vec![0u64; len];
                vx_data_source_layout_splits(
                    ds,
                    views.as_ptr(),
                    views.len(),
                    out.as_mut_ptr(),
                    out.len(),
                    &raw mut len,
                    &raw mut error,
                );
                assert_no_error(error);
                Ok(out)
            };
            assert_eq!(split(ds, &["a"])?, multiples(4096).collect::<Vec<_>>());
            assert_eq!(split(ds, &["b"])?, multiples(2048).collect::<Vec<_>>());
            assert_eq!(split(ds, &["c"])?, multiples(1000).collect::<Vec<_>>());
            assert_eq!(split(ds, &["a", "b"])?, multiples(4096).collect::<Vec<_>>());
            assert_eq!(split(ds, &["b", "b"])?, multiples(2048).collect::<Vec<_>>());
            assert_eq!(split(ds, &["a", "c"])?, vec![0, ROWS]);
            assert_eq!(split(ds, &[])?, vec![0, ROWS]);
            // A short buffer receives a prefix and still reports the full length.
            let mut out = [u64::MAX; 2];
            let view = vx_view::from_str("b");
            assert_eq!(
                vx_data_source_layout_splits(
                    ds,
                    &raw const view,
                    1,
                    out.as_mut_ptr(),
                    out.len(),
                    &raw mut len,
                    &raw mut error
                ),
                0
            );
            assert_no_error(error);
            assert_eq!(len, multiples(2048).count());
            assert_eq!(out, [0, 2048]);
            assert!(split(ds, &["missing"]).is_err());
            // Names are literal: no dot-path parsing and no case folding.
            assert!(split(ds, &["a.b"]).is_err());
            assert!(split(ds, &["A"]).is_err());
            vx_data_source_free(ds);

            // Literal dotted and non-ASCII names resolve; a zero-row source has one boundary.
            let input = StructArray::from_fields(&[
                ("x.y", PrimitiveArray::from_iter(0..0i64).into_array()),
                ("größe", PrimitiveArray::from_iter(0..0i64).into_array()),
            ])?
            .into_array();
            let mut bytes = ByteBufferMut::empty();
            RUNTIME.block_on(
                vortex_session
                    .write_options()
                    .write(&mut bytes, input.to_array_stream()),
            )?;
            let bytes = bytes.freeze();
            let size = bytes.len() as u64;
            let file = vortex_session.open_options().open_buffer(bytes)?;
            let ds = vx_data_source_from_file(file, Some(size), vortex_session, false)?;
            assert_eq!(split(ds, &[])?, vec![0]);
            assert_eq!(split(ds, &["x.y", "größe"])?, vec![0]);
            assert!(split(ds, &["x"]).is_err());
            vx_data_source_free(ds);

            // A non-struct root splits as a whole and rejects field names.
            let input = PrimitiveArray::from_iter(0..ROWS as i64).into_array();
            let mut bytes = ByteBufferMut::empty();
            RUNTIME.block_on(
                vortex_session
                    .write_options()
                    .with_strategy(blocks(4096))
                    .write(&mut bytes, input.to_array_stream()),
            )?;
            let bytes = bytes.freeze();
            let size = bytes.len() as u64;
            let file = vortex_session.open_options().open_buffer(bytes)?;
            let ds = vx_data_source_from_file(file, Some(size), vortex_session, false)?;
            assert_eq!(split(ds, &[])?, multiples(4096).collect::<Vec<_>>());
            assert!(split(ds, &["a"]).is_err());
            vx_data_source_free(ds);

            // Single-file buffer sources expose splits too; multi-file sources do not.
            let (sample, _) = write_sample(session);
            let file = read(sample.path())?;
            let ds = vx_data_source_new_buffer(
                session,
                file.as_ptr() as *const c_void,
                file.len(),
                &raw mut error,
            );
            assert_no_error(error);
            assert_eq!(
                vx_data_source_layout_splits(
                    ds,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &raw mut len,
                    &raw mut error
                ),
                0
            );
            assert_no_error(error);
            assert!(len >= 2);
            vx_data_source_free(ds);

            let dir = tempfile::tempdir()?;
            let copy = dir.path().join("copy.vortex");
            std::fs::copy(sample.path(), &copy)?;
            let paths = [
                vx_view::from_str(sample.path().to_str().unwrap()),
                vx_view::from_str(copy.to_str().unwrap()),
            ];
            let opts = vx_data_source_options {
                paths: paths.as_ptr(),
                paths_len: paths.len(),
            };
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert_no_error(error);
            assert_eq!(
                vx_data_source_layout_splits(
                    ds,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &raw mut len,
                    &raw mut error
                ),
                1
            );
            assert_error(error);
            vx_data_source_free(ds);
            vx_session_free(session);
        }
        Ok(())
    }
}
