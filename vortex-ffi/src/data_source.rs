// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::expr::stats::Precision::Absent;
use vortex::expr::stats::Precision::Exact;
use vortex::expr::stats::Precision::Inexact;
use vortex::file::FieldIds;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::multi::MultiFileDataSource;
use vortex::io::compat::Compat;
use vortex::io::filesystem::FileSystemRef;
use vortex::io::object_store::ObjectStoreFileSystem;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::scan::multi::MultiLayoutDataSource;
use vortex::scan::DataSource;
use vortex::session::VortexSession;

use crate::RUNTIME;
use crate::box_wrapper;
use crate::dtype::vx_dtype;
use crate::error::try_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::scan::vx_estimate;
use crate::scan::vx_estimate_type;
use crate::session::vx_session;
use crate::string::vx_view;

#[derive(Clone)]
pub(crate) struct DataSourceWithFieldIds {
    pub(crate) inner: MultiLayoutDataSource,
    pub(crate) field_ids: Result<Option<Arc<FieldIds>>, Arc<str>>,
}

fn cache_field_ids(
    result: VortexResult<Option<FieldIds>>,
) -> Result<Option<Arc<FieldIds>>, Arc<str>> {
    result
        .map(|ids| ids.map(Arc::new))
        .map_err(|err| Arc::from(err.to_string()))
}

// MultiLayoutDataSource's fields are Arc'd inside
box_wrapper!(
    /// A reference to one or more possibly remote paths.
    ///
    /// Creating vx_data_source opens the first matched path to read the schema.
    /// All other I/O is deferred until a scan is requested. Multiple vx_scan's
    /// may be requested from a single vx_data_source.
    ///
    /// Copying a vx_data_source via vx_data_source_clone is a cheap operation.
    DataSourceWithFieldIds,
    vx_data_source
);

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

    let (inner, field_ids) = RUNTIME.block_on(data_source.build_with_field_ids())?;
    Ok(vx_data_source::new(DataSourceWithFieldIds {
        inner,
        field_ids: cache_field_ids(field_ids),
    }))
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
        let field_ids = cache_field_ids(RUNTIME.block_on(file.field_ids()));
        let ds = MultiLayoutDataSource::new_with_first(
            file.layout_reader()?,
            Vec::new(),
            vec![Some(buffer_len as u64)],
            session,
        );

        Ok(vx_data_source::new(DataSourceWithFieldIds {
            inner: ds,
            field_ids,
        }))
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
    vx_dtype::new(ds.inner.dtype().clone())
}

/// Returns true if the data source's first discovered file carries a standardized
/// `vortex:field_ids` segment (including if its encoding is newer than this reader supports).
///
/// Only the first discovered file is inspected; later files in multi-file data sources are not
/// validated. Callers requiring cross-file consistency must open and validate each file separately.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_has_field_ids(ds: *const vx_data_source) -> bool {
    let Ok(ds) = vx_data_source::try_as_ref(ds) else {
        return false;
    };
    !matches!(ds.field_ids, Ok(None))
}

/// Returns the number of pre-order field ID slots carried by the data source's first discovered
/// file, or 0 if absent.
///
/// Only the first discovered file is inspected; later files in multi-file data sources are not
/// validated. Callers requiring cross-file consistency must open and validate each file separately.
///
/// If the first file carries a `vortex:field_ids` segment with an unsupported future encoding or
/// invalid payload, returns 0 and sets `error_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_field_ids_len(
    ds: *const vx_data_source,
    error_out: *mut *mut vx_error,
) -> usize {
    try_or_default(error_out, || {
        let ds = vx_data_source::try_as_ref(ds)?;
        let ids = ds.field_ids.as_ref().map_err(|msg| vortex_err!("{msg}"))?;
        Ok(ids.as_ref().map_or(0, |ids| ids.len()))
    })
}

/// Copies the pre-order field IDs from the data source's first discovered file into
/// caller-provided buffers.
///
/// Only the first discovered file is inspected; later files in multi-file data sources are not
/// validated. Callers requiring cross-file consistency must open and validate each file separately.
///
/// `len` must equal `vx_data_source_field_ids_len(ds, error_out)`. When `len > 0`, `ids_out` must
/// point to a buffer of `len` `int32_t` values (absent slots receive `0`). When `validity_out` is
/// non-NULL and `len > 0`, it must point to `ceil(len / 8)` bytes, which receive an LSB-first
/// validity bitmask where bit `i` is 1 iff slot `i` has a field ID (trailing padding bits are 0).
///
/// Returns `false` if the first file has no field IDs (without setting `error_out`), or returns
/// `false` and sets `error_out` if `ds` is NULL, `len` does not match, `ids_out` is NULL when
/// `len > 0`, or the first file's `vortex:field_ids` segment uses an unsupported future encoding.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_get_field_ids(
    ds: *const vx_data_source,
    ids_out: *mut i32,
    validity_out: *mut u8,
    len: usize,
    error_out: *mut *mut vx_error,
) -> bool {
    try_or(error_out, false, || {
        let ds = vx_data_source::try_as_ref(ds)?;
        let Some(field_ids) = ds
            .field_ids
            .as_ref()
            .map_err(|msg| vortex_err!("{msg}"))?
            .as_deref()
        else {
            return Ok(false);
        };
        vortex_ensure!(
            len == field_ids.len(),
            "field_ids buffer length ({len}) does not match expected slot count ({})",
            field_ids.len()
        );
        if len == 0 {
            return Ok(true);
        }
        vortex_ensure!(!ids_out.is_null(), "null ids_out with non-zero length");

        // The caller supplies writable storage, which need not be initialized yet.
        for (byte, slots) in field_ids.slots().chunks(8).enumerate() {
            let mut bits = 0u8;
            for (bit, slot) in slots.iter().enumerate() {
                let value = match slot {
                    Some(id) => {
                        bits |= 1 << bit;
                        id.as_i32()
                    }
                    None => 0,
                };
                // SAFETY: The slot index is below the checked output length.
                unsafe { ids_out.add(byte * 8 + bit).write(value) };
            }
            if !validity_out.is_null() {
                // SAFETY: The caller provides one byte for every group of up to eight slots.
                unsafe { validity_out.add(byte).write(bits) };
            }
        }
        Ok(true)
    })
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
    match ds.inner.row_count() {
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

    use crate::data_source::vx_data_source_dtype;
    use crate::data_source::vx_data_source_free;
    use crate::data_source::vx_data_source_get_row_count;
    use crate::data_source::vx_data_source_new;
    use crate::data_source::vx_data_source_new_buffer;
    use crate::data_source::vx_data_source_options;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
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
}
