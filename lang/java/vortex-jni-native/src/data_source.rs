// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JNI bindings for [`vortex::scan::DataSource`] (see the equivalent types in
//! `vortex-ffi/src/data_source.rs`).
//!
//! Globs are parsed with [`parse_uri_or_path`], so full URLs (`s3://...`, `file:///...`)
//! and bare file paths are both accepted. Filesystems are cached per base URL so repeated
//! globs against the same bucket share a single client.

use std::ptr;
use std::sync::Arc;

use arrow_array::ffi::FFI_ArrowSchema;
use jni::EnvUnowned;
use jni::objects::JClass;
use jni::objects::JLongArray;
use jni::objects::JObject;
use jni::objects::JObjectArray;
use jni::objects::JString;
use jni::sys::jint;
use jni::sys::jlong;
use url::Url;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::expr::stats::Precision;
use vortex::file::FieldIds;
use vortex::file::multi::MultiFileDataSource;
use vortex::file::multi::parse_uri_or_path;
use vortex::io::filesystem::FileSystemRef;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::scan::DataSourceRef;
use vortex_arrow::ArrowSessionExt;

use crate::RUNTIME;
use crate::errors::is_invalid_handle;
use crate::errors::try_or_throw;
use crate::file::extract_properties;
use crate::io::JavaFileSystem;
use crate::io::read_coalesce_config;
use crate::object_store::object_store_fs;
use crate::session::session_ref;

/// Wraps an `Arc<dyn DataSource>` behind a single pointer.
pub(crate) struct NativeDataSource {
    inner: DataSourceRef,
    field_ids: Result<Option<Arc<FieldIds>>, Arc<str>>,
    is_single_file: bool,
}

impl NativeDataSource {
    fn into_raw(self: Box<Self>) -> jlong {
        Box::into_raw(self) as jlong
    }

    /// SAFETY: pointer must have been returned from [`Self::into_raw`] (or `0`/`-1`, which are
    /// rejected with an error).
    pub(crate) unsafe fn from_ptr<'a>(ptr: jlong) -> VortexResult<&'a Self> {
        vortex_ensure!(!is_invalid_handle(ptr), "invalid data source pointer");
        Ok(unsafe { &*(ptr as *const Self) })
    }

    pub(crate) fn inner(&self) -> &DataSourceRef {
        &self.inner
    }

    /// Field IDs verified across the entire data source.
    ///
    /// Multi-file sources open later files lazily without validating their field IDs, so scans
    /// only attach field IDs when the source consists of a single file.
    pub(crate) fn scan_field_ids(&self) -> Option<Arc<FieldIds>> {
        self.is_single_file
            .then(|| {
                self.field_ids
                    .as_ref()
                    .ok()
                    .and_then(|ids| ids.as_ref().map(Arc::clone))
            })
            .flatten()
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_open(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    uris: JObjectArray,
    options: JObject,
) -> jlong {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let properties = extract_properties(env, &options)?;

        let mut glob_strings = Vec::new();
        let uri_count = uris.len(env)?;
        for idx in 0..uri_count {
            let uri = uris.get_element(env, idx)?;
            let uri = env.cast_local::<JString>(uri)?;
            let uri: String = uri.try_to_string(env)?;
            let uri = uri.trim();
            if !uri.is_empty() {
                glob_strings.push(uri.to_owned());
            }
        }
        if glob_strings.is_empty() {
            return Err(vortex_err!("no paths provided").into());
        }

        let glob_urls: Vec<Url> = glob_strings
            .iter()
            .map(|g| parse_uri_or_path(g.as_str()))
            .collect::<VortexResult<_>>()?;

        // Glob by the path the resolver reports — only it knows how deep each store is mounted.
        let mut builder = MultiFileDataSource::new(session.clone());
        for glob_url in &glob_urls {
            let (fs, glob) = object_store_fs(glob_url, &properties, session.handle())?;
            builder = builder.with_glob(glob, Some(fs));
        }

        let (inner, field_ids) = RUNTIME.block_on(builder.build_with_field_ids())?;
        let is_single_file = inner.children().len() == 1;
        let field_ids = field_ids
            .map(|ids| ids.map(Arc::new))
            .map_err(|err| Arc::from(err.to_string()));
        let inner: DataSourceRef = Arc::new(inner);
        Ok(Box::new(NativeDataSource {
            inner,
            field_ids,
            is_single_file,
        })
        .into_raw())
    })
}

/// Open a data source over caller-provided `dev.vortex.io.NativeReadable` objects.
///
/// Unlike [`Java_dev_vortex_jni_NativeDataSource_open`], no storage client is created
/// on the native side: every read is an upcall into the corresponding Java object.
/// `paths` are opaque identifiers (typically the original file locations) used for
/// debugging and deduplication, `lengths` are the known file sizes in bytes.
/// `read_concurrency` caps in-flight `readFully` upcalls across *all* files of the
/// data source; values `<= 0` select the library default.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_openFiles(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    readables: JObjectArray,
    paths: JObjectArray,
    lengths: JLongArray,
    read_concurrency: jint,
) -> jlong {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;

        let count = readables.len(env)?;
        if count == 0 {
            throw_runtime!("no readables provided");
        }
        if paths.len(env)? != count || lengths.len(env)? != count {
            throw_runtime!("readables, paths, and lengths must have equal length");
        }

        let mut sizes = vec![0 as jlong; count];
        lengths.get_region(env, 0, &mut sizes)?;

        let vm = env.get_java_vm()?;
        let concurrency = usize::try_from(read_concurrency).ok().filter(|c| *c > 0);
        let mut fs = JavaFileSystem::new(vm, session.handle(), concurrency);
        let mut ordered_paths = Vec::with_capacity(count);
        for idx in 0..count {
            let path_obj = paths.get_element(env, idx)?;
            let path: String = env.cast_local::<JString>(path_obj)?.try_to_string(env)?;
            if path.contains(['*', '?', '[']) {
                throw_runtime!("path '{path}' contains glob characters, which are unsupported");
            }
            let size = u64::try_from(sizes[idx])
                .map_err(|_| vortex_err!("negative length for path '{path}'"))?;

            let readable = readables.get_element(env, idx)?;
            if readable.is_null() {
                throw_runtime!("null readable for path '{path}'");
            }
            let coalesce_config = read_coalesce_config(env, &readable)?;
            let readable = Arc::new(env.new_global_ref(&readable)?);

            // `MultiFileDataSource::with_glob` strips leading slashes (object-store paths
            // are bucket-relative), so key the registry by the same normalized form.
            let key = path.trim_start_matches('/').to_string();
            fs.insert(key.clone(), readable, size, coalesce_config)?;
            ordered_paths.push(key);
        }

        let fs: FileSystemRef = Arc::new(fs);
        let mut builder = MultiFileDataSource::new(session.clone());
        for path in ordered_paths {
            builder = builder.with_glob(path, Some(Arc::clone(&fs)));
        }

        let (inner, field_ids) = RUNTIME.block_on(builder.build_with_field_ids())?;
        let is_single_file = inner.children().len() == 1;
        let field_ids = field_ids
            .map(|ids| ids.map(Arc::new))
            .map_err(|err| Arc::from(err.to_string()));
        let inner: DataSourceRef = Arc::new(inner);
        Ok(Box::new(NativeDataSource {
            inner,
            field_ids,
            is_single_file,
        })
        .into_raw())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_free(
    _env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    if is_invalid_handle(pointer) {
        return;
    }
    drop(unsafe { Box::from_raw(pointer as *mut NativeDataSource) });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_validateFieldIds(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    try_or_throw(&mut env, |_| {
        let ds = unsafe { NativeDataSource::from_ptr(pointer) }?;
        if let Err(err) = &ds.field_ids {
            return Err(vortex_err!("{err}").into());
        }
        Ok(())
    });
}

/// Export the Arrow schema with any successfully decoded field IDs.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_arrowSchema(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    pointer: jlong,
    schema_addr: jlong,
) {
    try_or_throw(&mut env, |_| {
        if schema_addr == 0 {
            throw_runtime!("null arrow schema address");
        }
        let session = unsafe { session_ref(session_ptr) }?;
        let ds = unsafe { NativeDataSource::from_ptr(pointer) }?;
        let mut arrow_schema = session.arrow().to_arrow_schema(ds.inner.dtype())?;
        if let Ok(Some(field_ids)) = &ds.field_ids {
            arrow_schema = field_ids.apply_to_arrow_schema(&arrow_schema)?;
        }
        let ffi_schema = FFI_ArrowSchema::try_from(&arrow_schema)?;
        unsafe {
            ptr::write(schema_addr as *mut FFI_ArrowSchema, ffi_schema);
        }
        Ok(())
    });
}

/// Write the row count into the two-slot jlong pair `out`:
/// `out[0]` receives the row count (0 when unknown), `out[1]` the cardinality (0=unknown, 1=estimate, 2=exact).
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_rowCount(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    out: JLongArray,
) {
    try_or_throw(&mut env, |env| {
        let ds = unsafe { NativeDataSource::from_ptr(pointer) }?;
        let (rows, cardinality) = match ds.inner.row_count() {
            Precision::Exact(r) => (r as jlong, 2),
            Precision::Inexact(r) => (r as jlong, 1),
            Precision::Absent => (0, 0),
        };
        out.set_region(env, 0, &[rows, cardinality])?;
        Ok(())
    });
}

/// Write the byte size into the two-slot jlong pair `out`:
/// `out[0]` receives the size in bytes (0 when unknown), `out[1]` the precision (0=unknown, 1=estimate, 2=exact).
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeDataSource_byteSize(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    out: JLongArray,
) {
    try_or_throw(&mut env, |env| {
        let ds = unsafe { NativeDataSource::from_ptr(pointer) }?;
        let (bytes, precision) = match ds.inner.byte_size() {
            Precision::Exact(b) => (b as jlong, 2),
            Precision::Inexact(b) => (b as jlong, 1),
            Precision::Absent => (0, 0),
        };
        out.set_region(env, 0, &[bytes, precision])?;
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::NativeDataSource;

    #[test]
    fn test_data_source_from_ptr_rejects_invalid_sentinel_pointers() {
        assert!(unsafe { NativeDataSource::from_ptr(0) }.is_err());
        assert!(unsafe { NativeDataSource::from_ptr(-1) }.is_err());
    }
}
