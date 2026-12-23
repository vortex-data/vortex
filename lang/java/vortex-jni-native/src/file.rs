// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Small utility JNI entry points for listing, deleting, and reading the user-defined
//! metadata and column statistics of Vortex files.

use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::join_all;
use jni::EnvUnowned;
use jni::objects::JByteArray;
use jni::objects::JClass;
use jni::objects::JLongArray;
use jni::objects::JMap;
use jni::objects::JObject;
use jni::objects::JObjectArray;
use jni::objects::JString;
use jni::sys::jlong;
use jni::sys::jlongArray;
use jni::sys::jobject;
use vortex::buffer::ByteBuffer;
use vortex::dtype::FieldMask;
use vortex::dtype::FieldPath;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::VortexFile;
use vortex::file::multi::open_cached;
use vortex::file::multi::parse_uri_or_path;
use vortex::file::multi::read_cached_footer;
use vortex::io::VortexReadAt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::Handle;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use vortex::utils::aliases::hash_map::HashMap;

use crate::RUNTIME;
use crate::errors::JNIError;
use crate::errors::try_or_throw;
use crate::io::java_readable;
use crate::io::read_coalesce_config;
use crate::object_store::object_store_fs;
use crate::session::session_ref;
use crate::statistics::MergedFileStatistics;
use crate::statistics::column_statistics_to_java;
use crate::statistics::read_column_statistics;

/// Extract a Java `Map<String, String>` into a Rust [`HashMap`].
pub(crate) fn extract_properties(
    env: &mut jni::Env,
    options: &JObject,
) -> Result<HashMap<String, String>, crate::errors::JNIError> {
    let mut properties = HashMap::new();
    if !options.is_null() {
        let options_ref = env.new_local_ref(options)?;
        let opts = env.cast_local::<JMap>(options_ref)?;
        let mut iterator = opts.iter(env)?;
        while let Some(entry) = iterator.next(env)? {
            let key_obj = entry.key(env)?;
            let val_obj = entry.value(env)?;
            let key_str = env.cast_local::<JString>(key_obj)?;
            let val_str = env.cast_local::<JString>(val_obj)?;
            properties.insert(key_str.try_to_string(env)?, val_str.try_to_string(env)?);
        }
    }
    Ok(properties)
}

/// Extract a Java `Map<String, byte[]>` of user-defined metadata segments.
///
/// Values are opaque bytes, so they are copied out of the Java arrays rather than
/// interpreted. A null map yields an empty set of segments.
pub(crate) fn extract_metadata(
    env: &mut jni::Env,
    metadata: &JObject,
) -> Result<HashMap<String, ByteBuffer>, crate::errors::JNIError> {
    let mut segments = HashMap::new();
    if metadata.is_null() {
        return Ok(segments);
    }

    let metadata_ref = env.new_local_ref(metadata)?;
    let map = env.cast_local::<JMap>(metadata_ref)?;
    let mut iterator = map.iter(env)?;
    while let Some(entry) = iterator.next(env)? {
        let key_obj = entry.key(env)?;
        let val_obj = entry.value(env)?;
        let key_str = env.cast_local::<JString>(key_obj)?;
        let key = key_str.try_to_string(env)?;
        if val_obj.is_null() {
            return Err(vortex_err!("null metadata value for key '{key}'").into());
        }
        let bytes = env.cast_local::<JByteArray>(val_obj)?;
        segments.insert(key, ByteBuffer::from(env.convert_byte_array(&bytes)?));
        // Each entry costs three local refs, so release them as we go rather than relying on
        // the frame's guaranteed capacity.
        env.delete_local_ref(bytes);
        env.delete_local_ref(key_str);
        env.delete_local_ref(entry);
    }

    Ok(segments)
}

/// Build a `java.util.HashMap<String, byte[]>` from user-defined metadata segments.
fn metadata_to_java(
    env: &mut jni::Env,
    segments: Vec<(String, ByteBuffer)>,
) -> Result<jobject, crate::errors::JNIError> {
    let map = env.new_object(
        jni::jni_str!("java/util/HashMap"),
        jni::jni_sig!("()V"),
        &[],
    )?;
    let raw = map.as_raw();
    let map = env.cast_local::<JMap>(map)?;
    for (key, value) in segments {
        let key = env.new_string(key)?;
        let value = env.byte_array_from_slice(value.as_slice())?;
        // A file may hold several segments and each entry costs two local refs, so release
        // them as we go rather than relying on the frame's guaranteed capacity.
        if let Some(previous) = map.put(env, key.as_ref(), value.as_ref())? {
            env.delete_local_ref(previous);
        }
        env.delete_local_ref(value);
        env.delete_local_ref(key);
    }

    Ok(raw)
}

struct FileSource {
    reader: Arc<dyn VortexReadAt>,
    size: Option<u64>,
}

impl FileSource {
    fn open(self, session: &VortexSession, include_metadata: bool) -> VortexResult<VortexFile> {
        RUNTIME.block_on(open_cached(
            session,
            None,
            self.reader,
            self.size,
            &|options| options.with_include_metadata(include_metadata),
        ))
    }

    fn statistics(self, env: &mut jni::Env, session: &VortexSession) -> Result<jobject, JNIError> {
        let footer = RUNTIME.block_on(read_cached_footer(session, None, self.reader, self.size))?;
        let statistics = read_column_statistics(&footer)?;
        Ok(column_statistics_to_java(env, &footer, statistics)?.into_raw())
    }
}

/// Collect the user-defined metadata segments of an opened Vortex file.
fn metadata_segments(file: &VortexFile) -> Vec<(String, ByteBuffer)> {
    file.metadata_segments()
        .map(|(key, value)| (key.to_string(), value.clone()))
        .collect()
}

fn uri_source(
    session: &VortexSession,
    uri: &str,
    properties: &HashMap<String, String>,
) -> Result<FileSource, JNIError> {
    let url = parse_uri_or_path(uri)?;
    let (fs, path) = object_store_fs(&url, properties, session.handle())?;
    Ok(FileSource {
        reader: RUNTIME.block_on(fs.open_read(&path))?,
        size: None,
    })
}

fn readable_source(
    env: &mut jni::Env,
    session: &VortexSession,
    readable: &JObject,
    name: &JString,
    length: jlong,
) -> Result<FileSource, JNIError> {
    if readable.is_null() {
        throw_runtime!("null readable");
    }
    let name: String = name.try_to_string(env)?;
    if name.is_empty() {
        throw_runtime!("readable name must not be empty");
    }
    let length =
        u64::try_from(length).map_err(|_| vortex_err!("negative readable length: {length}"))?;

    let vm = env.get_java_vm()?;
    let coalesce_config = read_coalesce_config(env, readable)?;
    let readable = Arc::new(env.new_global_ref(readable)?);
    Ok(FileSource {
        reader: java_readable(vm, &name, readable, length, coalesce_config, session.handle()),
        size: Some(length),
    })
}

/// Read the user-defined metadata segments of the Vortex file at `uri`.
///
/// Returns a `java.util.HashMap<String, byte[]>`, empty when the file carries no metadata.
/// Metadata lives in its own segments, so this may issue a read beyond the file tail.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readMetadata(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    uri: JString,
    options: JObject,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let uri = uri.try_to_string(env)?;
        let properties = extract_properties(env, &options)?;
        let file = uri_source(session, &uri, &properties)?.open(session, true)?;
        metadata_to_java(env, metadata_segments(&file))
    })
}

/// Read the user-defined metadata segments of a Vortex file through a caller-provided
/// `dev.vortex.io.NativeReadable`, so no native storage client is created.
///
/// `name` is the readable's `name()`, which the interface requires to be stable and unique; it
/// keys the file in the session footer cache, as it does for the scan path.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readMetadataFromReadable(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    readable: JObject,
    name: JString,
    length: jlong,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let file = readable_source(env, session, &readable, &name, length)?.open(session, true)?;
        metadata_to_java(env, metadata_segments(&file))
    })
}

/// Read the per-column statistics of the Vortex file at `uri`.
///
/// Returns a `dev.vortex.api.VortexColumnStatistics[]` in schema order. The statistics come
/// from the file footer, so no column data is read.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readStatistics(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    uri: JString,
    options: JObject,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let uri = uri.try_to_string(env)?;
        let properties = extract_properties(env, &options)?;
        uri_source(session, &uri, &properties)?.statistics(env, session)
    })
}

/// Read the per-column statistics of a Vortex file through a caller-provided
/// `dev.vortex.io.NativeReadable`, so no native storage client is created.
///
/// See [`Java_dev_vortex_jni_NativeFiles_readStatistics`] for the return value.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readStatisticsFromReadable(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    readable: JObject,
    name: JString,
    length: jlong,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        readable_source(env, session, &readable, &name, length)?.statistics(env, session)
    })
}

/// Bound both the live footers and the global JNI references to caller-owned readables.
/// Finish each batch before returning an error so the caller can close its readers.
fn merge_file_statistics(
    session: &VortexSession,
    count: usize,
    mut prepare: impl FnMut(usize) -> Result<FileSource, JNIError>,
) -> Result<MergedFileStatistics, JNIError> {
    const BATCH_SIZE: usize = 16;
    let mut merged = MergedFileStatistics::default();
    for start in (0..count).step_by(BATCH_SIZE) {
        // Share the read but count each occurrence in input order.
        let mut reads = HashMap::new();
        let mut batch = Vec::with_capacity(BATCH_SIZE);
        for index in start..count.min(start + BATCH_SIZE) {
            let FileSource { reader, size } = prepare(index)?;
            let key = (reader.uri().cloned(), size);
            let read = reads
                .entry(key)
                .or_insert_with(|| read_cached_footer(session, None, reader, size).shared());
            batch.push(read.clone());
        }
        for footer in RUNTIME.block_on(join_all(batch)) {
            let footer = footer?;
            merged.push(&footer, read_column_statistics(&footer)?)?;
        }
    }
    Ok(merged)
}

/// Read and merge per-column statistics from an explicit list of file URIs.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readStatisticsFromUris(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    uris: JObjectArray,
    options: JObject,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let properties = extract_properties(env, &options)?;
        let merged = merge_file_statistics(session, uris.len(env)?, |index| {
            let uri = uris.get_element(env, index)?;
            let uri = env.cast_local::<JString>(uri)?;
            let path = uri.try_to_string(env)?;
            env.delete_local_ref(uri);
            uri_source(session, &path, &properties)
        })?;
        Ok(merged.into_java(env)?.into_raw())
    })
}

/// Read and merge per-column statistics through caller-provided byte sources.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_readStatisticsFromReadables(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    readables: JObjectArray,
    names: JObjectArray,
    lengths: JLongArray,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let count = readables.len(env)?;
        let mut sizes = vec![0; count];
        lengths.get_region(env, 0, &mut sizes)?;
        let merged = merge_file_statistics(session, count, |index| {
            let readable = readables.get_element(env, index)?;
            let name = names.get_element(env, index)?;
            let name = env.cast_local::<JString>(name)?;
            let source = readable_source(env, session, &readable, &name, sizes[index])?;
            env.delete_local_ref(name);
            env.delete_local_ref(readable);
            Ok(source)
        })?;
        Ok(merged.into_java(env)?.into_raw())
    })
}

/// The natural row splits of a Vortex file read through a `dev.vortex.io.NativeReadable`, as their
/// boundaries: split `i` holds rows `[boundaries[i], boundaries[i + 1])`.
///
/// The splits use the default split policy, following the file's chunk boundaries and subdividing
/// large chunks. `name` keys the file in the session footer cache, as it does for the scan path.
///
/// `columns` names the top-level columns that the scan reads, and the splits then follow the chunks
/// of those columns only. A null `columns`, or one that names no column of the file, uses every
/// column.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_splitsFromReadable(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    readable: JObject,
    name: JString,
    length: jlong,
    columns: JObjectArray,
) -> jlongArray {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let file = readable_source(env, session, &readable, &name, length)?.open(session, false)?;

        let field_mask = scanned_fields(env, &columns, &file)?;
        let splits = file.splits_for(&field_mask)?;

        let mut boundaries = Vec::with_capacity(splits.len() + 1);
        boundaries.push(splits.first().map_or(0, |split| split.start));
        boundaries.extend(splits.iter().map(|split| split.end));
        let boundaries = boundaries
            .into_iter()
            .map(|boundary| jlong::try_from(boundary).map_err(Into::into))
            .collect::<VortexResult<Vec<jlong>>>()?;

        let array = env.new_long_array(boundaries.len())?;
        array.set_region(env, 0, &boundaries)?;
        Ok(array.into_raw())
    })
}

/// The field mask of the top-level `columns` that `file` holds, or of every field when there are
/// none.
fn scanned_fields(
    env: &mut jni::Env,
    columns: &JObjectArray,
    file: &VortexFile,
) -> Result<Vec<FieldMask>, crate::errors::JNIError> {
    let mut field_mask = Vec::new();

    if !columns.is_null()
        && let Some(fields) = file.dtype().as_struct_fields_opt()
    {
        for index in 0..columns.len(env)? {
            let element = columns.get_element(env, index)?;
            let column = env.cast_local::<JString>(element)?;
            let column = column.try_to_string(env)?;
            if fields.find(&column).is_some() {
                field_mask.push(FieldMask::Prefix(FieldPath::from_name(column)));
            }
        }
    }

    if field_mask.is_empty() {
        field_mask.push(FieldMask::All);
    }

    Ok(field_mask)
}

/// List Vortex files under the given URI prefix. Returns a `java.util.ArrayList<String>`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_listFiles(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    path: JString,
    options: JObject,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let root_path: String = path.try_to_string(env)?;
        let url = parse_uri_or_path(&root_path)?;

        let properties = extract_properties(env, &options)?;

        let (fs, prefix) = object_store_fs(&url, &properties, session.handle())?;

        let mut stream = fs.list(&prefix);

        let paths_vec = RUNTIME.block_on(async move {
            let mut paths = Vec::new();
            while let Some(file) = stream.next().await {
                let mut found = url.clone();
                found.set_path(&file?.path);
                paths.push(found.to_string());
            }

            VortexResult::Ok(paths)
        })?;

        let paths_result = env.new_object(
            jni::jni_str!("java/util/ArrayList"),
            jni::jni_sig!("()V"),
            &[],
        )?;
        let raw = paths_result.as_raw();
        let paths_list = env.cast_local::<jni::objects::JList>(paths_result)?;
        for path in paths_vec.into_iter() {
            let path_string = env.new_string(path)?;
            paths_list.add(env, path_string.as_ref())?;
        }

        Ok(raw)
    })
}

/// Delete Vortex files at the given URIs.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeFiles_delete(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    uris: JObjectArray,
    options: JObject,
) {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        let mut delete_uris = Vec::new();

        let num_uris = uris.len(env)?;
        for idx in 0..num_uris {
            let uri = uris.get_element(env, idx)?;
            let uri_str = env.cast_local::<JString>(uri)?;
            delete_uris.push(uri_str.try_to_string(env)?);
        }

        if delete_uris.is_empty() {
            return Ok(());
        }

        let properties = extract_properties(env, &options)?;
        delete_files(&delete_uris, &properties, session.handle())?;
        Ok(())
    });
}

fn delete_files(
    uris: &[String],
    properties: &HashMap<String, String>,
    handle: Handle,
) -> VortexResult<()> {
    let mut targets = Vec::with_capacity(uris.len());
    for uri in uris {
        let url = parse_uri_or_path(uri)?;
        targets.push(object_store_fs(&url, properties, handle.clone())?);
    }

    RUNTIME.block_on(async {
        for (fs, path) in targets {
            fs.delete(&path).await?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use object_store::ObjectStoreExt;
    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::buffer::ByteBufferMut;
    use vortex::buffer::buffer;
    use vortex::file::WriteOptionsSessionExt;

    use super::*;
    use crate::object_store::make_object_store;
    use crate::session::new_session;

    #[test]
    fn statistics_release_readers_on_cache_hits() -> VortexResult<()> {
        let session = new_session();
        let mut bytes = ByteBufferMut::empty();
        let rows = buffer![1i32].into_array().to_array_stream();
        RUNTIME.block_on(session.write_options().write(&mut bytes, rows))?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("stats.vortex");
        fs::write(&path, bytes.as_slice())?;
        let reader = uri_source(&session, &path.to_string_lossy(), &HashMap::new())?.reader;
        let weak = Arc::downgrade(&reader);
        for _ in 0..2 {
            merge_file_statistics(&session, 1, |_| {
                Ok(FileSource {
                    reader: Arc::clone(&reader),
                    size: None,
                })
            })?;
        }
        drop(reader);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[rstest]
    #[case::space("a b.vortex", "a%20b.vortex")]
    #[case::hash("a#b.vortex", "a%23b.vortex")]
    #[case::percent("a%20b.vortex", "a%2520b.vortex")]
    fn test_delete_keeps_encoded_sibling(
        #[case] name: &str,
        #[case] encoded: &str,
    ) -> VortexResult<()> {
        let dir = tempfile::tempdir()?;
        let target = dir.path().join(name);
        let sibling = dir.path().join(encoded);
        fs::write(&target, [])?;
        fs::write(&sibling, [])?;

        let uris = [target.display().to_string()];
        delete_files(&uris, &HashMap::new(), RUNTIME.handle())?;

        assert!(!target.try_exists()?);
        assert!(sibling.try_exists()?);
        Ok(())
    }

    #[test]
    fn test_delete_across_stores() -> VortexResult<()> {
        let dir = tempfile::tempdir()?;
        let local = dir.path().join("local.vortex");
        fs::write(&local, [])?;
        let remote = "memory:///remote.vortex";
        let properties = HashMap::new();
        let (store, path) = make_object_store(&parse_uri_or_path(remote)?, &properties)?;
        RUNTIME.block_on(store.put(&path, Default::default()))?;

        let uris = [remote.into(), local.display().to_string()];
        delete_files(&uris, &properties, RUNTIME.handle())?;

        assert!(!local.try_exists()?);
        assert!(matches!(
            RUNTIME.block_on(store.head(&path)),
            Err(object_store::Error::NotFound { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_delete_resolves_all_uris_before_deleting() -> VortexResult<()> {
        let dir = tempfile::tempdir()?;
        let target = dir.path().join("valid.vortex");
        fs::write(&target, [])?;
        let uris = [target.display().to_string(), "unknown-scheme://bad".into()];

        assert!(delete_files(&uris, &HashMap::new(), RUNTIME.handle()).is_err());
        assert!(target.try_exists()?);
        Ok(())
    }
}
