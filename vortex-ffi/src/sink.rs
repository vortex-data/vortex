// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::io;
use std::sync::Arc;

use futures::lock::Mutex;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::file::Writer;
use vortex::io::IoBuf;
use vortex::io::VortexWrite;
use vortex::io::runtime::BlockingRuntime;
use vortex::layout::LayoutStrategy;

use crate::RUNTIME;
use crate::array::vx_array;
use crate::dtype::vx_dtype;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::session::vx_session;
use crate::string::vx_view;

/// The `sink` interface is used to collect array chunks and place them into a resource
/// (e.g. an array stream or file (`vx_array_sink_open_file`)).
///
/// ## Thread Safety
///
/// Concurrent pushes are serialized in unspecified order. Use separate error
/// outputs for concurrent calls. `vx_array_sink_finish` stops accepting pushes
/// without releasing the handle. Once all callers have returned, release it
/// with `vx_array_sink_free`. Alternatively, after joining all producers, use
/// `vx_array_sink_close` or `vx_array_sink_abort` to consume the handle directly.
pub struct vx_array_sink {
    writer: Mutex<Option<Writer<LazyFile>>>,
}

/// Create the file on the first write so creation errors surface through the writer.
struct LazyFile {
    path: String,
    file: Option<async_fs::File>,
}

impl LazyFile {
    async fn file(&mut self) -> io::Result<&mut async_fs::File> {
        match &mut self.file {
            Some(file) => Ok(file),
            slot @ None => Ok(slot.insert(async_fs::File::create(&self.path).await?)),
        }
    }
}

impl VortexWrite for LazyFile {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> io::Result<B> {
        self.file().await?.write_all(buffer).await
    }

    async fn flush(&mut self) -> io::Result<()> {
        self.file().await?.flush().await
    }

    async fn shutdown(&mut self) -> io::Result<()> {
        self.file().await?.shutdown().await
    }
}

/// Open a file sink with an explicit layout strategy.
///
/// This is a Rust API for FFI crates layered on top of `vortex-ffi`; the base C API continues to
/// use the default write strategy. A `dtype` that the enabled editions do not permit is rejected
/// before the file is created. File creation and write errors are reported when the returned sink
/// is closed.
///
/// # Safety
///
/// `session`, `path`, and `dtype` must satisfy the same requirements as
/// `vx_array_sink_open_file`.
pub unsafe fn vx_array_sink_open_file_with_strategy(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    strategy: Arc<dyn LayoutStrategy>,
) -> VortexResult<*mut vx_array_sink> {
    vortex_ensure!(!session.is_null(), "null session");
    let session = vx_session::as_ref(session);

    if path.ptr.is_null() {
        vortex_bail!("null path");
    }
    let path = unsafe { path.as_str() }?.to_string();

    vortex_ensure!(!dtype.is_null(), "null dtype");
    let dtype = vx_dtype::as_ref(dtype).clone();
    let options = session.write_options().with_strategy(strategy);
    // Reject unsupported schemas synchronously, before the task can truncate an existing file.
    options.validate_dtype(&dtype)?;
    let writer = options.writer(LazyFile { path, file: None }, dtype);

    Ok(Box::into_raw(Box::new(vx_array_sink {
        writer: Mutex::new(Some(writer)),
    })))
}

/// Opens a writable array stream, where sink is used to push values into the stream.
/// To close the stream close the sink with `vx_array_sink_close`.
/// "path" is copied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_open_file(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    error_out: *mut *mut vx_error,
) -> *mut vx_array_sink {
    try_or_default(error_out, || {
        vortex_ensure!(!session.is_null(), "null session");
        let strategy = WriteStrategyBuilder::from_session(vx_session::try_as_ref(session)?).build();
        unsafe { vx_array_sink_open_file_with_strategy(session, path, dtype, strategy) }
    })
}

/// Push an array into a file sink.
/// Does not take ownership of array.
///
/// Errors if array's DType doesn't match sink's DType.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_push(
    sink: *mut vx_array_sink,
    array: *const vx_array,
    error_out: *mut *mut vx_error,
) {
    try_or_default(error_out, || {
        vortex_ensure!(!sink.is_null(), "null sink");
        let array = vx_array::try_as_ref(array)?;
        // SAFETY: the caller keeps the handle live through this call. Concurrent
        // callers share the handle and borrow the writer only under the lock.
        let sink = unsafe { &*sink };
        RUNTIME.block_on(async {
            let mut guard = sink.writer.lock().await;
            let writer = guard
                .as_mut()
                .ok_or_else(|| vortex_err!("sink is closed"))?;
            writer.push(array.clone()).await
        })
    })
}

/// Finish writing without freeing the handle. This may race with pushes.
/// A push accepted before finish is included. Later pushes and repeated
/// finish calls return an error. Free the handle even if finishing fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_finish(
    sink: *mut vx_array_sink,
    error_out: *mut *mut vx_error,
) {
    try_or_default(error_out, || {
        vortex_ensure!(!sink.is_null(), "null sink");
        // SAFETY: the caller keeps the handle alive until all calls return.
        let sink = unsafe { &*sink };
        RUNTIME.block_on(async {
            let writer = sink
                .writer
                .lock()
                .await
                .take()
                .ok_or_else(|| vortex_err!("sink is closed"))?;
            writer.finish().await?;
            Ok(())
        })
    })
}

/// Finish writing and consume the handle. Requires exclusive access.
/// Do not use the handle again, even if closing fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_close(
    sink: *mut vx_array_sink,
    error_out: *mut *mut vx_error,
) {
    try_or_default(error_out, || {
        vortex_ensure!(!sink.is_null(), "null sink");
        let sink = unsafe { Box::from_raw(sink) };
        let writer = sink
            .writer
            .into_inner()
            .ok_or_else(|| vortex_err!("sink is closed"))?;
        RUNTIME.block_on(writer.finish())?;

        Ok(())
    })
}

/// Abort an array sink and consume the handle. Requires exclusive access.
/// An unfinished file will have no footer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_abort(sink: *mut vx_array_sink) {
    // SAFETY: abort and free have the same ownership requirements.
    unsafe { vx_array_sink_free(sink) };
}

/// Release the sink after all calls have returned, aborting any unfinished
/// write. Requires exclusive access and invalidates all pointers to the sink.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_free(sink: *mut vx_array_sink) {
    if sink.is_null() {
        return;
    }
    let sink = unsafe { Box::from_raw(sink) };
    if let Some(writer) = sink.writer.into_inner() {
        RUNTIME.block_on(writer.abort());
    }
}

#[cfg(test)]
mod tests {

    use tempfile::NamedTempFile;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::file::OpenOptionsSessionExt;

    use super::*;
    use crate::array::vx_array;
    use crate::array::vx_array_free;
    use crate::data_source::vx_data_source_new;
    use crate::data_source::vx_data_source_options;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::error::vx_error_code;
    use crate::error::vx_error_free;
    use crate::error::vx_error_get_code;
    use crate::session::vx_session_enable_edition;
    use crate::session::vx_session_free;
    use crate::session::vx_session_new;

    unsafe fn assert_written(session: *const vx_session, path: vx_view, expected: ArrayRef) {
        let session = vx_session::as_ref(session);
        let bytes = ByteBuffer::from(std::fs::read(unsafe { path.as_str() }.unwrap()).unwrap());
        let file = session.open_options().open_buffer(bytes).unwrap();
        let actual = RUNTIME
            .block_on(file.scan().unwrap().into_array_stream().unwrap().read_all())
            .unwrap();
        assert_arrays_eq!(actual, expected, &mut session.create_execution_ctx());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_basic_workflow() {
        unsafe {
            let session = vx_session_new();

            let temp_file = NamedTempFile::new().unwrap();
            let path = vx_view::from_str(temp_file.path().to_str().unwrap());

            let dtype = DType::Primitive(vortex::dtype::PType::I32, false.into());
            let vx_dtype_ptr = vx_dtype::new(dtype);

            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(session, path, vx_dtype_ptr, &raw mut error);
            assert!(error.is_null());
            assert!(!sink.is_null());

            // Create and push an array
            let array = PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::NonNullable);
            let vx_array_ptr = vx_array::new(array.into_array());

            vx_array_sink_push(sink, vx_array_ptr, &raw mut error);
            assert!(error.is_null());

            // Close the sink
            vx_array_sink_close(sink, &raw mut error);
            assert!(error.is_null());

            assert_written(session, path, buffer![1i32, 2, 3].into_array());

            // Cleanup
            vx_array_free(vx_array_ptr);
            vx_dtype_free(vx_dtype_ptr);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn concurrent_pushes_and_late_push_after_finish() -> VortexResult<()> {
        let temp_file = NamedTempFile::new()?;
        let path = vx_view::from_str(temp_file.path().to_str().unwrap());
        let session = unsafe { vx_session_new() };
        let dtype = vx_dtype::new(buffer![7i32].into_array().dtype().clone());
        let mut error = std::ptr::null_mut();
        let sink = unsafe { vx_array_sink_open_file(session, path, dtype, &raw mut error) };
        assert!(error.is_null() && !sink.is_null());
        // SAFETY: all scoped producers join before the handle is released.
        let shared = unsafe { &*sink };
        let barrier = std::sync::Barrier::new(5);
        let push = |value: i32| {
            let mut error = std::ptr::null_mut();
            let array = vx_array::new(buffer![value].into_array());
            unsafe {
                vx_array_sink_push(std::ptr::from_ref(shared).cast_mut(), array, &raw mut error);
                vx_array_free(array);
                if !error.is_null() {
                    vx_error_free(error);
                    return false;
                }
            }
            true
        };
        // Prove that concurrent pushes succeed while the writer is open.
        std::thread::scope(|scope| {
            for value in 1..=4 {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    assert!(push(value));
                });
            }
            barrier.wait();
        });
        let mut accepted = vec![1, 2, 3, 4];
        std::thread::scope(|scope| {
            let handles: Vec<_> = (5..=8)
                .map(|value| {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        push(value).then_some(value)
                    })
                })
                .collect();
            barrier.wait();
            unsafe { vx_array_sink_finish(sink, &raw mut error) };
            assert!(error.is_null());
            for handle in handles {
                if let Some(value) = handle.join().unwrap() {
                    accepted.push(value);
                }
            }
        });
        assert!(!push(9));
        unsafe {
            vx_array_sink_finish(sink, &raw mut error);
            assert!(!error.is_null());
            vx_error_free(error);
            vx_array_sink_free(sink);
        }

        let reader = vx_session::as_ref(session);
        let bytes = ByteBuffer::from(std::fs::read(temp_file.path())?);
        let file = reader.open_options().open_buffer(bytes)?;
        let data = RUNTIME.block_on(file.scan()?.into_array_stream()?.read_all())?;
        let mut actual = data
            .execute::<PrimitiveArray>(&mut reader.create_execution_ctx())?
            .as_slice::<i32>()
            .to_vec();
        actual.sort_unstable();
        assert_eq!(actual, accepted);
        unsafe {
            vx_dtype_free(dtype);
            vx_session_free(session);
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_writes_legacy_zone_map_for_older_edition() -> VortexResult<()> {
        let temp_file = NamedTempFile::new()?;
        let path = temp_file
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("temporary file path is not UTF-8"))?;
        let path = vx_view::from_str(path);
        let array = buffer![1i32, 2, 3].into_array();
        let dtype = vx_dtype::new(array.dtype().clone());
        let array = vx_array::new(array);
        let session = unsafe { vx_session_new() };
        let mut error = std::ptr::null_mut();

        let edition = vx_view::from_str("core2025.10.0");
        assert_eq!(
            unsafe { vx_session_enable_edition(session, edition, &raw mut error) },
            0
        );
        assert!(error.is_null());

        let sink = unsafe { vx_array_sink_open_file(session, path, dtype, &raw mut error) };
        assert!(error.is_null());
        assert!(!sink.is_null());

        unsafe { vx_array_sink_push(sink, array, &raw mut error) };
        assert!(error.is_null());
        unsafe { vx_array_sink_close(sink, &raw mut error) };
        assert!(error.is_null());

        let reader_session = vx_session::as_ref(session).clone();
        unsafe {
            vx_array_free(array);
            vx_dtype_free(dtype);
            vx_session_free(session);
        }
        let bytes = ByteBuffer::from(std::fs::read(temp_file.path())?);
        let file = reader_session.open_options().open_buffer(bytes)?;
        assert_eq!(
            file.footer().layout().encoding_id().as_str(),
            "vortex.stats"
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_rejects_disallowed_dtype_before_truncating() -> VortexResult<()> {
        const EXISTING: &[u8] = b"existing contents";

        let temp_file = NamedTempFile::new()?;
        std::fs::write(temp_file.path(), EXISTING)?;
        let path = temp_file
            .path()
            .to_str()
            .ok_or_else(|| vortex_err!("temporary file path is not UTF-8"))?;
        let path = vx_view::from_str(path);

        let element = DType::Primitive(
            vortex::dtype::PType::I32,
            vortex::dtype::Nullability::NonNullable,
        );
        let dtype = vx_dtype::new(DType::FixedSizeList(
            element.into(),
            3,
            vortex::dtype::Nullability::NonNullable,
        ));
        // SAFETY: `vx_session_new` has no preconditions and returns an owned session pointer.
        let session = unsafe { vx_session_new() };
        let mut error = std::ptr::null_mut();

        let edition = vx_view::from_str("core2025.05.0");
        // SAFETY: `session` is a live owned pointer, `edition` is valid UTF-8, and `error` is a
        // valid writable out-pointer.
        assert_eq!(
            unsafe { vx_session_enable_edition(session, edition, &raw mut error) },
            0
        );
        assert!(error.is_null());

        // SAFETY: `session`, `path`, `dtype`, and `error` are valid pointers for this call.
        let sink = unsafe { vx_array_sink_open_file(session, path, dtype, &raw mut error) };
        assert!(sink.is_null());
        assert!(!error.is_null());

        // SAFETY: `error`, `dtype`, and `session` are non-null owned FFI handles allocated above.
        unsafe {
            vx_error_free(error);
            vx_dtype_free(dtype);
            vx_session_free(session);
        }
        assert_eq!(std::fs::read(temp_file.path())?, EXISTING);

        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_multiple_arrays() {
        unsafe {
            let session = vx_session_new();

            let temp_file = NamedTempFile::new().unwrap();
            let path = vx_view::from_str(temp_file.path().to_str().unwrap());

            let dtype = DType::Primitive(vortex::dtype::PType::U64, false.into());
            let vx_dtype_ptr = vx_dtype::new(dtype);

            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(session, path, vx_dtype_ptr, &raw mut error);
            assert!(error.is_null());

            // A schema error must cross the C boundary without poisoning the sink.
            let wrong = vx_array::new(buffer![1i32].into_array());
            vx_array_sink_push(sink, wrong, &raw mut error);
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);
            vx_array_free(wrong);
            error = std::ptr::null_mut();

            // Push multiple arrays
            for i in 0..3 {
                let start = i * 3;
                let array = PrimitiveArray::new(
                    buffer![start as u64, (start + 1) as u64, (start + 2) as u64],
                    Validity::NonNullable,
                );
                let vx_array_ptr = vx_array::new(array.into_array());

                vx_array_sink_push(sink, vx_array_ptr, &raw mut error);
                assert!(error.is_null());

                vx_array_free(vx_array_ptr);
            }

            vx_array_sink_close(sink, &raw mut error);
            assert!(error.is_null());
            assert_written(
                session,
                path,
                buffer![0u64, 1, 2, 3, 4, 5, 6, 7, 8].into_array(),
            );

            vx_dtype_free(vx_dtype_ptr);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_invalid_path() {
        unsafe {
            let session = vx_session_new();

            let parent_file = NamedTempFile::new().unwrap();
            let path = parent_file.path().join("invalid.vortex");
            let invalid_path = vx_view::from_str(path.to_str().unwrap());
            let dtype = DType::Primitive(vortex::dtype::PType::I32, false.into());
            let vx_dtype_ptr = vx_dtype::new(dtype);

            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(session, invalid_path, vx_dtype_ptr, &raw mut error);

            assert!(!sink.is_null());
            assert!(error.is_null());
            let array = PrimitiveArray::new(buffer![1i32], Validity::NonNullable);
            let vx_array_ptr = vx_array::new(array.into_array());
            vx_array_sink_push(sink, vx_array_ptr, &raw mut error);
            vx_array_free(vx_array_ptr);
            // The asynchronous writer can fail before or after push.
            if !error.is_null() {
                vx_error_free(error);
                error = std::ptr::null_mut();
            }
            vx_array_sink_close(sink, &raw mut error);
            assert!(!error.is_null());
            vx_error_free(error);

            vx_dtype_free(vx_dtype_ptr);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_abort() {
        let dtype = DType::Primitive(vortex::dtype::PType::I32, false.into());
        let array = PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::NonNullable);

        let file = NamedTempFile::new().unwrap();
        let path = vx_view::from_str(file.path().to_str().unwrap());

        unsafe {
            let session = vx_session_new();
            let dtype = vx_dtype::new(dtype);

            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(session, path, dtype, &raw mut error);
            assert!(error.is_null());

            let array = vx_array::new(array.into_array());
            vx_array_sink_push(sink, array, &raw mut error);
            assert!(error.is_null());
            vx_array_free(array);

            vx_array_sink_abort(sink);

            let opts = vx_data_source_options {
                paths: &raw const path,
                paths_len: 1,
            };
            let ds = vx_data_source_new(session, &raw const opts, &raw mut error);
            assert!(ds.is_null());
            assert!(!error.is_null());
            vx_error_free(error);

            vx_dtype_free(dtype);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_null_path() {
        unsafe {
            let session = vx_session_new();

            let dtype = DType::Primitive(vortex::dtype::PType::I32, false.into());
            let vx_dtype_ptr = vx_dtype::new(dtype);

            let mut error = std::ptr::null_mut();
            // This should return null and set error due to null path
            let sink =
                vx_array_sink_open_file(session, vx_view::null(), vx_dtype_ptr, &raw mut error);

            assert!(sink.is_null());
            assert!(!error.is_null());

            vx_error_free(error);
            vx_dtype_free(vx_dtype_ptr);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_null_pointers() {
        // SAFETY: `session` and `dtype` stay live until freed below, and the sink entry points
        // accept null pointers and report them through `error_out`.
        unsafe {
            let session = vx_session_new();
            let temp_file = NamedTempFile::new().unwrap();
            let path = vx_view::from_str(temp_file.path().to_str().unwrap());
            let dtype = vx_dtype::new(DType::Primitive(vortex::dtype::PType::I32, false.into()));

            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(std::ptr::null(), path, dtype, &raw mut error);
            assert!(sink.is_null());
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);

            error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file(session, path, std::ptr::null(), &raw mut error);
            assert!(sink.is_null());
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);

            error = std::ptr::null_mut();
            vx_array_sink_close(std::ptr::null_mut(), &raw mut error);
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);

            vx_dtype_free(dtype);
            vx_session_free(session);
        }
    }
}
