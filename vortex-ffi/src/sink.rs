// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::SinkExt;
use futures::TryStreamExt;
use futures::channel::mpsc;
use futures::channel::mpsc::Sender;
use vortex::array::ArrayRef;
use vortex::array::stream::ArrayStreamAdapter;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::DType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::file::ContentDefinedChunkingOptions;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::file::WriteSummary;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::Task;
use vortex::io::session::RuntimeSessionExt;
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
/// This struct is **not** thread-safe for concurrent operations. While the underlying
/// `Sender` is thread-safe, the FFI wrapper should only be accessed from a single thread
/// to avoid race conditions between `push` and `close` operations. The `close` operation
/// consumes the sink, making any subsequent operations undefined behavior.
///
/// Multiple threads may safely hold pointers to the same sink, but only one thread should
/// perform operations on it at a time, and coordination is required to ensure `close` is
/// called exactly once after all `push` operations are complete.
pub struct vx_array_sink {
    sink: Sender<VortexResult<ArrayRef>>,
    writer: Task<VortexResult<WriteSummary>>,
    dtype: DType,
}

/// Open a file sink with an explicit layout strategy.
///
/// The enabled editions must permit the dtype before the writer creates the file.
/// File creation and write errors are reported when the returned sink is closed.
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
    let session = vx_session::as_ref(session).clone();

    if path.ptr.is_null() {
        vortex_bail!("null path");
    }
    let path = unsafe { path.as_str() }?.to_string();

    vortex_ensure!(!dtype.is_null(), "null dtype");
    let file_dtype = vx_dtype::as_ref(dtype);
    let write_options = session.write_options().with_strategy(strategy);
    // Creating the file truncates any existing one, so reject the schema first.
    write_options.validate_dtype(file_dtype)?;

    // The channel size 32 was chosen arbitrarily.
    let (sink, rx) = mpsc::channel(32);
    let dtype = file_dtype.clone();
    let array_stream = ArrayStreamAdapter::new(dtype.clone(), rx.into_stream());

    let writer = session.handle().spawn(async move {
        let mut file = async_fs::File::create(path).await?;
        write_options.write(&mut file, array_stream).await
    });

    Ok(Box::into_raw(Box::new(vx_array_sink {
        sink,
        writer,
        dtype,
    })))
}

/// File write options.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct vx_write_options {
    /// If true, use compact encodings that trade read throughput for smaller file size.
    pub compact: bool,
    /// Experimental. By default, split columns at fixed row counts. Set to true to split
    /// based on content instead, so unchanged data can deduplicate after edits.
    pub content_defined_chunking: bool,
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
    unsafe { vx_array_sink_open_file_opts(session, path, dtype, std::ptr::null(), error_out) }
}

/// Opens a writable array stream configured by `options`, where sink is used to push values into
/// the stream.
///
/// `options` may be NULL, which selects the default write options. To close the stream close the
/// sink with `vx_array_sink_close`. "path" is copied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_open_file_opts(
    session: *const vx_session,
    path: vx_view,
    dtype: *const vx_dtype,
    options: *const vx_write_options,
    error_out: *mut *mut vx_error,
) -> *mut vx_array_sink {
    try_or_default(error_out, || {
        let session_ref = vx_session::try_as_ref(session)?;
        let opts = if options.is_null() {
            vx_write_options::default()
        } else {
            unsafe { *options }
        };

        let mut builder = WriteStrategyBuilder::from_session(session_ref);
        if opts.compact {
            builder = builder.with_btrblocks_builder(
                BtrBlocksCompressorBuilder::from_session(session_ref).with_compact(),
            );
        }
        if opts.content_defined_chunking {
            builder =
                builder.with_content_defined_chunking(ContentDefinedChunkingOptions::default());
        }

        unsafe { vx_array_sink_open_file_with_strategy(session, path, dtype, builder.build()) }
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
        let sink = unsafe { &mut *sink };

        vortex_ensure_eq!(*array.dtype(), sink.dtype);
        RUNTIME
            .block_on(sink.sink.send(Ok(array.clone())))
            .map_err(|e| vortex_err!("Send error: {e}"))
    })
}

/// Closes an array sink, must be called to ensure all the values pushed to the sink are written
/// to the external resource.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_close(
    sink: *mut vx_array_sink,
    error_out: *mut *mut vx_error,
) {
    try_or_default(error_out, || {
        vortex_ensure!(!sink.is_null(), "null sink");
        let vx_array_sink {
            sink,
            writer,
            dtype: _,
        } = *unsafe { Box::from_raw(sink) };
        drop(sink);

        RUNTIME.block_on(async {
            let _footer = writer.await?;
            VortexResult::Ok(())
        })?;

        Ok(())
    })
}

/// Abort an array sink. File footer is not written, and file is left invalid.
/// Don't use sink after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_sink_abort(sink: *mut vx_array_sink) {
    if sink.is_null() {
        return;
    }
    drop(unsafe { Box::from_raw(sink) });
}

#[cfg(test)]
mod tests {

    use tempfile::NamedTempFile;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::VarBinViewArray;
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

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_compact_option_compresses_repeated_string_prefixes() {
        // A long shared prefix with a unique suffix favors Zstd over a dictionary.
        let expected = VarBinViewArray::from_iter_str(
            (0..16_384).map(|i| format!("{}-{i:08}", "prefix/".repeat(32))),
        )
        .into_array();
        // SAFETY: all handles and the borrowed file path stay alive through close.
        unsafe {
            let session = vx_session_new();
            let dtype = vx_dtype::new(expected.dtype().clone());
            let array = vx_array::new(expected.clone());
            let [default_size, compact_size] = [false, true].map(|compact| {
                let file = NamedTempFile::new().unwrap();
                let path = vx_view::from_str(file.path().to_str().unwrap());
                let options = vx_write_options {
                    compact,
                    content_defined_chunking: true,
                };
                let mut error = std::ptr::null_mut();
                let sink = vx_array_sink_open_file_opts(
                    session,
                    path,
                    dtype,
                    &raw const options,
                    &raw mut error,
                );
                assert!(error.is_null());
                vx_array_sink_push(sink, array, &raw mut error);
                assert!(error.is_null());
                vx_array_sink_close(sink, &raw mut error);
                assert!(error.is_null());
                assert_written(session, path, expected.clone());
                file.as_file().metadata().unwrap().len()
            });
            vx_array_free(array);
            vx_dtype_free(dtype);
            vx_session_free(session);
            assert!(
                compact_size < default_size,
                "{compact_size} vs {default_size}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sink_write_options_cdc_and_compact() {
        unsafe {
            let session = vx_session_new();
            let temp_file = NamedTempFile::new().unwrap();
            let path = vx_view::from_str(temp_file.path().to_str().unwrap());

            let dtype = DType::Primitive(vortex::dtype::PType::I32, false.into());
            let vx_dtype_ptr = vx_dtype::new(dtype);
            let expected = PrimitiveArray::from_iter(0..50_000i32).into_array();
            let vx_array_ptr = vx_array::new(expected.clone());

            let options = vx_write_options {
                compact: true,
                content_defined_chunking: true,
            };
            let mut error = std::ptr::null_mut();
            let sink = vx_array_sink_open_file_opts(
                session,
                path,
                vx_dtype_ptr,
                &raw const options,
                &raw mut error,
            );
            assert!(error.is_null());

            vx_array_sink_push(sink, vx_array_ptr, &raw mut error);
            assert!(error.is_null());
            vx_array_free(vx_array_ptr);

            vx_array_sink_close(sink, &raw mut error);
            assert!(error.is_null());

            assert_written(session, path, expected);
            let bytes = ByteBuffer::from(std::fs::read(temp_file.path()).unwrap());
            let file = vx_session::as_ref(session)
                .open_options()
                .open_buffer(bytes)
                .unwrap();
            assert_eq!(file.splits().unwrap(), [0..36_162, 36_162..50_000]);

            vx_dtype_free(vx_dtype_ptr);
            vx_session_free(session);
        }
    }
}
