// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Detached metadata for reopening an owned reader without footer I/O.

use std::ptr;

use vortex::buffer::ByteBuffer;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::DeserializeStep;
use vortex::file::Footer;
use vortex::file::OpenOptionsSessionExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::session::VortexSession;

use super::vx_data_source;
use super::vx_data_source_from_file;
use super::vx_host_read_assembly_limits;
use super::vx_host_read_source;
use super::vx_host_read_source_reader;
use crate::RUNTIME;
use crate::box_wrapper;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::vx_error;
use crate::session::vx_session;

/// Detached footer and its serialized bytes, without a reader or data-plane storage.
pub struct FileMetadata {
    footer: Option<Footer>,
    serialized: ByteBuffer,
    // Absolute end offset of this serialized tail, including the unowned data segments before it.
    file_size: u64,
}

impl FileMetadata {
    fn parse(
        serialized: ByteBuffer,
        file_size: u64,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let mut decoder =
            Footer::deserializer(serialized.clone(), session.clone()).with_size(file_size);
        let DeserializeStep::Done(footer) = decoder.deserialize()? else {
            vortex_bail!("incomplete standalone footer");
        };
        Ok(Self {
            footer: Some(footer),
            serialized,
            file_size,
        })
    }

    /// Clone the detached parsed footer, without reading or retaining a file reader.
    /// Serialized-only handles must be reparsed before opening a source.
    fn footer(&self) -> VortexResult<Footer> {
        self.footer.clone().ok_or_else(||
            vortex_err!(External: invalid_argument("serialized-only metadata must be reparsed before open")))
    }
}

box_wrapper!(
    /// Detached parsed and serialized footer; no reader or decoded arrays.
    FileMetadata,
    vx_file_metadata
);

/// Clone a detached parsed footer for layered file openers without performing I/O.
/// Serialized-only metadata is rejected; reparse it before opening a source.
///
/// # Safety
/// `metadata` must be a live metadata handle or NULL for this call.
pub unsafe fn vx_file_metadata_footer(metadata: *const vx_file_metadata) -> VortexResult<Footer> {
    vortex_ensure!(!metadata.is_null(), External: invalid_argument("missing file metadata"));
    vx_file_metadata::as_ref(metadata).footer()
}

/// Copy a retained single-file source's footer into independent metadata storage.
/// Serializing and reparsing is deliberate: slicing/cloning its layout's backing buffer
/// can retain data segments covered by the original tail read.
///
/// # Safety
/// `session` and `source` must be live or NULL; `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_file_metadata(
    session: *const vx_session,
    source: *const vx_data_source,
    err: *mut *mut vx_error,
) -> *const vx_file_metadata {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!session.is_null() && !source.is_null(), External: invalid_argument("missing session or source"));
        let session = vx_session::as_ref(session);
        let source = vx_data_source::as_ref(source);
        let Some(file) = &source.retained_file else {
            vortex_bail!(External: invalid_argument("metadata requires a retained single-file source"));
        };
        let footer = file.footer();
        // User metadata locators retain their absolute offsets when serializing a footer.
        let offset = footer
            .segments_end()
            .ok_or_else(|| vortex_err!("segment end overflow"))?;
        let buffers = footer
            .clone()
            .into_serializer(session)
            .with_offset(offset)
            .serialize()?;
        let size: usize = buffers.iter().map(ByteBuffer::len).sum();
        let mut bytes = ByteBufferMut::with_capacity(size);
        for buffer in buffers {
            bytes.extend_from_slice(&buffer);
        }
        let file_size = offset
            .checked_add(u64::try_from(size)?)
            .ok_or_else(|| vortex_err!("serialized footer end overflow"))?;
        Ok(vx_file_metadata::new(FileMetadata::parse(
            bytes.freeze(),
            file_size,
            session,
        )?))
    })
}

/// Retain serialized metadata only, dropping the prepared footer in the returned handle.
///
/// # Safety
/// metadata must be live or NULL; non-null err must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_file_metadata_serialized_only(
    metadata: *const vx_file_metadata,
    err: *mut *mut vx_error,
) -> *const vx_file_metadata {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!metadata.is_null(), External: invalid_argument("missing file metadata"));
        let metadata = vx_file_metadata::as_ref(metadata);
        Ok(vx_file_metadata::new(FileMetadata {
            footer: None,
            serialized: metadata.serialized.clone(),
            file_size: metadata.file_size,
        }))
    })
}

/// Parse a fresh footer from detached immutable bytes, without file I/O or serialization.
///
/// # Safety
/// session and metadata must be live or NULL; non-null err must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_file_metadata_reparse(
    session: *const vx_session,
    metadata: *const vx_file_metadata,
    err: *mut *mut vx_error,
) -> *const vx_file_metadata {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!session.is_null() && !metadata.is_null(), External: invalid_argument("missing session or metadata"));
        let metadata = vx_file_metadata::as_ref(metadata);
        Ok(vx_file_metadata::new(FileMetadata::parse(
            metadata.serialized.clone(),
            metadata.file_size,
            vx_session::as_ref(session),
        )?))
    })
}

/// Reopen an owned reader with a known footer and the descriptor's file size, without I/O.
/// The caller must validate that metadata describes this reader's immutable byte generation.
/// Ownership transfer follows `vx_data_source_new_read_source`, also on errors.
/// NULL assembly limits disable assembly. No initial-read segments are retained.
///
/// # Safety
/// Handles/descriptors must be live/readable or NULL; callbacks obey the host-reader contract.
/// `err`, if non-NULL, must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new_read_source_with_metadata(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    metadata: *const vx_file_metadata,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || {
        // Adopt before any fallible metadata checks, as with all owned-reader openers.
        // SAFETY: The caller provides a readable descriptor/limits and live or NULL session.
        let (reader, size) =
            unsafe { vx_host_read_source_reader(session, source, assembly_limits) }?;
        vortex_ensure!(!metadata.is_null(), External: invalid_argument("missing file metadata"));
        let session = vx_session::as_ref(session);
        let footer = vx_file_metadata::as_ref(metadata).footer()?;
        let file = RUNTIME.block_on(
            session
                .open_options()
                .with_file_size(size)
                .with_footer(footer)
                .open_read(reader),
        )?;
        vx_data_source_from_file(file, Some(size), session, false)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use bytes::Bytes;
    use vortex::array::IntoArray;
    use vortex::buffer::Buffer;
    use vortex::error::VortexResult;
    use vortex::file::WriteOptionsSessionExt;

    use super::*;
    use crate::data_source::vx_data_source_free;
    use crate::session::vx_session_free;
    use crate::session::vx_session_new;

    struct FileBytes {
        bytes: Vec<u8>,
        dropped: Arc<AtomicBool>,
    }

    impl AsRef<[u8]> for FileBytes {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }

    impl Drop for FileBytes {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn detached_metadata_does_not_retain_file_bytes() -> VortexResult<()> {
        // SAFETY: All handles are created here and kept live through their last use.
        unsafe {
            let raw_session = vx_session_new();
            let session = vx_session::as_ref(raw_session);
            let mut bytes = Vec::new();
            let values = Buffer::from(vec![13i32, 21, 34, 55]).into_array();
            RUNTIME.block_on(
                session
                    .write_options()
                    .with_metadata_segment("custom", ByteBuffer::zeroed(16_384))
                    .write(&mut bytes, values.to_array_stream()),
            )?;
            let size = bytes.len() as u64;
            let dropped = Arc::new(AtomicBool::new(false));
            let buffer = ByteBuffer::from(Bytes::from_owner(FileBytes {
                bytes,
                dropped: Arc::clone(&dropped),
            }));
            let file = session.open_options().open_buffer(buffer)?;
            let source = vx_data_source_from_file(file, Some(size), session, false)?;
            let mut error = ptr::null_mut();
            let metadata = vx_data_source_file_metadata(raw_session, source, &raw mut error);
            assert!(error.is_null());
            assert!(!metadata.is_null());
            assert!(!dropped.load(Ordering::SeqCst));
            vx_data_source_free(source);
            // A plain Footer clone retains the layout's slice of the complete file buffer.
            // The independent metadata must let that allocation go while it remains alive.
            assert!(dropped.load(Ordering::SeqCst));
            assert_eq!(
                vx_file_metadata::as_ref(metadata)
                    .footer
                    .as_ref()
                    .expect("prepared footer")
                    .layout()
                    .row_count(),
                4
            );
            let raw = vx_file_metadata_serialized_only(metadata, &raw mut error);
            assert!(error.is_null());
            assert!(!raw.is_null());
            assert!(vx_file_metadata::as_ref(raw).footer.is_none());
            let reparsed = vx_file_metadata_reparse(raw_session, raw, &raw mut error);
            vx_file_metadata_free(raw);
            assert!(error.is_null());
            assert!(!reparsed.is_null());
            assert_ne!(metadata, reparsed);
            let footer = vx_file_metadata_footer(reparsed)?;
            assert_eq!(
                footer.metadata_segment("custom").map(|spec| spec.length),
                Some(16_384)
            );
            assert_eq!(
                vx_file_metadata::as_ref(reparsed)
                    .footer
                    .as_ref()
                    .expect("prepared footer")
                    .layout()
                    .row_count(),
                4
            );
            vx_file_metadata_free(metadata);
            assert_eq!(
                vx_file_metadata::as_ref(reparsed)
                    .footer
                    .as_ref()
                    .expect("prepared footer")
                    .layout()
                    .row_count(),
                4
            );
            vx_file_metadata_free(reparsed);
            vx_session_free(raw_session);
        }
        Ok(())
    }
}
