// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Optional borrowing extension. The original host descriptor's binary layout is unchanged.

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use vortex::buffer::ByteBuffer;

use super::*;
use crate::data_source::vx_file_metadata;
use crate::data_source::vx_file_metadata_footer;
use crate::error::invalid_argument;

/// A successful borrow transfers this token, even if Vortex rejects the returned pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_host_borrowed_range {
    /// Immutable bytes, valid until release_borrow(token). Must be non-NULL and aligned.
    pub data: *const u8,
    /// Opaque provider token; NULL is allowed.
    pub token: *mut c_void,
}

/// Optional callbacks sharing the base descriptor's context, generation and concurrency bound.
/// The provider retains ownership of storage and must account its capacity (including padding)
/// until every token is released. Vortex tracks live borrowed logical bytes separately from
/// destination/assembly allocation budgets; overlaps count once per returned buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_host_read_borrowing {
    /// Return 1 to transfer a borrow, 0 to decline without transferring anything, or a negative
    /// status to fail the read. On failure, no token transfers. No callback may unwind.
    pub try_borrow: Option<
        unsafe extern "C" fn(
            *mut c_void,
            u64,
            usize,
            usize,
            *mut vx_host_borrowed_range,
            *mut c_char,
            usize,
        ) -> i32,
    >,
    /// Called exactly once per successful token, on any thread, after the last clone/slice.
    /// The base context remains alive through this call. Must not unwind.
    pub release_borrow: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
}

#[derive(Clone)]
pub(super) struct Borrowing {
    callbacks: vx_host_read_borrowing,
    pub(super) live_bytes: Arc<AtomicUsize>,
}

struct BorrowedOwner {
    range: vx_host_borrowed_range,
    length: usize,
    owner: Arc<Owner>,
    borrowing: Borrowing,
    accounted: bool,
}

// SAFETY: the provider contract requires immutable, thread-safe storage and token release.
unsafe impl Send for BorrowedOwner {}
// SAFETY: all shared access is immutable until the final owner releases the token.
unsafe impl Sync for BorrowedOwner {}

impl AsRef<[u8]> for BorrowedOwner {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: validated non-NULL pointer, provider promises length immutable bytes until drop.
        unsafe { std::slice::from_raw_parts(self.range.data, self.length) }
    }
}

impl Drop for BorrowedOwner {
    fn drop(&mut self) {
        if let Some(release) = self.borrowing.callbacks.release_borrow {
            // SAFETY: a successful callback transferred this token exactly once; owner is live.
            unsafe { release(self.owner.0.context, self.range.token) };
        }
        if self.accounted {
            self.borrowing
                .live_bytes
                .fetch_sub(self.length, Ordering::AcqRel);
        }
    }
}

impl HostReader {
    pub(super) fn enable_borrowing(
        &mut self,
        callbacks: vx_host_read_borrowing,
    ) -> VortexResult<()> {
        vortex_ensure!(callbacks.try_borrow.is_some() == callbacks.release_borrow.is_some(),
            External: invalid_argument("host borrowing requires both callbacks or neither"));
        if callbacks.try_borrow.is_some() {
            self.borrowing = Some(Borrowing {
                callbacks,
                live_bytes: Arc::new(AtomicUsize::new(0)),
            });
        }
        Ok(())
    }

    pub(super) fn read_borrow_or_copy(
        &self,
        request: ReadAtRequest,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let reader = self.clone();
        async move {
            // Validate all original logical/transport bounds before asking the provider.
            if let Some(budget) = &reader.assembly {
                reader.assembly_plan(request, budget)?;
            } else {
                let opts = &reader.owner.0;
                vortex_ensure!(request.length <= opts.max_read_bytes as usize,
                    External: invalid_argument("host reader range exceeds byte bound"));
                let end = request.offset.checked_add(request.length as u64)
                    .ok_or_else(|| vortex_err!(External: invalid_argument("host reader range overflow")))?;
                vortex_ensure!(end <= opts.size, External: invalid_argument("host reader range exceeds source size"));
            }
            if request.length > 0 {
                let borrowing = reader.borrowing.clone().ok_or_else(|| vortex_err!("missing borrowing callbacks"))?;
                // A borrow consumes callback concurrency, but no writable destination permits.
                let permit = Arc::clone(&reader.callbacks).acquire_owned().await
                    .map_err(|err| vortex_err!("host borrow admission closed: {err}"))?;
                let owner = Arc::clone(&reader.owner);
                let result = reader.handle.spawn_blocking(move || {
                    let _permit = permit;
                    let mut range = vx_host_borrowed_range { data: ptr::null(), token: ptr::null_mut() };
                    let mut error = [0u8; 1024];
                    let callback = borrowing.callbacks.try_borrow.ok_or_else(|| vortex_err!("missing borrow callback"))?;
                    // SAFETY: callback context, out descriptor and error bytes survive the synchronous call.
                    let status = unsafe { callback(owner.0.context, request.offset, request.length,
                        request.alignment.as_usize(), &raw mut range, error.as_mut_ptr().cast(), error.len()) };
                    if status == 0 { return Ok(None); }
                    if status != 1 {
                        let end = error.iter().position(|&b| b == 0).unwrap_or(error.len());
                        return Err(vortex_err!("host borrow callback failed ({status}): {}", String::from_utf8_lossy(&error[..end])));
                    }
                    let mut borrowed = BorrowedOwner {
                        range, length: request.length, owner, borrowing, accounted: false,
                    };
                    // Own the token before validation, so malformed successful replies release too.
                    vortex_ensure!(!borrowed.range.data.is_null()
                        && (borrowed.range.data as usize).is_multiple_of(request.alignment.as_usize())
                        && request.length <= isize::MAX as usize,
                        External: invalid_argument("host borrowed pointer is NULL, misaligned or too large"));
                    borrowed.borrowing.live_bytes.try_update(Ordering::AcqRel, Ordering::Acquire,
                        |used| used.checked_add(request.length))
                        .map_err(|_| vortex_err!("host borrowed byte accounting overflow"))?;
                    borrowed.accounted = true;
                    Ok(Some(BufferHandle::new_host(ByteBuffer::from_bytes_aligned(
                        Bytes::from_owner(borrowed), request.alignment))))
                }).await?;
                if let Some(buffer) = result { return Ok(buffer); }
            }
            // A decline uses precisely the original allocation, assembly and admission path.
            if reader.assembly.is_some() {
                reader.read_assembled(request).await
            } else {
                reader.read_batch(Arc::from([request])).await?.pop()
                    .ok_or_else(|| vortex_err!("missing host read result"))
            }
        }.boxed()
    }
}

/// Open an owned host reader with optional borrowing and optional detached metadata.
/// Base descriptor ABI and ownership transfer are unchanged. NULL borrowing uses copying.
/// This opener disables the configured segment cache. With detached metadata no initial-read
/// segments are retained either, so buffers belong only to active scans. NULL metadata reads
/// a fresh footer; any segments in that tail read remain owned by the source's initial cache.
/// Borrowed reads obey logical bounds and callback concurrency, but allocate no destinations
/// and consume neither the in-flight destination budget nor the live assembly allocation budget.
///
/// # Safety
/// All descriptors must be readable or NULL, handles live or NULL, and err writable or NULL.
/// Callbacks must preserve the immutable generation and storage/token lifetime contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_new_read_source_borrowed(
    session: *const vx_session,
    source: *const vx_host_read_source,
    assembly_limits: *const vx_host_read_assembly_limits,
    borrowing: *const vx_host_read_borrowing,
    metadata: *const vx_file_metadata,
    err: *mut *mut vx_error,
) -> *const vx_data_source {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!source.is_null(), External: invalid_argument("missing host reader descriptor"));
        // SAFETY: caller supplies readable descriptor; adopt before fallible validation.
        let source = unsafe { *source };
        vortex_ensure!(source.release.is_some(), External: invalid_argument("host reader needs release to transfer ownership"));
        let owner = Arc::new(Owner(source));
        vortex_ensure!(!session.is_null(), External: invalid_argument("missing session"));
        let session = vx_session::as_ref(session);
        let mut reader = if assembly_limits.is_null() {
            HostReader::new(owner, session)?
        } else {
            // SAFETY: caller supplies readable assembly limits.
            HostReader::new_with_assembly(owner, session, unsafe { *assembly_limits })?
        };
        if !borrowing.is_null() {
            // SAFETY: caller supplies readable borrowing extension.
            reader.enable_borrowing(unsafe { *borrowing })?;
        }
        let mut options = session
            .open_options()
            .without_segment_cache()
            .with_file_size(source.size);
        if !metadata.is_null() {
            // SAFETY: caller supplies a live metadata handle.
            options = options.with_footer(unsafe { vx_file_metadata_footer(metadata) }?);
        }
        let file = RUNTIME.block_on(options.open_read(Arc::new(reader)))?;
        vx_data_source_from_file(file, Some(source.size), session, false)
    })
}
