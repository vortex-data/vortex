// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs::File;
use std::io;
#[cfg(all(not(unix), not(windows)))]
use std::io::Read;
#[cfg(all(not(unix), not(windows)))]
use std::io::Seek;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use vortex_array::buffer::BufferHandle;
use vortex_array::memory::BufferAllocatorRef;
use vortex_buffer::Alignment;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::CacheScope;
use crate::CoalesceConfig;
use crate::CoalescedReadAtRequest;
use crate::CoalescedReadAtStream;
use crate::CoalescedReadResult;
use crate::ReadAtRequest;
use crate::VortexReadAt;
use crate::filesystem::FileGeneration;
use crate::runtime::Handle;

/// Read exactly `buffer.len()` bytes from `file` starting at `offset`.
/// This is a platform-specific helper that uses the most efficient method available.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buffer, offset)
    }
    #[cfg(windows)]
    {
        let mut bytes_read = 0;
        while bytes_read < buffer.len() {
            let read = file.seek_read(&mut buffer[bytes_read..], offset + bytes_read as u64)?;
            if read == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            bytes_read += read;
        }
        Ok(())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        use std::io::SeekFrom;
        let mut file_ref = file;
        file_ref.seek(SeekFrom::Start(offset))?;
        file_ref.read_exact(buffer)
    }
}

#[cfg(unix)]
fn read_into(file: &File, buf: &mut BufferMut<u8>, offset: u64, length: usize) -> io::Result<()> {
    let dst = &mut buf.spare_capacity_mut()[..length];
    let mut filled = 0;
    while filled < length {
        let pos = offset
            .checked_add(filled as u64)
            .ok_or(io::ErrorKind::InvalidInput)?;
        match rustix::io::pread(file, &mut dst[filled..], pos) {
            Ok(([], _)) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok((bytes, _)) => filled += bytes.len(),
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(err.into()),
        }
    }
    // SAFETY: pread filled exactly `length` bytes of spare capacity.
    unsafe { buf.set_len(buf.len() + filled) };
    Ok(())
}

#[cfg(not(unix))]
fn read_into(file: &File, buf: &mut BufferMut<u8>, offset: u64, length: usize) -> io::Result<()> {
    let start = buf.len();
    buf.push_n(0, length);
    read_exact_at(file, &mut buf.as_mut_slice()[start..], offset)
}

/// Reads exactly the requested range into an aligned host buffer.
pub(crate) async fn read_file_range(
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    request: ReadAtRequest,
) -> VortexResult<BufferHandle> {
    handle
        .spawn_blocking(move || {
            let mut buf = allocator.with_capacity_aligned(request.length, request.alignment);
            read_into(&file, &mut buf, request.offset, request.length)?;
            Ok(BufferHandle::new_host(buf.freeze()))
        })
        .await
}

struct ReadEntry {
    index: usize,
    offset: u64,
    length: usize,
    buf: BufferMut<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_file_scattered(
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    sub_ranges: Arc<[ReadAtRequest]>,
) -> VortexResult<CoalescedReadResult> {
    handle
        .spawn_blocking(move || {
            let mut entries: Vec<_> = sub_ranges
                .iter()
                .enumerate()
                .map(|(index, sub)| ReadEntry {
                    index,
                    offset: sub.offset,
                    length: sub.length,
                    buf: allocator.with_capacity_aligned(sub.length, sub.alignment),
                })
                .collect();

            #[cfg(any(
                all(target_os = "linux", target_pointer_width = "64"),
                all(target_os = "macos", target_arch = "aarch64")
            ))]
            let bytes_read = vectored::read_entries(&file, &mut entries)?;

            #[cfg(not(any(
                all(target_os = "linux", target_pointer_width = "64"),
                all(target_os = "macos", target_arch = "aarch64")
            )))]
            let bytes_read = entries.iter_mut().try_fold(0, |bytes, entry| {
                read_into(&file, &mut entry.buf, entry.offset, entry.length)?;
                Ok::<_, io::Error>(bytes + entry.length as u64)
            })?;

            let mut results: Vec<Option<VortexResult<BufferHandle>>> =
                (0..entries.len()).map(|_| None).collect();
            for entry in entries {
                results[entry.index] = Some(Ok(BufferHandle::new_host(entry.buf.freeze())));
            }
            Ok(CoalescedReadResult::Scattered(
                results
                    .into_iter()
                    .map(|res| res.vortex_expect("every sub-range was initialized"))
                    .collect(),
                bytes_read,
            ))
        })
        .await
}

// preadv is available on macOS starting with 11.0, the first Apple Silicon release.
#[cfg(any(
    all(target_os = "linux", target_pointer_width = "64"),
    all(target_os = "macos", target_arch = "aarch64")
))]
mod vectored {
    use std::fs::File;
    use std::io;
    use std::mem::MaybeUninit;
    use std::os::fd::AsRawFd;

    use vortex_error::VortexExpect;

    use super::ReadEntry;
    use super::read_into;

    const MAX_GAP_TO_BRIDGE: usize = 64 * 1024;
    const MAX_IOV: usize = 512;

    pub(super) fn read_entries(file: &File, entries: &mut [ReadEntry]) -> io::Result<u64> {
        if !entries.is_sorted_by_key(|entry| entry.offset) {
            entries.sort_unstable_by_key(|entry| entry.offset);
        }

        let mut scratch = Vec::<u8>::new();
        let mut bytes_read = 0;
        let mut idx = 0;
        while idx < entries.len() {
            let first = &entries[idx];
            if first.length == 0 {
                idx += 1;
                continue;
            }

            let mut cursor = first
                .offset
                .checked_add(first.length as u64)
                .ok_or(io::ErrorKind::InvalidInput)?;
            let mut iov_count = 1;
            let mut scratch_used = 0;
            let mut run_end = idx + 1;
            while run_end < entries.len() {
                let entry = &entries[run_end];
                if entry.length == 0 {
                    run_end += 1;
                    continue;
                }
                let Some(gap) = entry.offset.checked_sub(cursor) else {
                    break;
                };
                let Ok(gap) = usize::try_from(gap) else {
                    break;
                };
                let next_count = iov_count + 1 + usize::from(gap > 0);
                if next_count > MAX_IOV || gap > MAX_GAP_TO_BRIDGE - scratch_used {
                    break;
                }
                scratch_used += gap;
                iov_count = next_count;
                cursor = entry
                    .offset
                    .checked_add(entry.length as u64)
                    .ok_or(io::ErrorKind::InvalidInput)?;
                run_end += 1;
            }

            if iov_count == 1 {
                let entry = &mut entries[idx];
                read_into(file, &mut entry.buf, entry.offset, entry.length)?;
            } else {
                scratch.reserve(scratch_used);
                preadv_exact(
                    file,
                    &mut entries[idx..run_end],
                    &mut scratch.spare_capacity_mut()[..scratch_used],
                    iov_count,
                )?;
            }
            bytes_read += cursor - entries[idx].offset;
            idx = run_end;
        }
        Ok(bytes_read)
    }

    fn iovec(bytes: &mut [MaybeUninit<u8>]) -> libc::iovec {
        libc::iovec {
            iov_base: bytes.as_mut_ptr().cast(),
            iov_len: bytes.len(),
        }
    }

    fn preadv_exact(
        file: &File,
        entries: &mut [ReadEntry],
        mut scratch: &mut [MaybeUninit<u8>],
        iov_count: usize,
    ) -> io::Result<()> {
        let mut iovecs = Vec::with_capacity(iov_count);
        let mut offset = entries[0].offset;
        let mut pos = offset;
        for entry in entries.iter_mut() {
            if entry.length == 0 {
                continue;
            }
            let gap = usize::try_from(entry.offset - pos).vortex_expect("gap checked above");
            if gap > 0 {
                let (gap_slice, rest) = scratch.split_at_mut(gap);
                scratch = rest;
                iovecs.push(iovec(gap_slice));
            }
            iovecs.push(iovec(&mut entry.buf.spare_capacity_mut()[..entry.length]));
            pos = entry.offset + entry.length as u64;
        }

        let mut remaining = iovecs.as_mut_slice();
        while !remaining.is_empty() {
            let count = remaining
                .len()
                .try_into()
                .vortex_expect("bounded by MAX_IOV");
            let pos = libc::off_t::try_from(offset).map_err(|_| io::ErrorKind::InvalidInput)?;
            // SAFETY: The iovecs borrow disjoint, writable regions of the buffers and scratch.
            // All allocations stay live and untouched until the synchronous read completes.
            let read = unsafe { libc::preadv(file.as_raw_fd(), remaining.as_ptr(), count, pos) };
            if read < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if read == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }

            offset += read as u64;
            let mut read = usize::try_from(read).vortex_expect("positive byte count");
            while !remaining.is_empty() && read >= remaining[0].iov_len {
                read -= remaining[0].iov_len;
                remaining = &mut remaining[1..];
            }
            if read > 0 {
                remaining[0].iov_base = remaining[0].iov_base.wrapping_byte_add(read);
                remaining[0].iov_len -= read;
            }
        }

        for entry in entries {
            // SAFETY: preadv consumed every iovec, including exactly `length` spare bytes
            // for each non-empty entry. Errors return before any lengths are advanced.
            unsafe { entry.buf.set_len(entry.buf.len() + entry.length) };
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_file_coalesced(
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    coalesced: CoalescedReadAtRequest,
) -> VortexResult<CoalescedReadResult> {
    if coalesced.sub_ranges.is_empty() {
        let buffer = read_file_range(file, handle, allocator, coalesced.request).await?;
        Ok(CoalescedReadResult::Single(buffer))
    } else {
        read_file_scattered(file, handle, allocator, coalesced.sub_ranges).await
    }
}

/// Default number of concurrent requests to allow for local file I/O.
pub const DEFAULT_CONCURRENCY: usize = 32;

/// An adapter type wrapping a [`File`] to implement [`VortexReadAt`].
pub struct FileReadAt {
    uri: Arc<str>,
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
}

impl FileReadAt {
    /// Open a file for reading.
    pub fn open(path: impl AsRef<Path>, handle: Handle) -> VortexResult<Self> {
        Self::open_with_allocator(path, handle, BufferAllocatorRef::statically_allocated())
    }

    /// Open a file for reading using a custom writable buffer allocator.
    pub fn open_with_allocator(
        path: impl AsRef<Path>,
        handle: Handle,
        allocator: BufferAllocatorRef,
    ) -> VortexResult<Self> {
        let path = path.as_ref();
        let uri = path.to_string_lossy().to_string().into();
        Ok(Self::from_file(
            Arc::new(File::open(path)?),
            uri,
            handle,
            allocator,
        ))
    }

    /// Read an already open `file`, identified by `uri`, using a custom writable buffer
    /// allocator.
    ///
    /// Readers that must read the same file as another reader share its open file: a path can
    /// be replaced between opens.
    pub fn from_file(
        file: Arc<File>,
        uri: Arc<str>,
        handle: Handle,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self {
            uri,
            file,
            handle,
            allocator,
        }
    }
}

impl VortexReadAt for FileReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn cache_scope(&self) -> CacheScope {
        CacheScope::LocalFileSystem
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        Some(CoalesceConfig::file())
    }

    fn concurrency(&self) -> usize {
        DEFAULT_CONCURRENCY
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let file = Arc::clone(&self.file);
        async move {
            let metadata = file.metadata()?;
            Ok(metadata.len())
        }
        .boxed()
    }

    /// Reads the generation of the open file handle, so a path that was replaced after the open
    /// cannot give the generation of a different file.
    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        let file = Arc::clone(&self.file);
        async move {
            let metadata = file.metadata()?;
            Ok(Some(FileGeneration::from_std_metadata(&metadata)))
        }
        .boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        read_file_range(
            Arc::clone(&self.file),
            self.handle.clone(),
            self.allocator.clone(),
            ReadAtRequest::new(offset, length, alignment),
        )
        .boxed()
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        let reads = requests
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, coalesced)| {
                let file = Arc::clone(&self.file);
                let handle = self.handle.clone();
                let allocator = self.allocator.clone();
                async move {
                    let result = read_file_coalesced(file, handle, allocator, coalesced).await;
                    (index, result)
                }
            })
            .collect::<Vec<_>>();
        stream::iter(reads)
            .buffer_unordered(self.concurrency().max(1))
            .boxed()
    }
}

#[cfg(test)]
#[cfg(feature = "tokio")]
mod tests {
    use std::fs;

    use tempfile::tempdir;
    use vortex_buffer::Alignment;

    use super::*;
    use crate::runtime::tokio::TokioRuntime;

    fn assert_tight_backing(buf: &vortex_buffer::ByteBuffer) {
        let slack = buf
            .alignment()
            .as_usize()
            .max(Alignment::DEFAULT_ALIGNMENT.as_usize());
        assert!(
            buf.backing_capacity() <= buf.len() + slack,
            "expected tight backing: len={}, backing_capacity={}, alignment={}",
            buf.len(),
            buf.backing_capacity(),
            buf.alignment()
        );
    }

    #[tokio::test]
    async fn file_read_coalesced_scatters_into_tight_buffers() -> VortexResult<()> {
        let dir = tempdir()?;
        let path = dir.path().join("scatter.bin");
        let data: Vec<u8> = (0..(160 * 1024usize))
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        fs::write(&path, &data)?;

        let reader = FileReadAt::open(&path, TokioRuntime::current())?;
        let sub_ranges: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(100, 32, Alignment::new(8)),
            ReadAtRequest::new(132, 48, Alignment::new(64)),
            ReadAtRequest::new(500, 0, Alignment::new(64)),
            ReadAtRequest::new(1024, 128, Alignment::new(4096)),
            ReadAtRequest::new(1088, 96, Alignment::new(64)),
            ReadAtRequest::new(120 * 1024, 256, Alignment::new(64)),
        ]);
        let coalesced = CoalescedReadAtRequest::coalesced(
            ReadAtRequest::new(0, 120 * 1024 + 256, Alignment::new(4096)),
            Arc::clone(&sub_ranges),
        );

        let mut results = reader
            .read_coalesced(Arc::from([coalesced]))
            .collect::<Vec<_>>()
            .await;
        assert_eq!(results.len(), 1);
        let (index, res) = results.pop().unwrap();
        assert_eq!(index, 0);
        let CoalescedReadResult::Scattered(buffers, bytes) = res? else {
            panic!("expected scattered result from FileReadAt");
        };
        let expected = 32 + 48 + 128 + 96 + 256;
        #[cfg(any(
            all(target_os = "linux", target_pointer_width = "64"),
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        let expected = expected + (1024 - 180);
        assert_eq!(bytes, expected);
        assert_eq!(buffers.len(), sub_ranges.len());

        for (sub, buf_res) in sub_ranges.iter().zip(buffers) {
            let buf = buf_res?.to_host().await;
            let start = usize::try_from(sub.offset).unwrap();
            assert_eq!(buf.as_slice(), &data[start..start + sub.length]);
            assert!(sub.alignment.is_ptr_aligned(buf.as_ptr()));
            assert_tight_backing(&buf);
        }
        Ok(())
    }

    #[tokio::test]
    async fn file_reads_at_eof() -> VortexResult<()> {
        let dir = tempdir()?;
        let path = dir.path().join("short.bin");
        fs::write(&path, b"0123456789")?;

        let reader = FileReadAt::open(&path, TokioRuntime::current())?;
        let alignment = Alignment::new(4096);
        let tail = reader.read_at(8, 2, alignment).await?.to_host().await;
        assert_eq!(tail.as_slice(), b"89");
        assert!(alignment.is_ptr_aligned(tail.as_ptr()));
        assert!(reader.read_at(8, 3, alignment).await.is_err());

        let coalesced = CoalescedReadAtRequest::coalesced(
            ReadAtRequest::new(0, 16, Alignment::none()),
            Arc::from([
                ReadAtRequest::new(0, 4, Alignment::none()),
                ReadAtRequest::new(8, 8, Alignment::none()),
            ]),
        );
        let mut results = reader
            .read_coalesced(Arc::from([coalesced]))
            .collect::<Vec<_>>()
            .await;
        assert_eq!(results.len(), 1);
        assert!(results.pop().unwrap().1.is_err());
        Ok(())
    }
}
