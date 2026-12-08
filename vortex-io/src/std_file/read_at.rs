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

use crate::CoalesceConfig;
use crate::CoalescedReadAtRequest;
use crate::CoalescedReadAtStream;
use crate::CoalescedReadResult;
use crate::ReadAtRequest;
use crate::VortexReadAt;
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

/// Maximum total gap bytes bridged with a scratch buffer in one `preadv` call.
///
/// Gaps larger than this start a new `preadv` inside the same blocking task so the kernel does not
/// copy large unused ranges into userspace.
#[cfg(unix)]
const MAX_GAP_TO_BRIDGE: usize = 64 * 1024;

/// Maximum `iovec` entries per `preadv` call (safely below POSIX `IOV_MAX` = 1024).
#[cfg(unix)]
const MAX_IOV: usize = 512;

#[cfg(unix)]
fn preadv_exact(
    file: &File,
    mut iovecs: &mut [io::IoSliceMut<'_>],
    mut offset: u64,
) -> io::Result<()> {
    while !iovecs.is_empty() {
        match rustix::io::preadv(file, iovecs, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole vectored buffer",
                ));
            }
            Ok(mut read) => {
                offset += read as u64;
                while !iovecs.is_empty() && read >= iovecs[0].len() {
                    read -= iovecs[0].len();
                    iovecs = &mut iovecs[1..];
                }
                if !iovecs.is_empty() && read > 0 {
                    iovecs[0].advance(read);
                }
            }
            Err(rustix::io::Errno::INTR) => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

/// Reads multiple target sub-ranges from `file` directly into per-sub-range buffers inside a single
/// blocking task.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_file_scattered(
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    sub_ranges: Arc<[ReadAtRequest]>,
) -> VortexResult<CoalescedReadResult> {
    handle
        .spawn_blocking(move || {
            let mut entries: Vec<(usize, u64, BufferMut<u8>)> = sub_ranges
                .iter()
                .enumerate()
                .map(|(idx, sub)| {
                    let buf = if sub.length == 0 {
                        BufferMut::empty_aligned_in(sub.alignment, allocator.clone())
                    } else {
                        let mut buf =
                            allocator.with_capacity_aligned::<u8>(sub.length, sub.alignment);
                        // SAFETY: every byte in `buf` is initialized by `read_exact_at` or
                        // `preadv_exact` before this closure returns `Ok`.
                        unsafe { buf.set_len(sub.length) };
                        buf
                    };
                    (idx, sub.offset, buf)
                })
                .collect();

            if !entries.is_sorted_by_key(|(_, offset, _)| *offset) {
                entries.sort_unstable_by_key(|(_, offset, _)| *offset);
            }

            #[cfg(unix)]
            read_entries_vectored(&file, &mut entries)?;

            #[cfg(not(unix))]
            for (_, offset, buf) in &mut entries {
                if !buf.is_empty() {
                    read_exact_at(&file, buf.as_mut_slice(), *offset)?;
                }
            }

            let mut results: Vec<Option<VortexResult<BufferHandle>>> =
                (0..entries.len()).map(|_| None).collect();
            for (orig_idx, _, buf) in entries {
                results[orig_idx] = Some(Ok(BufferHandle::new_host(buf.freeze())));
            }
            Ok(CoalescedReadResult::Scattered(
                results
                    .into_iter()
                    .map(|res| res.vortex_expect("every sub-range was initialized"))
                    .collect(),
            ))
        })
        .await
}

#[cfg(unix)]
fn read_entries_vectored(
    file: &File,
    entries: &mut [(usize, u64, BufferMut<u8>)],
) -> io::Result<()> {
    let mut scratch = Vec::new();
    let mut idx = 0;

    while idx < entries.len() {
        if entries[idx].2.is_empty() {
            idx += 1;
            continue;
        }

        let run_start = idx;
        let run_offset = entries[run_start].1;
        let mut cursor = run_offset + entries[run_start].2.len() as u64;
        let mut iov_count = 1usize;
        let mut scratch_used = 0usize;
        let mut run_end = run_start + 1;

        while run_end < entries.len() {
            let (_, offset, buf) = &entries[run_end];
            let offset = *offset;
            if buf.is_empty() {
                run_end += 1;
                continue;
            }
            if offset < cursor {
                // Overlapping range: start a fresh preadv at its offset.
                break;
            }
            let Ok(gap) = usize::try_from(offset - cursor) else {
                break;
            };
            if gap == 0 {
                if iov_count + 1 > MAX_IOV {
                    break;
                }
                iov_count += 1;
            } else if scratch_used.saturating_add(gap) <= MAX_GAP_TO_BRIDGE
                && iov_count + 2 <= MAX_IOV
            {
                scratch_used += gap;
                iov_count += 2;
            } else {
                break;
            }
            cursor = offset + buf.len() as u64;
            run_end += 1;
        }

        if iov_count == 1 {
            read_exact_at(file, entries[run_start].2.as_mut_slice(), run_offset)?;
        } else {
            if scratch.len() < scratch_used {
                scratch.resize(scratch_used, 0);
            }
            let mut scratch_rest = &mut scratch[..scratch_used];
            let mut iovecs = Vec::with_capacity(iov_count);
            let mut pos = run_offset;
            for (_, offset, buf) in &mut entries[run_start..run_end] {
                if buf.is_empty() {
                    continue;
                }
                let offset = *offset;
                let gap = usize::try_from(offset - pos).vortex_expect("gap checked above");
                if gap > 0 {
                    let (gap_slice, rest) = scratch_rest.split_at_mut(gap);
                    scratch_rest = rest;
                    iovecs.push(io::IoSliceMut::new(gap_slice));
                }
                let len = buf.len() as u64;
                iovecs.push(io::IoSliceMut::new(buf.as_mut_slice()));
                pos = offset + len;
            }
            preadv_exact(file, &mut iovecs, run_offset)?;
        }

        idx = run_end;
    }

    Ok(())
}

/// Reads a single [`CoalescedReadAtRequest`] from `file` directly into exact-sized buffers.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_file_coalesced(
    file: Arc<File>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    coalesced: CoalescedReadAtRequest,
) -> VortexResult<CoalescedReadResult> {
    if coalesced.sub_ranges.is_empty() {
        let req = coalesced.request;
        let buffer = handle
            .spawn_blocking(move || {
                let mut buffer = allocator.with_capacity_aligned::<u8>(req.length, req.alignment);
                // SAFETY: read_exact_at initializes every byte before the buffer is frozen.
                unsafe { buffer.set_len(req.length) };
                read_exact_at(&file, buffer.as_mut_slice(), req.offset)?;
                VortexResult::Ok(BufferHandle::new_host(buffer.freeze()))
            })
            .await?;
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

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let file = Arc::clone(&self.file);
        let handle = self.handle.clone();
        let allocator = self.allocator.clone();
        async move {
            handle
                .spawn_blocking(move || {
                    let mut buffer = allocator.with_capacity_aligned::<u8>(length, alignment);
                    // SAFETY: read_exact_at initializes every byte before the buffer is frozen.
                    unsafe { buffer.set_len(length) };
                    read_exact_at(&file, buffer.as_mut_slice(), offset)?;
                    Ok(BufferHandle::new_host(buffer.freeze()))
                })
                .await
        }
        .boxed()
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        let reads = requests
            .iter()
            .cloned()
            .map(|coalesced| {
                let file = Arc::clone(&self.file);
                let handle = self.handle.clone();
                let allocator = self.allocator.clone();
                async move {
                    let request = coalesced.request;
                    let result = read_file_coalesced(file, handle, allocator, coalesced).await;
                    (request, result)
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
        // Mix: contiguous, small gap (bridged by preadv), large gap (> 64 KiB, split preadv),
        // overlapping range, empty range, and varying alignments.
        let sub_ranges: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(100, 32, Alignment::new(8)),
            ReadAtRequest::new(132, 48, Alignment::new(64)),
            ReadAtRequest::new(500, 0, Alignment::new(64)),
            ReadAtRequest::new(1024, 128, Alignment::new(4096)),
            ReadAtRequest::new(1088, 96, Alignment::new(64)), // overlaps previous
            ReadAtRequest::new(120 * 1024, 256, Alignment::new(64)), // > 64 KiB gap
        ]);
        let coalesced = CoalescedReadAtRequest::coalesced(
            ReadAtRequest::new(0, 120 * 1024 + 256, Alignment::new(4096)),
            Arc::clone(&sub_ranges),
        );

        let mut results = reader
            .read_coalesced(Arc::from([coalesced.clone()]))
            .collect::<Vec<_>>()
            .await;
        assert_eq!(results.len(), 1);
        let (req, res) = results.pop().unwrap();
        assert_eq!(req, coalesced.request);
        let CoalescedReadResult::Scattered(buffers) = res? else {
            panic!("expected scattered result from FileReadAt");
        };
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
    async fn file_read_coalesced_reports_eof() -> VortexResult<()> {
        let dir = tempdir()?;
        let path = dir.path().join("short.bin");
        fs::write(&path, b"0123456789")?;

        let reader = FileReadAt::open(&path, TokioRuntime::current())?;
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
