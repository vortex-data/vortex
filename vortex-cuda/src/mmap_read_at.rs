// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Read-only file mappings exposed as GPU-readable segments on pageable-access devices.

use std::fs::File;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use memmap2::MmapOptions;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::io::CoalesceConfig;
use vortex::io::VortexReadAt;

use crate::CudaDeviceBuffer;
use crate::stream::VortexCudaStream;

#[derive(Clone)]
pub(crate) struct MmapDeviceReadAt {
    buffer: BufferHandle,
    uri: Arc<str>,
}

impl MmapDeviceReadAt {
    pub(crate) fn from_file(
        file: &File,
        uri: Arc<str>,
        stream: VortexCudaStream,
    ) -> VortexResult<Self> {
        vortex_ensure!(file.metadata()?.len() != 0, External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "cannot mmap an empty Vortex file"));
        // SAFETY: Like retained Vortex footers, this source requires immutable input files.
        // Every returned slice retains the mapping until GPU consumers finish using it.
        let mapping = unsafe { MmapOptions::new().map(file)? };
        let buffer = CudaDeviceBuffer::from_mmap(mapping, &stream)?;
        Ok(Self {
            buffer: BufferHandle::new_device(Arc::new(buffer)),
            uri,
        })
    }
}

fn read_range(offset: u64, length: usize, file_len: usize) -> VortexResult<Range<usize>> {
    let start = usize::try_from(offset)
        .map_err(|_| vortex_err!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "mmap offset exceeds address space")))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| vortex_err!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "mmap read range overflow")))?;
    vortex_ensure!(end <= file_len, External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "mmap read extends past end of file"));
    Ok(start..end)
}

impl VortexReadAt for MmapDeviceReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        // Slicing does no I/O: the GPU faults in file pages when it consumes them.
        None
    }

    fn concurrency(&self) -> usize {
        1 // Range slicing is immediate; concurrency is in the consuming GPU work.
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let len = self.buffer.len() as u64;
        async move { Ok(len) }.boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let buffer = self.buffer.clone();
        async move {
            let range = read_range(offset, length, buffer.len())?;
            let slice = buffer.slice(range);
            vortex_ensure!(
                slice.alignment().is_aligned_to(alignment),
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("mmap segment does not satisfy requested alignment {alignment}")));
            Ok(slice)
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use vortex::array::buffer::DeviceBuffer;
    use vortex_cuda_driver::CudaContext;
    use vortex_cuda_driver::sys;

    use super::*;
    use crate::CudaBufferExt;

    #[test]
    fn ranges_reject_overflow_and_out_of_file_reads() -> VortexResult<()> {
        assert_eq!(read_range(3, 5, 8)?, 3..8);
        assert_eq!(read_range(8, 0, 8)?, 8..8);
        assert!(read_range(9, 0, 8).is_err());
        assert!(read_range(7, 2, 8).is_err());
        assert!(read_range(u64::MAX, 2, 8).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device; also checks explicit rejection without pageable access"]
    fn mmap_slices_borrow_and_retain_read_only_mapping() -> VortexResult<()> {
        let context = CudaContext::new(0).map_err(|e| vortex_err!("{e}"))?;
        let stream =
            VortexCudaStream::new(context.new_stream().map_err(|e| vortex_err!("{e}"))?, None);
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&(0..128u8).collect::<Vec<_>>())?;
        let opened = MmapDeviceReadAt::from_file(
            file.as_file(),
            file.path().to_string_lossy().into_owned().into(),
            stream,
        );
        let supported = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)
            .map_err(|e| vortex_err!("{e}"))?
            == 1;
        if !supported {
            assert!(
                opened
                    .err()
                    .is_some_and(|e| e.to_string().contains("pageable memory access"))
            );
            return Ok(());
        }
        let reader = opened?;
        let base = reader.buffer.cuda_device_address()?;
        let slice = futures::executor::block_on(reader.read_at(16, 32, Alignment::new(16)))?;
        assert_eq!(slice.cuda_device_address()?, base + 16);
        assert!(futures::executor::block_on(reader.read_at(1, 8, Alignment::new(8))).is_err());
        drop(reader);
        let mut buffer = slice
            .unwrap_device()
            .as_any()
            .downcast_ref::<CudaDeviceBuffer>()
            .ok_or_else(|| vortex_err!("expected CUDA buffer"))?
            .clone();
        assert!(buffer.with_view_mut::<u8, _>(|_| ()).is_none());
        let bytes = buffer.copy_to_host_sync(Alignment::of::<u8>())?;
        assert_eq!(bytes.as_ref(), &(16..48u8).collect::<Vec<_>>());

        let consumer = context.new_stream().map_err(|e| vortex_err!("{e}"))?;
        let mut copied = consumer
            .alloc_zeros::<u8>(32)
            .map_err(|e| vortex_err!("{e}"))?;
        VortexCudaStream::new(Arc::clone(&consumer), None)
            .memcpy_dtod(&buffer.as_view::<u8>(), &mut copied)
            .map_err(|e| vortex_err!("{e}"))?;
        // Release the last mapping owner with a read queued on a different stream.
        // Teardown must finish that read before munmap; the destination outlives the source.
        drop(buffer);
        let copied = consumer
            .clone_dtoh(&copied)
            .map_err(|e| vortex_err!("{e}"))?;
        assert_eq!(copied, (16..48u8).collect::<Vec<_>>());
        assert_eq!(std::fs::read(file.path())?, (0..128u8).collect::<Vec<_>>());
        Ok(())
    }
}
