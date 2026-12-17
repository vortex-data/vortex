// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Immutable externally owned encoded ranges; a miss never reads the file.

use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::SegmentSpec;
use vortex::io::VortexReadAt;
use vortex::layout::segments::SegmentFuture;
use vortex::layout::segments::SegmentId;
use vortex::layout::segments::SegmentSource;

use crate::CudaDeviceBuffer;
use crate::stream::VortexCudaStream;

/// A resident byte range. Location 0 is device memory, 1 is pinned host memory.
#[derive(Clone, Copy)]
pub struct ResidentRange {
    /// Byte offset in the original file.
    pub offset: u64,
    /// Byte length of the range.
    pub length: u64,
    /// Immutable external address, represented as an integer for thread-safe transport.
    pub ptr: usize,
    /// 0 for device, 1 for pinned host.
    pub location: i32,
    /// CUDA device ordinal (required to match the reader).
    pub device_ordinal: i32,
}

struct ResidentOwner {
    keepalive: Option<Arc<dyn Send + Sync>>,
    stream: VortexCudaStream,
}

impl Drop for ResidentOwner {
    fn drop(&mut self) {
        // Decoders and Arrow imports can consume these bytes on other streams. This also
        // protects pinned sources if an H2D future is cancelled before completion.
        if let Err(error) = self.stream.context().synchronize() {
            tracing::error!(%error, "resident teardown failed; retaining external owner");
            if let Some(owner) = self.keepalive.take() {
                let _retained = std::mem::ManuallyDrop::new(owner);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct ResidentReadAt {
    ranges: Arc<[ResidentRange]>,
    owner: Arc<ResidentOwner>,
    file_size: u64,
    device_ranges: Arc<[Option<BufferHandle>]>,
}

impl ResidentReadAt {
    /// # Safety
    /// Ranges must remain immutable, allocated and accessible until `keepalive` is released.
    pub(crate) unsafe fn new(
        mut ranges: Vec<ResidentRange>,
        keepalive: Arc<dyn Send + Sync>,
        file_size: u64,
        stream: VortexCudaStream,
    ) -> VortexResult<Self> {
        let owner = Arc::new(ResidentOwner {
            keepalive: Some(keepalive),
            stream,
        });
        ranges.sort_by_key(|r| r.offset);
        let device_ordinal = i32::try_from(owner.stream.context().ordinal())?;
        let mut previous_end = 0;
        for range in &ranges {
            let end = range.offset.checked_add(range.length).ok_or_else(
                || vortex_err!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident range overflow at {}", range.offset))),
            )?;
            vortex_ensure!(range.length > 0 && range.offset >= previous_end && end <= file_size,
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid or overlapping resident range at {}", range.offset)));
            let len = usize::try_from(range.length)?;
            vortex_ensure!(range.ptr != 0 && len <= isize::MAX as usize && range.ptr.checked_add(len).is_some(),
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid resident pointer at {}", range.offset)));
            vortex_ensure!(range.location == 0 || range.location == 1,
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid resident location {}", range.location)));
            vortex_ensure!(range.device_ordinal == device_ordinal,
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident range at {} belongs to device {}, reader uses {}",
                range.offset, range.device_ordinal, owner.stream.context().ordinal())));
            previous_end = end;
        }
        // The minimal resident view has no producer event. Establish readiness once here,
        // including external uploads on a different stream. Final release fences this same
        // context in ResidentOwner::drop; every view retains that owner.
        if ranges.iter().any(|range| range.location == 0) {
            owner
                .stream
                .context()
                .synchronize()
                .map_err(|e| vortex_err!("resident readiness: {e}"))?;
        }
        // Wrap immutable device ranges once. These wrappers cannot free external storage and
        // retain the final context fence through owner; they are safe for concurrent readers.
        let device_ranges = ranges
            .iter()
            .map(|range| {
                if range.location != 0 {
                    return Ok(None);
                }
                let len = usize::try_from(range.length)?;
                // SAFETY: Validated above and retained through every slice of this wrapper.
                let buffer = unsafe {
                    CudaDeviceBuffer::from_external(
                        range.ptr as u64,
                        len,
                        &owner.stream,
                        Arc::clone(&owner) as Arc<dyn Send + Sync>,
                    )
                };
                Ok(Some(BufferHandle::new_device(Arc::new(buffer))))
            })
            .collect::<VortexResult<Vec<_>>>()?
            .into();
        Ok(Self {
            device_ranges,
            ranges: ranges.into(),
            owner,
            file_size,
        })
    }
}

// An immutable host view over already-pinned bytes, used only by pin-time deserialization.
struct ResidentHostBytes {
    ptr: usize,
    len: usize,
    _owner: Arc<ResidentOwner>,
}
impl AsRef<[u8]> for ResidentHostBytes {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: The opener's contract guarantees initialized immutable bytes for this owner.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl ResidentReadAt {
    fn metadata_segment(&self, offset: u64, length: usize) -> VortexResult<Option<BufferHandle>> {
        let Some(index) = self
            .ranges
            .partition_point(|r| r.offset <= offset)
            .checked_sub(1)
        else {
            return Ok(None);
        };
        let range = self.ranges[index];
        let end = offset
            .checked_add(length as u64)
            .ok_or_else(|| vortex_err!("resident metadata overflow"))?;
        if end > range.offset + range.length {
            return Ok(None);
        }
        let start = usize::try_from(offset - range.offset)?;
        if let Some(buffer) = &self.device_ranges[index] {
            return Ok(Some(buffer.slice(start..start + length)));
        }
        let host = ResidentHostBytes {
            ptr: range.ptr + start,
            len: length,
            _owner: Arc::clone(&self.owner),
        };
        Ok(Some(BufferHandle::new_host(
            vortex::buffer::ByteBuffer::from(bytes::Bytes::from_owner(host)),
        )))
    }
}

impl VortexReadAt for ResidentReadAt {
    fn concurrency(&self) -> usize {
        1
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let size = self.file_size;
        async move { Ok(size) }.boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let ranges = Arc::clone(&self.ranges);
        let device_ranges = Arc::clone(&self.device_ranges);
        let owner = Arc::clone(&self.owner);
        async move {
            let end = offset.checked_add(length as u64)
                .ok_or_else(|| vortex_err!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident read overflow at {offset}"))))?;
            let index = ranges.partition_point(|range| range.offset <= offset).checked_sub(1)
                .ok_or_else(|| vortex_err!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident data-plane miss at offset {offset}, length {length}"))))?;
            let range = &ranges[index];
            vortex_ensure!(end <= range.offset + range.length,
                External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident data-plane miss at offset {offset}, length {length}")));
            let start = usize::try_from(offset - range.offset)?;
            if range.location == 0 {
                let buffer = device_ranges[index].as_ref()
                    .ok_or_else(|| vortex_err!("missing resident device wrapper"))?
                    .slice(start..start + length);
                vortex_ensure!(buffer.alignment().is_aligned_to(alignment),
                    External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident range at {offset} does not satisfy alignment {alignment}")));
                Ok(buffer)
            } else {
                let mut output = owner.stream.device_alloc::<u8>(length)?;
                // SAFETY: The opener guarantees initialized pinned bytes; owner retains them.
                let source = unsafe { std::slice::from_raw_parts((range.ptr + start) as *const u8, length) };
                // SAFETY: Every output slice retains the immutable source owner, whose drop
                // synchronizes the context before releasing the pinned allocation.
                unsafe { owner.stream.memcpy_htod_async(source, &mut output) }
                    .map_err(|e| vortex_err!("resident H2D at offset {offset}: {e}"))?;
                let buffer = CudaDeviceBuffer::from_allocation(output).with_owner(owner);
                let buffer = BufferHandle::new_device(Arc::new(buffer));
                vortex_ensure!(buffer.alignment().is_aligned_to(alignment),
                    External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("resident upload at {offset} does not satisfy alignment {alignment}")));
                Ok(buffer)
            }
        }.boxed()
    }
}

/// Resident reads need neither coalescing nor a background I/O task. In particular, queuing
/// cancellation on a caller-driven runtime would retain the ranges until the next runtime call.
pub(crate) struct ResidentSegmentSource {
    segments: Arc<[SegmentSpec]>,
    reader: ResidentReadAt,
    arrays: crate::resident_array::ResidentArrays,
}

impl ResidentSegmentSource {
    pub(crate) fn new(segments: Arc<[SegmentSpec]>, reader: ResidentReadAt) -> Self {
        Self {
            segments,
            reader,
            arrays: Default::default(),
        }
    }
}

impl ResidentSegmentSource {
    pub(crate) fn prepare_arrays(
        &mut self,
        layout: &dyn vortex::layout::DynLayout,
        control: &[bool],
        session: &vortex::session::VortexSession,
    ) -> VortexResult<()> {
        if let Some(flat) = layout.as_opt::<crate::layout::CudaFlat>() {
            let id = flat.segment_id();
            if !control.get(*id as usize).copied().unwrap_or(true) {
                let spec = &self.segments[*id as usize];
                if let Some(segment) = self
                    .reader
                    .metadata_segment(spec.offset, spec.length as usize)?
                {
                    self.arrays.prepare(id, flat, segment, session)?;
                }
            }
        }
        for child in layout.children()? {
            self.prepare_arrays(child.as_ref(), control, session)?;
        }
        Ok(())
    }
}

impl SegmentSource for ResidentSegmentSource {
    fn request_array(
        &self,
        id: SegmentId,
        tree: &vortex::buffer::ByteBuffer,
    ) -> Option<BoxFuture<'static, VortexResult<vortex::array::ArrayRef>>> {
        self.arrays.request(id, tree, || self.request(id))
    }

    fn request(&self, id: SegmentId) -> SegmentFuture {
        let Some(segment) = self.segments.get(*id as usize) else {
            return async move { Err(vortex_err!("Missing resident segment: {id}")) }.boxed();
        };
        self.reader
            .read_at(segment.offset, segment.length as usize, segment.alignment)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::buffer::DeviceBuffer;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DecimalDType;
    use vortex::extension::datetime::TimeUnit;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::runtime::current::CurrentThreadRuntime;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::layout::layouts::zoned::LegacyStats;
    use vortex::layout::layouts::zoned::Zoned;
    use vortex::session::VortexSession;
    use vortex::temporal::arrays::TemporalArray;
    use vortex_cuda_driver::DevicePtr;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::CudaBufferExt;
    use crate::CudaOpenOptionsExt;
    use crate::CudaSession;
    use crate::CudaSessionExt;
    use crate::executor::CudaArrayExt;
    use crate::layout::cuda_write_strategy;
    use crate::layout::register_cuda_layout;

    pub(crate) fn resident_ranges(
        segments: &[SegmentSpec],
        base: usize,
        location: i32,
        stream: &VortexCudaStream,
    ) -> VortexResult<Vec<ResidentRange>> {
        let device_ordinal = i32::try_from(stream.context().ordinal())?;
        segments
            .iter()
            .filter(|segment| segment.length != 0)
            .map(|segment| {
                Ok(ResidentRange {
                    offset: segment.offset,
                    length: u64::from(segment.length),
                    ptr: base + usize::try_from(segment.offset)?,
                    location,
                    device_ordinal,
                })
            })
            .collect()
    }

    #[rstest::rstest]
    #[case::prepared_cuda(false, true)]
    #[case::unprepared_cuda(false, false)]
    #[case::prepared_none(true, true)]
    #[case::unprepared_none(true, false)]
    #[crate::test]
    fn resident_device_and_pinned_host_scans_match_file(
        #[case] uncompressed: bool,
        #[case] prepared: bool,
    ) -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?.with_integration_options(
                crate::IntegrationOptions {
                    prepared_scans: prepared,
                    ..Default::default()
                },
            )?);
        register_cuda_layout(&session);
        runtime.block_on(async {
            let mut fields = vec![(
                "ids",
                PrimitiveArray::from_iter((0..4096i64).map(|i| i * 7 + i % 3)).into_array(),
            )];
            if uncompressed {
                fields.extend([
                    (
                        "text",
                        VarBinViewArray::from_iter_nullable_str((0..4096).map(|i| {
                            (i % 5 != 0).then_some(if i % 3 == 0 { "alpha" } else { "beta" })
                        }))
                        .into_array(),
                    ),
                    (
                        "money",
                        DecimalArray::from_iter(
                            (0..4096).map(|i| i128::from(i) * 123),
                            DecimalDType::new(15, 2),
                        )
                        .into_array(),
                    ),
                    (
                        "flag",
                        BoolArray::from_iter((0..4096).map(|i| (i % 7 != 0).then_some(i % 3 == 0)))
                            .into_array(),
                    ),
                    (
                        "day",
                        TemporalArray::new_date(
                            PrimitiveArray::from_iter(0..4096i32).into_array(),
                            TimeUnit::Days,
                        )
                        .into_array(),
                    ),
                ]);
            }
            let input = StructArray::from_fields(&fields)?.into_array();
            let mut bytes = ByteBufferMut::empty();
            let strategy = if uncompressed {
                crate::layout::cuda_write_strategy_with_profile(
                    &session,
                    4096,
                    crate::layout::CudaCompressionProfile::None,
                )
            } else {
                cuda_write_strategy(&session, 4096)
            };
            session
                .write_options()
                .with_strategy(strategy)
                .write(&mut bytes, input.clone().to_array_stream())
                .await?;
            let bytes = bytes.freeze();
            let mut path = tempfile::NamedTempFile::new()?;
            path.write_all(bytes.as_ref())?;
            let mut ctx =
                CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
            let file = session
                .open_options()
                .with_cuda()
                .open_path(path.path())
                .await?;
            let expected = file
                .scan()?
                .into_array_stream()?
                .read_all()
                .await?
                .execute_cuda(&mut ctx)
                .await?
                .into_host(ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(expected.clone(), input, &mut session.create_execution_ctx());
            let stream = session.cuda_session().stream()?;
            for location in [0, 1] {
                let (ptr, owner): (usize, Arc<dyn Send + Sync>) = if location == 0 {
                    let mut device = stream.device_alloc::<u8>(bytes.len())?;
                    stream
                        .memcpy_htod(bytes.as_ref(), &mut device)
                        .map_err(|e| vortex_err!("{e}"))?;
                    stream.synchronize().map_err(|e| vortex_err!("{e}"))?;
                    let (ptr, _) = device
                        .device_ptr(&stream)
                        .map_err(vortex::error::VortexError::external)?;
                    (usize::try_from(ptr)?, Arc::new(device))
                } else {
                    let mut pinned = session
                        .cuda_session()
                        .pinned_buffer_pool()
                        .get(bytes.len())?;
                    pinned.as_mut_slice().copy_from_slice(bytes.as_ref());
                    (pinned.as_mut_slice().as_ptr() as usize, Arc::new(pinned))
                };
                // Resident segments only: footer and all other control reads still use the file.
                let ranges = resident_ranges(file.footer().segment_map(), ptr, location, &stream)?;
                let allocations_before = session.cuda_session().pinned_buffer_pool().stats().allocs;
                // SAFETY: The source retains the initialized allocation until all reads finish.
                let resident = unsafe {
                    session.open_options().with_cuda().open_resident(
                        path.path(),
                        ranges.clone(),
                        Arc::clone(&owner),
                    )
                }
                .await?;
                assert!(resident.layout_reader()?.is_resident());
                let mut layouts = vec![Arc::clone(resident.footer().layout())];
                let mut leaves = 0;
                while let Some(layout) = layouts.pop() {
                    if layout.is::<Zoned>() || layout.is::<LegacyStats>() {
                        if let Some(data) = layout.slot(0)? {
                            layouts.push(data);
                        }
                        continue;
                    }
                    if let Some(flat) = layout.as_opt::<crate::layout::CudaFlat>() {
                        leaves += 1;
                        assert_eq!(
                            resident
                                .segment_source()
                                .request_array(flat.segment_id(), flat.array_tree())
                                .is_some(),
                            prepared
                        );
                    }
                    layouts.extend(layout.children()?);
                }
                assert!(leaves > 0);
                let actual = resident
                    .scan()?
                    .into_array_stream()?
                    .read_all()
                    .await?
                    .execute_cuda(&mut ctx)
                    .await?
                    .into_host(ctx.execution_ctx())
                    .await?
                    .into_array();
                assert_arrays_eq!(actual, expected, &mut session.create_execution_ctx());
                assert_eq!(
                    session.cuda_session().pinned_buffer_pool().stats().allocs,
                    allocations_before,
                    "resident reads must not allocate intermediate pinned staging"
                );
                // Keep one byte per segment: metadata opens, but complete data reads must fail.
                let incomplete_ranges = ranges
                    .into_iter()
                    .map(|range| ResidentRange { length: 1, ..range })
                    .collect();
                // SAFETY: The same initialized allocations remain retained by owner.
                let incomplete = unsafe {
                    session.open_options().with_cuda().open_resident(
                        path.path(),
                        incomplete_ranges,
                        owner,
                    )
                }
                .await?;
                let error = incomplete
                    .scan()?
                    .into_array_stream()?
                    .read_all()
                    .await
                    .err()
                    .ok_or_else(|| {
                        vortex_err!("incomplete resident scan unexpectedly succeeded")
                    })?;
                assert!(
                    error
                        .to_string()
                        .contains("resident data-plane miss at offset"),
                    "{error}"
                );
            }
            Ok(())
        })
    }

    #[crate::test]
    fn resident_file_drop_releases_owner_without_runtime_progress() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?);
        register_cuda_layout(&session);
        for location in [0, 1] {
            for scan in [false, true] {
                let (resident, owner) = runtime.block_on(async {
                    let input = StructArray::from_fields(&[(
                        "ids",
                        PrimitiveArray::from_iter((0..4096i64).map(|i| i * 7 + i % 3)).into_array(),
                    )])?
                    .into_array();
                    let mut bytes = ByteBufferMut::empty();
                    session
                        .write_options()
                        .with_strategy(cuda_write_strategy(&session, 4096))
                        .write(&mut bytes, input.clone().to_array_stream())
                        .await?;
                    let bytes = bytes.freeze();
                    let file = session.open_options().open_buffer(bytes.clone())?;
                    let stream = session.cuda_session().stream()?;
                    let (ptr, owner): (usize, Arc<dyn Send + Sync>) = if location == 0 {
                        let mut device = stream.device_alloc::<u8>(bytes.len())?;
                        stream
                            .memcpy_htod(bytes.as_ref(), &mut device)
                            .map_err(|e| vortex_err!("{e}"))?;
                        stream.synchronize().map_err(|e| vortex_err!("{e}"))?;
                        let (ptr, _) = device
                            .device_ptr(&stream)
                            .map_err(vortex::error::VortexError::external)?;
                        (usize::try_from(ptr)?, Arc::new(device))
                    } else {
                        let mut pinned = session
                            .cuda_session()
                            .pinned_buffer_pool()
                            .get(bytes.len())?;
                        pinned.as_mut_slice().copy_from_slice(bytes.as_ref());
                        (pinned.as_mut_slice().as_ptr() as usize, Arc::new(pinned))
                    };
                    let weak = Arc::downgrade(&owner);
                    let ranges =
                        resident_ranges(file.footer().segment_map(), ptr, location, &stream)?;
                    // SAFETY: Bytes and all resident ranges describe the same immutable file.
                    let resident = unsafe {
                        session
                            .open_options()
                            .with_cuda()
                            .open_resident_read(bytes, ranges, owner)
                    }
                    .await?;
                    if scan {
                        let mut ctx = CudaSession::create_execution_ctx(&session)?
                            .with_require_gpu_decode(true);
                        let actual = resident
                            .scan()?
                            .into_array_stream()?
                            .read_all()
                            .await?
                            .execute_cuda(&mut ctx)
                            .await?
                            .into_host(ctx.execution_ctx())
                            .await?
                            .into_array();
                        assert_arrays_eq!(actual, input, &mut session.create_execution_ctx());
                    }
                    Ok::<_, vortex::error::VortexError>((resident, weak))
                })?;
                // Keep the session and runtime alive but idle, as after the last C++ FFI call.
                // There must be no executor call, polling loop or extra wait after dropping.
                assert!(owner.strong_count() > 0);
                drop(resident);
                assert_eq!(owner.strong_count(), 0, "location={location}, scan={scan}");
            }
        }
        Ok(())
    }

    #[crate::test]
    fn resident_device_slices_retain_owner_and_misses_error() -> VortexResult<()> {
        let session = crate::cuda_session();
        let stream = session.cuda_session().stream()?;
        let mut device = stream.device_alloc::<u8>(128)?;
        let bytes = (0..128u8).collect::<Vec<_>>();
        stream
            .memcpy_htod(&bytes, &mut device)
            .map_err(|e| vortex_err!("{e}"))?;
        stream.synchronize().map_err(|e| vortex_err!("{e}"))?;
        let (ptr, _) = device
            .device_ptr(&stream)
            .map_err(vortex::error::VortexError::external)?;
        let owner = Arc::new(device);
        let weak = Arc::downgrade(&owner);
        let ranges = vec![ResidentRange {
            offset: 32,
            length: 128,
            ptr: usize::try_from(ptr)?,
            location: 0,
            device_ordinal: i32::try_from(stream.context().ordinal())?,
        }];
        // SAFETY: Initialized device storage is transferred to the reader's keepalive.
        let reader = unsafe { ResidentReadAt::new(ranges, owner, 256, stream) }?;
        let buffer = futures::executor::block_on(reader.read_at(48, 32, Alignment::new(16)))?;
        assert_eq!(buffer.cuda_device_address()?, ptr + 16);
        for (offset, length) in [(0, 1), (159, 2), (u64::MAX, 2)] {
            let error =
                futures::executor::block_on(reader.read_at(offset, length, Alignment::of::<u8>()))
                    .err()
                    .ok_or_else(|| vortex_err!("resident miss unexpectedly succeeded"))?;
            assert!(error.to_string().contains(&offset.to_string()), "{error}");
        }
        assert!(futures::executor::block_on(reader.read_at(33, 8, Alignment::new(8))).is_err());
        drop(reader);
        assert!(weak.upgrade().is_some());
        assert_eq!(
            buffer.try_to_host_sync()?.as_ref(),
            &(16..48u8).collect::<Vec<_>>()
        );
        drop(buffer);
        assert!(weak.upgrade().is_none());
        Ok(())
    }
    #[crate::test]
    fn resident_host_overlapping_requests_have_independent_uploads() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?);
        register_cuda_layout(&session);
        runtime.block_on(async {
            let input = StructArray::from_fields(&[(
                "ids",
                PrimitiveArray::from_iter(0..4096i64).into_array(),
            )])?
            .into_array();
            let mut bytes = ByteBufferMut::empty();
            session
                .write_options()
                .with_strategy(cuda_write_strategy(&session, 4096))
                .write(&mut bytes, input.to_array_stream())
                .await?;
            let bytes = bytes.freeze();
            let file = session.open_options().open_buffer(bytes.clone())?;
            let stream = session.cuda_session().stream()?;
            let slow = VortexCudaStream::new(
                stream
                    .context()
                    .new_stream()
                    .map_err(|e| vortex_err!("{e}"))?,
                None,
            );
            let fast = VortexCudaStream::new(
                stream
                    .context()
                    .new_stream()
                    .map_err(|e| vortex_err!("{e}"))?,
                None,
            );
            let mut pinned = session
                .cuda_session()
                .pinned_buffer_pool()
                .get(bytes.len())?;
            pinned.as_mut_slice().copy_from_slice(bytes.as_ref());
            let ptr = pinned.as_mut_slice().as_ptr() as usize;
            let ranges = resident_ranges(file.footer().segment_map(), ptr, 1, &stream)?;
            // SAFETY: Ranges and control reader describe the same immutable owned bytes.
            let resident = unsafe {
                session.open_options().with_cuda().open_resident_read(
                    bytes.clone(),
                    ranges,
                    Arc::new(pinned),
                )
            }
            .await?;
            let mut checked = 0;
            for (id, segment) in file.footer().segment_map().iter().enumerate() {
                if segment.length == 0 {
                    continue;
                }
                // Register both requests before either is polled, reproducing SharedSegmentSource
                // deduplication. Control-plane segments may legitimately stay on the host.
                let id = SegmentId::from(u32::try_from(id)?);
                let first = resident.segment_source().request(id);
                let second = resident.segment_source().request(id);
                let (first, second) = futures::future::try_join(first, second).await?;
                if !first.is_on_device() {
                    continue;
                }
                assert_ne!(
                    first.cuda_device_address()?,
                    second.cuda_device_address()?,
                    "overlapping host scans must not share an uploaded CudaSlice"
                );
                stream.synchronize().map_err(|e| vortex_err!("{e}"))?;
                let mut slow_result = slow.device_alloc::<u8>(first.len())?;
                let mut fast_result = fast.device_alloc::<u8>(second.len())?;
                slow.memcpy_dtod(&first.cuda_view::<u8>()?, &mut slow_result)
                    .map_err(|e| vortex_err!("{e}"))?;
                fast.memcpy_dtod(&second.cuda_view::<u8>()?, &mut fast_result)
                    .map_err(|e| vortex_err!("{e}"))?;
                drop(first);
                drop(second);
                // Exercise reuse while the slow reader may still be enqueued.
                let mut churn = fast.device_alloc::<u8>(segment.length as usize)?;
                fast.memset_zeros(&mut churn)
                    .map_err(|e| vortex_err!("{e}"))?;
                let start = usize::try_from(segment.offset)?;
                let expected = &bytes.as_ref()[start..start + segment.length as usize];
                assert_eq!(
                    CudaDeviceBuffer::from_allocation(slow_result)
                        .copy_to_host(Alignment::of::<u8>())?
                        .await?
                        .as_ref(),
                    expected
                );
                assert_eq!(
                    CudaDeviceBuffer::from_allocation(fast_result)
                        .copy_to_host(Alignment::of::<u8>())?
                        .await?
                        .as_ref(),
                    expected
                );
                checked += 1;
            }
            assert!(
                checked > 0,
                "fixture must exercise resident data-plane uploads"
            );
            Ok(())
        })
    }
}
