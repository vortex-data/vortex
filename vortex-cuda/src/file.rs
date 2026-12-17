// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA-aware Vortex file opening.

mod prepared;
use std::any::Any;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use futures::FutureExt;
use prepared::ResidentPlans;
pub(crate) use prepared::ResidentScanRequest;
use vortex::array::MaskFuture;
use vortex::array::arrays::Filter;
use vortex::array::expr::BoundExpression;
use vortex::array::memory::MemorySessionExt;
use vortex::dtype::DType;
use vortex::dtype::FieldMask;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::file::VortexFile;
use vortex::file::VortexOpenOptions;
use vortex::io::VortexReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::io::std_file::FileReadAt;
use vortex::layout::ArrayFuture;
use vortex::layout::DynLayout;
use vortex::layout::LayoutReader;
use vortex::layout::LayoutReaderRef;
use vortex::layout::RowSplits;
use vortex::layout::SplitRange;
use vortex::layout::layouts::list::List;
use vortex::layout::layouts::list::OFFSETS_CHILD_INDEX;
use vortex::layout::layouts::zoned::LegacyStats;
use vortex::layout::layouts::zoned::Zoned;
use vortex::layout::scan::split_by::SplitBy;
use vortex::layout::segment_hints::SegmentHintCollector;
use vortex::layout::segments::SegmentFuture;
use vortex::layout::segments::SegmentId;
use vortex::layout::segments::SegmentSource;
use vortex::mask::Mask;
use vortex::session::SessionExt;
use vortex::session::VortexSession;

use crate::CudaSession;
use crate::CudaSessionExt;
use crate::DevicePlacingReadAt;
use crate::PooledFileReadAt;
use crate::PooledFileReadAtOptions;
use crate::layout::register_cuda_layout;
use crate::pinned::PinnedByteBufferPool;
use crate::stream::VortexCudaStream;

/// Extension trait for opening CUDA-readable files from [`VortexOpenOptions`].
pub trait CudaOpenOptionsExt {
    /// Configure the opener to keep control-plane segments on the host and read data-plane
    /// segments into CUDA device memory.
    fn with_cuda(self) -> CudaOpenOptions;
}

impl CudaOpenOptionsExt for VortexOpenOptions {
    fn with_cuda(self) -> CudaOpenOptions {
        CudaOpenOptions {
            inner: self,
            read_at_options: PooledFileReadAtOptions::default(),
        }
    }
}

/// CUDA-aware Vortex file open options.
///
/// Construct this adapter with [`CudaOpenOptionsExt::with_cuda`]. Standard file options should be
/// configured before calling `with_cuda`.
pub struct CudaOpenOptions {
    inner: VortexOpenOptions,
    read_at_options: PooledFileReadAtOptions,
}

impl CudaOpenOptions {
    /// Configure how the pooled data-plane reader opens and reads the local file.
    ///
    /// Footer, zone-map and list-offset reads continue to use the standard buffered host reader.
    pub fn with_read_at_options(mut self, options: PooledFileReadAtOptions) -> Self {
        self.read_at_options = options;
        self
    }

    /// Open a local Vortex file for CUDA execution.
    ///
    /// The footer, zone-map and list-offset segments are read through the ordinary host path. All
    /// other file segments are staged through the session-scoped pinned buffer pool and
    /// transferred to the device.
    ///
    /// The session must already hold CUDA state (for example from
    /// [`CudaSession::create_execution_ctx`]); the opener never creates it, so a CPU-only session
    /// fails with an invalid-argument error. Scans of the returned file may project and restrict
    /// row ranges. Filters and selections fail with an invalid-argument error, because CPU
    /// predicate and selection evaluation cannot read device-resident blocks; filter on the device
    /// after export.
    /// Device-resident blocks have no CPU decode fallback, so an encoding or expression without
    /// a CUDA kernel (for example a dictionary of structs, or the validity merge for a nullable
    /// struct nested in a nullable struct) fails when the scan is exported.
    pub async fn open_path(self, path: impl AsRef<Path>) -> VortexResult<VortexFile> {
        let path = path.as_ref().to_owned();
        let read_at_options = self.read_at_options;
        let control_options = self.control_options()?;
        let file = File::open(&path)?;
        let control_source = FileReadAt::from_file(
            Arc::new(file.try_clone()?),
            Arc::from(path.to_string_lossy().into_owned()),
            control_options.session().handle(),
            control_options.session().allocator(),
        );
        let control_file = control_options.open(Arc::new(control_source)).await?;
        self.route_data_plane(control_file, |session, pool, stream| {
            let reader = PooledFileReadAt::from_file(
                &path,
                &file,
                session.handle(),
                pool,
                stream,
                read_at_options,
            )?;
            let reader = if read_at_options.is_direct_io() {
                reader
            } else {
                reader.with_mapped_copy(&file, &session.cuda_session())?
            };
            Ok(Arc::new(reader))
        })
        .await
    }

    /// Open a local immutable file with data segments read directly by CUDA from an mmap.
    ///
    /// Requires Linux and CUDA pageable-memory access (HMM or hardware coherence). There is no
    /// pinned staging, explicit H2D copy, O_DIRECT, or fallback to buffered device placement.
    /// Metadata routing and scan restrictions are the same as [`Self::open_path`]. The file must
    /// not be modified or truncated while any source, array or exported batch remains alive.
    /// The final mapping release synchronizes its CUDA context before unmapping.
    /// Pooled reader options do not apply to this separate opener.
    pub async fn open_mmap_path(self, path: impl AsRef<Path>) -> VortexResult<VortexFile> {
        #[cfg(target_os = "linux")]
        {
            let path = path.as_ref().to_owned();
            let options = self.control_options()?;
            let file = Arc::new(File::open(&path)?);
            let uri: Arc<str> = path.to_string_lossy().into_owned().into();
            let control = FileReadAt::from_file(
                Arc::clone(&file),
                Arc::clone(&uri),
                options.session().handle(),
                options.session().allocator(),
            );
            let control_file = options.open(Arc::new(control)).await?;
            self.route_data_plane(control_file, |_, _, stream| {
                crate::mmap_read_at::MmapDeviceReadAt::from_file(&file, uri, stream)
            })
            .await
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            vortex_bail!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "CUDA mmap is only supported on Linux"))
        }
    }

    /// Open immutable externally owned data ranges, retaining normal file reads for metadata.
    /// Data reads outside the supplied ranges fail; there is no file fallback.
    ///
    /// # Safety
    /// Every range must be allocated, immutable and accessible on this session's device until
    /// the last reference to `keepalive` is released. Host ranges must be CUDA page-locked.
    pub async unsafe fn open_resident(
        self,
        path: impl AsRef<Path>,
        ranges: Vec<crate::ResidentRange>,
        keepalive: Arc<dyn Send + Sync>,
    ) -> VortexResult<VortexFile> {
        let session = self.inner.session();
        let reader = Arc::new(FileReadAt::open_with_allocator(
            path,
            session.handle(),
            session.allocator(),
        )?);
        // SAFETY: Forward the caller's storage and lifetime contract.
        unsafe { self.open_resident_read(reader, ranges, keepalive).await }
    }

    /// Open a resident data plane with metadata from the same retained reader that supplied
    /// its bytes. No pathname is reopened, even if the original path has been replaced.
    ///
    /// # Safety
    /// The reader and resident ranges must describe the same immutable file generation.
    /// Range storage must satisfy the lifetime and placement contract of [`Self::open_resident`].
    pub async unsafe fn open_resident_read<R: VortexReadAt + Clone>(
        self,
        reader: R,
        ranges: Vec<crate::ResidentRange>,
        keepalive: Arc<dyn Send + Sync>,
    ) -> VortexResult<VortexFile> {
        let file_size = reader.size().await?;
        let control_file = self
            .control_options()?
            .with_file_size(file_size)
            .open_read(reader)
            .await?;
        let prepared = control_file
            .session()
            .cuda_session()
            .integration_options()
            .prepared_scans;
        let device_resident = !ranges.is_empty() && ranges.iter().all(|range| range.location == 0);
        let stream = control_file.session().cuda_session().stream()?;
        // SAFETY: Forward the caller's range-lifetime contract to the reader.
        let reader = unsafe {
            crate::resident_read_at::ResidentReadAt::new(ranges, keepalive, file_size, stream)
        }?;
        // Bypass FileSegmentSource and all data caches: the ranges are already resident. Its
        // background driver otherwise retains the reader on the idle caller-driven FFI runtime.
        // Each request owns its host upload. Sharing an upload across scan streams would
        // overwrite the driver's single consumer event and could free it under a slower reader.
        let mut data = crate::resident_read_at::ResidentSegmentSource::new(
            Arc::clone(control_file.footer().segment_map()),
            reader,
        );
        // Decode only resident CUDA-flat metadata, before publishing the source to scan tasks.
        if prepared {
            let control_segments = control_plane_segments(
                control_file.footer().layout().as_ref(),
                control_file.footer().segment_map().len(),
            )?;
            data.prepare_arrays(
                control_file.footer().layout().as_ref(),
                &control_segments,
                control_file.session(),
            )?;
        }
        let data = Arc::new(data);
        let control = control_file.segment_source();
        route_segment_sources(control_file, control, data, true, device_resident)
    }

    /// Open a Vortex file over a caller-supplied reader for CUDA execution.
    ///
    /// The footer, zone-map and list-offset segments are read through `reader` and kept on the
    /// host. All other segments are read through the same `reader`, so its I/O stack and any
    /// cache it fronts supply the bytes, then staged through the session-scoped pinned pool to the
    /// device. Session requirements and scan restrictions follow [`Self::open_path`].
    pub async fn open_read<R: VortexReadAt + Clone>(self, reader: R) -> VortexResult<VortexFile> {
        let control_file = self.control_options()?.open_read(reader.clone()).await?;
        self.route_data_plane(control_file, |_, pool, stream| {
            Ok(DevicePlacingReadAt::new(reader, pool, stream))
        })
        .await
    }

    /// Open separate control and data readers over the same immutable generation.
    /// Device results from `data` pass through placement without host staging.
    pub async fn open_read_with_data<C: VortexReadAt + Clone, D: VortexReadAt + Clone>(
        self,
        control: C,
        data: D,
    ) -> VortexResult<VortexFile> {
        let control_file = self.control_options()?.open_read(control).await?;
        self.route_data_plane(control_file, |_, pool, stream| {
            Ok(DevicePlacingReadAt::new(data, pool, stream))
        })
        .await
    }

    /// Check for existing CUDA state, register the CUDA-flat layout and return the options for
    /// the host control-plane file. Fails before any I/O on a session without CUDA state.
    fn control_options(&self) -> VortexResult<VortexOpenOptions> {
        let session = self.inner.session();
        vortex_ensure!(
            session.get_opt::<CudaSession>().is_some(),
            External: std::io::Error::new(std::io::ErrorKind::InvalidInput, "Vortex session has no CUDA state; create it before opening a CUDA file"));
        let prepared = session.cuda_session().integration_options().prepared_scans;
        if !prepared
            || session
                .get_opt::<vortex::layout::ScanPreparationOptions>()
                .is_some()
        {
            session.register(vortex::layout::ScanPreparationOptions { enabled: prepared });
        }
        register_cuda_layout(session);
        Ok(self.inner.clone())
    }

    /// Open a nonresident data plane over a device-placing reader. All openers share the
    /// control/data routing and scan restrictions through `route_segment_sources`.
    async fn route_data_plane<R: VortexReadAt + Clone>(
        self,
        control_file: VortexFile,
        data_reader: impl FnOnce(
            &VortexSession,
            Arc<PinnedByteBufferPool>,
            VortexCudaStream,
        ) -> VortexResult<R>,
    ) -> VortexResult<VortexFile> {
        let footer = control_file.footer().clone();
        let session = control_file.session().clone();
        // `control_options` checked that CUDA state exists, so this never creates it.
        let cuda_session = session.cuda_session();
        let stream = cuda_session.stream()?;
        let pool = Arc::clone(cuda_session.staging_buffer_pool());
        drop(cuda_session);

        // A host cache cannot front the data source: cached host buffers would violate the CUDA
        // source's device-placement contract. It remains enabled on the control-plane source.
        let data_file = self
            .inner
            .without_segment_cache()
            .with_footer(footer)
            .open_read(data_reader(&session, pool, stream)?)
            .await?;
        let data = data_file.segment_source();
        route_segment_sources(data_file, control_file.segment_source(), data, false, false)
    }
}

fn route_segment_sources(
    file: VortexFile,
    control: Arc<dyn SegmentSource>,
    data: Arc<dyn SegmentSource>,
    resident: bool,
    device_resident: bool,
) -> VortexResult<VortexFile> {
    let footer = file.footer();
    let control_segments =
        control_plane_segments(footer.layout().as_ref(), footer.segment_map().len())?;
    let routed = Arc::new(RoutingSegmentSource {
        control_segments: control_segments.into(),
        control,
        data,
    });
    let encoded_filters = resident
        && file
            .session()
            .cuda_session()
            .integration_options()
            .encoded_filters;
    let session = file.session().clone();
    let plans = (resident && session.cuda_session().integration_options().prepared_scans)
        .then(|| Arc::new(ResidentPlans::new(device_resident)));
    Ok(file
        .with_segment_source(routed)
        .with_reader_layer(Arc::new(move |reader| {
            Arc::new(DeviceScanReader {
                reader,
                resident,
                encoded_filters,
                session: session.clone(),
                plans: plans.clone(),
            })
        })))
}

/// Resident files with encoded filtering enabled evaluate predicates and row selections on device.
/// Other device files accept projections and row ranges.
struct DeviceScanReader {
    reader: LayoutReaderRef,
    resident: bool,
    encoded_filters: bool,
    session: VortexSession,
    plans: Option<Arc<ResidentPlans>>,
}

const DEVICE_SCAN_REQUESTS: &str =
    "device-placed files support projection and row ranges only; filter and select after export";

impl LayoutReader for DeviceScanReader {
    fn scan_metadata(
        &self,
        projection: &BoundExpression,
        range: &Range<u64>,
        batching: SplitBy,
    ) -> Option<Arc<dyn Any + Send + Sync>> {
        let request =
            self.plans
                .as_ref()?
                .request(self.reader.as_ref(), projection, range, batching)?;
        Some(Arc::new(request))
    }

    fn is_resident(&self) -> bool {
        self.resident
    }
    fn name(&self) -> &Arc<str> {
        self.reader.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        self.reader.dtype()
    }

    fn row_count(&self) -> u64 {
        self.reader.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.reader.register_splits(field_mask, split_range, splits)
    }

    fn register_segment_hints(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<()> {
        self.reader
            .register_segment_hints(field_mask, split_range, hints)
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        if self.encoded_filters {
            // Avoid fetching zone maps when the exact predicate can run on resident data.
            return Ok(MaskFuture::ready(mask));
        }
        vortex_bail!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, DEVICE_SCAN_REQUESTS))
    }

    fn evaluate_filter_together(&self) -> bool {
        self.encoded_filters
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if self.encoded_filters {
            // Build the complete lazy predicate as a projection. The ordinary filter API
            // partitions conjuncts across leaves and combines their host masks; doing that
            // would force one readback per leaf and lose the shared device selection.
            let predicate = self.reader.projection_evaluation(
                row_range,
                expr,
                MaskFuture::new_true(mask.len()),
            )?;
            let session = self.session.clone();
            return Ok(MaskFuture::new(mask.len(), async move {
                let incoming = mask.await?;
                if incoming.all_false() {
                    return Ok(incoming);
                }
                let mut ctx =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                crate::encoded_filter::evaluate_mask(predicate.await?, incoming, &mut ctx).await
            }));
        }
        vortex_bail!(External: std::io::Error::new(std::io::ErrorKind::InvalidInput, DEVICE_SCAN_REQUESTS))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        if self.encoded_filters {
            let array = self.reader.projection_evaluation(row_range, expr, mask)?;
            let session = self.session.clone();
            return Ok(async move {
                let array = array.await?;
                if !array.depth_first_traversal().any(|a| a.is::<Filter>()) {
                    return Ok(array);
                }
                // Host-only leaves (including inlined Constant/FoR children) may use the
                // ordinary lazy layout path. Resolve their filters before carrier inspection.
                let mut ctx =
                    CudaSession::create_execution_ctx(&session)?.with_require_gpu_decode(true);
                let array = crate::encoded_filter::materialize_filters(array, &mut ctx).await?;
                ctx.validate_checked_output().await?;
                Ok(array)
            }
            .boxed());
        }
        let array = self
            .reader
            .projection_evaluation(row_range, expr, mask.clone())?;
        Ok(async move {
            vortex_ensure!(mask.await?.all_true(), External: std::io::Error::new(std::io::ErrorKind::InvalidInput, DEVICE_SCAN_REQUESTS));
            array.await
        }
        .boxed())
    }
}

struct RoutingSegmentSource {
    control_segments: Arc<[bool]>,
    control: Arc<dyn SegmentSource>,
    data: Arc<dyn SegmentSource>,
}

impl SegmentSource for RoutingSegmentSource {
    fn request_array(
        &self,
        id: SegmentId,
        tree: &vortex::buffer::ByteBuffer,
    ) -> Option<futures::future::BoxFuture<'static, VortexResult<vortex::array::ArrayRef>>> {
        if self
            .control_segments
            .get(*id as usize)
            .copied()
            .unwrap_or(false)
        {
            self.control.request_array(id, tree)
        } else {
            self.data.request_array(id, tree)
        }
    }

    fn request(&self, id: SegmentId) -> SegmentFuture {
        let Ok(idx) = usize::try_from(*id) else {
            return self.data.request(id);
        };
        if self.control_segments.get(idx).copied().unwrap_or(false) {
            self.control.request(id)
        } else {
            self.data.request(id)
        }
    }
}

/// Mark the segments that layout readers consume on the CPU: zone maps, which pruning evaluates,
/// and list offsets, whose endpoints bound the elements range of a row-range read. Device export
/// accepts host-resident list offsets.
fn control_plane_segments(layout: &dyn DynLayout, segment_count: usize) -> VortexResult<Vec<bool>> {
    let mut control_segments = vec![false; segment_count];
    mark_control_plane_segments(layout, &mut control_segments)?;
    Ok(control_segments)
}

fn mark_control_plane_segments(
    layout: &dyn DynLayout,
    control_segments: &mut [bool],
) -> VortexResult<()> {
    if layout.is::<Zoned>() || layout.is::<LegacyStats>() {
        let children = layout.children()?;
        let Some((data, zones)) = children.split_first() else {
            vortex_bail!("zone map layout is missing its data child");
        };
        vortex_ensure!(!zones.is_empty(), "zone map layout is missing its zones");
        for zone_map in zones {
            mark_layout_segments(zone_map.as_ref(), control_segments)?;
        }
        mark_control_plane_segments(data.as_ref(), control_segments)?;
        return Ok(());
    }
    if layout.is::<List>() {
        let Some(offsets) = layout.slot(OFFSETS_CHILD_INDEX)? else {
            vortex_bail!("list layout is missing its offsets child");
        };
        mark_layout_segments(offsets.as_ref(), control_segments)?;
    }

    for child in layout.children()? {
        mark_control_plane_segments(child.as_ref(), control_segments)?;
    }
    Ok(())
}

fn mark_layout_segments(layout: &dyn DynLayout, control_segments: &mut [bool]) -> VortexResult<()> {
    for id in layout.segment_ids() {
        let idx = usize::try_from(*id)?;
        let Some(is_control) = control_segments.get_mut(idx) else {
            vortex_bail!("layout references out-of-range segment {id}");
        };
        *is_control = true;
    }

    for child in layout.children()? {
        mark_layout_segments(child.as_ref(), control_segments)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use futures::FutureExt;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ListArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::buffer::BufferHandle;
    use vortex::array::dtype::DType;
    use vortex::array::dtype::Nullability::NonNullable;
    use vortex::array::dtype::PType;
    use vortex::array::dtype::StructFields;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::array::validity::Validity;
    use vortex::buffer::Buffer;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::ByteBufferMut;
    use vortex::compressor::BtrBlocksCompressorBuilder;
    use vortex::editions::ComponentKind;
    use vortex::editions::DEFAULT_PREVIEW_EDITION;
    use vortex::editions::EditionInclusion;
    use vortex::editions::EditionSessionExt;
    use vortex::expr::get_item;
    use vortex::expr::gt;
    use vortex::expr::is_not_null;
    use vortex::expr::lit;
    use vortex::expr::root;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::file::WriteStrategyBuilder;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::runtime::current::CurrentThreadRuntime;
    use vortex::layout::LayoutChildType;
    use vortex::layout::LayoutRef;
    use vortex::layout::layouts::flat::FlatLayout;
    use vortex::layout::layouts::list::ELEMENTS_CHILD_INDEX;
    use vortex::layout::layouts::zoned::ZonedLayout;
    use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
    use vortex::session::registry::ReadContext;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::executor::CudaArrayExt;
    use crate::layout::CudaFlatLayoutStrategy;

    #[derive(Clone)]
    struct RecordingSource {
        requests: Arc<Mutex<Vec<SegmentId>>>,
        value: u8,
    }

    impl RecordingSource {
        fn new(value: u8) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                value,
            }
        }
    }

    impl SegmentSource for RecordingSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requests.lock().push(id);
            let value = self.value;
            async move { Ok(BufferHandle::new_host(ByteBuffer::from(vec![value]))) }.boxed()
        }
    }

    #[tokio::test]
    async fn routes_control_and_data_segments() {
        let control = RecordingSource::new(1);
        let data = RecordingSource::new(2);
        let source = RoutingSegmentSource {
            control_segments: Arc::from([false, true, false]),
            control: Arc::new(control.clone()),
            data: Arc::new(data.clone()),
        };

        let control_buffer = source
            .request(SegmentId::from(1))
            .await
            .unwrap()
            .unwrap_host();
        let data_buffer = source
            .request(SegmentId::from(2))
            .await
            .unwrap()
            .unwrap_host();

        assert_eq!(control_buffer.as_ref(), &[1]);
        assert_eq!(data_buffer.as_ref(), &[2]);
        assert_eq!(*control.requests.lock(), [SegmentId::from(1)]);
        assert_eq!(*data.requests.lock(), [SegmentId::from(2)]);
    }

    #[test]
    fn marks_only_zone_map_subtree_segments_as_control_plane() -> VortexResult<()> {
        let read_ctx = ReadContext::new([]);
        let data_dtype = DType::Primitive(PType::I32, NonNullable);
        let data =
            FlatLayout::new(16, data_dtype, SegmentId::from(0), read_ctx.clone()).into_layout();
        let zones = FlatLayout::new(
            1,
            DType::Struct(StructFields::empty(), NonNullable),
            SegmentId::from(1),
            read_ctx,
        )
        .into_layout();
        let layout =
            ZonedLayout::try_new(data, zones, NonZeroUsize::new(16).unwrap(), Arc::new([]))?
                .into_layout();

        let control_segments = control_plane_segments(layout.as_ref(), 2)?;

        assert_eq!(control_segments, [false, true]);
        Ok(())
    }

    /// A struct with `ids` and a nullable `items` list column of 4 rows. The ids are irregular so
    /// the writer keeps a data buffer (a sequence encoding would have none to place).
    fn list_table() -> VortexResult<ArrayRef> {
        let items = ListArray::try_new(
            PrimitiveArray::from_iter(0i32..6).into_array(),
            PrimitiveArray::from_iter([0u32, 1, 3, 3, 6]).into_array(),
            Validity::from_iter([true, true, false, true]),
            &mut VortexSession::empty().create_execution_ctx(),
        )?;
        Ok(StructArray::from_fields(&[
            (
                "ids",
                PrimitiveArray::from_iter([17i64, 3, 42, 8]).into_array(),
            ),
            (
                "limits",
                PrimitiveArray::from_iter([9i64, 31, 5, 70]).into_array(),
            ),
            ("items", items.into_array()),
        ])?
        .into_array())
    }

    /// Write `array` with list layouts and CUDA-flat (or, with `cuda_flat` false, plain flat)
    /// leaves. List layouts are outside every edition, so the writer disables edition checks.
    async fn list_file_bytes(
        session: &VortexSession,
        array: ArrayRef,
        cuda_flat: bool,
    ) -> VortexResult<ByteBuffer> {
        register_cuda_layout(session);
        session.editions().declare_inclusion(EditionInclusion::new(
            ComponentKind::Layout,
            "vortex.list",
            DEFAULT_PREVIEW_EDITION,
        ))?;
        session.enable_edition(DEFAULT_PREVIEW_EDITION)?;
        let strategy = WriteStrategyBuilder::from_session(session);
        let strategy = if cuda_flat {
            strategy.with_flat_strategy(Arc::new(CudaFlatLayoutStrategy::default()))
        } else {
            strategy
        };
        let strategy = strategy
            .with_compressor(
                BtrBlocksCompressorBuilder::from_session(session)
                    .only_cuda_compatible()
                    .build(),
            )
            .build();
        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .disable_editions()
            .with_strategy(strategy)
            .write(&mut bytes, array.to_array_stream())
            .await?;
        Ok(bytes.freeze())
    }

    /// Collect a subtree's segments; `data_only` skips auxiliary children such as zone maps.
    fn segment_ids(
        layout: &dyn DynLayout,
        data_only: bool,
        out: &mut Vec<usize>,
    ) -> VortexResult<()> {
        for id in layout.segment_ids() {
            out.push(usize::try_from(*id)?);
        }
        for (kind, child) in layout.child_types().zip(layout.children()?) {
            if !(data_only && matches!(kind, LayoutChildType::Auxiliary(_))) {
                segment_ids(child.as_ref(), data_only, out)?;
            }
        }
        Ok(())
    }

    fn find_list(layout: &LayoutRef) -> VortexResult<Option<LayoutRef>> {
        if layout.is::<List>() {
            return Ok(Some(Arc::clone(layout)));
        }
        for child in layout.children()? {
            if let Some(list) = find_list(&child)? {
                return Ok(Some(list));
            }
        }
        Ok(None)
    }

    #[test]
    fn marks_list_offsets_as_control_plane() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with_handle(runtime.handle());
        let bytes = runtime.block_on(list_file_bytes(&session, list_table()?, true))?;
        let file = session.open_options().open_buffer(bytes)?;
        let footer = file.footer();
        let list = find_list(footer.layout())?
            .ok_or_else(|| vortex::error::vortex_err!("writer produced no list layout"))?;
        let (mut offsets, mut elements) = (Vec::new(), Vec::new());
        let child = |idx| {
            list.slot(idx)?
                .ok_or_else(|| vortex::error::vortex_err!("list layout misses child {idx}"))
        };
        segment_ids(child(OFFSETS_CHILD_INDEX)?.as_ref(), false, &mut offsets)?;
        // Element zone maps are control-plane; element data must stay device-placed.
        segment_ids(child(ELEMENTS_CHILD_INDEX)?.as_ref(), true, &mut elements)?;
        assert!(!offsets.is_empty() && !elements.is_empty());

        let control = control_plane_segments(footer.layout().as_ref(), footer.segment_map().len())?;

        assert!(offsets.iter().all(|&id| control[id]));
        assert!(elements.iter().all(|&id| !control[id]));
        Ok(())
    }

    #[test]
    fn openers_require_existing_cuda_state() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with_handle(runtime.handle());
        let bytes = runtime.block_on(list_file_bytes(&session, list_table()?, true))?;

        let read = runtime.block_on(session.open_options().with_cuda().open_read(bytes));
        // The check precedes I/O, so even a missing path reports the absent CUDA state.
        let path = runtime.block_on(
            session
                .open_options()
                .with_cuda()
                .open_path("/nonexistent/vortex-cuda-state.vortex"),
        );

        for result in [read, path] {
            let Err(error) = result else {
                vortex::error::vortex_bail!("opened a CUDA file on a session without CUDA state");
            };
            assert!(error.to_string().contains("no CUDA state"), "{error}");
        }
        assert!(session.get_opt::<CudaSession>().is_none());
        Ok(())
    }

    #[test]
    fn device_scan_reader_allows_ranges_and_rejects_filters_and_selections() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with_handle(runtime.handle());
        let input = list_table()?;
        let bytes = runtime.block_on(list_file_bytes(&session, input.clone(), false))?;
        // A host file behind the device-scan guard: the guard alone decides what is rejected.
        let reader_session = session.clone();
        let file = session
            .open_options()
            .open_buffer(bytes)?
            .with_reader_layer(Arc::new(move |reader| {
                Arc::new(DeviceScanReader {
                    reader,
                    resident: false,
                    encoded_filters: false,
                    session: reader_session.clone(),
                    plans: None,
                })
            }))
            // A later layer composes with the guard instead of replacing it.
            .with_reader_layer(Arc::new(|reader| reader));
        runtime.block_on(async {
            let mut ctx = session.create_execution_ctx();
            let all = file.scan()?.into_array_stream()?.read_all().await?;
            assert_arrays_eq!(all, input, &mut ctx);
            let range = file
                .scan()?
                .with_row_range(1..3)
                .into_array_stream()?
                .read_all()
                .await?;
            assert_arrays_eq!(range, input.slice(1..3)?, &mut ctx);

            let rejected = [
                file.scan()?
                    .with_filter(gt(get_item("ids", root()), lit(10i64)).bind(file.dtype())?),
                file.scan()?.with_filter(
                    gt(get_item("ids", root()), get_item("limits", root())).bind(file.dtype())?,
                ),
                file.scan()?
                    .with_filter(is_not_null(get_item("items", root())).bind(file.dtype())?),
                file.scan()?
                    .with_row_indices(StrictSortedBuffer::try_new(Buffer::from_iter([1u64, 3]))?),
            ];
            for scan in rejected {
                let Err(error) = scan.into_array_stream()?.read_all().await else {
                    vortex::error::vortex_bail!("a filtered or selected device scan succeeded");
                };
                assert!(
                    error.to_string().contains("projection and row ranges only"),
                    "{error}"
                );
            }
            Ok(())
        })
    }

    #[rstest]
    #[case::cuda_flat(true)]
    #[case::flat(false)]
    #[crate::test]
    fn device_reads_list_row_ranges_and_reject_filters(
        #[case] cuda_flat: bool,
    ) -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default()
            .with_handle(runtime.handle())
            .with_some(CudaSession::try_default()?);
        let input = list_table()?;
        runtime.block_on(async {
            let bytes = list_file_bytes(&session, input.clone(), cuda_flat).await?;
            let file = session.open_options().with_cuda().open_read(bytes).await?;

            // A bounded range inside one list block reads the host offsets' endpoints.
            let actual = file
                .scan()?
                .with_row_range(1..3)
                .into_array_stream()?
                .read_all()
                .await?;
            let mut ctx = CudaSession::create_execution_ctx(&session)?;
            let actual = actual
                .execute_cuda(&mut ctx)
                .await?
                .into_host(ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(
                actual,
                input.slice(1..3)?,
                &mut session.create_execution_ctx()
            );

            // Leaf, cross-column and list predicates and a selection all fail at the root reader
            // instead of reaching CPU evaluation of device-resident blocks.
            let filters = [
                gt(get_item("ids", root()), lit(10i64)),
                gt(get_item("ids", root()), get_item("limits", root())),
                is_not_null(get_item("items", root())),
            ];
            let mut scans = Vec::new();
            for filter in filters {
                scans.push(file.scan()?.with_filter(filter.bind(file.dtype())?));
            }
            scans.push(
                file.scan()?
                    .with_row_indices(StrictSortedBuffer::try_new(Buffer::from_iter([1u64, 3]))?),
            );
            for scan in scans {
                let Err(error) = scan.into_array_stream()?.read_all().await else {
                    vortex::error::vortex_bail!("a filtered or selected device scan succeeded");
                };
                assert!(
                    error.to_string().contains("projection and row ranges only"),
                    "{error}"
                );
            }
            Ok(())
        })
    }
}
