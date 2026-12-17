// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A CUDA-optimized flat layout that inlines constant scalars and small FSST tables.

mod plugin;

use std::any::Any;
use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Once;

use async_trait::async_trait;
use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
pub use plugin::CudaFlatLayoutMetadata;
pub use plugin::InlinedBuffer;
use vortex::array::ArrayRef;
use vortex::array::ArrayVTable;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::MaskFuture;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Constant;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::serde::SerializeOptions;
use vortex::array::serde::SerializedArray;
use vortex::array::stats::Precision;
use vortex::array::stats::Stat;
use vortex::array::stats::StatsProvider;
use vortex::array::stats::StatsSetRef;
use vortex::buffer::BufferString;
use vortex::buffer::ByteBuffer;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::DType;
use vortex::dtype::FieldMask;
use vortex::editions::Edition;
use vortex::editions::EditionDeclaration;
use vortex::editions::EditionFamily;
use vortex::editions::EditionId;
use vortex::editions::EditionMember;
use vortex::editions::EditionSessionExt;
use vortex::encodings::fsst::FSST;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_panic;
use vortex::expr::ArrayExprExt;
use vortex::expr::BoundExpression;
use vortex::file::WriteStrategyBuilder;
use vortex::flatbuffers::FlatBuffer;
use vortex::flatbuffers::array as fba;
use vortex::layout::ArrayFuture;
use vortex::layout::Layout;
use vortex::layout::LayoutChildType;
use vortex::layout::LayoutId;
use vortex::layout::LayoutParts;
use vortex::layout::LayoutPluginRef;
use vortex::layout::LayoutReader;
use vortex::layout::LayoutReaderRef;
use vortex::layout::LayoutRef;
use vortex::layout::LayoutStrategy;
use vortex::layout::LayoutWriterContext;
use vortex::layout::RowSplits;
use vortex::layout::SplitRange;
use vortex::layout::VTable;
use vortex::layout::layout_children;
use vortex::layout::segment_hints::SegmentHintCollector;
use vortex::layout::segments::SegmentId;
use vortex::layout::segments::SegmentSinkRef;
use vortex::layout::segments::SegmentSource;
use vortex::layout::sequence::SendableSequentialStream;
use vortex::layout::sequence::SequencePointer;
use vortex::layout::session::LayoutSessionExt;
use vortex::mask::Mask;
use vortex::scalar::Scalar;
use vortex::scalar::ScalarTruncation;
use vortex::scalar::lower_bound;
use vortex::scalar::upper_bound;
use vortex::session::SessionExt;
use vortex::session::SessionVar;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;
use vortex::session::registry::ReadContext;
use vortex::utils::aliases::hash_map::HashMap;

/// CUDA flat layout vtable.
#[derive(Clone, Debug)]
pub struct CudaFlat;

/// Backwards-compatible plugin name.
pub use CudaFlat as CudaFlatLayoutEncoding;

/// CUDA-flat-specific data.
#[derive(Clone, Debug)]
pub struct CudaFlatData {
    segment_id: SegmentId,
    ctx: ReadContext,
    array_tree: ByteBuffer,
    /// Small buffers kept on host, keyed by global buffer index.
    host_buffers: Arc<HashMap<u32, ByteBuffer>>,
}

impl std::fmt::Display for CudaFlatData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "host_buffers: {}", self.host_buffers.len())
    }
}

/// A CUDA-optimized terminal layout.
pub type CudaFlatLayout = Layout<CudaFlat>;

impl CudaFlatData {
    #[inline]
    pub fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    #[inline]
    pub fn array_ctx(&self) -> &ReadContext {
        &self.ctx
    }

    #[inline]
    pub fn array_tree(&self) -> &ByteBuffer {
        &self.array_tree
    }

    #[inline]
    pub fn host_buffers(&self) -> &Arc<HashMap<u32, ByteBuffer>> {
        &self.host_buffers
    }
}

impl VTable for CudaFlat {
    fn supports_segment_hints(&self) -> bool {
        true
    }
    type LayoutData = CudaFlatData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.cuda_flat");
        *ID
    }

    fn child_dtype(_layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        vortex_bail!("CudaFlatLayout has no child {idx}");
    }

    fn child_type(_layout: &Layout<Self>, _idx: usize) -> LayoutChildType {
        vortex_panic!("CudaFlatLayout has no children");
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        _ctx: &vortex::layout::LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(CudaFlatReader {
            layout: layout.clone(),
            name,
            segment_source,
            session: session.clone(),
        }))
    }
}

// Threshold to order filter and apply expression, copied from FlatLayout.
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

pub struct CudaFlatReader {
    layout: CudaFlatLayout,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
}

impl CudaFlatReader {
    fn array_future(&self) -> ArrayFuture {
        if let Some(array) = self
            .segment_source
            .request_array(self.layout.segment_id, &self.layout.array_tree)
        {
            return array;
        }
        let row_count =
            usize::try_from(self.layout.row_count()).vortex_expect("row count must fit in usize");

        let segment_fut = self.segment_source.request(self.layout.segment_id);

        let ctx = self.layout.ctx.clone();
        let session = self.session.clone();
        let dtype = self.layout.dtype().clone();
        let array_tree = self.layout.array_tree.clone();
        let host_buffers = Arc::clone(&self.layout.host_buffers);

        async move {
            let segment = segment_fut.await?;
            let parts = SerializedArray::from_flatbuffer_and_segment_with_overrides(
                array_tree,
                segment,
                &host_buffers,
            )?;
            parts.decode(&dtype, row_count, &ctx, &session)
        }
        .boxed()
    }
}

impl LayoutReader for CudaFlatReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_segment_hints(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        hints: &mut SegmentHintCollector<'_>,
    ) -> VortexResult<()> {
        SegmentHintCollector::check_range(split_range, self.row_count())?;
        if split_range.is_empty() {
            return Ok(());
        }
        if !field_mask.is_empty() {
            hints.push(self.layout.segment_id())?;
        }
        Ok(())
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.layout.row_count())?;
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within CudaFlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within CudaFlatLayout size");
        if mask.peek().is_some_and(Mask::all_false) {
            return Ok(mask);
        }
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }
            let mut array = array.await?;

            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            // Host-backed scans can evaluate the predicate before upload.
            if !array.is_host()
                && session
                    .get_opt::<crate::CudaSession>()
                    .is_some_and(|cuda| cuda.integration_options().encoded_filters)
            {
                let mut cuda = crate::CudaSession::create_execution_ctx(&session)?
                    .with_require_gpu_decode(true);
                let predicate = array.apply_bound(&expr)?;
                return crate::encoded_filter::evaluate_mask(predicate, mask, &mut cuda).await;
            }

            let mask_density = mask.density();
            let array_mask = if mask_density < EXPR_EVAL_THRESHOLD {
                let array = array.apply_bound(&expr)?;
                let array = array.filter(mask.clone())?;
                let mut ctx = session.create_execution_ctx();
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;
                mask.intersect_by_rank(&array_mask)
            } else {
                let array = array.apply_bound(&expr)?;
                let mut ctx = session.create_execution_ctx();
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;
                mask.bitand(&array_mask)
            };

            tracing::debug!(
                "CudaFlat mask evaluation {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                array_mask.density(),
            );

            Ok(array_mask)
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within CudaFlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within CudaFlatLayout size");
        if mask.peek().is_some_and(Mask::all_false) {
            let dtype = expr.dtype().clone();
            return Ok(
                async move { Canonical::try_empty(&dtype).map(IntoArray::into_array) }.boxed(),
            );
        }
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();
        let session = self.session.clone();

        Ok(async move {
            tracing::debug!("CudaFlat array evaluation {} - {}", name, expr);

            let mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }
            let mut array = array.await?;

            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            if !mask.all_true() {
                if !array.is_host()
                    && session
                        .get_opt::<crate::CudaSession>()
                        .is_some_and(|cuda| cuda.integration_options().encoded_filters)
                {
                    let mut ctx = crate::CudaSession::create_execution_ctx(&session)?
                        .with_require_gpu_decode(true);
                    array = crate::encoded_filter::select(array, mask, &mut ctx).await?;
                    ctx.validate_checked_output().await?;
                } else {
                    array = array.filter(mask)?;
                }
            }

            array = array.apply_bound(&expr)?;

            Ok(array)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A [`LayoutStrategy`] that inlines constant scalars and small FSST tables for GPU reads.
#[derive(Clone)]
pub struct CudaFlatLayoutStrategy {
    /// Whether to include padding for memory-mapped reads.
    pub include_padding: bool,
    /// Maximum length of variable length statistics.
    pub max_variable_length_statistics_size: usize,
}

impl Default for CudaFlatLayoutStrategy {
    fn default() -> Self {
        Self {
            include_padding: true,
            max_variable_length_statistics_size: 64,
        }
    }
}

impl CudaFlatLayoutStrategy {
    pub fn with_include_padding(mut self, include_padding: bool) -> Self {
        self.include_padding = include_padding;
        self
    }

    pub fn with_max_variable_length_statistics_size(mut self, size: usize) -> Self {
        self.max_variable_length_statistics_size = size;
        self
    }
}

fn truncate_scalar_stat<F: Fn(Scalar) -> Option<(Scalar, bool)>>(
    statistics: StatsSetRef<'_>,
    stat: Stat,
    truncation: F,
) {
    if let Some(sv) = statistics.get(stat).into_inner() {
        if let Some((truncated_value, truncated)) = truncation(sv) {
            if truncated && let Some(v) = truncated_value.into_value() {
                statistics.set(stat, Precision::Inexact(v));
            }
        } else {
            statistics.clear(stat)
        }
    }
}

#[async_trait]
impl LayoutStrategy for CudaFlatLayoutStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        mut stream: SendableSequentialStream,
        _eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let options = self.clone();
        let Some(chunk) = stream.next().await else {
            vortex_bail!("CudaFlatLayoutStrategy needs a single chunk");
        };
        let (sequence_id, chunk, _) = chunk?.into_parts();
        let row_count = chunk.len() as u64;

        match chunk.dtype() {
            DType::Utf8(n) => {
                truncate_scalar_stat(chunk.statistics(), Stat::Min, |v| {
                    lower_bound(
                        BufferString::from_scalar(v)
                            .vortex_expect("utf8 scalar must be a BufferString"),
                        self.max_variable_length_statistics_size,
                        *n,
                    )
                });
                truncate_scalar_stat(chunk.statistics(), Stat::Max, |v| {
                    upper_bound(
                        BufferString::from_scalar(v)
                            .vortex_expect("utf8 scalar must be a BufferString"),
                        self.max_variable_length_statistics_size,
                        *n,
                    )
                });
            }
            DType::Binary(n) => {
                truncate_scalar_stat(chunk.statistics(), Stat::Min, |v| {
                    lower_bound(
                        ByteBuffer::from_scalar(v)
                            .vortex_expect("binary scalar must be a ByteBuffer"),
                        self.max_variable_length_statistics_size,
                        *n,
                    )
                });
                truncate_scalar_stat(chunk.statistics(), Stat::Max, |v| {
                    upper_bound(
                        ByteBuffer::from_scalar(v)
                            .vortex_expect("binary scalar must be a ByteBuffer"),
                        self.max_variable_length_statistics_size,
                        *n,
                    )
                });
            }
            _ => {}
        }

        let buffers = chunk.serialize(
            ctx.array_ctx(),
            session,
            &SerializeOptions {
                offset: 0,
                include_padding: options.include_padding,
            },
        )?;
        assert!(buffers.len() >= 2);

        // Always store the array tree inline (the cuda path requires it for planning).
        let array_tree = buffers[buffers.len() - 2].clone();
        let read_ctx = ReadContext::new(ctx.array_ctx().to_ids());
        let host_buffers = extract_host_buffers(&buffers, &read_ctx)?;

        let segment_id = segment_sink.write(sequence_id, buffers).await?;

        let None = stream.next().await else {
            vortex_bail!("CudaFlatLayoutStrategy received stream with more than a single chunk");
        };

        Ok(LayoutParts::new(
            CudaFlat,
            stream.dtype().clone(),
            row_count,
            vec![segment_id],
            layout_children(Vec::new()),
            CudaFlatData {
                segment_id,
                ctx: read_ctx,
                array_tree,
                host_buffers: Arc::new(host_buffers),
            },
        )
        .into_layout())
    }
}

/// Bounds footer growth per leaf. Constants are not charged to this budget.
const FSST_INLINE_BYTES_MAX: usize = 4 * 1024;

/// Collect buffers that deserializers need on the host. Use the serialized tree: a serializer
/// can replace the input array's buffers and children when writing an older encoding.
fn extract_host_buffers(
    chunks: &[ByteBuffer],
    ctx: &ReadContext,
) -> VortexResult<HashMap<u32, ByteBuffer>> {
    let aligned = FlatBuffer::align_from(chunks[chunks.len() - 2].clone());
    let tree = fba::root_as_array(aligned.as_ref())?;
    let payloads = serialized_payloads(tree, chunks);
    let mut result = HashMap::new();
    let mut fsst_bytes_left = FSST_INLINE_BYTES_MAX;
    let mut nodes = Vec::from_iter(tree.root());
    while let Some(node) = nodes.pop() {
        nodes.extend(node.children().unwrap_or_default().iter());
        let indices = node.buffers().unwrap_or_default();
        let inlined = match ctx.resolve(node.encoding()) {
            Some(id) if id == Constant.id() => indices.len(),
            Some(id) if id == FSST.id() && indices.len() >= 2 => {
                // Both FSST layouts store symbols and lengths before the codes.
                let symbols = payloads[usize::from(indices.get(0))];
                let lengths = payloads[usize::from(indices.get(1))];
                // Each entry needs at most 10 extra bytes of protobuf framing.
                let cost = symbols.len() + lengths.len() + 2 * 10;
                // Empty tables are never read back, so inlining them saves nothing.
                if !lengths.is_empty() && cost <= fsst_bytes_left {
                    fsst_bytes_left -= cost;
                    2
                } else {
                    0
                }
            }
            _ => 0,
        };
        for idx in indices.iter().take(inlined) {
            let payload = payloads[usize::from(idx)];
            result.insert(u32::from(idx), ByteBuffer::copy_from(payload));
        }
    }
    Ok(result)
}

/// Index payload chunks by wire buffer index. Chunks start with an alignment marker, and each
/// payload may follow a padding chunk.
fn serialized_payloads<'a>(tree: fba::Array<'_>, chunks: &'a [ByteBuffer]) -> Vec<&'a ByteBuffer> {
    let mut chunks = chunks[1..].iter();
    let descriptors = tree.buffers().unwrap_or_default();
    descriptors
        .iter()
        .map(|desc| {
            let payload = chunks
                .nth(usize::from(desc.padding() != 0))
                .vortex_expect("serialized buffer payload");
            debug_assert_eq!(payload.len(), desc.length() as usize);
            payload
        })
        .collect()
}

/// Compression is a write-time fixture choice, independent of runtime integration options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaCompressionProfile {
    /// Existing CUDA-compatible cascading compression.
    #[default]
    Cuda,
    /// Recursively canonical leaves, including validity and zone-map arrays.
    None,
}

/// Select a write-time compression profile without changing row blocking or CUDA-flat leaves.
/// The Cuda profile calls the existing writer unchanged. For None, nonzero block_rows is
/// recommended to compare fixtures with fixed physical block boundaries.
pub fn cuda_write_strategy_with_profile(
    session: &VortexSession,
    block_rows: usize,
    profile: CudaCompressionProfile,
) -> Arc<dyn LayoutStrategy> {
    if profile == CudaCompressionProfile::Cuda {
        return cuda_write_strategy(session, block_rows);
    }
    let mut strategy = WriteStrategyBuilder::from_session(session)
        .with_flat_strategy(Arc::new(CudaFlatLayoutStrategy::default()))
        .with_probe_compressor(BtrBlocksCompressorBuilder::empty().build());
    if block_rows != 0 {
        strategy = strategy
            .with_row_block_size(block_rows)
            .with_data_block_target_bytes(None);
    }
    strategy
        .with_compressor(
            |array: &ArrayRef, ctx: &mut vortex::array::ExecutionCtx| -> VortexResult<ArrayRef> {
                Ok(array
                    .clone()
                    .execute::<vortex::array::RecursiveCanonical>(ctx)?
                    .0
                    .into_array())
            },
        )
        .build()
}

/// Rows per block that [`cuda_write_strategy`] writes when given zero `block_rows`.
///
/// A GPU scan decodes at most one block per batch, and every batch pays fixed costs: kernel
/// launches, device-to-host readbacks that size string outputs, and stream synchronization. Blocks
/// of millions of rows amortize those costs; smaller blocks leave the GPU idle between launches.
pub const DEFAULT_CUDA_BLOCK_ROWS: usize = 8 * 1024 * 1024;

/// Build a CUDA-flat writer using only CUDA-compatible, session-enabled array encodings.
///
/// Requires [`register_cuda_layout`]. Writes row blocks of `block_rows` rows, or
/// [`DEFAULT_CUDA_BLOCK_ROWS`] for zero, without outer dictionaries or byte coalescing, retaining
/// per-block dictionary compression.
pub fn cuda_write_strategy(session: &VortexSession, block_rows: usize) -> Arc<dyn LayoutStrategy> {
    let block_rows = if block_rows == 0 {
        DEFAULT_CUDA_BLOCK_ROWS
    } else {
        block_rows
    };
    let builder = BtrBlocksCompressorBuilder::from_session(session).only_cuda_compatible();
    // An opaque compressor keeps IntDict; disabling the probe avoids u16-sized outer blocks.
    WriteStrategyBuilder::from_session(session)
        .with_flat_strategy(Arc::new(CudaFlatLayoutStrategy::default()))
        .with_compressor(builder.build())
        .with_probe_compressor(BtrBlocksCompressorBuilder::empty().build())
        .with_row_block_size(block_rows)
        .with_data_block_target_bytes(None)
        .build()
}

#[derive(Clone, Debug)]
struct CudaLayoutRegistration(Arc<Once>);

impl Default for CudaLayoutRegistration {
    fn default() -> Self {
        Self(Arc::new(Once::new()))
    }
}

impl SessionVar for CudaLayoutRegistration {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const CUDA_EDITION_FAMILY: EditionFamily = EditionFamily {
    name: "cuda",
    origin: "vortex-cuda",
    doc: "CUDA-readable layouts, enabled only when CUDA layout support is registered.",
};
const CUDA_EDITION: EditionId = EditionId::new("cuda", 2026, 9, 0);
static CUDA_EDITION_DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: CUDA_EDITION,
        immutable: true,
        min_library_version: None,
    },
    added: &[EditionMember::layout(&"vortex.cuda_flat")],
};

/// Register [`CudaFlat`] and its draft `cuda` edition once per session.
///
/// Enables a newly registered edition only if no `cuda` edition is selected; otherwise preserves
/// writer policy, including on repeated calls. The draft has no cross-version compatibility
/// guarantee. Readers must also register the layout.
///
/// Call alongside [`crate::initialize_cuda`]; registration itself needs no GPU.
pub fn register_cuda_layout(session: &VortexSession) {
    // Editions are published before their members; concurrent callers must wait for both.
    session.get::<CudaLayoutRegistration>().0.call_once(|| {
        session
            .layouts()
            .register(LayoutPluginRef::new_ref(&CudaFlat));
        if session.editions().find(&CUDA_EDITION).is_some() {
            return;
        }
        if session.editions().find_family("cuda").is_none() {
            session
                .editions()
                .declare_family(&CUDA_EDITION_FAMILY)
                .vortex_expect("CUDA edition family is valid");
        }
        session
            .register_edition(&CUDA_EDITION_DECLARATION)
            .vortex_expect("CUDA edition declaration is valid");
        if !session
            .enabled_editions()
            .editions()
            .iter()
            .any(|edition| edition.family == CUDA_EDITION.family)
        {
            session
                .enable_edition(CUDA_EDITION)
                .vortex_expect("CUDA edition is registered");
        }
    });
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayContext;
    use vortex::array::ExecutionCtx;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::Dict;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinArray;
    use vortex::array::arrays::struct_::StructArrayExt;
    use vortex::array::assert_arrays_eq;
    use vortex::buffer::Buffer;
    use vortex::buffer::ByteBufferMut;
    use vortex::editions::CORE_2025_05_0;
    use vortex::editions::ComponentKind;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::VortexFile;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::runtime::BlockingRuntime;
    use vortex::io::runtime::current::CurrentThreadRuntime;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::layout::scan::split_by::SplitBy;

    use super::*;

    fn fsst_node(
        symbols: Range<u64>,
        symbol_len: u8,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let symbols = Buffer::from_iter(symbols.map(u64::to_le));
        let lengths = ByteBuffer::full(symbol_len, symbols.len());
        // An escaped literal is valid even when the table is empty.
        let codes = VarBinArray::from_bytes(vec![b"\xff!"]);
        Ok(FSST::try_new(
            codes.dtype().clone(),
            Buffer::from_byte_buffer(symbols.into_byte_buffer()),
            lengths,
            codes,
            PrimitiveArray::from_iter([1u32]).into_array(),
            ctx,
        )?
        .into_array())
    }

    fn serialized_host_buffers(
        array: StructArray,
        session: &VortexSession,
    ) -> VortexResult<HashMap<u32, ByteBuffer>> {
        let ctx = ArrayContext::empty();
        let chunks = array.into_array().serialize(
            &ctx,
            session,
            &SerializeOptions {
                offset: 1,
                include_padding: true,
            },
        )?;
        // Offset 1 misaligns the payloads, so the index mapping must skip padding chunks.
        let tree = FlatBuffer::align_from(chunks[chunks.len() - 2].clone());
        let descriptors = fba::root_as_array(tree.as_ref())?
            .buffers()
            .unwrap_or_default();
        assert!(descriptors.iter().any(|desc| desc.padding() > 0));
        extract_host_buffers(&chunks, &ReadContext::new(ctx.to_ids()))
    }

    #[test]
    fn test_inline_only_constant_and_nonempty_fsst_table() -> VortexResult<()> {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let scalar = ConstantArray::new("c".repeat(FSST_INLINE_BYTES_MAX), 1).into_array();
        let fsst = fsst_node(1..3, 1, &mut ctx)?;
        let array = StructArray::from_fields(&[
            ("scalar", scalar.clone()),
            ("strings", fsst.clone()),
            ("empty_table", fsst_node(0..0, 1, &mut ctx)?),
        ])?;

        let host = serialized_host_buffers(array, &session)?;
        let buffers = fsst.buffers();
        assert_eq!(host.len(), 3);
        assert_eq!(host[&0], scalar.buffers()[0]);
        assert_eq!(host[&1], buffers[0]); // Symbols
        assert_eq!(host[&2], buffers[1]); // Symbol lengths
        Ok(())
    }

    #[rstest]
    #[case::both_fit(2, 2)]
    #[case::only_one_fits(230, 1)] // Two 2,070-byte tables exceed `FSST_INLINE_BYTES_MAX`.
    fn test_fsst_budget_keeps_whole_tables(
        #[case] table_len: u64,
        #[case] expected: usize,
    ) -> VortexResult<()> {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let left = fsst_node(1..1 + table_len, 1, &mut ctx)?;
        let right = fsst_node(257..257 + table_len, 2, &mut ctx)?;
        let array = StructArray::from_fields(&[("left", left.clone()), ("right", right.clone())])?;
        let host = serialized_host_buffers(array, &session)?;

        let has_table = |node: &ArrayRef| {
            node.buffers()[..2]
                .iter()
                .all(|buffer| host.values().any(|inlined| inlined == buffer))
        };
        assert_eq!(host.len(), 2 * expected);
        assert_eq!(
            [left, right].iter().filter(|node| has_table(node)).count(),
            expected
        );
        Ok(())
    }

    fn repeated_ids(unique: i64, rows: usize) -> VortexResult<ArrayRef> {
        // Wide, shuffled values favor dictionaries over bitpacking and FoR.
        let ids = PrimitiveArray::from_iter(
            (0..unique)
                .cycle()
                .take(rows)
                .map(|id| (id * 7_919 % unique).wrapping_mul(0x5851_f42d_4c95_7f2d)),
        );
        Ok(StructArray::from_fields(&[("ids", ids.into_array())])?.into_array())
    }

    async fn write_file(
        session: &VortexSession,
        array: ArrayRef,
        block_rows: usize,
    ) -> VortexResult<VortexFile> {
        let mut buffer = ByteBufferMut::empty();
        session
            .write_options()
            .with_strategy(cuda_write_strategy(session, block_rows))
            .write(&mut buffer, array.to_array_stream())
            .await?;
        session.open_options().open_buffer(buffer.freeze())
    }

    fn data_block_rows(layout: &LayoutRef) -> VortexResult<Vec<u64>> {
        let mut rows = Vec::new();
        if layout.is::<CudaFlat>() {
            rows.push(layout.row_count());
        }
        for (kind, child) in layout.child_types().zip(layout.children()?) {
            // Exclude zone maps and dictionary values from data row counts.
            if !matches!(kind, LayoutChildType::Auxiliary(_)) {
                rows.extend(data_block_rows(&child)?);
            }
        }
        Ok(rows)
    }

    #[test]
    fn test_cuda_write_strategy_preserves_integer_dictionary_compression() -> VortexResult<()> {
        let block_rows = 1024;
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with_handle(runtime.handle());
        register_cuda_layout(&session);
        runtime.block_on(async {
            let input = repeated_ids(8, 2 * block_rows + 137)?;
            let file = write_file(&session, input.clone(), block_rows).await?;

            let batches: Vec<_> = file
                .scan()?
                .with_split_by(SplitBy::Layout)
                .into_array_stream()?
                .try_collect()
                .await?;
            assert_eq!(
                batches.iter().map(|batch| batch.len()).collect::<Vec<_>>(),
                [block_rows, block_rows, 137]
            );
            let mut ctx = session.create_execution_ctx();
            let mut offset = 0;
            for batch in batches {
                // Keep the child encoded to detect loss of IntDict compression.
                let batch = batch.execute::<StructArray>(&mut ctx)?;
                assert!(batch.unmasked_field(0).is::<Dict>());
                let end = offset + batch.len();
                assert_arrays_eq!(batch.into_array(), input.slice(offset..end)?, &mut ctx);
                offset = end;
            }

            Ok(())
        })
    }

    #[test]
    fn test_cuda_write_strategy_preserves_high_cardinality_row_blocks() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with_handle(runtime.handle());
        register_cuda_layout(&session);
        runtime.block_on(async {
            // Exceed u16 cardinality while remaining eligible for outer dictionaries.
            let block_rows = 70_000 * 8;
            let input = repeated_ids(70_000, block_rows)?;
            let file = write_file(&session, input, block_rows).await?;
            assert_eq!(
                data_block_rows(file.footer().layout())?,
                [block_rows as u64]
            );
            Ok(())
        })
    }

    #[test]
    fn test_concurrent_cuda_registration_preserves_edition_policy() -> VortexResult<()> {
        let session = VortexSession::default();
        session.enable_edition(CORE_2025_05_0)?;
        let mut expected_editions = session.enabled_editions().editions();
        expected_editions.push(CUDA_EDITION);
        expected_editions.sort_unstable();
        let expected_arrays = session.enabled_component_ids(ComponentKind::Array);
        let barrier = std::sync::Barrier::new(4);

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let session = session.clone();
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    register_cuda_layout(&session);
                    assert!(
                        session
                            .enabled_component_ids(ComponentKind::Layout)
                            .contains(&VTable::id(&CudaFlat))
                    );
                });
            }
        });

        let mut enabled_editions = session.enabled_editions().editions();
        enabled_editions.sort_unstable();
        assert_eq!(enabled_editions, expected_editions);
        assert_eq!(
            session.enabled_component_ids(ComponentKind::Array),
            expected_arrays
        );
        Ok(())
    }

    #[rstest]
    fn test_cuda_registration_preserves_selected_cuda_edition(
        #[values(false, true)] register_first: bool,
    ) -> VortexResult<()> {
        const OTHER_CUDA_EDITION: EditionId = EditionId::new("cuda", 2026, 8, 0);
        let session = VortexSession::default();
        if register_first {
            register_cuda_layout(&session);
        } else {
            session.editions().declare_family(&CUDA_EDITION_FAMILY)?;
        }
        session.register_edition(&EditionDeclaration {
            edition: Edition {
                id: OTHER_CUDA_EDITION,
                immutable: true,
                min_library_version: None,
            },
            added: &[],
        })?;
        session.enable_edition(OTHER_CUDA_EDITION)?;
        let mut expected_editions = session.enabled_editions().editions();
        expected_editions.sort_unstable();
        let expected_layouts = session.enabled_component_ids(ComponentKind::Layout);

        register_cuda_layout(&session);

        let mut enabled_editions = session.enabled_editions().editions();
        enabled_editions.sort_unstable();
        assert_eq!(enabled_editions, expected_editions);
        assert_eq!(
            session.enabled_component_ids(ComponentKind::Layout),
            expected_layouts
        );
        Ok(())
    }

    #[test]
    fn test_cuda_registration_preserves_disabled_pre_registered_edition() -> VortexResult<()> {
        let session = VortexSession::default();
        session.editions().declare_family(&CUDA_EDITION_FAMILY)?;
        session.register_edition(&CUDA_EDITION_DECLARATION)?;
        let mut expected_editions = session.enabled_editions().editions();
        expected_editions.sort_unstable();
        let expected_layouts = session.enabled_component_ids(ComponentKind::Layout);

        register_cuda_layout(&session);

        let mut enabled_editions = session.enabled_editions().editions();
        enabled_editions.sort_unstable();
        assert_eq!(enabled_editions, expected_editions);
        assert_eq!(
            session.enabled_component_ids(ComponentKind::Layout),
            expected_layouts
        );
        Ok(())
    }
}
