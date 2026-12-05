// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`FileStatsLayout`] (`vortex.file_stats`): a wrapper layout storing post-order column
//! statistics for its child layout in a dedicated segment.
//!
//! Storing the statistics payload in its own segment avoids bloating the footer's `Layout` tree
//! for wide tables or deeply shredded Variants, while remaining completely self-describing from
//! the layout's `DType` alone.
//!
//! **Note**: this is an unstable and experimental layout that is expected to change. Using it may
//! lead to unreadable files in the future.

use std::any::Any;
use std::fmt::Display;
use std::fmt::Formatter;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use prost::Message;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::NullArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_buffer::ByteBuffer;
use vortex_error::SharedVortexResult;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::bound::lit;
use vortex_expr::lambda::row_count::substitute_row_count;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::variant_get::VariantGet;
use vortex_functions::variant_get::VariantPathElement;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
use vortex_utils::aliases::hash_map::HashMap;

use super::AggregateStats;
use super::EncodedAggregateStats;
use super::FileStatsAccumulator;
use super::FileStatsSelection;
use super::postorder_stats_layout;
use crate::ArrayFuture;
use crate::DynLayout;
use crate::Layout;
use crate::LayoutBuildContext;
use crate::LayoutChildType;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutPlugin;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::layouts::SharedFutureSlot;
use crate::layouts::chunked::Chunked;
use crate::layouts::struct_::Struct;
use crate::layouts::variant::Variant;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentId;
use crate::segments::SegmentSinkRef;
use crate::segments::SegmentSource;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Serialized aggregate specification inside [`FileStatsSegmentProto`].
#[derive(Clone, prost::Message)]
struct AggregateSpecProto {
    #[prost(string, tag = "1")]
    id: String,
    #[prost(bytes, tag = "2")]
    options: Vec<u8>,
}

/// Serialized aggregate set inside [`FileStatsSegmentProto`].
#[derive(Clone, prost::Message)]
struct AggregateSetProto {
    #[prost(uint32, repeated, tag = "1")]
    specs: Vec<u32>,
}

/// Wire payload stored in segment 0 of [`FileStatsLayout`].
#[derive(Clone, prost::Message)]
struct FileStatsSegmentProto {
    #[prost(message, repeated, tag = "1")]
    aggregate_specs: Vec<AggregateSpecProto>,
    #[prost(message, repeated, tag = "2")]
    aggregate_sets: Vec<AggregateSetProto>,
    /// One index into `aggregate_sets` per post-order entry of the layout's `DType`.
    #[prost(uint32, repeated, tag = "3")]
    entry_sets: Vec<u32>,
    /// Concatenated varint-length-prefixed protobuf `vortex.scalar.ScalarValue` partials.
    #[prost(bytes, tag = "4")]
    partials: Vec<u8>,
}

/// Decoded post-order column statistics carried by a [`FileStatsLayout`].
///
/// Paths are relative to the [`FileStatsLayout`]'s own `DType`.
#[derive(Clone, Debug)]
pub struct FileStatsTable {
    aggregates: Arc<[AggregateStats]>,
    dtypes: Arc<[DType]>,
    paths: Arc<[FieldPath]>,
    path_index: HashMap<FieldPath, usize>,
}

impl FileStatsTable {
    /// Builds a [`FileStatsTable`] from post-order `aggregates` matching
    /// [`postorder_stats_layout`] for `dtype`.
    pub fn try_new(aggregates: Vec<AggregateStats>, dtype: &DType) -> VortexResult<Self> {
        let layout = postorder_stats_layout(dtype);
        vortex_ensure_eq!(
            aggregates.len(),
            layout.len(),
            "FileStatsTable entry count must match post-order layout for {dtype}"
        );
        let (paths, dtypes): (Vec<FieldPath>, Vec<DType>) = layout.into_iter().unzip();
        Ok(Self::from_parts(paths, dtypes, aggregates))
    }

    fn from_parts(
        paths: Vec<FieldPath>,
        dtypes: Vec<DType>,
        aggregates: Vec<AggregateStats>,
    ) -> Self {
        let path_index = paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();
        Self {
            aggregates: aggregates.into(),
            dtypes: dtypes.into(),
            paths: paths.into(),
            path_index,
        }
    }

    /// Returns the statistics and dtype recorded for `path` (relative to this layout's `DType`).
    pub fn get_by_path(&self, path: &FieldPath) -> Option<(&AggregateStats, &DType)> {
        let &idx = self.path_index.get(path)?;
        Some((&self.aggregates[idx], &self.dtypes[idx]))
    }

    /// Returns all `(path, aggregates, dtype)` entries in post-order.
    pub fn iter(&self) -> impl Iterator<Item = (&FieldPath, &AggregateStats, &DType)> {
        self.paths
            .iter()
            .zip(self.aggregates.iter())
            .zip(self.dtypes.iter())
            .map(|((path, aggs), dtype)| (path, aggs, dtype))
    }

    /// Serializes this table into a segment buffer using [`EncodedAggregateStats`].
    pub fn encode_segment(&self) -> VortexResult<ByteBuffer> {
        let encoded = EncodedAggregateStats::encode(&self.aggregates)?;
        let proto = FileStatsSegmentProto {
            aggregate_specs: encoded
                .specs
                .into_iter()
                .map(|spec| AggregateSpecProto {
                    id: spec.id,
                    options: spec.options,
                })
                .collect(),
            aggregate_sets: encoded
                .sets
                .into_iter()
                .map(|specs| AggregateSetProto {
                    specs: specs.into_iter().map(u32::from).collect(),
                })
                .collect(),
            entry_sets: encoded.entry_sets.into_iter().map(u32::from).collect(),
            partials: encoded.partials,
        };
        Ok(ByteBuffer::from(proto.encode_to_vec()))
    }

    /// Deserializes a segment buffer written by [`Self::encode_segment`] for `dtype`.
    pub fn decode_segment(
        bytes: &[u8],
        dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let proto = FileStatsSegmentProto::decode(bytes)
            .map_err(|e| vortex_err!("invalid FileStatsLayout segment payload: {e}"))?;
        let specs: Vec<(&str, &[u8])> = proto
            .aggregate_specs
            .iter()
            .map(|s| (s.id.as_str(), s.options.as_slice()))
            .collect();
        let sets: Vec<Vec<u16>> = proto
            .aggregate_sets
            .iter()
            .map(|set| {
                set.specs
                    .iter()
                    .map(|&idx| {
                        u16::try_from(idx)
                            .map_err(|_| vortex_err!("aggregate spec index {idx} exceeds u16::MAX"))
                    })
                    .collect()
            })
            .collect::<VortexResult<_>>()?;
        let entry_sets: Vec<u16> = proto
            .entry_sets
            .iter()
            .map(|&idx| {
                u16::try_from(idx)
                    .map_err(|_| vortex_err!("aggregate set index {idx} exceeds u16::MAX"))
            })
            .collect::<VortexResult<_>>()?;

        let (paths, dtypes, aggregates) = EncodedAggregateStats::decode(
            &specs,
            &sets,
            &entry_sets,
            &proto.partials,
            dtype,
            session,
        )?;
        Ok(Self::from_parts(paths, dtypes, aggregates))
    }

    /// Returns `true` if the statistics prove `expr` is false for every row in `row_count`.
    pub fn is_falsified(
        &self,
        expr: &BoundExpression,
        row_count: u64,
        session: &VortexSession,
    ) -> VortexResult<bool> {
        let Some(proof) = expr.falsify(session)? else {
            return Ok(false);
        };
        self.evaluate_proof(proof, row_count, session)
    }

    /// Returns `true` if the statistics prove `expr` is true for every row in `row_count`.
    pub fn is_satisfied(
        &self,
        expr: &BoundExpression,
        row_count: u64,
        session: &VortexSession,
    ) -> VortexResult<bool> {
        let Some(proof) = expr.satisfy(session)? else {
            return Ok(false);
        };
        self.evaluate_proof(proof, row_count, session)
    }

    fn evaluate_proof(
        &self,
        proof: BoundExpression,
        row_count: u64,
        session: &VortexSession,
    ) -> VortexResult<bool> {
        let binder = TableStatsBinder { table: self };
        let proof = bind_stats(proof, &binder)?;

        if let Some(result) = proof.as_opt::<Literal>() {
            return Ok(result.as_bool().value() == Some(true));
        }

        let pruning = NullArray::new(1).into_array().apply_bound(&proof)?;
        let row_count_replacement = ConstantArray::new(row_count, pruning.len()).into_array();
        let pruning = substitute_row_count(pruning, &row_count_replacement)?;

        let mut ctx = session.create_execution_ctx();
        let result = pruning
            .execute::<Canonical>(&mut ctx)?
            .into_bool()
            .into_array()
            .execute_scalar(0, &mut ctx)?;
        Ok(result.as_bool().value() == Some(true))
    }
}

struct TableStatsBinder<'a> {
    table: &'a FileStatsTable,
}

impl StatBinder for TableStatsBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        let Some(field_path) = direct_field_path(input) else {
            return Ok(None);
        };
        let Some((aggregates, _)) = self.table.get_by_path(&field_path) else {
            return Ok(None);
        };
        let Some(value) = aggregates.get(aggregate_fn).into_inner() else {
            return Ok(None);
        };
        let value = if value.dtype() == stat_dtype {
            value
        } else {
            let Ok(casted) = value.cast(stat_dtype) else {
                return Ok(None);
            };
            casted
        };
        Ok(Some(lit(value)))
    }
}

fn direct_field_path(expr: &BoundExpression) -> Option<FieldPath> {
    if expr.is_root() {
        return Some(FieldPath::root());
    }
    if expr.is::<Cast>() {
        return direct_field_path(expr.child(0));
    }
    let field_name = expr.as_opt::<GetItem>()?;
    direct_field_path(expr.child(0)).map(|path| path.push(field_name.clone()))
}

/// Layout data for [`FileStatsLayout`]: references the segment holding [`FileStatsSegmentProto`].
#[derive(Clone, Debug)]
pub struct FileStatsData {
    stats_segment: SegmentId,
}

impl Display for FileStatsData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "stats_segment={}", self.stats_segment)
    }
}

/// Layout vtable for `vortex.file_stats`.
#[derive(Clone, Debug)]
pub struct FileStats;

/// A wrapper layout attaching segment-backed column statistics to a child layout.
pub type FileStatsLayout = Layout<FileStats>;

impl VTable for FileStats {
    type LayoutData = FileStatsData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.file_stats");
        *ID
    }

    fn nslots(_layout: &FileStatsLayout) -> usize {
        1
    }

    fn slot_to_child(_layout: &FileStatsLayout, slot: usize) -> Option<usize> {
        (slot == 0).then_some(0)
    }

    fn child_dtype(layout: &FileStatsLayout, slot: usize) -> VortexResult<DType> {
        vortex_ensure!(slot == 0, "FileStatsLayout only has slot 0, got {slot}");
        Ok(layout.dtype().clone())
    }

    fn child_type(_layout: &FileStatsLayout, _slot: usize) -> LayoutChildType {
        LayoutChildType::Transparent("data".into())
    }

    fn new_reader(
        layout: &FileStatsLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        let child = layout.child()?.new_reader(
            Arc::clone(&name),
            Arc::clone(&segment_source),
            session,
            ctx,
        )?;
        Ok(Arc::new(FileStatsSegmentReader::new(
            layout.clone(),
            child,
            segment_source,
            session.clone(),
        )))
    }

    fn new_plan(layout: &FileStatsLayout) -> VortexResult<PlanRef> {
        layout.child()?.new_plan()
    }
}

impl FileStatsLayout {
    /// Wraps `child` with column statistics stored in `stats_segment`.
    pub fn new(child: LayoutRef, stats_segment: SegmentId) -> Self {
        let dtype = child.dtype().clone();
        let row_count = child.row_count();
        LayoutParts::new(
            FileStats,
            dtype,
            row_count,
            vec![stats_segment],
            OwnedLayoutChildren::layout_children(vec![child]),
            FileStatsData { stats_segment },
        )
        .into_typed()
    }

    /// Returns the wrapped data child layout.
    pub fn child(&self) -> VortexResult<LayoutRef> {
        self.slot(0)?
            .ok_or_else(|| vortex_err!("FileStatsLayout missing data child"))
    }

    /// Returns the segment ID storing the serialized [`FileStatsTable`].
    pub fn stats_segment(&self) -> SegmentId {
        self.data().stats_segment
    }

    /// Reads and decodes the [`FileStatsTable`] from `segment_source`.
    pub async fn read_stats(
        &self,
        segment_source: &Arc<dyn SegmentSource>,
        session: &VortexSession,
    ) -> VortexResult<FileStatsTable> {
        let bytes = segment_source
            .request(self.stats_segment())
            .await?
            .to_host()
            .await;
        FileStatsTable::decode_segment(bytes.as_ref(), self.dtype(), session)
    }
}

impl LayoutPlugin for FileStats {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(_layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: Vec::new(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        vortex_ensure_eq!(
            parts.children.nchildren(),
            1,
            "FileStatsLayout expects exactly 1 child"
        );
        vortex_ensure_eq!(
            parts.children.child_row_count(0),
            parts.row_count,
            "FileStatsLayout child row count does not match parent"
        );
        vortex_ensure_eq!(
            parts.segment_ids.len(),
            1,
            "FileStatsLayout expects exactly 1 stats segment"
        );
        let stats_segment = parts.segment_ids[0];
        Ok(parts.into_layout(self, FileStatsData { stats_segment }))
    }

    fn is_indivisible(&self) -> bool {
        false
    }
}

/// Layout strategy that accumulates nested column statistics for a stream, writes them into a
/// segment after the child's data segments, and wraps the child layout in [`FileStatsLayout`].
#[derive(Clone)]
pub struct FileStatsStrategy {
    child: Arc<dyn LayoutStrategy>,
    selection: FileStatsSelection,
}

impl FileStatsStrategy {
    /// Wraps `child` with a [`FileStatsLayout`] using default per-dtype aggregates when permitted
    /// by [`LayoutWriterContext`].
    pub fn new(child: Arc<dyn LayoutStrategy>) -> Self {
        Self::with_selection(child, FileStatsSelection::new())
    }

    /// Wraps `child` with a [`FileStatsLayout`] using `selection` when permitted by
    /// [`LayoutWriterContext`].
    pub fn with_selection(child: Arc<dyn LayoutStrategy>, selection: FileStatsSelection) -> Self {
        Self { child, selection }
    }
}

#[async_trait]
impl LayoutStrategy for FileStatsStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        if self.selection.is_empty()
            || !ctx.allows_layout(&VTable::id(&FileStats))
            || !ctx.allows_aggregate(&Min.id())
        {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let dtype = stream.dtype().clone();
        let acc = FileStatsAccumulator::try_new_nested_with_selection(
            &dtype,
            self.selection.clone(),
            &ctx,
        )?;
        let push_acc = acc.clone();
        let push_session = session.clone();
        let observed = SequentialStreamAdapter::new(
            dtype.clone(),
            stream.map(move |item| {
                let (id, chunk, defined) = item?.into_parts();
                let mut exec = push_session.create_execution_ctx();
                push_acc.push_chunk(&chunk, &defined, &mut exec)?;
                SequentialChunk::try_new(id, chunk, defined)
            }),
        )
        .sendable();

        let data_eof = eof.split_off();
        let child_layout = self
            .child
            .write_stream(ctx, Arc::clone(&segment_sink), observed, data_eof, session)
            .await?;

        let table = FileStatsTable::try_new(acc.aggregate_stats()?, &dtype)?;
        let stats_buf = table.encode_segment()?;
        let stats_segment = segment_sink.write(eof.advance(), vec![stats_buf]).await?;
        Ok(FileStatsLayout::new(child_layout, stats_segment).into_layout())
    }
}

/// [`LayoutReader`] for [`FileStatsLayout`]: lazily reads its stats segment once and prunes or
/// short-circuits predicates across the wrapped subtree.
struct FileStatsSegmentReader {
    layout: FileStatsLayout,
    child: LayoutReaderRef,
    segment_source: Arc<dyn SegmentSource>,
    session: VortexSession,
    stats_slot: SharedFutureSlot<Arc<FileStatsTable>>,
}

impl FileStatsSegmentReader {
    fn new(
        layout: FileStatsLayout,
        child: LayoutReaderRef,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            layout,
            child,
            segment_source,
            session,
            stats_slot: SharedFutureSlot::new(),
        }
    }

    fn stats_future(&self) -> Shared<BoxFuture<'static, SharedVortexResult<Arc<FileStatsTable>>>> {
        self.stats_slot.get_or_init(|| {
            let layout = self.layout.clone();
            let segment_source = Arc::clone(&self.segment_source);
            let session = self.session.clone();
            async move {
                let table = layout.read_stats(&segment_source, &session).await?;
                Ok(Arc::new(table))
            }
            .boxed()
            .shared()
        })
    }
}

impl LayoutReader for FileStatsSegmentReader {
    fn name(&self) -> &Arc<str> {
        self.child.name()
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.child.register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        let stats_fut = self.stats_future();
        let child = Arc::clone(&self.child);
        let session = self.session.clone();
        let row_count = self.row_count();
        let expr = expr.clone();
        let row_range = row_range.clone();
        Ok(MaskFuture::new(mask.len(), async move {
            let table = stats_fut.await.map_err(VortexError::from)?;
            if table.is_falsified(&expr, row_count, &session)? {
                return Ok(Mask::new_false(mask.len()));
            }
            child.pruning_evaluation(&row_range, &expr, mask)?.await
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let stats_fut = self.stats_future();
        let child = Arc::clone(&self.child);
        let session = self.session.clone();
        let row_count = self.row_count();
        let expr = expr.clone();
        let row_range = row_range.clone();
        Ok(MaskFuture::new(mask.len(), async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }
            if let Ok(table) = stats_fut.await
                && table
                    .is_satisfied(&expr, row_count, &session)
                    .unwrap_or(false)
            {
                return Ok(mask);
            }
            child
                .filter_evaluation(&row_range, &expr, MaskFuture::ready(mask))?
                .await
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        self.child.projection_evaluation(row_range, expr, mask)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Propagates column statistics from any [`FileStatsLayout`] nodes beneath `layout` for `path`,
/// descending through `Struct`, `Chunked`, and complete `Variant` layouts and merging partial
/// states across chunked runs.
pub async fn resolve_layout_field_stats(
    layout: &LayoutRef,
    path: &FieldPath,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<Option<(AggregateStats, DType)>> {
    let mut parts = Vec::with_capacity(path.parts().len());
    for part in path.parts() {
        let Field::Name(name) = part else {
            return Ok(None);
        };
        parts.push(name.clone());
    }
    resolve_in_layout(layout, &parts, segment_source, session).await
}

fn resolve_in_layout<'a>(
    layout: &'a LayoutRef,
    parts: &'a [FieldName],
    segment_source: &'a Arc<dyn SegmentSource>,
    session: &'a VortexSession,
) -> BoxFuture<'a, VortexResult<Option<(AggregateStats, DType)>>> {
    async move {
        if layout.row_count() == 0 {
            return Ok(None);
        }

        if let Some(file_stats) = layout.as_opt::<FileStats>() {
            let table = file_stats.read_stats(segment_source, session).await?;
            let mut rel_path = FieldPath::root();
            for name in parts {
                rel_path = rel_path.push(name.clone());
            }
            if let Some((aggs, dt)) = table.get_by_path(&rel_path) {
                return Ok(Some((aggs.clone(), dt.clone())));
            }
            let child = file_stats.child()?;
            return resolve_in_layout(&child, parts, segment_source, session).await;
        }

        if layout.is::<Chunked>() {
            let mut merged: Option<(AggregateStats, DType)> = None;
            for child in layout.children()? {
                if child.row_count() == 0 {
                    continue;
                }
                let Some((child_stats, child_dtype)) =
                    resolve_in_layout(&child, parts, segment_source, session).await?
                else {
                    return Ok(None);
                };
                merged = match merged {
                    None => Some((child_stats, child_dtype)),
                    Some((acc_stats, acc_dtype)) => {
                        if acc_dtype != child_dtype {
                            return Ok(None);
                        }
                        let combined = acc_stats.merge_partials(&child_stats, &acc_dtype)?;
                        Some((combined, acc_dtype))
                    }
                };
            }
            return Ok(merged);
        }

        if let Some(variant) = layout.as_opt::<Variant>() {
            if !variant.is_complete() {
                return Ok(None);
            }
            // VariantLayout uses pack slot convention: slot 0 validity, slot 1 core, slot 2 shredded.
            let Some(shredded) = variant.slot(2)? else {
                return Ok(None);
            };
            return resolve_in_layout(&shredded, parts, segment_source, session).await;
        }

        let Some((first, rest)) = parts.split_first() else {
            return Ok(None);
        };
        let Some(st) = layout.as_opt::<Struct>() else {
            return Ok(None);
        };
        let Some(idx) = st.struct_fields().find(first.as_ref()) else {
            return Ok(None);
        };
        // StructLayout uses pack slot convention: slot 0 is validity, fields start at slot 1.
        let Some(child) = st.slot(idx + 1)? else {
            return Ok(None);
        };
        resolve_in_layout(&child, rest, segment_source, session).await
    }
    .boxed()
}

/// Evaluates whether [`FileStatsLayout`] statistics beneath `layout` falsify `expr`.
pub async fn is_falsified_by_layout_stats(
    expr: &BoundExpression,
    row_count: u64,
    layout: &LayoutRef,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<bool> {
    let Some(proof) = expr.falsify(session)? else {
        return Ok(false);
    };
    let paths = collect_proof_field_paths(&proof);
    if paths.is_empty() {
        return Ok(false);
    }
    let mut resolved = HashMap::default();
    for path in paths {
        if let Some(entry) =
            resolve_layout_field_stats(layout, &path, segment_source, session).await?
        {
            resolved.insert(path, entry);
        }
    }
    if resolved.is_empty() {
        return Ok(false);
    }
    let binder = ResolvedStatsBinder {
        resolved: &resolved,
    };
    let proof = bind_stats(proof, &binder)?;
    if let Some(result) = proof.as_opt::<Literal>() {
        return Ok(result.as_bool().value() == Some(true));
    }
    let pruning = NullArray::new(1).into_array().apply_bound(&proof)?;
    let row_count_replacement = ConstantArray::new(row_count, pruning.len()).into_array();
    let pruning = substitute_row_count(pruning, &row_count_replacement)?;
    let mut ctx = session.create_execution_ctx();
    let result = pruning
        .execute::<Canonical>(&mut ctx)?
        .into_bool()
        .into_array()
        .execute_scalar(0, &mut ctx)?;
    Ok(result.as_bool().value() == Some(true))
}

fn collect_proof_field_paths(expr: &BoundExpression) -> Vec<FieldPath> {
    let mut out = Vec::new();
    collect_paths_rec(expr, &mut out);
    out
}

fn collect_paths_rec(expr: &BoundExpression, out: &mut Vec<FieldPath>) {
    if let Some((path, _)) = extract_field_or_variant_path(expr)
        && !path.parts().is_empty()
        && !out.contains(&path)
    {
        out.push(path);
        return;
    }
    for child in expr.children() {
        collect_paths_rec(child, out);
    }
}

fn extract_field_or_variant_path(expr: &BoundExpression) -> Option<(FieldPath, bool)> {
    if expr.is_root() {
        return Some((FieldPath::root(), false));
    }
    if expr.is::<Cast>() {
        return extract_field_or_variant_path(expr.child(0));
    }
    if let Some(vg) = expr.as_opt::<VariantGet>() {
        let (mut path, _) = extract_field_or_variant_path(expr.child(0))?;
        for elem in vg.path().elements() {
            match elem {
                VariantPathElement::Field(name) => {
                    path = path.push(name.clone());
                }
                VariantPathElement::Index(_) => return None,
            }
        }
        return Some((path, true));
    }
    let field_name = expr.as_opt::<GetItem>()?;
    extract_field_or_variant_path(expr.child(0))
        .map(|(path, via_vg)| (path.push(field_name.clone()), via_vg))
}

struct ResolvedStatsBinder<'a> {
    resolved: &'a HashMap<FieldPath, (AggregateStats, DType)>,
}

impl StatBinder for ResolvedStatsBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        let Some((field_path, via_variant_get)) = extract_field_or_variant_path(input) else {
            return Ok(None);
        };
        let Some((aggregates, field_dtype)) = self.resolved.get(&field_path) else {
            return Ok(None);
        };
        if via_variant_get
            && input.dtype().with_nullability(Nullability::Nullable)
                != field_dtype.with_nullability(Nullability::Nullable)
        {
            return Ok(None);
        }
        let Some(value) = aggregates.get(aggregate_fn).into_inner() else {
            return Ok(None);
        };
        let value = if value.dtype() == stat_dtype {
            value
        } else {
            let Ok(casted) = value.cast(stat_dtype) else {
                return Ok(None);
            };
            casted
        };
        Ok(Some(lit(value)))
    }
}
