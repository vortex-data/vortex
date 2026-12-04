// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused dictionary-aware execution for single-key `GROUP BY k0` with `MIN`/`MAX`/`COUNT`
//! aggregates over Vortex V2 scans.
//!
//! Replaces the three-operator subtree:
//!
//! ```text
//! AggregateExec(FinalPartitioned, gby=[k0], aggr=[min/max/count...])
//!   RepartitionExec(Hash([k0], N))
//!     VortexPartialAggregateExec(SingleUtf8)
//! ```
//!
//! Eliminates `RepartitionExec` string hashing/taking and DataFusion's `GroupValuesBytesView`
//! (`libc::memcmp` on shared-prefix strings such as `did:plc:...`) by hashing each active
//! dictionary entry once, streaming compact `(hash, bytes, slot)` chunks directly to shard
//! consumers, and merging in flat arena-backed open-addressing tables with 16-row software
//! prefetching.

#![expect(
    clippy::cast_possible_truncation,
    reason = "integer dictionary code dispatch and hash-table indexing truncate across 64-bit targets"
)]

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_schema::DataType;
use arrow_schema::SchemaRef;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::exec_datafusion_err;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::aggregates::AggregateMode;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;
use futures::stream;
use parking_lot::Mutex;
use tokio::sync::mpsc;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Filter;
use vortex::array::arrays::Slice;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::mask::Mask;
use vortex_utils::aliases::hash_map::HashMap;

use super::AggSpec;
use super::GroupPlan;
use super::SingleSlot;
use super::VortexPartialAggregateExec;
use super::accumulate_single_slots_direct;
use super::append_agg_columns_from_slots;
use super::arrow_str_at;
use super::execute_arrow_dt;
use super::execute_i64_aggs;
use super::fused_distinct::bytes_eq_fast;
use super::fused_distinct::hash_bytes_64;
use super::fused_distinct::shard_for_hash;
use super::match_column_opt;
use super::merge_single_slot;
use super::try_unwrap_dict;
use crate::VortexSource;
use crate::persistent::opener::ScanChunk;

const PREFETCH_BATCH: usize = 16;

/// Fused Vortex scan + sharded single-key aggregation for high-cardinality `GROUP BY k0` with
/// `MIN`/`MAX`/`COUNT` aggregates.
pub struct VortexFusedSingleAggExec {
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
    col_idx: usize,
    output_type: DataType,
    aggs: Vec<AggSpec>,
    num_scanners: usize,
    num_shards: usize,
    active_run: Mutex<Option<Arc<FusedSingleRun>>>,
}

impl fmt::Debug for VortexFusedSingleAggExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexFusedSingleAggExec")
            .field("col_idx", &self.col_idx)
            .field("aggs", &self.aggs)
            .field("num_scanners", &self.num_scanners)
            .field("num_shards", &self.num_shards)
            .finish()
    }
}

impl VortexFusedSingleAggExec {
    /// Attempts to fuse a `FinalPartitioned` [`AggregateExec`] above a `RepartitionExec` above a
    /// [`VortexPartialAggregateExec`] with [`GroupPlan::SingleUtf8`] containing at least one
    /// `MIN`/`MAX` aggregate.
    pub fn try_from_aggregate(
        final_agg: &AggregateExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if *final_agg.mode() != AggregateMode::FinalPartitioned
            || !final_agg.group_expr().is_single()
            || final_agg.limit_options().is_some()
            || !final_agg.dynamic_expressions_produced().is_empty()
            || !final_agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(repart) = final_agg.input().downcast_ref::<RepartitionExec>() else {
            return Ok(None);
        };
        let Some(partial) = repart.input().downcast_ref::<VortexPartialAggregateExec>() else {
            return Ok(None);
        };
        let GroupPlan::SingleUtf8 {
            col_idx,
            output_type,
            aggs,
        } = &partial.plan
        else {
            return Ok(None);
        };

        // Only fuse high-cardinality MIN/MAX queries (1–2 MIN/MAX aggregates, no COUNT(*), e.g.
        // Q3/Q4) so each table slot stays 32 bytes (2 slots per 64-byte cache line).
        if aggs.is_empty() || aggs.len() > 2 || aggs.iter().any(|a| matches!(a, AggSpec::CountAll))
        {
            return Ok(None);
        }

        // Verify final_agg groups on column 0 and has matching aggregate count/types.
        let gby = final_agg.group_expr().expr();
        if gby.len() != 1 || match_column_opt(gby[0].0.as_ref()) != Some(0) {
            return Ok(None);
        }
        let final_schema = final_agg.schema();
        if final_schema.fields().len() != 1 + aggs.len()
            || final_schema.field(0).data_type() != output_type
        {
            return Ok(None);
        }
        if final_agg.aggr_expr().len() != aggs.len() {
            return Ok(None);
        }
        for (idx, (df_aggr, spec)) in final_agg.aggr_expr().iter().zip(aggs.iter()).enumerate() {
            if df_aggr.is_distinct() || !df_aggr.order_bys().is_empty() {
                return Ok(None);
            }
            let out_dt = final_schema.field(1 + idx).data_type();
            let expected_name = match spec {
                AggSpec::CountAll => {
                    if *out_dt != DataType::Int64 {
                        return Ok(None);
                    }
                    "count"
                }
                AggSpec::MinI64 { output_type, .. } => {
                    if out_dt != output_type {
                        return Ok(None);
                    }
                    "min"
                }
                AggSpec::MaxI64 { output_type, .. } => {
                    if out_dt != output_type {
                        return Ok(None);
                    }
                    "max"
                }
            };
            if df_aggr.fun().name() != expected_name {
                return Ok(None);
            }
        }

        let num_scanners = partial.file_scan_config.file_groups.len();
        let num_shards = final_agg.properties().partitioning.partition_count();
        if num_shards == 0 || num_scanners > num_shards {
            return Ok(None);
        }

        Ok(Some(Arc::new(Self {
            schema: final_schema,
            properties: Arc::clone(final_agg.properties()),
            source_exec: Arc::clone(&partial.source_exec),
            file_scan_config: Arc::clone(&partial.file_scan_config),
            vortex_source: Arc::clone(&partial.vortex_source),
            col_idx: *col_idx,
            output_type: output_type.clone(),
            aggs: aggs.clone(),
            num_scanners,
            num_shards,
            active_run: Mutex::new(None),
        })))
    }
}

impl DisplayAs for VortexFusedSingleAggExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "VortexFusedSingleAggExec: col={}, aggs={}, scanners={}, shards={}",
                    self.col_idx,
                    self.aggs.len(),
                    self.num_scanners,
                    self.num_shards
                )
            }
        }
    }
}

impl ExecutionPlan for VortexFusedSingleAggExec {
    fn name(&self) -> &'static str {
        "VortexFusedSingleAggExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        self.source_exec.apply_expressions(f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(exec_datafusion_err!(
                "VortexFusedSingleAggExec expects 0 children, got {}",
                children.len()
            ));
        }
        Ok(self)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.source_exec.metrics()
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let (tx_opt, rx) = {
            let mut guard = self.active_run.lock();
            let run = Arc::clone(guard.get_or_insert_with(|| {
                Arc::new(FusedSingleRun::new(self.num_scanners, self.num_shards))
            }));
            let tx_opt = if partition < self.num_scanners {
                Some(run.take_scanner_senders(partition)?)
            } else {
                None
            };
            let rx = run.take_shard_receiver(partition)?;
            if run.mark_claimed() == self.num_shards {
                *guard = None;
            }
            (tx_opt, rx)
        };

        let scanner_setup = if let Some(txs) = tx_opt {
            let object_store = context
                .runtime_env()
                .object_store(&self.file_scan_config.object_store_url)?;
            let opener = self.vortex_source.create_vortex_opener(
                object_store,
                &self.file_scan_config,
                partition,
            )?;
            let files: VecDeque<PartitionedFile> = self
                .file_scan_config
                .file_groups
                .get(partition)
                .map(|fg| fg.files().iter().cloned().collect())
                .unwrap_or_default();
            let ctx = self.vortex_source.session.create_execution_ctx();
            Some((opener, files, ctx, txs))
        } else {
            None
        };

        let col_idx = self.col_idx;
        let output_type = self.output_type.clone();
        let aggs = self.aggs.clone();
        let aggs_consumer = self.aggs.clone();
        let aggs_out = self.aggs.clone();
        let schema = Arc::clone(&self.schema);
        let num_shards = self.num_shards;

        let fut = async move {
            let scan_fut = async {
                if let Some((opener, mut files, mut ctx, txs)) = scanner_setup {
                    let mut scanner = SingleScannerState::new(
                        col_idx,
                        output_type.clone(),
                        aggs,
                        num_shards,
                        txs,
                    );
                    while let Some(file) = files.pop_front() {
                        let mut file_stream = opener.open_vortex_chunks(file)?.await?;
                        while let Some(chunk) = file_stream.try_next().await? {
                            match chunk {
                                ScanChunk::Vortex {
                                    chunk,
                                    column_indices,
                                } => {
                                    scanner.ingest_vortex(chunk, &column_indices, &mut ctx)?;
                                }
                                ScanChunk::Arrow(batch) => {
                                    scanner.ingest_arrow(&batch)?;
                                }
                            }
                        }
                    }
                    scanner.finish(&mut ctx)?;
                }
                Ok::<(), DataFusionError>(())
            };

            let consume_fut = async move {
                let mut rx = rx;
                let mut table = ShardSingleAggMap::new(16_384);
                while let Some(chunk) = rx.recv().await {
                    table.ingest_chunk(&chunk, &aggs_consumer);
                }
                Ok::<ShardSingleAggMap, DataFusionError>(table)
            };

            let ((), table) = tokio::try_join!(scan_fut, consume_fut)?;
            let batch_opt = table.into_record_batch(&output_type, &aggs_out, &schema)?;
            let batches: Vec<DFResult<RecordBatch>> = batch_opt.into_iter().map(Ok).collect();
            Ok::<_, DataFusionError>(stream::iter(batches))
        };

        let s = stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            s,
        )))
    }
}

#[derive(Clone, Copy)]
struct SingleShardEntry {
    hash: u64,
    offset_or_idx: u32,
    len_and_mask: u32,
    v0: i64,
    v1: i64,
}

impl SingleShardEntry {
    #[inline]
    fn pack(hash: u64, offset_or_idx: u32, len: u32, slot: &SingleSlot) -> Self {
        let mask_bits = (slot.valid_mask as u32) & 0x3;
        Self {
            hash,
            offset_or_idx,
            len_and_mask: (len << 2) | mask_bits,
            v0: slot.values[0],
            v1: slot.values[1],
        }
    }

    #[inline]
    fn len(&self) -> u32 {
        self.len_and_mask >> 2
    }

    #[inline]
    fn valid_mask(&self) -> u32 {
        self.len_and_mask & 0x3
    }
}

struct SingleShardChunk {
    values: Option<ArrowArrayRef>,
    fallback_bytes: Vec<u8>,
    entries: Vec<SingleShardEntry>,
    null_slot: Option<SingleSlot>,
}

impl SingleShardChunk {
    fn new() -> Self {
        Self {
            values: None,
            fallback_bytes: Vec::new(),
            entries: Vec::new(),
            null_slot: None,
        }
    }

    fn with_values(values: ArrowArrayRef, cap: usize) -> Self {
        Self {
            values: Some(values),
            fallback_bytes: Vec::new(),
            entries: Vec::with_capacity(cap),
            null_slot: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.null_slot.is_none()
    }
}

struct FusedSingleRun {
    scanner_senders: Vec<Mutex<Option<Vec<mpsc::UnboundedSender<SingleShardChunk>>>>>,
    shard_receivers: Vec<Mutex<Option<mpsc::UnboundedReceiver<SingleShardChunk>>>>,
    claimed: Mutex<usize>,
}

impl FusedSingleRun {
    fn new(num_scanners: usize, num_shards: usize) -> Self {
        let mut txs = Vec::with_capacity(num_shards);
        let mut rxs = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            let (tx, rx) = mpsc::unbounded_channel();
            txs.push(tx);
            rxs.push(Mutex::new(Some(rx)));
        }
        let mut scanner_senders = Vec::with_capacity(num_scanners);
        for _ in 0..num_scanners {
            scanner_senders.push(Mutex::new(Some(txs.clone())));
        }
        drop(txs);
        Self {
            scanner_senders,
            shard_receivers: rxs,
            claimed: Mutex::new(0),
        }
    }

    fn take_scanner_senders(
        &self,
        partition: usize,
    ) -> DFResult<Vec<mpsc::UnboundedSender<SingleShardChunk>>> {
        self.scanner_senders[partition]
            .lock()
            .take()
            .ok_or_else(|| exec_datafusion_err!("scanner partition {partition} already claimed"))
    }

    fn take_shard_receiver(
        &self,
        partition: usize,
    ) -> DFResult<mpsc::UnboundedReceiver<SingleShardChunk>> {
        self.shard_receivers[partition]
            .lock()
            .take()
            .ok_or_else(|| exec_datafusion_err!("shard partition {partition} already claimed"))
    }

    fn mark_claimed(&self) -> usize {
        let mut g = self.claimed.lock();
        *g += 1;
        *g
    }
}

struct ActiveFusedSingleDict {
    values: ArrayRef,
    values_valid: Mask,
    slots: Vec<SingleSlot>,
    has_data: bool,
}

struct SingleScannerState {
    col_idx: usize,
    output_type: DataType,
    aggs: Vec<AggSpec>,
    num_shards: usize,
    txs: Vec<mpsc::UnboundedSender<SingleShardChunk>>,
    active: Option<ActiveFusedSingleDict>,
    reusable_slots: Vec<SingleSlot>,
    fallback: HashMap<Option<String>, SingleSlot>,
}

impl SingleScannerState {
    fn new(
        col_idx: usize,
        output_type: DataType,
        aggs: Vec<AggSpec>,
        num_shards: usize,
        txs: Vec<mpsc::UnboundedSender<SingleShardChunk>>,
    ) -> Self {
        Self {
            col_idx,
            output_type,
            aggs,
            num_shards,
            txs,
            active: None,
            reusable_slots: Vec::new(),
            fallback: HashMap::default(),
        }
    }

    fn ingest_vortex(
        &mut self,
        chunk: ArrayRef,
        column_indices: &[usize],
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if let Some(chunked) = chunk.as_opt::<Chunked>() {
            for piece in chunked.chunks() {
                self.ingest_vortex(piece, column_indices, ctx)?;
            }
            return Ok(());
        }
        if let Some(filter) = chunk.as_opt::<Filter>()
            && let Some(chunked) = filter.child().as_opt::<Chunked>()
        {
            let mask = filter.filter_mask();
            let mut offset = 0usize;
            for piece in chunked.chunks() {
                let len = piece.len();
                let sub_mask = mask.slice(offset..offset + len);
                offset += len;
                if !sub_mask.all_false() {
                    let filtered = piece
                        .filter(sub_mask)
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    self.ingest_vortex(filtered, column_indices, ctx)?;
                }
            }
            return Ok(());
        }
        if let Some(slice) = chunk.as_opt::<Slice>()
            && let Some(chunked) = slice.child().as_opt::<Chunked>()
        {
            let range = slice.slice_range().clone();
            let mut offset = 0usize;
            for piece in chunked.chunks() {
                let len = piece.len();
                let piece_end = offset + len;
                if piece_end > range.start && offset < range.end {
                    let s = range.start.saturating_sub(offset);
                    let e = range.end.min(piece_end) - offset;
                    let sliced = if s == 0 && e == len {
                        piece
                    } else {
                        piece.slice(s..e).map_err(|e| exec_datafusion_err!("{e}"))?
                    };
                    self.ingest_vortex(sliced, column_indices, ctx)?;
                }
                offset = piece_end;
            }
            return Ok(());
        }

        let struct_arr = chunk
            .execute::<StructArray>(ctx)
            .map_err(|e| exec_datafusion_err!("Failed to execute scan struct: {e}"))?;
        let key_arr = struct_arr
            .unmasked_field(column_indices[self.col_idx])
            .clone();
        let agg_arrays = execute_i64_aggs(&self.aggs, &struct_arr, column_indices, ctx)?;
        let slices: Vec<Option<(&[i64], &Mask)>> = agg_arrays
            .iter()
            .map(|opt| opt.as_ref().map(|(p, m)| (p.as_slice::<i64>(), m)))
            .collect();
        self.ingest_single_col(key_arr, &slices, 0, ctx)
    }

    fn ingest_single_col(
        &mut self,
        key_arr: ArrayRef,
        agg_slices: &[Option<(&[i64], &Mask)>],
        base_offset: usize,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if key_arr.is_empty() {
            return Ok(());
        }
        if let Some(chunked) = key_arr.as_opt::<Chunked>() {
            let mut off = base_offset;
            for piece in chunked.chunks() {
                let len = piece.len();
                self.ingest_single_col(piece, agg_slices, off, ctx)?;
                off += len;
            }
            return Ok(());
        }

        let len = key_arr.len();
        let sub_masks: Vec<Option<Mask>> = if base_offset == 0
            && agg_slices
                .iter()
                .all(|o| o.is_none_or(|(s, _)| s.len() == len))
        {
            Vec::new()
        } else {
            agg_slices
                .iter()
                .map(|opt| opt.map(|(_, m)| m.slice(base_offset..base_offset + len)))
                .collect()
        };
        let sub_slices_vec: Vec<Option<(&[i64], &Mask)>> = if sub_masks.is_empty() {
            Vec::new()
        } else {
            agg_slices
                .iter()
                .zip(sub_masks.iter())
                .map(|(opt, m)| {
                    opt.zip(m.as_ref())
                        .map(|((s, _), mask)| (&s[base_offset..base_offset + len], mask))
                })
                .collect()
        };
        let cur_slices = if sub_slices_vec.is_empty() {
            agg_slices
        } else {
            &sub_slices_vec
        };

        if let Some(dict) =
            try_unwrap_dict(key_arr.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?
        {
            let same_dict = self
                .active
                .as_ref()
                .is_some_and(|a| ArrayRef::ptr_eq(&a.values, &dict.values));
            if !same_dict {
                if let Some(prev) = self.active.take() {
                    self.flush_active_dict(prev, ctx)?;
                }
                let vlen = dict.values.len();
                let values_valid = dict
                    .values
                    .validity()
                    .and_then(|v| v.execute_mask(vlen, ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let mut slots = std::mem::take(&mut self.reusable_slots);
                slots.clear();
                slots.resize(vlen + 1, SingleSlot::EMPTY);
                self.active = Some(ActiveFusedSingleDict {
                    values: dict.values,
                    values_valid,
                    slots,
                    has_data: false,
                });
            }
            let Some(acc) = self.active.as_mut() else {
                return Err(exec_datafusion_err!("active dict not initialized"));
            };
            acc.has_data = true;
            accumulate_single_slots_direct(
                dict.codes,
                dict.extra_mask,
                &self.aggs,
                cur_slices,
                &mut acc.slots,
                ctx,
            )
            .map_err(|e| exec_datafusion_err!("{e}"))?;
            return Ok(());
        }

        if let Some(c) = key_arr.as_opt::<Constant>() {
            let scalar = c.scalar();
            let key = if scalar.is_null() {
                None
            } else {
                scalar.as_utf8().value().map(|s| s.as_str().to_owned())
            };
            let entry = self.fallback.entry(key).or_insert(SingleSlot::EMPTY);
            entry.count += len as i64;
            for (a_idx, spec) in self.aggs.iter().enumerate() {
                if let Some((slice, valid)) = cur_slices[a_idx] {
                    let bit = 1u64 << a_idx;
                    for (row, &v) in slice.iter().enumerate() {
                        if valid.value(row) {
                            if entry.valid_mask & bit == 0 {
                                entry.values[a_idx] = v;
                                entry.valid_mask |= bit;
                            } else {
                                match spec {
                                    AggSpec::MinI64 { .. } => {
                                        entry.values[a_idx] = entry.values[a_idx].min(v)
                                    }
                                    AggSpec::MaxI64 { .. } => {
                                        entry.values[a_idx] = entry.values[a_idx].max(v)
                                    }
                                    AggSpec::CountAll => {}
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        let arrow_key = execute_arrow_dt(key_arr, &self.output_type, ctx)?;
        super::ingest_single_arrow_slices(
            &arrow_key,
            &self.aggs,
            false,
            cur_slices,
            &mut self.fallback,
        );
        Ok(())
    }

    fn ingest_arrow(&mut self, batch: &RecordBatch) -> DFResult<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let key = batch.column(self.col_idx);
        let agg_arrays: Vec<Option<(Vec<i64>, Mask)>> = self
            .aggs
            .iter()
            .map(|a| match a {
                AggSpec::CountAll => None,
                AggSpec::MinI64 { col_idx, .. } | AggSpec::MaxI64 { col_idx, .. } => {
                    let arr = batch.column(*col_idx).as_primitive::<Int64Type>();
                    let vals = arr.values().to_vec();
                    let mask = if arr.null_count() == 0 {
                        Mask::new_true(arr.len())
                    } else {
                        Mask::from_iter((0..arr.len()).map(|i| arr.is_valid(i)))
                    };
                    Some((vals, mask))
                }
            })
            .collect();
        super::ingest_single_arrow_key_owned(
            key,
            &self.aggs,
            false,
            &agg_arrays,
            &mut self.fallback,
        );
        Ok(())
    }

    fn flush_active_dict(
        &mut self,
        acc: ActiveFusedSingleDict,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if !acc.has_data {
            self.reusable_slots = acc.slots;
            return Ok(());
        }

        let vlen = acc.values.len();
        let values_all_valid = acc.values_valid.all_true();
        let arrow_vals = execute_arrow_dt(acc.values, &self.output_type, ctx)?;
        let num_shards = self.num_shards;

        let est = (vlen / num_shards).max(32);
        let mut shard_chunks: Vec<SingleShardChunk> = (0..num_shards)
            .map(|_| SingleShardChunk::with_values(Arc::clone(&arrow_vals), est))
            .collect();

        let mut null_slot = acc.slots[vlen];

        if let Some(sv) = arrow_vals.as_any().downcast_ref::<StringViewArray>() {
            let has_nulls = !values_all_valid || sv.null_count() > 0;
            for (code, &slot) in acc.slots[..vlen].iter().enumerate() {
                if slot.count == 0 {
                    continue;
                }
                if has_nulls && (!acc.values_valid.value(code) || !sv.is_valid(code)) {
                    merge_single_slot(&mut null_slot, &slot, &self.aggs);
                    continue;
                }
                let bytes = sv.value(code).as_bytes();
                let h = hash_bytes_64(bytes);
                let shard = shard_for_hash(h, num_shards);
                shard_chunks[shard].entries.push(SingleShardEntry::pack(
                    h,
                    code as u32,
                    bytes.len() as u32,
                    &slot,
                ));
            }
        } else {
            for (code, &slot) in acc.slots[..vlen].iter().enumerate() {
                if slot.count == 0 {
                    continue;
                }
                if !values_all_valid && !acc.values_valid.value(code) {
                    merge_single_slot(&mut null_slot, &slot, &self.aggs);
                    continue;
                }
                match arrow_str_at(&arrow_vals, code) {
                    None => merge_single_slot(&mut null_slot, &slot, &self.aggs),
                    Some(s) => {
                        let bytes = s.as_bytes();
                        let h = hash_bytes_64(bytes);
                        let shard = shard_for_hash(h, num_shards);
                        shard_chunks[shard].entries.push(SingleShardEntry::pack(
                            h,
                            code as u32,
                            bytes.len() as u32,
                            &slot,
                        ));
                    }
                }
            }
        }

        if null_slot.count > 0 {
            shard_chunks[0].null_slot = Some(null_slot);
        }

        for (shard, sc) in shard_chunks.into_iter().enumerate() {
            if !sc.is_empty() {
                drop(self.txs[shard].send(sc));
            }
        }

        self.reusable_slots = acc.slots;
        Ok(())
    }

    fn finish(mut self, ctx: &mut ExecutionCtx) -> DFResult<()> {
        if let Some(prev) = self.active.take() {
            self.flush_active_dict(prev, ctx)?;
        }
        if !self.fallback.is_empty() {
            let mut shard_chunks: Vec<SingleShardChunk> = (0..self.num_shards)
                .map(|_| SingleShardChunk::new())
                .collect();
            for (k_opt, slot) in std::mem::take(&mut self.fallback) {
                match k_opt {
                    None => match &mut shard_chunks[0].null_slot {
                        Some(existing) => merge_single_slot(existing, &slot, &self.aggs),
                        None => shard_chunks[0].null_slot = Some(slot),
                    },
                    Some(s) => {
                        let bytes = s.as_bytes();
                        let h = hash_bytes_64(bytes);
                        let shard = shard_for_hash(h, self.num_shards);
                        let dst = &mut shard_chunks[shard];
                        let off = dst.fallback_bytes.len() as u32;
                        dst.fallback_bytes.extend_from_slice(bytes);
                        dst.entries
                            .push(SingleShardEntry::pack(h, off, bytes.len() as u32, &slot));
                    }
                }
            }
            for (shard, sc) in shard_chunks.into_iter().enumerate() {
                if !sc.is_empty() {
                    drop(self.txs[shard].send(sc));
                }
            }
        }
        drop(self.txs);
        Ok(())
    }
}

/// Cache-line-aligned 32-byte slot (2 slots per 64-byte cache line) for up to 2 MIN/MAX i64
/// aggregates.
#[derive(Clone, Copy)]
struct AggTableSlot {
    /// Upper 32 bits of the 64-bit hash (`0` marks an empty slot).
    tag: u32,
    /// Byte offset into `arena`.
    offset: u32,
    /// Byte length in `arena`.
    len: u32,
    /// Valid bitmask for `v0` (bit 0) and `v1` (bit 1).
    valid_mask: u32,
    v0: i64,
    v1: i64,
}

impl AggTableSlot {
    const EMPTY: Self = Self {
        tag: 0,
        offset: 0,
        len: 0,
        valid_mask: 0,
        v0: 0,
        v1: 0,
    };

    #[inline]
    fn tag_of(h: u64) -> u32 {
        let t = (h >> 32) as u32;
        if t == 0 { 1 } else { t }
    }

    #[inline]
    fn merge_vals(&mut self, valid_mask: u32, v0: i64, v1: i64, aggs: &[AggSpec]) {
        if valid_mask & 1 != 0 {
            if self.valid_mask & 1 == 0 {
                self.v0 = v0;
                self.valid_mask |= 1;
            } else {
                match aggs[0] {
                    AggSpec::MinI64 { .. } => {
                        if v0 < self.v0 {
                            self.v0 = v0;
                        }
                    }
                    AggSpec::MaxI64 { .. } => {
                        if v0 > self.v0 {
                            self.v0 = v0;
                        }
                    }
                    AggSpec::CountAll => {}
                }
            }
        }
        if aggs.len() > 1 && valid_mask & 2 != 0 {
            if self.valid_mask & 2 == 0 {
                self.v1 = v1;
                self.valid_mask |= 2;
            } else {
                match aggs[1] {
                    AggSpec::MinI64 { .. } => {
                        if v1 < self.v1 {
                            self.v1 = v1;
                        }
                    }
                    AggSpec::MaxI64 { .. } => {
                        if v1 > self.v1 {
                            self.v1 = v1;
                        }
                    }
                    AggSpec::CountAll => {}
                }
            }
        }
    }

    #[inline]
    fn to_single_slot(self) -> SingleSlot {
        SingleSlot {
            count: 1,
            values: [self.v0, self.v1, 0, 0],
            valid_mask: u64::from(self.valid_mask),
        }
    }
}

struct ShardSingleAggMap {
    slots: Vec<AggTableSlot>,
    mask: usize,
    len: usize,
    grow_at: usize,
    arena: Vec<u8>,
    null_slot: Option<SingleSlot>,
    overflow: HashMap<Vec<u8>, SingleSlot>,
}

impl ShardSingleAggMap {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            slots: vec![AggTableSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 6) / 10,
            arena: Vec::with_capacity(cap * 32),
            null_slot: None,
            overflow: HashMap::default(),
        }
    }

    #[inline]
    fn ensure_capacity_for(&mut self, extra: usize) {
        if self.len + extra >= self.grow_at {
            while self.len + extra >= self.grow_at {
                self.grow();
            }
        }
    }

    #[inline]
    fn prefetch_slot(&self, h: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = (h as usize) & self.mask;
            // SAFETY: `idx` is masked to `0..self.slots.len()`; prefetch is a non-faulting hint.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.slots.as_ptr().add(idx).cast::<i8>(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = h;
    }

    #[inline]
    fn prefetch_arena_if_hit(&self, h: u64, len: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = (h as usize) & self.mask;
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.tag == AggTableSlot::tag_of(h) && slot.len == len {
                let off = slot.offset as usize;
                if off < self.arena.len() {
                    // SAFETY: `off < self.arena.len()`; prefetch is a non-faulting hint.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                            self.arena.as_ptr().add(off).cast::<i8>(),
                        );
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (h, len);
    }

    fn ingest_chunk(&mut self, chunk: &SingleShardChunk, aggs: &[AggSpec]) {
        if let Some(ns) = chunk.null_slot {
            match &mut self.null_slot {
                Some(existing) => merge_single_slot(existing, &ns, aggs),
                None => self.null_slot = Some(ns),
            }
        }
        let entries = &chunk.entries;
        let n = entries.len();
        if n == 0 {
            return;
        }
        let sv_opt = chunk
            .values
            .as_ref()
            .and_then(|v| v.as_any().downcast_ref::<StringViewArray>());

        let mut base = 0usize;
        while base < n {
            let batch_len = (n - base).min(PREFETCH_BATCH);
            let slice = &entries[base..base + batch_len];
            self.ensure_capacity_for(batch_len);

            for e in slice {
                self.prefetch_slot(e.hash);
            }
            for e in slice {
                self.prefetch_arena_if_hit(e.hash, e.len());
            }
            if let Some(sv) = sv_opt {
                for e in slice {
                    let bytes = sv.value(e.offset_or_idx as usize).as_bytes();
                    self.insert_or_merge(e.hash, bytes, e.valid_mask(), e.v0, e.v1, aggs);
                }
            } else if let Some(arr) = &chunk.values {
                for e in slice {
                    if let Some(s) = arrow_str_at(arr, e.offset_or_idx as usize) {
                        self.insert_or_merge(
                            e.hash,
                            s.as_bytes(),
                            e.valid_mask(),
                            e.v0,
                            e.v1,
                            aggs,
                        );
                    }
                }
            } else {
                let all_bytes = &chunk.fallback_bytes;
                for e in slice {
                    let start = e.offset_or_idx as usize;
                    let bytes = &all_bytes[start..start + e.len() as usize];
                    self.insert_or_merge(e.hash, bytes, e.valid_mask(), e.v0, e.v1, aggs);
                }
            }
            base += batch_len;
        }
    }

    #[inline]
    fn insert_or_merge(
        &mut self,
        h: u64,
        bytes: &[u8],
        valid_mask: u32,
        v0: i64,
        v1: i64,
        aggs: &[AggSpec],
    ) {
        if self.arena.len().saturating_add(bytes.len()) > u32::MAX as usize {
            let src = SingleSlot {
                count: 1,
                values: [v0, v1, 0, 0],
                valid_mask: u64::from(valid_mask),
            };
            let entry = self
                .overflow
                .entry(bytes.to_vec())
                .or_insert(SingleSlot::EMPTY);
            merge_single_slot(entry, &src, aggs);
            return;
        }
        if self.len >= self.grow_at {
            self.grow();
        }
        let tag = AggTableSlot::tag_of(h);
        let len_u32 = bytes.len() as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.tag == 0 {
                let offset = self.arena.len() as u32;
                self.arena.extend_from_slice(bytes);
                slot.tag = tag;
                slot.offset = offset;
                slot.len = len_u32;
                slot.valid_mask = valid_mask;
                slot.v0 = v0;
                slot.v1 = v1;
                self.len += 1;
                return;
            }
            if slot.tag == tag && slot.len == len_u32 {
                let start = slot.offset as usize;
                let existing = &self.arena[start..start + bytes.len()];
                if bytes_eq_fast(existing, bytes) {
                    slot.merge_vals(valid_mask, v0, v1, aggs);
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![AggTableSlot::EMPTY; new_cap];
        for &slot in &self.slots {
            if slot.tag != 0 {
                let start = slot.offset as usize;
                let h = hash_bytes_64(&self.arena[start..start + slot.len as usize]);
                let mut idx = (h as usize) & new_mask;
                while new_slots[idx].tag != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.grow_at = (new_cap * 6) / 10;
    }

    fn into_record_batch(
        self,
        output_type: &DataType,
        aggs: &[AggSpec],
        schema: &SchemaRef,
    ) -> DFResult<Option<RecordBatch>> {
        let total = self.len + usize::from(self.null_slot.is_some()) + self.overflow.len();
        if total == 0 {
            return Ok(None);
        }

        let mut out_slots = Vec::with_capacity(total);
        let key_col: ArrowArrayRef = match output_type {
            DataType::Utf8View => {
                let mut builder = arrow_array::builder::StringViewBuilder::with_capacity(total);
                for slot in &self.slots {
                    if slot.tag != 0 {
                        let start = slot.offset as usize;
                        // SAFETY: Every slice appended to `self.arena` came from a valid `&str`.
                        let s = unsafe {
                            std::str::from_utf8_unchecked(
                                &self.arena[start..start + slot.len as usize],
                            )
                        };
                        builder.append_value(s);
                        out_slots.push(slot.to_single_slot());
                    }
                }
                for (k, agg) in &self.overflow {
                    // SAFETY: Every key inserted into `self.overflow` came from a valid `&str`.
                    let s = unsafe { std::str::from_utf8_unchecked(k) };
                    builder.append_value(s);
                    out_slots.push(*agg);
                }
                if let Some(ns) = self.null_slot {
                    builder.append_null();
                    out_slots.push(ns);
                }
                Arc::new(builder.finish())
            }
            _ => {
                let mut keys: Vec<Option<&str>> = Vec::with_capacity(total);
                for slot in &self.slots {
                    if slot.tag != 0 {
                        let start = slot.offset as usize;
                        // SAFETY: Every slice appended to `self.arena` came from a valid `&str`.
                        let s = unsafe {
                            std::str::from_utf8_unchecked(
                                &self.arena[start..start + slot.len as usize],
                            )
                        };
                        keys.push(Some(s));
                        out_slots.push(slot.to_single_slot());
                    }
                }
                for (k, agg) in &self.overflow {
                    // SAFETY: Every key inserted into `self.overflow` came from a valid `&str`.
                    let s = unsafe { std::str::from_utf8_unchecked(k) };
                    keys.push(Some(s));
                    out_slots.push(*agg);
                }
                if let Some(ns) = self.null_slot {
                    keys.push(None);
                    out_slots.push(ns);
                }
                Arc::new(StringArray::from_iter(keys))
            }
        };

        let row_count = out_slots.len();
        let mut cols = Vec::with_capacity(1 + aggs.len());
        cols.push(key_col);
        append_agg_columns_from_slots(&out_slots, aggs, &mut cols);
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?;
        Ok(Some(batch))
    }
}
