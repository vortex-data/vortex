// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused dictionary-aware execution for `SELECT k0, COUNT(*), COUNT(DISTINCT k1) GROUP BY k0`
//! over Vortex scans.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cognitive_complexity,
    reason = "integer dictionary code dispatch and hash-table indexing truncate/expand across ptypes"
)]

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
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
use datafusion_physical_expr::expressions as df_expr;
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
use vortex::array::arrays::Filter;
use vortex::array::arrays::Masked;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::Slice;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::masked::MaskedArraySlotsExt;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::match_each_integer_ptype;
use vortex::array::scalar_fn::builtin::cast::Cast;
use vortex::mask::Mask;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use super::DistinctOuterAgg;
use super::GroupPlan;
use super::VortexPartialAggregateExec;
use super::arrow_str_at;
use super::build_string_array;
use super::execute_arrow_dt;
use super::match_column_opt;
use super::try_unwrap_dict;
use crate::VortexSource;
use crate::persistent::opener::ScanChunk;

const MAX_MASK_GROUPS: usize = 64;
const PREFETCH_DIST: usize = 32;
const INLINE_MAX_LEN: usize = 32;
const SHARD_BATCH_SIZE: usize = 512;
const HASH_BITS_MASK: u64 = (1u64 << 58) - 1;
const LEN_SHIFT: u32 = 58;

/// Fused Vortex scan + sharded bitmask distinct aggregation for
/// `SELECT k0, COUNT(*), COUNT(DISTINCT k1) FROM vortex_table GROUP BY k0`.
pub struct VortexFusedDistinctExec {
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
    col0: usize,
    type0: DataType,
    col1: usize,
    type1: DataType,
    outer_aggs: Vec<DistinctOuterAgg>,
    num_scanners: usize,
    num_shards: usize,
    /// Active per-execution run state, cleared once all output partitions have claimed their slot.
    active_run: Mutex<Option<Arc<FusedDistinctRun>>>,
}

impl fmt::Debug for VortexFusedDistinctExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexFusedDistinctExec")
            .field("col0", &self.col0)
            .field("col1", &self.col1)
            .field("outer_aggs", &self.outer_aggs)
            .field("num_scanners", &self.num_scanners)
            .field("num_shards", &self.num_shards)
            .finish()
    }
}

impl VortexFusedDistinctExec {
    /// Attempts to fuse the four-operator `SingleDistinctToGroupBy` subtree rooted at `outer_agg`
    /// when its leaf is a [`VortexPartialAggregateExec`] with [`GroupPlan::PairUtf8Count`].
    pub fn try_from_aggregate(
        outer_agg: &AggregateExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if *outer_agg.mode() != AggregateMode::Partial
            || !outer_agg.group_expr().is_single()
            || outer_agg.limit_options().is_some()
            || !outer_agg.dynamic_expressions_produced().is_empty()
            || !outer_agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(inner_agg) = outer_agg.input().downcast_ref::<AggregateExec>() else {
            return Ok(None);
        };
        if *inner_agg.mode() != AggregateMode::FinalPartitioned
            || !inner_agg.group_expr().is_single()
            || inner_agg.limit_options().is_some()
            || !inner_agg.dynamic_expressions_produced().is_empty()
            || !inner_agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(repart) = inner_agg.input().downcast_ref::<RepartitionExec>() else {
            return Ok(None);
        };
        let Some(partial) = repart.input().downcast_ref::<VortexPartialAggregateExec>() else {
            return Ok(None);
        };
        let GroupPlan::PairUtf8Count {
            col0,
            type0,
            col1,
            type1,
            num_counts,
        } = &partial.plan
        else {
            return Ok(None);
        };
        if *num_counts > 1 {
            return Ok(None);
        }

        // Verify inner_agg groups on (col 0, col 1) with 0 or 1 `count(*)` aggregate.
        let inner_gby = inner_agg.group_expr().expr();
        if inner_gby.len() != 2
            || match_column_opt(inner_gby[0].0.as_ref()) != Some(0)
            || match_column_opt(inner_gby[1].0.as_ref()) != Some(1)
        {
            return Ok(None);
        }
        let inner_in_schema = inner_agg.input().schema();
        let inner_out_schema = inner_agg.schema();
        let has_count_col = match inner_agg.aggr_expr() {
            [] => false,
            [aggr] => {
                if aggr.is_distinct()
                    || !aggr.order_bys().is_empty()
                    || aggr.fun().name() != "count"
                {
                    return Ok(None);
                }
                let exprs = aggr.expressions();
                if exprs.len() != 1 {
                    return Ok(None);
                }
                let Some(lit) = exprs[0].downcast_ref::<df_expr::Literal>() else {
                    return Ok(None);
                };
                if lit.value().is_null()
                    || inner_in_schema.fields().len() <= 2
                    || *inner_in_schema.field(2).data_type() != DataType::Int64
                    || *inner_out_schema.field(2).data_type() != DataType::Int64
                {
                    return Ok(None);
                }
                true
            }
            _ => return Ok(None),
        };

        // Verify outer_agg groups on column 0 and aggregates `sum(2)` / `count(1)`.
        let outer_gby = outer_agg.group_expr().expr();
        if outer_gby.len() != 1 || match_column_opt(outer_gby[0].0.as_ref()) != Some(0) {
            return Ok(None);
        }
        let outer_out_schema = outer_agg.schema();
        let k0_out_type = outer_out_schema.field(0).data_type();
        if k0_out_type != type0 {
            return Ok(None);
        }

        let mut outer_aggs = Vec::with_capacity(outer_agg.aggr_expr().len());
        for (idx, aggr) in outer_agg.aggr_expr().iter().enumerate() {
            if aggr.is_distinct() || !aggr.order_bys().is_empty() {
                return Ok(None);
            }
            let Ok(state_fields) = aggr.state_fields() else {
                return Ok(None);
            };
            if state_fields.len() != 1
                || *outer_out_schema.field(1 + idx).data_type() != DataType::Int64
            {
                return Ok(None);
            }
            let exprs = aggr.expressions();
            if exprs.len() != 1 {
                return Ok(None);
            }
            let Some(col) = match_column_opt(exprs[0].as_ref()) else {
                return Ok(None);
            };
            match aggr.fun().name() {
                "sum" if has_count_col && col == 2 => outer_aggs.push(DistinctOuterAgg::SumCount),
                "count" if col == 1 => outer_aggs.push(DistinctOuterAgg::CountDistinct),
                _ => return Ok(None),
            }
        }
        if outer_aggs.is_empty() {
            return Ok(None);
        }

        let num_scanners = partial.file_scan_config.file_groups.len();
        let num_shards = outer_agg.properties().partitioning.partition_count();
        if num_shards == 0 || num_scanners > num_shards {
            return Ok(None);
        }

        Ok(Some(Arc::new(Self {
            schema: outer_out_schema,
            properties: Arc::clone(outer_agg.properties()),
            source_exec: Arc::clone(&partial.source_exec),
            file_scan_config: Arc::clone(&partial.file_scan_config),
            vortex_source: Arc::clone(&partial.vortex_source),
            col0: *col0,
            type0: type0.clone(),
            col1: *col1,
            type1: type1.clone(),
            outer_aggs,
            num_scanners,
            num_shards,
            active_run: Mutex::new(None),
        })))
    }
}

impl DisplayAs for VortexFusedDistinctExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "VortexFusedDistinctExec: col0={}, col1={}, scanners={}, shards={}",
                    self.col0, self.col1, self.num_scanners, self.num_shards
                )
            }
        }
    }
}

impl ExecutionPlan for VortexFusedDistinctExec {
    fn name(&self) -> &'static str {
        "VortexFusedDistinctExec"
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
                "VortexFusedDistinctExec expects 0 children, got {}",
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
        let (run, tx_opt, rx) = {
            let mut guard = self.active_run.lock();
            let run = Arc::clone(guard.get_or_insert_with(|| {
                Arc::new(FusedDistinctRun::new(self.num_scanners, self.num_shards))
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
            (run, tx_opt, rx)
        };

        let total_files: usize = self
            .file_scan_config
            .file_groups
            .iter()
            .map(|fg| fg.len())
            .sum();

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

        let col0 = self.col0;
        let type0 = self.type0.clone();
        let col1 = self.col1;
        let type1 = self.type1.clone();
        let outer_aggs = self.outer_aggs.clone();
        let schema = Arc::clone(&self.schema);
        let num_shards = self.num_shards;

        // With 75% load factor: 524,288 slots hold up to 393,216 unique keys per shard
        // (~12.6M total across 32 shards) without a single resize.
        let initial_cap = if total_files >= 200 {
            524_288
        } else if total_files >= 20 {
            131_072
        } else {
            8_192
        };

        let fut = async move {
            let scan_fut = async {
                let mut local_k0_counts: Vec<i64> = Vec::new();
                if let Some((opener, mut files, mut ctx, txs)) = scanner_setup {
                    let mut scanner = ScannerState::new(
                        col0,
                        type0.clone(),
                        col1,
                        type1.clone(),
                        num_shards,
                        Arc::clone(&run),
                        txs,
                    );
                    let mut next_open = files
                        .pop_front()
                        .map(|f| opener.open_vortex_chunks(f))
                        .transpose()?;
                    while let Some(open_fut) = next_open {
                        let mut file_stream = open_fut.await?;
                        next_open = files
                            .pop_front()
                            .map(|f| opener.open_vortex_chunks(f))
                            .transpose()?;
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
                        scanner.flush_all_dicts(&mut ctx)?;
                        if scanner.take_flushed() {
                            // Let the co-located shard consumer drain this file's buffered chunks
                            // while they are hot in L2/L3 cache.
                            tokio::task::yield_now().await;
                        }
                    }
                    local_k0_counts = scanner.finish(&mut ctx)?;
                }
                Ok::<Vec<i64>, DataFusionError>(local_k0_counts)
            };

            let consume_fut = async move {
                let mut rx = rx;
                let mut mask_set = ShardDistinctMaskSet::new(initial_cap);
                let mut overflow_set: HashSet<(u32, Vec<u8>)> = HashSet::default();

                while let Some(chunk) = rx.recv().await {
                    mask_set.ingest_chunk(&chunk);
                    for (g0, bytes) in chunk.overflow {
                        overflow_set.insert((g0, bytes));
                    }
                    // Drain any immediately queued chunks in one burst before yielding back.
                    while let Ok(chunk) = rx.try_recv() {
                        mask_set.ingest_chunk(&chunk);
                        for (g0, bytes) in chunk.overflow {
                            overflow_set.insert((g0, bytes));
                        }
                    }
                }

                let mut distinct_counts = mask_set.finalize_counts();
                for (g0, _) in overflow_set {
                    let idx = g0 as usize;
                    if idx >= distinct_counts.len() {
                        distinct_counts.resize(idx + 1, 0);
                    }
                    distinct_counts[idx] += 1;
                }
                Ok::<Vec<i64>, DataFusionError>(distinct_counts)
            };

            let (local_k0_counts, distinct_counts) = tokio::try_join!(scan_fut, consume_fut)?;

            let k0_snapshot = run.snapshot_k0_keys();
            let total_groups = k0_snapshot
                .len()
                .max(local_k0_counts.len())
                .max(distinct_counts.len());

            let mut out_keys: Vec<Option<String>> = Vec::new();
            let mut out_sums: Vec<Option<i64>> = Vec::new();
            let mut out_distinct: Vec<i64> = Vec::new();

            for g0 in 0..total_groups {
                let cnt = local_k0_counts.get(g0).copied().unwrap_or(0);
                let dist = distinct_counts.get(g0).copied().unwrap_or(0);
                if cnt == 0 && dist == 0 {
                    continue;
                }
                out_keys.push(k0_snapshot[g0].clone());
                out_sums.push((cnt > 0).then_some(cnt));
                out_distinct.push(dist);
            }

            let row_count = out_keys.len();
            let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(1 + outer_aggs.len());
            cols.push(build_string_array(&out_keys, &type0));
            for agg in &outer_aggs {
                match agg {
                    DistinctOuterAgg::SumCount => {
                        cols.push(Arc::new(Int64Array::from(out_sums.clone())));
                    }
                    DistinctOuterAgg::CountDistinct => {
                        cols.push(Arc::new(Int64Array::from(out_distinct.clone())));
                    }
                }
            }
            let batch = RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                cols,
                &RecordBatchOptions::new().with_row_count(Some(row_count)),
            )?;
            Ok::<_, DataFusionError>(stream::iter(vec![Ok(batch)]))
        };

        let s = stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            s,
        )))
    }
}

struct GlobalK0Table {
    keys: Vec<Option<String>>,
    map: HashMap<String, u32>,
    null_id: Option<u32>,
}

impl GlobalK0Table {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            map: HashMap::default(),
            null_id: None,
        }
    }

    fn get_or_insert(&mut self, key: Option<&str>) -> u32 {
        match key {
            None => match self.null_id {
                Some(id) => id,
                None => {
                    let id = self.keys.len() as u32;
                    self.keys.push(None);
                    self.null_id = Some(id);
                    id
                }
            },
            Some(s) => {
                if let Some(&id) = self.map.get(s) {
                    id
                } else {
                    let id = self.keys.len() as u32;
                    self.keys.push(Some(s.to_owned()));
                    self.map.insert(s.to_owned(), id);
                    id
                }
            }
        }
    }
}

/// 48-byte inline slot/entry for `k1` values of length `<= 32` bytes.
/// `hash_len` packs the 58-bit non-zero hash in bits `0..58` and the byte length (`0..=32`) in
/// bits `58..64`, so a single `u64` check tests both hash and length and `0` marks an empty slot.
/// Compact 48-byte entry shipped over shard channels.
#[repr(C)]
#[derive(Clone, Copy)]
struct InlineEntry {
    hash_len: u64,
    mask: u64,
    words: [u64; 4],
}

/// Single-cache-line 64-byte hash table slot so a single prefetch loads hash, mask, and all 32
/// key bytes without ever straddling two cache lines.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct InlineSlot {
    hash_len: u64,
    mask: u64,
    words: [u64; 4],
}

impl InlineSlot {
    const EMPTY: Self = Self {
        hash_len: 0,
        mask: 0,
        words: [0u64; 4],
    };
}

#[inline]
fn pack_hash_len(h: u64, len: usize) -> u64 {
    let low = h & HASH_BITS_MASK;
    let low = if low == 0 { 1 } else { low };
    low | ((len as u64) << LEN_SHIFT)
}

struct ShardChunk {
    inline: Vec<InlineEntry>,
    long_entries: Vec<(u64, u64, Vec<u8>)>,
    overflow: Vec<(u32, Vec<u8>)>,
}

impl ShardChunk {
    fn with_capacity(cap: usize) -> Self {
        Self {
            inline: Vec::with_capacity(cap),
            long_entries: Vec::new(),
            overflow: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.inline.is_empty() && self.long_entries.is_empty() && self.overflow.is_empty()
    }
}

struct FusedDistinctRun {
    global_k0: Mutex<GlobalK0Table>,
    scanner_senders: Vec<Mutex<Option<Vec<mpsc::UnboundedSender<ShardChunk>>>>>,
    shard_receivers: Vec<Mutex<Option<mpsc::UnboundedReceiver<ShardChunk>>>>,
    claimed: Mutex<usize>,
}

impl FusedDistinctRun {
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
            global_k0: Mutex::new(GlobalK0Table::new()),
            scanner_senders,
            shard_receivers: rxs,
            claimed: Mutex::new(0),
        }
    }

    fn take_scanner_senders(
        &self,
        partition: usize,
    ) -> DFResult<Vec<mpsc::UnboundedSender<ShardChunk>>> {
        self.scanner_senders[partition]
            .lock()
            .take()
            .ok_or_else(|| exec_datafusion_err!("scanner partition {partition} already claimed"))
    }

    fn take_shard_receiver(
        &self,
        partition: usize,
    ) -> DFResult<mpsc::UnboundedReceiver<ShardChunk>> {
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

    fn snapshot_k0_keys(&self) -> Vec<Option<String>> {
        self.global_k0.lock().keys.clone()
    }
}

fn unwrap_dict_values_identity(mut arr: ArrayRef) -> ArrayRef {
    loop {
        if arr.encoding_id().as_ref() == "vortex.shared"
            && let Some(child) = arr.children().into_iter().next()
        {
            arr = child;
            continue;
        }
        if let Some(m) = arr.as_opt::<Masked>() {
            arr = m.child().clone();
            continue;
        }
        if let Some(sf) = arr.as_opt::<ScalarFn>()
            && sf.scalar_fn().is::<Cast>()
            && sf.child_at(0).dtype().is_utf8()
        {
            arr = sf.child_at(0).clone();
            continue;
        }
        if let Some(ch) = arr.as_opt::<Chunked>()
            && ch.nchunks() == 1
        {
            arr = ch.chunk(0).clone();
            continue;
        }
        return arr;
    }
}

struct CachedValues0 {
    values0_id: ArrayRef,
    c0_to_g0: Vec<u32>,
    c0_to_bit: Vec<u64>,
    has_overflow_g0: bool,
}

struct ActiveBitmaskDict {
    values1: ArrayRef,
    values1_id: ArrayRef,
    values1_valid: Mask,
    seen_mask: Vec<u64>,
    overflow_pairs: Vec<(u32, u32)>,
    has_data: bool,
}

struct ScannerState {
    col0: usize,
    type0: DataType,
    col1: usize,
    type1: DataType,
    num_shards: usize,
    run: Arc<FusedDistinctRun>,
    txs: Vec<mpsc::UnboundedSender<ShardChunk>>,
    local_k0_counts: Vec<i64>,
    active_dicts: Vec<ActiveBitmaskDict>,
    last_v0: Option<CachedValues0>,
    reusable_seen_masks: Vec<Vec<u64>>,
    reusable_c0_counts: Vec<i64>,
    pending_shards: Vec<ShardChunk>,
    just_flushed: bool,
}

impl ScannerState {
    fn new(
        col0: usize,
        type0: DataType,
        col1: usize,
        type1: DataType,
        num_shards: usize,
        run: Arc<FusedDistinctRun>,
        txs: Vec<mpsc::UnboundedSender<ShardChunk>>,
    ) -> Self {
        Self {
            col0,
            type0,
            col1,
            type1,
            num_shards,
            run,
            txs,
            local_k0_counts: Vec::with_capacity(64),
            active_dicts: Vec::with_capacity(16),
            last_v0: None,
            reusable_seen_masks: Vec::with_capacity(16),
            reusable_c0_counts: Vec::with_capacity(64),
            pending_shards: (0..num_shards)
                .map(|_| ShardChunk::with_capacity(SHARD_BATCH_SIZE))
                .collect(),
            just_flushed: false,
        }
    }

    #[inline]
    fn take_flushed(&mut self) -> bool {
        std::mem::replace(&mut self.just_flushed, false)
    }

    #[inline]
    fn add_k0_count(&mut self, g0: u32, delta: i64) {
        let idx = g0 as usize;
        if idx >= self.local_k0_counts.len() {
            self.local_k0_counts.resize(idx + 1, 0);
        }
        self.local_k0_counts[idx] += delta;
    }

    #[inline(always)]
    fn push_bytes_to_shard(&mut self, bytes: &[u8], mask: u64) {
        if bytes.len() == INLINE_MAX_LEN {
            // Single 32-byte load directly into 4 u64 registers for both hashing and storage.
            let p = bytes.as_ptr();
            // SAFETY: bytes.len() == 32.
            let (w0, w1, w2, w3) = unsafe {
                (
                    p.cast::<u64>().read_unaligned(),
                    p.add(8).cast::<u64>().read_unaligned(),
                    p.add(16).cast::<u64>().read_unaligned(),
                    p.add(24).cast::<u64>().read_unaligned(),
                )
            };
            let lane0 = (w0 ^ w2).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let lane1 = (w1 ^ w3).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let mut h = (lane0 ^ lane1.rotate_left(27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            let shard = shard_for_hash(h, self.num_shards);
            let dst = &mut self.pending_shards[shard];
            dst.inline.push(InlineEntry {
                hash_len: pack_hash_len(h, INLINE_MAX_LEN),
                mask,
                words: [w0, w1, w2, w3],
            });
            if dst.inline.len() >= SHARD_BATCH_SIZE {
                let full = std::mem::replace(dst, ShardChunk::with_capacity(SHARD_BATCH_SIZE));
                drop(self.txs[shard].send(full));
            }
            return;
        }
        let h = hash_bytes_64(bytes);
        let shard = shard_for_hash(h, self.num_shards);
        let dst = &mut self.pending_shards[shard];
        if bytes.len() < INLINE_MAX_LEN {
            dst.inline.push(InlineEntry {
                hash_len: pack_hash_len(h, bytes.len()),
                mask,
                words: pack_inline_words(bytes),
            });
            if dst.inline.len() >= SHARD_BATCH_SIZE {
                let full = std::mem::replace(dst, ShardChunk::with_capacity(SHARD_BATCH_SIZE));
                drop(self.txs[shard].send(full));
            }
        } else {
            dst.long_entries.push((h, mask, bytes.to_vec()));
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
        let arr0 = struct_arr.unmasked_field(column_indices[self.col0]).clone();
        let arr1 = struct_arr.unmasked_field(column_indices[self.col1]).clone();
        self.ingest_pair_cols(arr0, arr1, ctx)
    }

    fn ingest_pair_cols(
        &mut self,
        arr0: ArrayRef,
        arr1: ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if arr0.is_empty() {
            return Ok(());
        }
        if let Some(c0) = arr0.as_opt::<Chunked>() {
            let mut off = 0usize;
            for p0 in c0.chunks() {
                let n = p0.len();
                let p1 = arr1
                    .slice(off..off + n)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                self.ingest_pair_cols(p0, p1, ctx)?;
                off += n;
            }
            return Ok(());
        }
        if let Some(c1) = arr1.as_opt::<Chunked>() {
            let mut off = 0usize;
            for p1 in c1.chunks() {
                let n = p1.len();
                let p0 = arr0
                    .slice(off..off + n)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                self.ingest_pair_cols(p0, p1, ctx)?;
                off += n;
            }
            return Ok(());
        }

        let d0 = try_unwrap_dict(arr0.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
        let d1 = try_unwrap_dict(arr1.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
        if let (Some(d0), Some(d1)) = (d0, d1) {
            let v0_id = unwrap_dict_values_identity(d0.values.clone());
            let same_v0 = self
                .last_v0
                .as_ref()
                .is_some_and(|c| ArrayRef::ptr_eq(&c.values0_id, &v0_id));
            if !same_v0 {
                let (c0_to_g0, c0_to_bit, has_overflow_g0) =
                    self.resolve_values0(&d0.values, ctx)?;
                self.last_v0 = Some(CachedValues0 {
                    values0_id: v0_id,
                    c0_to_g0,
                    c0_to_bit,
                    has_overflow_g0,
                });
            }

            let v1_id = unwrap_dict_values_identity(d1.values.clone());
            let dict_pos = match self
                .active_dicts
                .iter()
                .position(|a| ArrayRef::ptr_eq(&a.values1_id, &v1_id))
            {
                Some(pos) => pos,
                None => {
                    let v1_len = d1.values.len();
                    let v1_valid = d1
                        .values
                        .validity()
                        .and_then(|v| v.execute_mask(v1_len, ctx))
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    let mut seen_mask = self.reusable_seen_masks.pop().unwrap_or_default();
                    seen_mask.clear();
                    seen_mask.resize(v1_len, 0u64);
                    self.active_dicts.push(ActiveBitmaskDict {
                        values1: d1.values,
                        values1_id: v1_id,
                        values1_valid: v1_valid,
                        seen_mask,
                        overflow_pairs: Vec::new(),
                        has_data: false,
                    });
                    self.active_dicts.len() - 1
                }
            };

            let len = d0.codes.len();
            let c0_prim = d0
                .codes
                .execute::<PrimitiveArray>(ctx)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let c1_prim = d1
                .codes
                .execute::<PrimitiveArray>(ctx)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let mut v0 = c0_prim
                .validity()
                .and_then(|v| v.execute_mask(len, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            if let Some(em) = d0.extra_mask {
                v0 = v0 & &em;
            }
            let mut v1 = c1_prim
                .validity()
                .and_then(|v| v.execute_mask(len, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            if let Some(em) = d1.extra_mask {
                v1 = v1 & &em;
            }

            let Some(v0_cache) = self.last_v0.as_ref() else {
                return Err(exec_datafusion_err!("values0 cache not initialized"));
            };
            let acc = &mut self.active_dicts[dict_pos];
            acc.has_data = true;
            let v0_len = v0_cache.c0_to_g0.len() - 1;
            let v1_len = acc.seen_mask.len();

            self.reusable_c0_counts.clear();
            self.reusable_c0_counts.resize(v0_len + 1, 0i64);
            let c0_counts = &mut self.reusable_c0_counts;

            if v0.all_true() && v1.all_true() && !v0_cache.has_overflow_g0 {
                let c0_to_bit = &v0_cache.c0_to_bit;
                let seen_mask = &mut acc.seen_mask;
                match_each_integer_ptype!(c0_prim.ptype(), |P0| {
                    let s0 = c0_prim.as_slice::<P0>();
                    match_each_integer_ptype!(c1_prim.ptype(), |P1| {
                        let s1 = c1_prim.as_slice::<P1>();
                        if v0_len <= 64 {
                            let mut h0 = [0i64; 65];
                            let mut h1 = [0i64; 65];
                            let mut h2 = [0i64; 65];
                            let mut h3 = [0i64; 65];
                            let n = s0.len().min(s1.len());
                            let mut i = 0usize;
                            while i + 4 <= n {
                                let ia0 = (s0[i] as usize).min(v0_len);
                                let ia1 = (s0[i + 1] as usize).min(v0_len);
                                let ia2 = (s0[i + 2] as usize).min(v0_len);
                                let ia3 = (s0[i + 3] as usize).min(v0_len);
                                h0[ia0] += 1;
                                h1[ia1] += 1;
                                h2[ia2] += 1;
                                h3[ia3] += 1;
                                let ib0 = s1[i] as usize;
                                let ib1 = s1[i + 1] as usize;
                                let ib2 = s1[i + 2] as usize;
                                let ib3 = s1[i + 3] as usize;
                                if ib0 < v1_len {
                                    seen_mask[ib0] |= c0_to_bit[ia0];
                                }
                                if ib1 < v1_len {
                                    seen_mask[ib1] |= c0_to_bit[ia1];
                                }
                                if ib2 < v1_len {
                                    seen_mask[ib2] |= c0_to_bit[ia2];
                                }
                                if ib3 < v1_len {
                                    seen_mask[ib3] |= c0_to_bit[ia3];
                                }
                                i += 4;
                            }
                            while i < n {
                                let ia = (s0[i] as usize).min(v0_len);
                                h0[ia] += 1;
                                let ib = s1[i] as usize;
                                if ib < v1_len {
                                    seen_mask[ib] |= c0_to_bit[ia];
                                }
                                i += 1;
                            }
                            for k in 0..=v0_len {
                                c0_counts[k] += h0[k] + h1[k] + h2[k] + h3[k];
                            }
                        } else {
                            for (&a, &b) in s0.iter().zip(s1.iter()) {
                                let ia = (a as usize).min(v0_len);
                                c0_counts[ia] += 1;
                                let ib = b as usize;
                                if ib < v1_len {
                                    seen_mask[ib] |= c0_to_bit[ia];
                                }
                            }
                        }
                    });
                });
            } else {
                let c0_to_bit = &v0_cache.c0_to_bit;
                let c0_to_g0 = &v0_cache.c0_to_g0;
                let seen_mask = &mut acc.seen_mask;
                let overflow_pairs = &mut acc.overflow_pairs;
                let v0_all_true = v0.all_true();
                let v1_all_true = v1.all_true();
                match_each_integer_ptype!(c0_prim.ptype(), |P0| {
                    let s0 = c0_prim.as_slice::<P0>();
                    match_each_integer_ptype!(c1_prim.ptype(), |P1| {
                        let s1 = c1_prim.as_slice::<P1>();
                        for (row, (&a, &b)) in s0.iter().zip(s1.iter()).enumerate() {
                            let ia = if v0_all_true || v0.value(row) {
                                a as usize
                            } else {
                                v0_len
                            };
                            c0_counts[ia] += 1;
                            if v1_all_true || v1.value(row) {
                                let ib = b as usize;
                                if ib < v1_len {
                                    let bit = c0_to_bit[ia];
                                    if bit != 0 {
                                        seen_mask[ib] |= bit;
                                    } else {
                                        overflow_pairs.push((c0_to_g0[ia], ib as u32));
                                    }
                                }
                            }
                        }
                    });
                });
            }

            let local_k0_counts = &mut self.local_k0_counts;
            for (ia, &cnt) in self.reusable_c0_counts.iter().enumerate() {
                if cnt > 0 {
                    let g0 = v0_cache.c0_to_g0[ia] as usize;
                    if g0 >= local_k0_counts.len() {
                        local_k0_counts.resize(g0 + 1, 0);
                    }
                    local_k0_counts[g0] += cnt;
                }
            }
            return Ok(());
        }

        let a0 = execute_arrow_dt(arr0, &self.type0, ctx)?;
        let a1 = execute_arrow_dt(arr1, &self.type1, ctx)?;
        self.ingest_arrow_cols(&a0, &a1);
        Ok(())
    }

    fn ingest_arrow(&mut self, batch: &RecordBatch) -> DFResult<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        self.ingest_arrow_cols(batch.column(self.col0), batch.column(self.col1));
        Ok(())
    }

    fn ingest_arrow_cols(&mut self, a0: &ArrowArrayRef, a1: &ArrowArrayRef) {
        let row_g0 = {
            let mut table = self.run.global_k0.lock();
            let n = a0.len();
            let mut row_g0 = Vec::with_capacity(n);
            for i in 0..n {
                row_g0.push(table.get_or_insert(arrow_str_at(a0, i)));
            }
            row_g0
        };

        for (i, g0) in row_g0.into_iter().enumerate() {
            self.add_k0_count(g0, 1);
            if let Some(s1) = arrow_str_at(a1, i) {
                let bytes = s1.as_bytes();
                if (g0 as usize) < MAX_MASK_GROUPS {
                    self.push_bytes_to_shard(bytes, 1u64 << g0);
                } else {
                    let h = hash_bytes_64(bytes);
                    let shard = shard_for_hash(h, self.num_shards);
                    self.pending_shards[shard]
                        .overflow
                        .push((g0, bytes.to_vec()));
                }
            }
        }
    }

    fn resolve_values0(
        &self,
        values0: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<(Vec<u32>, Vec<u64>, bool)> {
        let arrow0 = execute_arrow_dt(values0.clone(), &self.type0, ctx)?;
        let v0_len = arrow0.len();
        let mut table = self.run.global_k0.lock();
        let mut c0_to_g0 = Vec::with_capacity(v0_len + 1);
        let mut c0_to_bit = Vec::with_capacity(v0_len + 1);
        let mut has_overflow = false;
        for i in 0..v0_len {
            let g0 = table.get_or_insert(arrow_str_at(&arrow0, i));
            c0_to_g0.push(g0);
            if (g0 as usize) < MAX_MASK_GROUPS {
                c0_to_bit.push(1u64 << g0);
            } else {
                c0_to_bit.push(0);
                has_overflow = true;
            }
        }
        let null_g0 = table.get_or_insert(None);
        c0_to_g0.push(null_g0);
        if (null_g0 as usize) < MAX_MASK_GROUPS {
            c0_to_bit.push(1u64 << null_g0);
        } else {
            c0_to_bit.push(0);
            has_overflow = true;
        }
        Ok((c0_to_g0, c0_to_bit, has_overflow))
    }

    fn flush_active_dict(
        &mut self,
        acc: ActiveBitmaskDict,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if !acc.has_data {
            self.reusable_seen_masks.push(acc.seen_mask);
            return Ok(());
        }

        let v1_all_valid = acc.values1_valid.all_true();

        // Fastest path: decode OnPair dictionary values directly into contiguous bytes without
        // constructing an intermediate VarBinViewArray / BinaryView table.
        self.just_flushed = true;
        let unwrapped_v1 = acc.values1_id;
        if let Some(op) = unwrapped_v1.as_opt::<vortex_onpair::OnPair>()
            && let Ok((out_bytes, lengths)) = vortex_onpair::onpair_decode_bytes(op, ctx)
        {
            let raw = out_bytes.as_slice();
            let op_valid = unwrapped_v1
                .validity()
                .and_then(|v| v.execute_mask(acc.seen_mask.len(), ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let has_nulls = !v1_all_valid || !op_valid.all_true();
            match_each_integer_ptype!(lengths.ptype(), |L| {
                let lens = lengths.as_slice::<L>();
                if acc.overflow_pairs.is_empty() {
                    let mut off = 0usize;
                    if !has_nulls {
                        for (&mask, &l) in acc.seen_mask.iter().zip(lens.iter()) {
                            let byte_len = l as usize;
                            let bytes = &raw[off..off + byte_len];
                            off += byte_len;
                            if mask != 0 {
                                self.push_bytes_to_shard(bytes, mask);
                            }
                        }
                    } else {
                        for (c1, (&mask, &l)) in acc.seen_mask.iter().zip(lens.iter()).enumerate() {
                            let byte_len = l as usize;
                            let bytes = &raw[off..off + byte_len];
                            off += byte_len;
                            if mask != 0 && acc.values1_valid.value(c1) && op_valid.value(c1) {
                                self.push_bytes_to_shard(bytes, mask);
                            }
                        }
                    }
                } else {
                    let mut offsets = Vec::with_capacity(lens.len() + 1);
                    let mut off = 0usize;
                    offsets.push(0usize);
                    for &l in lens {
                        off += l as usize;
                        offsets.push(off);
                    }
                    for (c1, &mask) in acc.seen_mask.iter().enumerate() {
                        if mask == 0 {
                            continue;
                        }
                        if has_nulls && (!acc.values1_valid.value(c1) || !op_valid.value(c1)) {
                            continue;
                        }
                        self.push_bytes_to_shard(&raw[offsets[c1]..offsets[c1 + 1]], mask);
                    }
                    for (g0, c1) in acc.overflow_pairs {
                        let idx = c1 as usize;
                        if has_nulls && (!acc.values1_valid.value(idx) || !op_valid.value(idx)) {
                            continue;
                        }
                        let bytes = &raw[offsets[idx]..offsets[idx + 1]];
                        let h = hash_bytes_64(bytes);
                        let shard = shard_for_hash(h, self.num_shards);
                        self.pending_shards[shard]
                            .overflow
                            .push((g0, bytes.to_vec()));
                    }
                }
            });
            self.reusable_seen_masks.push(acc.seen_mask);
            return Ok(());
        }

        if let Ok(vbv) = acc.values1.clone().execute::<VarBinViewArray>(ctx) {
            let views = vbv.views();
            let buffers: Vec<&[u8]> = vbv
                .data_buffers()
                .iter()
                .map(|b| b.as_host().as_slice())
                .collect();
            let vbv_valid = vbv
                .validity()
                .and_then(|v| v.execute_mask(views.len(), ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let has_nulls = !v1_all_valid || !vbv_valid.all_true();

            for (c1, &mask) in acc.seen_mask.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                if has_nulls && (!acc.values1_valid.value(c1) || !vbv_valid.value(c1)) {
                    continue;
                }
                let view = &views[c1];
                let bytes: &[u8] = if !view.is_inlined() {
                    let vr = view.as_view();
                    &buffers[vr.buffer_index as usize][vr.as_range()]
                } else {
                    view.as_inlined().value()
                };
                self.push_bytes_to_shard(bytes, mask);
            }

            if !acc.overflow_pairs.is_empty() {
                for (g0, c1) in acc.overflow_pairs {
                    let idx = c1 as usize;
                    if has_nulls && (!acc.values1_valid.value(idx) || !vbv_valid.value(idx)) {
                        continue;
                    }
                    let view = &views[idx];
                    let bytes: &[u8] = if !view.is_inlined() {
                        let vr = view.as_view();
                        &buffers[vr.buffer_index as usize][vr.as_range()]
                    } else {
                        view.as_inlined().value()
                    };
                    let h = hash_bytes_64(bytes);
                    let shard = shard_for_hash(h, self.num_shards);
                    self.pending_shards[shard]
                        .overflow
                        .push((g0, bytes.to_vec()));
                }
            }
        } else {
            let arrow1 = execute_arrow_dt(acc.values1, &self.type1, ctx)?;
            for (c1, &mask) in acc.seen_mask.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                if !v1_all_valid && !acc.values1_valid.value(c1) {
                    continue;
                }
                if let Some(s) = arrow_str_at(&arrow1, c1) {
                    self.push_bytes_to_shard(s.as_bytes(), mask);
                }
            }
            if !acc.overflow_pairs.is_empty() {
                for (g0, c1) in acc.overflow_pairs {
                    let idx = c1 as usize;
                    if (!v1_all_valid && !acc.values1_valid.value(idx)) || !arrow1.is_valid(idx) {
                        continue;
                    }
                    if let Some(s) = arrow_str_at(&arrow1, idx) {
                        let bytes = s.as_bytes();
                        let h = hash_bytes_64(bytes);
                        let shard = shard_for_hash(h, self.num_shards);
                        self.pending_shards[shard]
                            .overflow
                            .push((g0, bytes.to_vec()));
                    }
                }
            }
        }

        self.reusable_seen_masks.push(acc.seen_mask);
        Ok(())
    }

    fn flush_all_dicts(&mut self, ctx: &mut ExecutionCtx) -> DFResult<()> {
        let dicts = std::mem::take(&mut self.active_dicts);
        for d in dicts {
            self.flush_active_dict(d, ctx)?;
        }
        Ok(())
    }

    fn finish(mut self, ctx: &mut ExecutionCtx) -> DFResult<Vec<i64>> {
        self.flush_all_dicts(ctx)?;
        let pending = std::mem::take(&mut self.pending_shards);
        for (shard, sc) in pending.into_iter().enumerate() {
            if !sc.is_empty() {
                drop(self.txs[shard].send(sc));
            }
        }
        drop(self.txs);
        Ok(self.local_k0_counts)
    }
}

#[inline]
fn pack_inline_words(bytes: &[u8]) -> [u64; 4] {
    let mut out = [0u8; INLINE_MAX_LEN];
    out[..bytes.len()].copy_from_slice(bytes);
    [
        u64::from_ne_bytes([
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ]),
        u64::from_ne_bytes([
            out[8], out[9], out[10], out[11], out[12], out[13], out[14], out[15],
        ]),
        u64::from_ne_bytes([
            out[16], out[17], out[18], out[19], out[20], out[21], out[22], out[23],
        ]),
        u64::from_ne_bytes([
            out[24], out[25], out[26], out[27], out[28], out[29], out[30], out[31],
        ]),
    ]
}

#[inline(always)]
fn eq_inline_words(a: &[u64; 4], b: &[u64; 4]) -> bool {
    ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3])) == 0
}

#[inline]
pub(super) fn hash_bytes_64(bytes: &[u8]) -> u64 {
    if bytes.len() == 32 {
        let w0 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let w1 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let w2 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let w3 = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let lane0 = (w0 ^ w2).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let lane1 = (w1 ^ w3).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut h = (lane0 ^ lane1.rotate_left(27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        return if h == 0 { 1 } else { h };
    }
    let mut hash = (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut rem = bytes;
    while rem.len() >= 8 {
        let word = u64::from_le_bytes([
            rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7],
        ]);
        hash = (hash ^ word).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        rem = &rem[8..];
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (idx, &byte) in rem.iter().enumerate() {
            tail |= u64::from(byte) << (idx * 8);
        }
        hash = (hash ^ tail).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    hash ^= hash >> 31;
    if hash == 0 { 1 } else { hash }
}

#[inline]
pub(super) fn shard_for_hash(h: u64, num_shards: usize) -> usize {
    let top = ((h >> 48) & 0x3ff) as usize;
    if num_shards.is_power_of_two() {
        top & (num_shards - 1)
    } else {
        top % num_shards
    }
}

#[inline]
pub(super) fn bytes_eq_fast(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a.len() == 32 {
        let a0 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
        let b0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let a1 = u64::from_le_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
        let b1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let a2 = u64::from_le_bytes([a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23]]);
        let b2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        let a3 = u64::from_le_bytes([a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31]]);
        let b3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0;
    }
    a == b
}

struct ShardDistinctMaskSet {
    slots: Vec<InlineSlot>,
    mask: usize,
    len: usize,
    grow_at: usize,
    overflow_long: HashMap<Vec<u8>, u64>,
}

impl ShardDistinctMaskSet {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            slots: vec![InlineSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 75) / 100,
            overflow_long: HashMap::default(),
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
    fn prefetch_slot(&self, hash_len: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = (hash_len as usize) & self.mask;
            // SAFETY: `idx` is masked to `0..self.slots.len()`; prefetch is a non-faulting hint.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.slots.as_ptr().add(idx).cast::<i8>(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash_len;
    }

    fn ingest_chunk(&mut self, chunk: &ShardChunk) {
        let entries = &chunk.inline;
        let n = entries.len();
        if n > 0 {
            self.ensure_capacity_for(n);
            let lead = n.min(PREFETCH_DIST);
            for e in &entries[..lead] {
                self.prefetch_slot(e.hash_len);
            }
            for i in 0..n {
                if i + PREFETCH_DIST < n {
                    self.prefetch_slot(entries[i + PREFETCH_DIST].hash_len);
                }
                self.insert_inline_no_grow(&entries[i]);
            }
        }
        for &(_, g0_mask, ref bytes) in &chunk.long_entries {
            *self.overflow_long.entry(bytes.clone()).or_insert(0) |= g0_mask;
        }
    }

    #[inline(always)]
    fn insert_inline_no_grow(&mut self, e: &InlineEntry) {
        let mut idx = (e.hash_len as usize) & self.mask;
        loop {
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.hash_len == 0 {
                slot.hash_len = e.hash_len;
                slot.mask = e.mask;
                slot.words = e.words;
                self.len += 1;
                return;
            }
            if slot.hash_len == e.hash_len && eq_inline_words(&slot.words, &e.words) {
                slot.mask |= e.mask;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![InlineSlot::EMPTY; new_cap];
        for &slot in &self.slots {
            if slot.hash_len != 0 {
                let mut idx = (slot.hash_len as usize) & new_mask;
                while new_slots[idx].hash_len != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.grow_at = (new_cap * 75) / 100;
    }

    fn finalize_counts(&self) -> Vec<i64> {
        let mut counts = vec![0i64; MAX_MASK_GROUPS];
        for slot in &self.slots {
            if slot.hash_len == 0 {
                continue;
            }
            let mut m = slot.mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                counts[bit] += 1;
                m &= m - 1;
            }
        }
        for &mask in self.overflow_long.values() {
            let mut m = mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                counts[bit] += 1;
                m &= m - 1;
            }
        }
        counts
    }
}
