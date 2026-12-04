// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused dictionary-aware execution for `SELECT k0, COUNT(*), COUNT(DISTINCT k1) GROUP BY k0`
//! over Vortex V2 scans.
//!
//! Replaces the four-operator `SingleDistinctToGroupBy` subtree:
//!
//! ```text
//! AggregateExec(Partial, gby=[k0], aggr=[sum(c), count(k1)])
//!   AggregateExec(FinalPartitioned, gby=[k0, k1], aggr=[count(1) as c])
//!     RepartitionExec(Hash([k0, k1], N))
//!       VortexPartialAggregateExec(PairUtf8Count)
//! ```
//!
//! Instead of building a `(k0, k1)` hash map per dictionary, materializing millions of repeated
//! `(k0, k1)` Arrow `StringViewArray` rows, shuffling them through `RepartitionExec`, and
//! re-hashing them downstream, [`VortexFusedDistinctExec`]:
//!
//! 1. Counts `COUNT(*)` per `k0` directly in dictionary code space (no pair hash map).
//! 2. Tracks which global `k0` groups each dictionary entry `c1` appears in using a 64-bit
//!    bitmask (`seen_mask[c1] |= 1u64 << g0`).
//! 3. Decodes each `k1` dictionary once, hashes each active `k1` string once, and streams compact
//!    `(hash, bytes, mask)` chunks directly to the owning shard consumer without Arrow shuffling.
//! 4. Deduplicates `k1` once per shard (merging collection bitmasks with bitwise OR) using
//!    batched software-prefetched probing, then emits one small partial batch per partition.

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
use arrow_array::StringViewArray;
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
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::match_each_integer_ptype;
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
const PREFETCH_BATCH: usize = 16;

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
        // Claim this partition's channels synchronously in `execute()` so all scanners own their
        // senders before polling begins and channels close cleanly when all scanners complete.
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
                    local_k0_counts = scanner.finish(&mut ctx)?;
                }
                Ok::<Vec<i64>, DataFusionError>(local_k0_counts)
            };

            let consume_fut = async move {
                let mut rx = rx;
                let mut mask_set = ShardDistinctMaskSet::new(65_536);
                let mut overflow_set: HashSet<(u32, Vec<u8>)> = HashSet::default();

                while let Some(chunk) = rx.recv().await {
                    mask_set.ingest_chunk(&chunk);
                    for (g0, bytes) in chunk.overflow {
                        overflow_set.insert((g0, bytes));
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

            // Snapshot global k0 keys (all scanners have finished by now).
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

            if out_keys.is_empty() {
                return Ok::<_, DataFusionError>(stream::iter(Vec::new()));
            }

            let row_count = out_keys.len();
            let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(1 + outer_aggs.len());
            cols.push(build_string_array(&out_keys, &type0));
            for agg in &outer_aggs {
                match agg {
                    DistinctOuterAgg::SumCount => {
                        cols.push(Arc::new(Int64Array::from_iter(out_sums.iter().copied())));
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
            Ok(stream::iter(vec![Ok(batch)]))
        };

        let s = stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            s,
        )))
    }
}

/// Shared global `k0` dictionary (`Option<String>` -> `u32` ID) across all partitions in a run.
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

/// Compact prehashed entry shipped from a scanner to a shard consumer.
#[derive(Clone, Copy)]
struct ShardEntry {
    hash: u64,
    offset: u32,
    len: u32,
    mask: u64,
}

/// Batch of unique `k1` values (from one dictionary) destined for a single shard consumer.
struct ShardChunk {
    bytes: Vec<u8>,
    entries: Vec<ShardEntry>,
    overflow: Vec<(u32, Vec<u8>)>,
}

impl ShardChunk {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            entries: Vec::new(),
            overflow: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.overflow.is_empty()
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
        // Drop template `txs` immediately so only scanner-owned senders keep channels open.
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

/// Active dictionary state for a single scanner partition.
struct ActiveBitmaskDict {
    values0: ArrayRef,
    /// Maps local `c0` code (`0..v0_len`) and `v0_len` (null code) to global `g0` ID.
    c0_to_g0: Vec<u32>,
    /// Precomputed bitmask `1u64 << g0` (or `0` if `g0 >= 64`).
    c0_to_bit: Vec<u64>,
    has_overflow_g0: bool,
    values1: ArrayRef,
    values1_valid: Mask,
    /// Per-`c1` 64-bit bitmask of global `g0` groups seen in this dictionary.
    seen_mask: Vec<u64>,
    /// Overflow `(g0, c1)` pairs when `g0 >= 64`.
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
    active: Option<ActiveBitmaskDict>,
    /// Reusable `seen_mask` buffer across consecutive `did` dictionaries.
    reusable_seen_mask: Vec<u64>,
    /// Fallback shard buffers for non-dict chunks.
    fallback_shards: Vec<ShardChunk>,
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
            active: None,
            reusable_seen_mask: Vec::new(),
            fallback_shards: (0..num_shards).map(|_| ShardChunk::new()).collect(),
        }
    }

    #[inline]
    fn add_k0_count(&mut self, g0: u32, delta: i64) {
        let idx = g0 as usize;
        if idx >= self.local_k0_counts.len() {
            self.local_k0_counts.resize(idx + 1, 0);
        }
        self.local_k0_counts[idx] += delta;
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
            let same = self.active.as_ref().is_some_and(|a| {
                ArrayRef::ptr_eq(&a.values0, &d0.values) && ArrayRef::ptr_eq(&a.values1, &d1.values)
            });
            if !same {
                // Keep `c0_to_g0` mapping if `values0` pointer is unchanged (common when only
                // `values1` changes across the 8 `did` dictionaries in a file!).
                let cached_k0 = if let Some(prev) = self.active.take() {
                    let same_v0 = ArrayRef::ptr_eq(&prev.values0, &d0.values);
                    let cached = same_v0.then(|| {
                        (
                            prev.c0_to_g0.clone(),
                            prev.c0_to_bit.clone(),
                            prev.has_overflow_g0,
                        )
                    });
                    self.flush_active_dict(prev, ctx)?;
                    cached
                } else {
                    None
                };

                let (c0_to_g0, c0_to_bit, has_overflow_g0) = match cached_k0 {
                    Some(c) => c,
                    None => self.resolve_values0(&d0.values, ctx)?,
                };

                let v1_len = d1.values.len();
                let v1_valid = d1
                    .values
                    .validity()
                    .and_then(|v| v.execute_mask(v1_len, ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let mut seen_mask = std::mem::take(&mut self.reusable_seen_mask);
                seen_mask.clear();
                seen_mask.resize(v1_len, 0u64);

                self.active = Some(ActiveBitmaskDict {
                    values0: d0.values,
                    c0_to_g0,
                    c0_to_bit,
                    has_overflow_g0,
                    values1: d1.values,
                    values1_valid: v1_valid,
                    seen_mask,
                    overflow_pairs: Vec::new(),
                    has_data: false,
                });
            }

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

            let Some(acc) = self.active.as_mut() else {
                return Err(exec_datafusion_err!("active dict not initialized"));
            };
            acc.has_data = true;
            let v0_len = acc.c0_to_g0.len() - 1;
            let v1_len = acc.seen_mask.len();

            // Local histogram of c0 codes (tiny, fits in L1 cache) -> folded into local_k0_counts.
            let mut c0_counts = vec![0i64; v0_len + 1];

            if v0.all_true() && v1.all_true() && !acc.has_overflow_g0 {
                let c0_to_bit = &acc.c0_to_bit;
                let seen_mask = &mut acc.seen_mask;
                match_each_integer_ptype!(c0_prim.ptype(), |P0| {
                    let s0 = c0_prim.as_slice::<P0>();
                    match_each_integer_ptype!(c1_prim.ptype(), |P1| {
                        let s1 = c1_prim.as_slice::<P1>();
                        for (&a, &b) in s0.iter().zip(s1.iter()) {
                            let ia = a as usize;
                            let ib = b as usize;
                            c0_counts[ia] += 1;
                            seen_mask[ib] |= c0_to_bit[ia];
                        }
                    });
                });
            } else {
                let c0_to_g0 = &acc.c0_to_g0;
                let c0_to_bit = &acc.c0_to_bit;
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

            let c0_to_g0 = acc.c0_to_g0.clone();
            for (ia, cnt) in c0_counts.into_iter().enumerate() {
                if cnt > 0 {
                    self.add_k0_count(c0_to_g0[ia], cnt);
                }
            }
            return Ok(());
        }

        // General non-dict fallback.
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
        let mut table = self.run.global_k0.lock();
        let n = a0.len();
        let mut row_g0 = Vec::with_capacity(n);
        for i in 0..n {
            row_g0.push(table.get_or_insert(arrow_str_at(a0, i)));
        }
        drop(table);

        for (i, g0) in row_g0.into_iter().enumerate() {
            self.add_k0_count(g0, 1);
            if let Some(s1) = arrow_str_at(a1, i) {
                let bytes = s1.as_bytes();
                let h = hash_bytes_64(bytes);
                let shard = shard_for_hash(h, self.num_shards);
                let dst = &mut self.fallback_shards[shard];
                if (g0 as usize) < MAX_MASK_GROUPS {
                    let off = dst.bytes.len() as u32;
                    dst.bytes.extend_from_slice(bytes);
                    dst.entries.push(ShardEntry {
                        hash: h,
                        offset: off,
                        len: bytes.len() as u32,
                        mask: 1u64 << g0,
                    });
                } else {
                    dst.overflow.push((g0, bytes.to_vec()));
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
        // Extra slot at index `v0_len` represents a NULL code in `c0`.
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
            self.reusable_seen_mask = acc.seen_mask;
            return Ok(());
        }

        // Decode `values1` ONCE sequentially (e.g. OnPair -> StringViewArray) and pack active
        // entries contiguously per shard so consumers stream sequentially from L1/L2.
        let arrow1 = execute_arrow_dt(acc.values1, &self.type1, ctx)?;
        let v1_all_valid = acc.values1_valid.all_true();
        let num_shards = self.num_shards;

        let mut shard_chunks: Vec<ShardChunk> =
            (0..num_shards).map(|_| ShardChunk::new()).collect();
        let est_per_shard = (acc.seen_mask.len() / num_shards).max(64);
        for sc in &mut shard_chunks {
            sc.entries.reserve(est_per_shard);
            sc.bytes.reserve(est_per_shard * 32);
        }

        if let Some(sv1) = arrow1.as_any().downcast_ref::<StringViewArray>() {
            let has_nulls = !v1_all_valid || sv1.null_count() > 0;
            for (c1, &mask) in acc.seen_mask.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                if has_nulls && (!acc.values1_valid.value(c1) || !sv1.is_valid(c1)) {
                    continue;
                }
                let bytes = sv1.value(c1).as_bytes();
                let h = hash_bytes_64(bytes);
                let shard = shard_for_hash(h, num_shards);
                let dst = &mut shard_chunks[shard];
                let off = dst.bytes.len() as u32;
                dst.bytes.extend_from_slice(bytes);
                dst.entries.push(ShardEntry {
                    hash: h,
                    offset: off,
                    len: bytes.len() as u32,
                    mask,
                });
            }
        } else {
            for (c1, &mask) in acc.seen_mask.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                if !v1_all_valid && !acc.values1_valid.value(c1) {
                    continue;
                }
                if let Some(s) = arrow_str_at(&arrow1, c1) {
                    let bytes = s.as_bytes();
                    let h = hash_bytes_64(bytes);
                    let shard = shard_for_hash(h, num_shards);
                    let dst = &mut shard_chunks[shard];
                    let off = dst.bytes.len() as u32;
                    dst.bytes.extend_from_slice(bytes);
                    dst.entries.push(ShardEntry {
                        hash: h,
                        offset: off,
                        len: bytes.len() as u32,
                        mask,
                    });
                }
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
                    let shard = shard_for_hash(h, num_shards);
                    shard_chunks[shard].overflow.push((g0, bytes.to_vec()));
                }
            }
        }

        for (shard, sc) in shard_chunks.into_iter().enumerate() {
            if !sc.is_empty() {
                drop(self.txs[shard].send(sc));
            }
        }

        self.reusable_seen_mask = acc.seen_mask;
        Ok(())
    }

    fn finish(mut self, ctx: &mut ExecutionCtx) -> DFResult<Vec<i64>> {
        if let Some(prev) = self.active.take() {
            self.flush_active_dict(prev, ctx)?;
        }
        for (shard, sc) in self.fallback_shards.into_iter().enumerate() {
            if !sc.is_empty() {
                drop(self.txs[shard].send(sc));
            }
        }
        drop(self.txs);
        Ok(self.local_k0_counts)
    }
}

#[inline]
pub(super) fn hash_bytes_64(bytes: &[u8]) -> u64 {
    // Fast 2-lane parallel hash for 32-byte identifiers (e.g. `did:plc:...`), breaking the
    // serial multiply dependency chain while mixing all 32 bytes.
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
    let top = (h >> 48) as usize;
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

/// 24-byte slot storing ONE unique `k1` value plus its full 64-bit hash and 64-bit `k0` group
/// bitmask (so `grow()` rehashes without touching `arena`).
#[derive(Clone, Copy)]
struct MaskSlot {
    /// 64-bit hash (`0` marks an empty slot).
    hash: u64,
    /// Bitmask of `g0` (`0..64`) groups seen for this `k1` value.
    mask: u64,
    /// Byte offset into `arena`.
    offset: u32,
    /// Byte length in `arena`.
    len: u32,
}

impl MaskSlot {
    const EMPTY: Self = Self {
        hash: 0,
        mask: 0,
        offset: 0,
        len: 0,
    };
}

struct ShardDistinctMaskSet {
    slots: Vec<MaskSlot>,
    mask: usize,
    len: usize,
    grow_at: usize,
    arena: Vec<u8>,
    overflow: HashMap<Vec<u8>, u64>,
}

impl ShardDistinctMaskSet {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            slots: vec![MaskSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 6) / 10,
            arena: Vec::with_capacity(cap * 24),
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
            if slot.hash == h && slot.len == len {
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

    fn ingest_chunk(&mut self, chunk: &ShardChunk) {
        let entries = &chunk.entries;
        let all_bytes = &chunk.bytes;
        let n = entries.len();
        let mut base = 0usize;
        while base < n {
            let batch_len = (n - base).min(PREFETCH_BATCH);
            let slice = &entries[base..base + batch_len];
            self.ensure_capacity_for(batch_len);

            for e in slice {
                self.prefetch_slot(e.hash);
            }
            for e in slice {
                self.prefetch_arena_if_hit(e.hash, e.len);
            }
            for e in slice {
                let start = e.offset as usize;
                let bytes = &all_bytes[start..start + e.len as usize];
                self.insert_or_merge(e.hash, bytes, e.mask);
            }
            base += batch_len;
        }
    }

    #[inline]
    fn insert_or_merge(&mut self, h: u64, bytes: &[u8], g0_mask: u64) {
        if self.arena.len().saturating_add(bytes.len()) > u32::MAX as usize {
            *self.overflow.entry(bytes.to_vec()).or_insert(0) |= g0_mask;
            return;
        }
        if self.len >= self.grow_at {
            self.grow();
        }
        let len_u32 = bytes.len() as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.hash == 0 {
                let offset = self.arena.len() as u32;
                self.arena.extend_from_slice(bytes);
                slot.hash = h;
                slot.mask = g0_mask;
                slot.offset = offset;
                slot.len = len_u32;
                self.len += 1;
                return;
            }
            if slot.hash == h && slot.len == len_u32 {
                let start = slot.offset as usize;
                let existing = &self.arena[start..start + bytes.len()];
                if bytes_eq_fast(existing, bytes) {
                    slot.mask |= g0_mask;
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
        let mut new_slots = vec![MaskSlot::EMPTY; new_cap];
        for &slot in &self.slots {
            if slot.hash != 0 {
                let mut idx = (slot.hash as usize) & new_mask;
                while new_slots[idx].hash != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.grow_at = (new_cap * 6) / 10;
    }

    fn finalize_counts(&self) -> Vec<i64> {
        let mut counts = vec![0i64; MAX_MASK_GROUPS];
        for slot in &self.slots {
            if slot.hash == 0 {
                continue;
            }
            let mut m = slot.mask;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                counts[bit] += 1;
                m &= m - 1;
            }
        }
        for &mask in self.overflow.values() {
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
