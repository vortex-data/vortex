// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Dictionary-aware partial aggregation over Vortex V2 scans.
//!
//! When DataFusion plans a `Partial` `AggregateExec` directly above a `DataSourceExec` backed by
//! [`VortexSource`], materializing dictionary-encoded columns into Arrow `StringViewArray`s before
//! partial aggregation forces Vortex to expand every row's views and forces DataFusion to hash and
//! compare the repeated strings on every row.
//!
//! [`VortexPartialAggregateExec`] consumes raw Vortex chunks directly from [`VortexOpener`],
//! accumulating `COUNT(*)`, `MIN`, and `MAX` directly in dictionary code space across consecutive
//! chunks that share the same dictionary values, and decodes only the active unique dictionary
//! entries once per dictionary when flushing partial results downstream.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cognitive_complexity,
    clippy::unnecessary_cast,
    reason = "integer dictionary code dispatch and hash-table indexing truncate/expand across ptypes"
)]

mod fused_distinct;
mod fused_single;

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::TimestampMicrosecondArray;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use arrow_schema::TimeUnit;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::buffer::NullBuffer;
use datafusion_common::arrow::buffer::ScalarBuffer;
use datafusion_common::exec_datafusion_err;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::aggregates::AggregateMode;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
pub use fused_distinct::VortexFusedDistinctExec;
pub use fused_single::VortexFusedSingleAggExec;
use futures::TryStreamExt;
use futures::stream;
use futures::stream::BoxStream;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Filter;
use vortex::array::arrays::Masked;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::Slice;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::masked::MaskedArrayExt;
use vortex::array::arrays::masked::MaskedArraySlotsExt;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::match_each_integer_ptype;
use vortex::array::scalar_fn::builtin::cast::Cast;
use vortex::array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::error::VortexResult;
use vortex::mask::Mask;
use vortex_arrow::ExecuteArrowExt;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::VortexSource;
use crate::persistent::opener::ScanChunk;
use crate::persistent::opener::VortexOpener;

const MICROS_PER_HOUR: i64 = 3_600_000_000;
const HOURS_PER_DAY: usize = 24;
const HOUR_NULL_SLOT: usize = 24;
const HOUR_SLOTS: usize = 25;
const NULL_CODE_U32: u32 = u32::MAX;
const MAX_INLINE_AGGS: usize = 4;

/// Which grouping shape [`VortexPartialAggregateExec`] executes.
#[derive(Debug, Clone)]
enum GroupPlan {
    /// `GROUP BY col` on a Utf8/Utf8View column with COUNT/MIN/MAX aggregates.
    SingleUtf8 {
        col_idx: usize,
        output_type: DataType,
        aggs: Vec<AggSpec>,
    },
    /// `GROUP BY col0, col1` on two Utf8/Utf8View columns with COUNT(*) aggregates.
    PairUtf8Count {
        col0: usize,
        type0: DataType,
        col1: usize,
        type1: DataType,
        num_counts: usize,
    },
    /// `GROUP BY col0, EXTRACT(HOUR FROM to_timestamp_micros(col1))` with COUNT(*) aggregates.
    Utf8AndHourCount {
        utf8_col: usize,
        utf8_type: DataType,
        time_us_col: usize,
        num_counts: usize,
    },
}

/// Supported partial aggregate expressions.
#[derive(Debug, Clone)]
enum AggSpec {
    CountAll,
    MinI64 {
        col_idx: usize,
        output_type: DataType,
    },
    MaxI64 {
        col_idx: usize,
        output_type: DataType,
    },
}

/// Dictionary-aware partial aggregation directly over a Vortex V2 [`DataSourceExec`].
pub struct VortexPartialAggregateExec {
    plan: GroupPlan,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
}

impl fmt::Debug for VortexPartialAggregateExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexPartialAggregateExec")
            .field("plan", &self.plan)
            .field("schema", &self.schema)
            .finish()
    }
}

impl VortexPartialAggregateExec {
    /// Attempts to replace a `Partial` [`AggregateExec`] directly above a Vortex V2
    /// [`DataSourceExec`] with a dictionary-aware [`VortexPartialAggregateExec`].
    ///
    /// Returns `Ok(None)` when the aggregate or its input is outside the supported fast paths.
    pub fn try_from_aggregate(agg: &AggregateExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if *agg.mode() != AggregateMode::Partial
            || !agg.group_expr().is_single()
            || agg.limit_options().is_some()
            || !agg.dynamic_expressions_produced().is_empty()
            || !agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(source_exec) = agg.input().downcast_ref::<DataSourceExec>() else {
            return Ok(None);
        };
        let Some(file_scan_config) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        else {
            return Ok(None);
        };
        let Some(vortex_source) = file_scan_config
            .file_source()
            .downcast_ref::<VortexSource>()
        else {
            return Ok(None);
        };
        if !vortex_source.is_scan_v2() || file_scan_config.limit.is_some() {
            return Ok(None);
        }

        let input_schema = agg.input_schema();
        let output_schema = agg.schema();

        let aggs = match parse_aggs(agg, &input_schema, &output_schema) {
            Some(aggs) if !aggs.is_empty() && aggs.len() <= MAX_INLINE_AGGS => aggs,
            _ => return Ok(None),
        };

        let group_exprs = agg.group_expr().expr();
        let plan = match group_exprs {
            [(g0, _)] => {
                let Some(col_idx) = match_column_opt(g0.as_ref()) else {
                    return Ok(None);
                };
                let output_type = output_schema.field(0).data_type().clone();
                if !matches!(output_type, DataType::Utf8View | DataType::Utf8) {
                    return Ok(None);
                }
                if !matches!(
                    input_schema.field(col_idx).data_type(),
                    DataType::Utf8View | DataType::Utf8
                ) {
                    return Ok(None);
                }
                GroupPlan::SingleUtf8 {
                    col_idx,
                    output_type,
                    aggs,
                }
            }
            [(g0, _), (g1, _)] => {
                if !aggs.iter().all(|a| matches!(a, AggSpec::CountAll)) {
                    return Ok(None);
                }
                let Some(col0) = match_column_opt(g0.as_ref()) else {
                    return Ok(None);
                };
                let type0 = output_schema.field(0).data_type().clone();
                if !matches!(type0, DataType::Utf8View | DataType::Utf8)
                    || !matches!(
                        input_schema.field(col0).data_type(),
                        DataType::Utf8View | DataType::Utf8
                    )
                {
                    return Ok(None);
                }

                if let Some(col1) = match_column_opt(g1.as_ref()) {
                    let type1 = output_schema.field(1).data_type().clone();
                    if !matches!(type1, DataType::Utf8View | DataType::Utf8)
                        || !matches!(
                            input_schema.field(col1).data_type(),
                            DataType::Utf8View | DataType::Utf8
                        )
                    {
                        return Ok(None);
                    }
                    GroupPlan::PairUtf8Count {
                        col0,
                        type0,
                        col1,
                        type1,
                        num_counts: aggs.len(),
                    }
                } else if let Some(time_us_col) = match_hour_of_micros(g1.as_ref()) {
                    if *output_schema.field(1).data_type() != DataType::Int32
                        || *input_schema.field(time_us_col).data_type() != DataType::Int64
                    {
                        return Ok(None);
                    }
                    GroupPlan::Utf8AndHourCount {
                        utf8_col: col0,
                        utf8_type: type0,
                        time_us_col,
                        num_counts: aggs.len(),
                    }
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };

        let source_exec = Arc::new(DataSourceExec::new(Arc::clone(source_exec.data_source())));

        Ok(Some(Arc::new(Self {
            plan,
            schema: output_schema,
            properties: Arc::clone(agg.properties()),
            source_exec,
            file_scan_config: Arc::new(file_scan_config.clone()),
            vortex_source: Arc::new(vortex_source.clone()),
        })))
    }
}

fn match_column_opt(expr: &dyn PhysicalExpr) -> Option<usize> {
    expr.downcast_ref::<df_expr::Column>()
        .map(df_expr::Column::index)
}

/// Matches `date_part('HOUR', to_timestamp_micros(col))`.
fn match_hour_of_micros(expr: &dyn PhysicalExpr) -> Option<usize> {
    let f = expr.downcast_ref::<ScalarFunctionExpr>()?;
    if !f.name().eq_ignore_ascii_case("date_part") || f.args().len() != 2 {
        return None;
    }
    let part = f.args()[0].downcast_ref::<df_expr::Literal>()?.value();
    let is_hour = match part {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::Utf8View(Some(s))
        | ScalarValue::LargeUtf8(Some(s)) => s.eq_ignore_ascii_case("hour"),
        _ => false,
    };
    if !is_hour {
        return None;
    }
    match_to_timestamp_micros(f.args()[1].as_ref())
}

/// Matches `to_timestamp_micros(col)`.
fn match_to_timestamp_micros(expr: &dyn PhysicalExpr) -> Option<usize> {
    let f = expr.downcast_ref::<ScalarFunctionExpr>()?;
    if !f.name().eq_ignore_ascii_case("to_timestamp_micros") || f.args().len() != 1 {
        return None;
    }
    match_column_opt(f.args()[0].as_ref())
}

fn parse_aggs(
    agg: &AggregateExec,
    input_schema: &SchemaRef,
    output_schema: &SchemaRef,
) -> Option<Vec<AggSpec>> {
    let num_groups = agg.group_expr().expr().len();
    let mut specs = Vec::with_capacity(agg.aggr_expr().len());
    for (idx, aggr) in agg.aggr_expr().iter().enumerate() {
        if aggr.is_distinct() || !aggr.order_bys().is_empty() {
            return None;
        }
        let state_fields = aggr.state_fields().ok()?;
        if state_fields.len() != 1 {
            return None;
        }
        let out_field = output_schema.field(num_groups + idx);
        let out_dt = out_field.data_type().clone();
        let name = aggr.fun().name();
        let exprs = aggr.expressions();
        if exprs.len() != 1 {
            return None;
        }
        match name {
            "count" => {
                let lit = exprs[0].downcast_ref::<df_expr::Literal>()?;
                if lit.value().is_null() || out_dt != DataType::Int64 {
                    return None;
                }
                specs.push(AggSpec::CountAll);
            }
            "min" | "max" => {
                let col_idx = if let Some(c) = match_column_opt(exprs[0].as_ref()) {
                    if *input_schema.field(c).data_type() != DataType::Int64
                        || out_dt != DataType::Int64
                    {
                        return None;
                    }
                    c
                } else {
                    let c = match_to_timestamp_micros(exprs[0].as_ref())?;
                    if *input_schema.field(c).data_type() != DataType::Int64
                        || out_dt != DataType::Timestamp(TimeUnit::Microsecond, None)
                    {
                        return None;
                    }
                    c
                };
                if name == "min" {
                    specs.push(AggSpec::MinI64 {
                        col_idx,
                        output_type: out_dt,
                    });
                } else {
                    specs.push(AggSpec::MaxI64 {
                        col_idx,
                        output_type: out_dt,
                    });
                }
            }
            _ => return None,
        }
    }
    Some(specs)
}

impl DisplayAs for VortexPartialAggregateExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "VortexPartialAggregateExec")
            }
        }
    }
}

impl ExecutionPlan for VortexPartialAggregateExec {
    fn name(&self) -> &'static str {
        "VortexPartialAggregateExec"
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
                "VortexPartialAggregateExec expects 0 children, got {}",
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
        let object_store = context
            .runtime_env()
            .object_store(&self.file_scan_config.object_store_url)?;
        let opener = self.vortex_source.create_vortex_opener(
            object_store,
            &self.file_scan_config,
            partition,
        )?;
        let mut files: VecDeque<PartitionedFile> = self
            .file_scan_config
            .file_groups
            .get(partition)
            .map(|fg| fg.files().iter().cloned().collect())
            .unwrap_or_default();
        let plan = self.plan.clone();
        let schema = Arc::clone(&self.schema);
        let ctx = self.vortex_source.session.create_execution_ctx();

        let next_open = files
            .pop_front()
            .map(|f| opener.open_vortex_chunks(f))
            .transpose()?;
        let init = StreamState {
            opener,
            files,
            next_open,
            current_stream: None,
            pending: VecDeque::new(),
            agg: PartitionAggState::new(&plan),
            schema: Arc::clone(&schema),
            ctx,
            flushed: false,
        };

        let s = stream::try_unfold(init, |mut st| async move {
            loop {
                if let Some(batch) = st.pending.pop_front() {
                    return Ok(Some((batch, st)));
                }
                if st.flushed {
                    return Ok(None);
                }
                if st.current_stream.is_none() {
                    if let Some(open_fut) = st.next_open.take() {
                        st.current_stream = Some(open_fut.await?);
                        st.next_open = st
                            .files
                            .pop_front()
                            .map(|f| st.opener.open_vortex_chunks(f))
                            .transpose()?;
                    } else {
                        st.agg.flush(&st.schema, &mut st.ctx, &mut st.pending)?;
                        st.flushed = true;
                        continue;
                    }
                }
                let Some(stream) = st.current_stream.as_mut() else {
                    return Err(exec_datafusion_err!("current stream not initialized"));
                };
                let next_chunk = stream.try_next().await?;
                match next_chunk {
                    Some(ScanChunk::Vortex {
                        chunk,
                        column_indices,
                    }) => {
                        st.agg.ingest_vortex(
                            chunk,
                            &column_indices,
                            &st.schema,
                            &mut st.ctx,
                            &mut st.pending,
                        )?;
                    }
                    Some(ScanChunk::Arrow(batch)) => {
                        st.agg
                            .ingest_arrow(&batch, &st.schema, &mut st.ctx, &mut st.pending)?;
                    }
                    None => {
                        st.current_stream = None;
                    }
                }
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, s)))
    }
}

struct StreamState {
    opener: VortexOpener,
    files: VecDeque<PartitionedFile>,
    next_open: Option<futures::future::BoxFuture<'static, DFResult<BoxStream<'static, DFResult<ScanChunk>>>>>,
    current_stream: Option<BoxStream<'static, DFResult<ScanChunk>>>,
    pending: VecDeque<RecordBatch>,
    agg: PartitionAggState,
    schema: SchemaRef,
    ctx: ExecutionCtx,
    flushed: bool,
}

/// Unwraps optional `Mask`/`Masked`/`Cast`/`Filter`/`Slice` layers around a `Dict` column,
/// collecting any extra row-level validity mask that must be intersected with the codes' validity.
struct DictView {
    codes: ArrayRef,
    values: ArrayRef,
    extra_mask: Option<Mask>,
}

fn filter_mask_by_mask(mask: Mask, filter: &Mask, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
    match mask {
        Mask::AllTrue(_) => Ok(Mask::new_true(filter.true_count())),
        Mask::AllFalse(_) => Ok(Mask::new_false(filter.true_count())),
        Mask::Values(mv) => {
            let bool_arr = BoolArray::from(mv.bit_buffer().clone()).into_array();
            bool_arr.filter(filter.clone())?.execute::<Mask>(ctx)
        }
    }
}

fn intersect_opt_mask(outer: Option<Mask>, inner: Option<Mask>) -> Option<Mask> {
    match (outer, inner) {
        (Some(a), Some(b)) => Some(a & &b),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn try_unwrap_dict(mut array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DictView>> {
    let mut extra_mask: Option<Mask> = None;
    loop {
        if let Some(dict) = array.as_opt::<Dict>() {
            return Ok(Some(DictView {
                codes: dict.codes().clone(),
                values: dict.values().clone(),
                extra_mask,
            }));
        }
        if let Some(masked) = array.as_opt::<Masked>() {
            let m = masked.masked_validity().execute_mask(masked.len(), ctx)?;
            extra_mask = intersect_opt_mask(extra_mask, Some(m));
            array = masked.child().clone();
            continue;
        }
        if let Some(sf) = array.as_opt::<ScalarFn>() {
            if sf.scalar_fn().is::<MaskFn>() {
                let mask_arr = sf.child_at(1).clone();
                let m = mask_arr.execute::<Mask>(ctx)?;
                extra_mask = intersect_opt_mask(extra_mask, Some(m));
                array = sf.child_at(0).clone();
                continue;
            }
            if sf.scalar_fn().is::<Cast>() && sf.child_at(0).dtype().is_utf8() {
                array = sf.child_at(0).clone();
                continue;
            }
        }
        if let Some(filter) = array.as_opt::<Filter>() {
            let Some(inner) = try_unwrap_dict(filter.child().clone(), ctx)? else {
                return Ok(None);
            };
            let fmask = filter.filter_mask();
            let codes = inner.codes.filter(fmask.clone())?;
            let inner_extra = match inner.extra_mask {
                Some(im) => Some(filter_mask_by_mask(im, fmask, ctx)?),
                None => None,
            };
            return Ok(Some(DictView {
                codes,
                values: inner.values,
                extra_mask: intersect_opt_mask(extra_mask, inner_extra),
            }));
        }
        if let Some(slice) = array.as_opt::<Slice>() {
            let Some(inner) = try_unwrap_dict(slice.child().clone(), ctx)? else {
                return Ok(None);
            };
            let range = slice.slice_range().clone();
            let codes = inner.codes.slice(range.clone())?;
            let inner_extra = inner.extra_mask.map(|im| im.slice(range));
            return Ok(Some(DictView {
                codes,
                values: inner.values,
                extra_mask: intersect_opt_mask(extra_mask, inner_extra),
            }));
        }
        return Ok(None);
    }
}

#[inline]
fn hour_of_micros(ts: i64) -> usize {
    if ts >= 0 {
        (((ts as u64) / (MICROS_PER_HOUR as u64)) % (HOURS_PER_DAY as u64)) as usize
    } else {
        ts.div_euclid(MICROS_PER_HOUR)
            .rem_euclid(HOURS_PER_DAY as i64) as usize
    }
}

/// Accumulates `COUNT(*)` directly from dictionary codes without an intermediate buffer.
/// Null dictionary value slots (`!values_valid.value(c)`) are folded into `counts[vlen]` once
/// at flush time rather than checked on every row.
fn accumulate_counts_direct(
    codes: ArrayRef,
    extra_mask: Option<Mask>,
    counts: &mut [i64],
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let len = codes.len();
    let vlen = counts.len() - 1;
    let codes_prim = codes.execute::<PrimitiveArray>(ctx)?;
    let mut valid = codes_prim.validity()?.execute_mask(len, ctx)?;
    if let Some(em) = extra_mask {
        valid = valid & &em;
    }

    if valid.all_false() {
        counts[vlen] += len as i64;
        return Ok(());
    }

    match_each_integer_ptype!(codes_prim.ptype(), |P| {
        let slice = codes_prim.as_slice::<P>();
        match &valid {
            Mask::AllTrue(_) => {
                if vlen <= 64 {
                    let mut c0 = [0i64; 64];
                    let mut c1 = [0i64; 64];
                    let mut c2 = [0i64; 64];
                    let mut c3 = [0i64; 64];
                    let (chunks, rem) = slice.as_chunks::<4>();
                    for ch in chunks {
                        c0[(ch[0] as usize) & 63] += 1;
                        c1[(ch[1] as usize) & 63] += 1;
                        c2[(ch[2] as usize) & 63] += 1;
                        c3[(ch[3] as usize) & 63] += 1;
                    }
                    for &c in rem {
                        c0[(c as usize) & 63] += 1;
                    }
                    for i in 0..vlen {
                        counts[i] += c0[i] + c1[i] + c2[i] + c3[i];
                    }
                } else {
                    for &c in slice {
                        counts[c as usize] += 1;
                    }
                }
            }
            Mask::Values(mv) => {
                let mut valid_total = 0usize;
                if vlen <= 64 {
                    // Slot 64 accumulates null rows branchlessly inside mixed 64-row bit words.
                    let mut c0 = [0i64; 65];
                    let mut c1 = [0i64; 65];
                    let mut c2 = [0i64; 65];
                    let mut c3 = [0i64; 65];
                    let bb = mv.bit_buffer();
                    let mut row = 0usize;
                    let total = slice.len();
                    // Fast aligned 64-bit word scan when bit offset is 0 (common case).
                    if bb.offset() == 0 {
                        let raw = bb.inner().as_slice();
                        let full_words = total / 64;
                        for w_idx in 0..full_words {
                            let base = w_idx * 64;
                            let word = u64::from_le_bytes([
                                raw[w_idx * 8],
                                raw[w_idx * 8 + 1],
                                raw[w_idx * 8 + 2],
                                raw[w_idx * 8 + 3],
                                raw[w_idx * 8 + 4],
                                raw[w_idx * 8 + 5],
                                raw[w_idx * 8 + 6],
                                raw[w_idx * 8 + 7],
                            ]);
                            if word == u64::MAX {
                                valid_total += 64;
                                let blk = &slice[base..base + 64];
                                let (chunks, _) = blk.as_chunks::<4>();
                                for ch in chunks {
                                    c0[(ch[0] as usize) & 63] += 1;
                                    c1[(ch[1] as usize) & 63] += 1;
                                    c2[(ch[2] as usize) & 63] += 1;
                                    c3[(ch[3] as usize) & 63] += 1;
                                }
                            } else if word != 0 {
                                valid_total += word.count_ones() as usize;
                                let blk = &slice[base..base + 64];
                                let mut w = word;
                                for j in (0..64).step_by(4) {
                                    let b0 = if (w & 1) != 0 { (blk[j] as usize) & 63 } else { 64 };
                                    let b1 = if (w & 2) != 0 { (blk[j + 1] as usize) & 63 } else { 64 };
                                    let b2 = if (w & 4) != 0 { (blk[j + 2] as usize) & 63 } else { 64 };
                                    let b3 = if (w & 8) != 0 { (blk[j + 3] as usize) & 63 } else { 64 };
                                    c0[b0] += 1;
                                    c1[b1] += 1;
                                    c2[b2] += 1;
                                    c3[b3] += 1;
                                    w >>= 4;
                                }
                            }
                        }
                        row = full_words * 64;
                        for j in row..total {
                            if bb.value(j) {
                                valid_total += 1;
                                c0[(slice[j] as usize) & 63] += 1;
                            }
                        }
                    } else {
                        for (start, end) in bb.set_slices() {
                            valid_total += end - start;
                            let (chunks, rem) = slice[start..end].as_chunks::<4>();
                            for ch in chunks {
                                c0[(ch[0] as usize) & 63] += 1;
                                c1[(ch[1] as usize) & 63] += 1;
                                c2[(ch[2] as usize) & 63] += 1;
                                c3[(ch[3] as usize) & 63] += 1;
                            }
                            for &c in rem {
                                c0[(c as usize) & 63] += 1;
                            }
                        }
                    }
                    let _ = row;
                    for i in 0..vlen {
                        counts[i] += c0[i] + c1[i] + c2[i] + c3[i];
                    }
                } else {
                    for (start, end) in mv.bit_buffer().set_slices() {
                        valid_total += end - start;
                        for &c in &slice[start..end] {
                            counts[c as usize] += 1;
                        }
                    }
                }
                counts[vlen] += (len - valid_total) as i64;
            }
            Mask::AllFalse(_) => {
                counts[vlen] += len as i64;
            }
        }
    });
    Ok(())
}

/// Accumulates `SingleUtf8` with MIN/MAX/COUNT directly from dictionary codes without an
/// intermediate `code_buf`. Null dictionary value slots are folded into `slots[vlen]` at flush time.
fn accumulate_single_slots_direct(
    codes: ArrayRef,
    extra_mask: Option<Mask>,
    aggs: &[AggSpec],
    agg_slices: &[Option<(&[i64], &Mask)>],
    slots: &mut [SingleSlot],
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let len = codes.len();
    let vlen = slots.len() - 1;
    let codes_prim = codes.execute::<PrimitiveArray>(ctx)?;
    let mut valid = codes_prim.validity()?.execute_mask(len, ctx)?;
    if let Some(em) = extra_mask {
        valid = valid & &em;
    }

    #[inline]
    fn update_slot(
        slot: &mut SingleSlot,
        row: usize,
        aggs: &[AggSpec],
        agg_slices: &[Option<(&[i64], &Mask)>],
    ) {
        slot.count += 1;
        for (a_idx, spec) in aggs.iter().enumerate() {
            if let Some((slice, valid)) = agg_slices[a_idx]
                && valid.value(row)
            {
                let v = slice[row];
                let bit = 1u64 << a_idx;
                if slot.valid_mask & bit == 0 {
                    slot.values[a_idx] = v;
                    slot.valid_mask |= bit;
                } else {
                    match spec {
                        AggSpec::MinI64 { .. } => {
                            if v < slot.values[a_idx] {
                                slot.values[a_idx] = v;
                            }
                        }
                        AggSpec::MaxI64 { .. } => {
                            if v > slot.values[a_idx] {
                                slot.values[a_idx] = v;
                            }
                        }
                        AggSpec::CountAll => {}
                    }
                }
            }
        }
    }

    if valid.all_false() {
        let null_slot = &mut slots[vlen];
        for row in 0..len {
            update_slot(null_slot, row, aggs, agg_slices);
        }
        return Ok(());
    }

    match_each_integer_ptype!(codes_prim.ptype(), |P| {
        let slice = codes_prim.as_slice::<P>();
        if valid.all_true() {
            for (row, &c) in slice.iter().enumerate() {
                update_slot(&mut slots[c as usize], row, aggs, agg_slices);
            }
        } else {
            for (row, &c) in slice.iter().enumerate() {
                let slot_idx = if valid.value(row) { c as usize } else { vlen };
                update_slot(&mut slots[slot_idx], row, aggs, agg_slices);
            }
        }
    });
    Ok(())
}

/// Accumulates `(code, hour)` counts directly without an intermediate `code_buf`.
/// Null dictionary value slots are folded into `counts[vlen * HOUR_SLOTS..]` at flush time.
fn accumulate_hour_direct(
    codes: ArrayRef,
    extra_mask: Option<Mask>,
    ts_slice: &[i64],
    ts_valid: &Mask,
    vlen: usize,
    counts: &mut [i64],
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let len = codes.len();
    let codes_prim = codes.execute::<PrimitiveArray>(ctx)?;
    let mut valid = codes_prim.validity()?.execute_mask(len, ctx)?;
    if let Some(em) = extra_mask {
        valid = valid & &em;
    }

    let ts_all_valid = ts_valid.all_true();
    if valid.all_false() {
        let base = vlen * HOUR_SLOTS;
        if ts_all_valid {
            for &ts in ts_slice {
                counts[base + hour_of_micros(ts)] += 1;
            }
        } else {
            for (i, &ts) in ts_slice.iter().enumerate() {
                let h = if ts_valid.value(i) {
                    hour_of_micros(ts)
                } else {
                    HOUR_NULL_SLOT
                };
                counts[base + h] += 1;
            }
        }
        return Ok(());
    }

    match_each_integer_ptype!(codes_prim.ptype(), |P| {
        let slice = codes_prim.as_slice::<P>();
        if valid.all_true() && ts_all_valid {
            for (&c, &ts) in slice.iter().zip(ts_slice.iter()) {
                counts[(c as usize) * HOUR_SLOTS + hour_of_micros(ts)] += 1;
            }
        } else if ts_all_valid {
            for (i, (&c, &ts)) in slice.iter().zip(ts_slice.iter()).enumerate() {
                let c_slot = if valid.value(i) { c as usize } else { vlen };
                counts[c_slot * HOUR_SLOTS + hour_of_micros(ts)] += 1;
            }
        } else {
            for (i, (&c, &ts)) in slice.iter().zip(ts_slice.iter()).enumerate() {
                let c_slot = if valid.value(i) { c as usize } else { vlen };
                let h = if ts_valid.value(i) {
                    hour_of_micros(ts)
                } else {
                    HOUR_NULL_SLOT
                };
                counts[c_slot * HOUR_SLOTS + h] += 1;
            }
        }
    });
    Ok(())
}

/// Compact 8-byte-per-slot open-addressing map for packed `(u16, u16)` keys -> `u32` counts.
/// Fits 131k slots in 1 MiB (inside per-core L2 cache). `count == 0` marks an empty slot.
struct U32CountMap {
    entries: Vec<(u32, u32)>,
    mask: usize,
    shift: u32,
    len: usize,
    grow_at: usize,
}

impl U32CountMap {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        let shift = 32 - cap.trailing_zeros();
        Self {
            entries: vec![(0, 0); cap],
            mask: cap - 1,
            shift,
            len: 0,
            grow_at: (cap * 6) / 10,
        }
    }

    #[inline]
    fn hash(&self, key: u32) -> usize {
        (key.wrapping_mul(0x9e37_79b1) >> self.shift) as usize
    }

    #[inline]
    fn add_one(&mut self, key: u32) {
        if self.len >= self.grow_at {
            self.grow();
        }
        let mut idx = self.hash(key);
        loop {
            // SAFETY: `idx` is masked to `0..self.entries.len()` and `cap` is a power of two.
            let entry = unsafe { self.entries.get_unchecked_mut(idx) };
            if entry.1 == 0 {
                entry.0 = key;
                entry.1 = 1;
                self.len += 1;
                return;
            }
            if entry.0 == key {
                entry.1 += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.entries.len() * 2;
        let new_mask = new_cap - 1;
        let new_shift = 32 - new_cap.trailing_zeros();
        let mut new_entries = vec![(0u32, 0u32); new_cap];
        for &(k, v) in &self.entries {
            if v != 0 {
                let mut idx = (k.wrapping_mul(0x9e37_79b1) >> new_shift) as usize;
                while new_entries[idx].1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_entries[idx] = (k, v);
            }
        }
        self.entries = new_entries;
        self.mask = new_mask;
        self.shift = new_shift;
        self.grow_at = (new_cap * 6) / 10;
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear_for_reuse(&mut self) {
        if self.len > 0 {
            self.entries.fill((0, 0));
            self.len = 0;
        }
    }
}

/// Fast open-addressing map from `u64` packed `(code0, code1)` keys to `i64` counts.
/// `count == 0` marks an empty slot.
struct U64CountMap {
    entries: Vec<(u64, i64)>,
    mask: usize,
    len: usize,
    grow_at: usize,
}

impl U64CountMap {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            entries: vec![(0, 0); cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 6) / 10,
        }
    }

    #[inline]
    fn hash(key: u64) -> usize {
        let x = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((x >> 32) ^ x) as usize
    }

    #[inline]
    fn add(&mut self, key: u64, delta: i64) {
        if self.len >= self.grow_at {
            self.grow();
        }
        let mut idx = Self::hash(key) & self.mask;
        loop {
            // SAFETY: `idx` is masked to `0..self.entries.len()`.
            let entry = unsafe { self.entries.get_unchecked_mut(idx) };
            if entry.1 == 0 {
                entry.0 = key;
                entry.1 = delta;
                self.len += 1;
                return;
            }
            if entry.0 == key {
                entry.1 += delta;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.entries.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_entries = vec![(0u64, 0i64); new_cap];
        for &(k, v) in &self.entries {
            if v != 0 {
                let mut idx = Self::hash(k) & new_mask;
                while new_entries[idx].1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_entries[idx] = (k, v);
            }
        }
        self.entries = new_entries;
        self.mask = new_mask;
        self.grow_at = (new_cap * 6) / 10;
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear_for_reuse(&mut self) {
        if self.len > 0 {
            self.entries.fill((0, 0));
            self.len = 0;
        }
    }
}

enum PairCountMap {
    Compact(U32CountMap),
    Wide(U64CountMap),
}

impl PairCountMap {
    fn is_empty(&self) -> bool {
        match self {
            Self::Compact(m) => m.is_empty(),
            Self::Wide(m) => m.is_empty(),
        }
    }
}

/// Per-group accumulator slot for `SingleUtf8` with MIN/MAX/COUNT (inline, zero heap allocations).
#[derive(Clone, Copy, Debug)]
struct SingleSlot {
    count: i64,
    values: [i64; MAX_INLINE_AGGS],
    valid_mask: u64,
}

impl SingleSlot {
    const EMPTY: Self = Self {
        count: 0,
        values: [0; MAX_INLINE_AGGS],
        valid_mask: 0,
    };
}

struct ActiveSingleDict {
    values: ArrayRef,
    values_valid: Mask,
    /// Fast path when all aggregates are `CountAll`.
    counts_only: Vec<i64>,
    /// General slots when MIN/MAX are present.
    slots: Vec<SingleSlot>,
    has_data: bool,
}

struct ActivePairDict {
    values0: ArrayRef,
    values0_valid: Mask,
    values1: ArrayRef,
    values1_valid: Mask,
    map: PairCountMap,
}

struct ActiveHourDict {
    values: ArrayRef,
    values_valid: Mask,
    counts: Vec<i64>,
    has_data: bool,
}

enum PartitionAggState {
    SingleUtf8 {
        col_idx: usize,
        output_type: DataType,
        aggs: Vec<AggSpec>,
        all_counts: bool,
        active: Option<ActiveSingleDict>,
        fallback: HashMap<Option<String>, SingleSlot>,
    },
    PairUtf8Count {
        col0: usize,
        type0: DataType,
        col1: usize,
        type1: DataType,
        num_counts: usize,
        active: Option<ActivePairDict>,
        fallback: HashMap<(Option<String>, Option<String>), i64>,
        code_buf0: Vec<u32>,
        code_buf1: Vec<u32>,
    },
    Utf8AndHourCount {
        utf8_col: usize,
        utf8_type: DataType,
        time_us_col: usize,
        num_counts: usize,
        active: Option<ActiveHourDict>,
        fallback: HashMap<(Option<String>, Option<i32>), i64>,
    },
}

impl PartitionAggState {
    fn new(plan: &GroupPlan) -> Self {
        match plan {
            GroupPlan::SingleUtf8 {
                col_idx,
                output_type,
                aggs,
            } => Self::SingleUtf8 {
                col_idx: *col_idx,
                output_type: output_type.clone(),
                all_counts: aggs.iter().all(|a| matches!(a, AggSpec::CountAll)),
                aggs: aggs.clone(),
                active: None,
                fallback: HashMap::default(),
            },
            GroupPlan::PairUtf8Count {
                col0,
                type0,
                col1,
                type1,
                num_counts,
            } => Self::PairUtf8Count {
                col0: *col0,
                type0: type0.clone(),
                col1: *col1,
                type1: type1.clone(),
                num_counts: *num_counts,
                active: None,
                fallback: HashMap::default(),
                code_buf0: Vec::new(),
                code_buf1: Vec::new(),
            },
            GroupPlan::Utf8AndHourCount {
                utf8_col,
                utf8_type,
                time_us_col,
                num_counts,
            } => Self::Utf8AndHourCount {
                utf8_col: *utf8_col,
                utf8_type: utf8_type.clone(),
                time_us_col: *time_us_col,
                num_counts: *num_counts,
                active: None,
                fallback: HashMap::default(),
            },
        }
    }

    fn ingest_vortex(
        &mut self,
        chunk: ArrayRef,
        column_indices: &[usize],
        schema: &SchemaRef,
        ctx: &mut ExecutionCtx,
        out: &mut VecDeque<RecordBatch>,
    ) -> DFResult<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        // Unwrap top-level Chunked / Filter(Chunked) / Slice(Chunked) BEFORE executing to
        // StructArray so each piece keeps its dictionary encoding intact instead of being
        // concatenated into canonical VarBinView.
        if let Some(chunked) = chunk.as_opt::<Chunked>() {
            for piece in chunked.chunks() {
                self.ingest_vortex(piece, column_indices, schema, ctx, out)?;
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
                    self.ingest_vortex(filtered, column_indices, schema, ctx, out)?;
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
                    self.ingest_vortex(sliced, column_indices, schema, ctx, out)?;
                }
                offset = piece_end;
            }
            return Ok(());
        }

        let struct_arr = chunk
            .execute::<StructArray>(ctx)
            .map_err(|e| exec_datafusion_err!("Failed to execute scan struct: {e}"))?;

        match self {
            Self::SingleUtf8 {
                col_idx,
                output_type,
                aggs,
                all_counts,
                active,
                fallback,
            } => {
                let key_arr = struct_arr.unmasked_field(column_indices[*col_idx]).clone();
                let agg_arrays = if *all_counts {
                    Vec::new()
                } else {
                    execute_i64_aggs(aggs, &struct_arr, column_indices, ctx)?
                };
                let slices: Vec<Option<(&[i64], &Mask)>> = agg_arrays
                    .iter()
                    .map(|opt| opt.as_ref().map(|(p, m)| (p.as_slice::<i64>(), m)))
                    .collect();
                ingest_single_column(
                    key_arr,
                    &slices,
                    0,
                    output_type,
                    aggs,
                    *all_counts,
                    active,
                    fallback,
                    schema,
                    ctx,
                    out,
                )
            }
            Self::PairUtf8Count {
                col0,
                type0,
                col1,
                type1,
                num_counts,
                active,
                fallback,
                code_buf0,
                code_buf1,
            } => {
                let arr0 = struct_arr.unmasked_field(column_indices[*col0]).clone();
                let arr1 = struct_arr.unmasked_field(column_indices[*col1]).clone();
                ingest_pair_columns(
                    arr0,
                    arr1,
                    type0,
                    type1,
                    *num_counts,
                    active,
                    fallback,
                    code_buf0,
                    code_buf1,
                    schema,
                    ctx,
                    out,
                )
            }
            Self::Utf8AndHourCount {
                utf8_col,
                utf8_type,
                time_us_col,
                num_counts,
                active,
                fallback,
            } => {
                let str_arr = struct_arr.unmasked_field(column_indices[*utf8_col]).clone();
                let ts_prim = struct_arr
                    .unmasked_field(column_indices[*time_us_col])
                    .clone()
                    .execute::<PrimitiveArray>(ctx)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let ts_valid = ts_prim
                    .validity()
                    .and_then(|v| v.execute_mask(ts_prim.len(), ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let ts_slice = ts_prim.as_slice::<i64>();
                ingest_hour_column(
                    str_arr,
                    ts_slice,
                    &ts_valid,
                    utf8_type,
                    *num_counts,
                    active,
                    fallback,
                    schema,
                    ctx,
                    out,
                )
            }
        }
    }

    fn ingest_arrow(
        &mut self,
        batch: &RecordBatch,
        _schema: &SchemaRef,
        _ctx: &mut ExecutionCtx,
        _out: &mut VecDeque<RecordBatch>,
    ) -> DFResult<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        match self {
            Self::SingleUtf8 {
                col_idx,
                aggs,
                all_counts,
                fallback,
                ..
            } => {
                let key = batch.column(*col_idx);
                let agg_arrays: Vec<Option<(Vec<i64>, Mask)>> = if *all_counts {
                    Vec::new()
                } else {
                    aggs.iter()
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
                        .collect()
                };
                ingest_single_arrow_key_owned(key, aggs, *all_counts, &agg_arrays, fallback);
                Ok(())
            }
            Self::PairUtf8Count {
                col0,
                col1,
                fallback,
                ..
            } => {
                ingest_pair_arrow(batch.column(*col0), batch.column(*col1), fallback);
                Ok(())
            }
            Self::Utf8AndHourCount {
                utf8_col,
                time_us_col,
                fallback,
                ..
            } => {
                let a0 = batch.column(*utf8_col);
                let ts = batch.column(*time_us_col).as_primitive::<Int64Type>();
                for i in 0..batch.num_rows() {
                    let s = arrow_str_at(a0, i).map(str::to_owned);
                    let h = ts.is_valid(i).then(|| hour_of_micros(ts.value(i)) as i32);
                    *fallback.entry((s, h)).or_insert(0) += 1;
                }
                Ok(())
            }
        }
    }

    fn flush(
        &mut self,
        schema: &SchemaRef,
        ctx: &mut ExecutionCtx,
        out: &mut VecDeque<RecordBatch>,
    ) -> DFResult<()> {
        match self {
            Self::SingleUtf8 {
                output_type,
                aggs,
                all_counts,
                active,
                fallback,
                ..
            } => {
                if let Some(prev) = active.take() {
                    flush_single_dict(prev, output_type, aggs, *all_counts, schema, ctx, out)?;
                }
                if !fallback.is_empty() {
                    let entries = std::mem::take(fallback);
                    let mut keys = Vec::with_capacity(entries.len());
                    let mut slots = Vec::with_capacity(entries.len());
                    for (k, s) in entries {
                        keys.push(k);
                        slots.push(s);
                    }
                    let key_col = build_string_array(&keys, output_type);
                    let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(1 + aggs.len());
                    cols.push(key_col);
                    append_agg_columns_from_slots(&slots, aggs, &mut cols);
                    out.push_back(RecordBatch::try_new(Arc::clone(schema), cols)?);
                }
                Ok(())
            }
            Self::PairUtf8Count {
                type0,
                type1,
                num_counts,
                active,
                fallback,
                ..
            } => {
                if let Some(prev) = active.take() {
                    flush_pair_dict(&prev, type0, type1, *num_counts, schema, ctx, out)?;
                }
                if !fallback.is_empty() {
                    let entries = std::mem::take(fallback);
                    let mut k0 = Vec::with_capacity(entries.len());
                    let mut k1 = Vec::with_capacity(entries.len());
                    let mut counts = Vec::with_capacity(entries.len());
                    for ((a, b), c) in entries {
                        k0.push(a);
                        k1.push(b);
                        counts.push(c);
                    }
                    let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(2 + *num_counts);
                    cols.push(build_string_array(&k0, type0));
                    cols.push(build_string_array(&k1, type1));
                    let c_arr: ArrowArrayRef = Arc::new(Int64Array::from(counts));
                    for _ in 0..*num_counts {
                        cols.push(Arc::clone(&c_arr));
                    }
                    out.push_back(RecordBatch::try_new(Arc::clone(schema), cols)?);
                }
                Ok(())
            }
            Self::Utf8AndHourCount {
                utf8_type,
                num_counts,
                active,
                fallback,
                ..
            } => {
                if let Some(prev) = active.take() {
                    flush_hour_dict(prev, utf8_type, *num_counts, schema, ctx, out)?;
                }
                if !fallback.is_empty() {
                    let entries = std::mem::take(fallback);
                    let mut k0 = Vec::with_capacity(entries.len());
                    let mut hours = Vec::with_capacity(entries.len());
                    let mut counts = Vec::with_capacity(entries.len());
                    for ((s, h), c) in entries {
                        k0.push(s);
                        hours.push(h);
                        counts.push(c);
                    }
                    let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(2 + *num_counts);
                    cols.push(build_string_array(&k0, utf8_type));
                    cols.push(Arc::new(Int32Array::from(hours)));
                    let c_arr: ArrowArrayRef = Arc::new(Int64Array::from(counts));
                    for _ in 0..*num_counts {
                        cols.push(Arc::clone(&c_arr));
                    }
                    out.push_back(RecordBatch::try_new(Arc::clone(schema), cols)?);
                }
                Ok(())
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn ingest_single_column(
    key_arr: ArrayRef,
    agg_slices: &[Option<(&[i64], &Mask)>],
    base_offset: usize,
    output_type: &DataType,
    aggs: &[AggSpec],
    all_counts: bool,
    active: &mut Option<ActiveSingleDict>,
    fallback: &mut HashMap<Option<String>, SingleSlot>,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if key_arr.is_empty() {
        return Ok(());
    }
    if let Some(chunked) = key_arr.as_opt::<Chunked>() {
        let mut off = base_offset;
        for piece in chunked.chunks() {
            let len = piece.len();
            ingest_single_column(
                piece,
                agg_slices,
                off,
                output_type,
                aggs,
                all_counts,
                active,
                fallback,
                schema,
                ctx,
                out,
            )?;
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
        let same_dict = active
            .as_ref()
            .is_some_and(|a| ArrayRef::ptr_eq(&a.values, &dict.values));
        if !same_dict {
            if let Some(prev) = active.take() {
                flush_single_dict(prev, output_type, aggs, all_counts, schema, ctx, out)?;
            }
            let vlen = dict.values.len();
            let values_valid = dict
                .values
                .validity()
                .and_then(|v| v.execute_mask(vlen, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            *active = Some(ActiveSingleDict {
                values: dict.values,
                values_valid,
                counts_only: if all_counts {
                    vec![0i64; vlen + 1]
                } else {
                    Vec::new()
                },
                slots: if all_counts {
                    Vec::new()
                } else {
                    vec![SingleSlot::EMPTY; vlen + 1]
                },
                has_data: false,
            });
        }
        let Some(acc) = active.as_mut() else {
            return Err(exec_datafusion_err!("active dict not initialized"));
        };
        acc.has_data = true;
        if all_counts {
            accumulate_counts_direct(dict.codes, dict.extra_mask, &mut acc.counts_only, ctx)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
        } else {
            accumulate_single_slots_direct(
                dict.codes,
                dict.extra_mask,
                aggs,
                cur_slices,
                &mut acc.slots,
                ctx,
            )
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        }
        return Ok(());
    }

    if let Some(c) = key_arr.as_opt::<Constant>() {
        let scalar = c.scalar();
        let key = if scalar.is_null() {
            None
        } else {
            scalar.as_utf8().value().map(|s| s.as_str().to_owned())
        };
        let entry = fallback.entry(key).or_insert(SingleSlot::EMPTY);
        entry.count += len as i64;
        if !all_counts {
            for (a_idx, agg_spec) in aggs.iter().enumerate() {
                if let Some((slice, valid)) = cur_slices[a_idx] {
                    let bit = 1u64 << a_idx;
                    for (row, &v) in slice.iter().enumerate() {
                        if valid.value(row) {
                            if entry.valid_mask & bit == 0 {
                                entry.values[a_idx] = v;
                                entry.valid_mask |= bit;
                            } else {
                                match agg_spec {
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
        }
        return Ok(());
    }

    let arrow_key = execute_arrow_dt(key_arr, output_type, ctx)?;
    ingest_single_arrow_slices(&arrow_key, aggs, all_counts, cur_slices, fallback);
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn ingest_pair_columns(
    arr0: ArrayRef,
    arr1: ArrayRef,
    type0: &DataType,
    type1: &DataType,
    num_counts: usize,
    active: &mut Option<ActivePairDict>,
    fallback: &mut HashMap<(Option<String>, Option<String>), i64>,
    code_buf0: &mut Vec<u32>,
    code_buf1: &mut Vec<u32>,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if arr0.is_empty() {
        return Ok(());
    }
    if let (Some(c0), Some(c1)) = (arr0.as_opt::<Constant>(), arr1.as_opt::<Constant>()) {
        let k0 = if c0.scalar().is_null() {
            None
        } else {
            c0.scalar().as_utf8().value().map(|s| s.as_str().to_owned())
        };
        let k1 = if c1.scalar().is_null() {
            None
        } else {
            c1.scalar().as_utf8().value().map(|s| s.as_str().to_owned())
        };
        *fallback.entry((k0, k1)).or_insert(0) += arr0.len() as i64;
        return Ok(());
    }
    if let Some(c0) = arr0.as_opt::<Chunked>() {
        let mut off = 0usize;
        for p0 in c0.chunks() {
            let n = p0.len();
            let p1 = arr1
                .slice(off..off + n)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            ingest_pair_columns(
                p0, p1, type0, type1, num_counts, active, fallback, code_buf0, code_buf1, schema,
                ctx, out,
            )?;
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
            ingest_pair_columns(
                p0, p1, type0, type1, num_counts, active, fallback, code_buf0, code_buf1, schema,
                ctx, out,
            )?;
            off += n;
        }
        return Ok(());
    }

    let d0 = try_unwrap_dict(arr0.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
    let d1 = try_unwrap_dict(arr1.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
    // Fast path for `(Constant, Dict)` or `(Dict, Constant)`: count dict codes in O(unique codes)
    // without canonicalizing millions of strings!
    let count_dict_with_const = |const_key: Option<String>,
                                 dict: DictView,
                                 const_is_first: bool,
                                 fallback: &mut HashMap<(Option<String>, Option<String>), i64>,
                                 ctx: &mut ExecutionCtx|
     -> DFResult<()> {
        let len = dict.codes.len();
        let v_len = dict.values.len();
        let c_prim = dict
            .codes
            .execute::<PrimitiveArray>(ctx)
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let mut valid = c_prim
            .validity()
            .and_then(|v| v.execute_mask(len, ctx))
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        if let Some(em) = dict.extra_mask {
            valid = valid & &em;
        }
        let mut counts: HashMap<u32, i64> = HashMap::default();
        let mut null_cnt: i64 = 0;
        if valid.all_true() {
            match_each_integer_ptype!(c_prim.ptype(), |P| {
                for &code in c_prim.as_slice::<P>() {
                    *counts.entry(code as u32).or_insert(0) += 1;
                }
            });
        } else {
            match_each_integer_ptype!(c_prim.ptype(), |P| {
                let slice = c_prim.as_slice::<P>();
                for (i, &code) in slice.iter().enumerate() {
                    if valid.value(i) {
                        *counts.entry(code as u32).or_insert(0) += 1;
                    } else {
                        null_cnt += 1;
                    }
                }
            });
        }
        let values_vbv = dict
            .values
            .execute::<vortex::array::arrays::VarBinViewArray>(ctx)
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let v_valid = values_vbv
            .validity()
            .and_then(|v| v.execute_mask(v_len, ctx))
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        for (code, cnt) in counts {
            let idx = code as usize;
            let s = if v_valid.value(idx) {
                Some(
                    std::str::from_utf8(values_vbv.bytes_at(idx).as_slice())
                        .map_err(|e| exec_datafusion_err!("{e}"))?
                        .to_owned(),
                )
            } else {
                None
            };
            let pair = if const_is_first {
                (const_key.clone(), s)
            } else {
                (s, const_key.clone())
            };
            *fallback.entry(pair).or_insert(0) += cnt;
        }
        if null_cnt > 0 {
            let pair = if const_is_first {
                (const_key, None)
            } else {
                (None, const_key)
            };
            *fallback.entry(pair).or_insert(0) += null_cnt;
        }
        Ok(())
    };
    if let (Some(c0), Some(d1)) = (arr0.as_opt::<Constant>(), d1) {
        let k0 = if c0.scalar().is_null() {
            None
        } else {
            c0.scalar().as_utf8().value().map(|s| s.as_str().to_owned())
        };
        return count_dict_with_const(k0, d1, true, fallback, ctx);
    }
    let d1 = try_unwrap_dict(arr1.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
    if let (Some(d0), Some(c1)) = (d0, arr1.as_opt::<Constant>()) {
        let k1 = if c1.scalar().is_null() {
            None
        } else {
            c1.scalar().as_utf8().value().map(|s| s.as_str().to_owned())
        };
        return count_dict_with_const(k1, d0, false, fallback, ctx);
    }
    let d0 = try_unwrap_dict(arr0.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?;
    if let (Some(d0), Some(d1)) = (d0, d1) {
        let same = active.as_ref().is_some_and(|a| {
            ArrayRef::ptr_eq(&a.values0, &d0.values) && ArrayRef::ptr_eq(&a.values1, &d1.values)
        });
        if !same {
            let v0_len = d0.values.len();
            let v1_len = d1.values.len();
            let want_compact = v0_len < usize::from(u16::MAX) && v1_len < usize::from(u16::MAX);
            let reused_map = if let Some(mut prev) = active.take() {
                flush_pair_dict(&prev, type0, type1, num_counts, schema, ctx, out)?;
                match &mut prev.map {
                    PairCountMap::Compact(m) if want_compact => {
                        m.clear_for_reuse();
                        Some(prev.map)
                    }
                    PairCountMap::Wide(m) if !want_compact => {
                        m.clear_for_reuse();
                        Some(prev.map)
                    }
                    _ => None,
                }
            } else {
                None
            };
            let v0_valid = d0
                .values
                .validity()
                .and_then(|v| v.execute_mask(v0_len, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let v1_valid = d1
                .values
                .validity()
                .and_then(|v| v.execute_mask(v1_len, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let map = reused_map.unwrap_or_else(|| {
                let cap = v1_len.max(1024) * 2;
                if want_compact {
                    PairCountMap::Compact(U32CountMap::new(cap))
                } else {
                    PairCountMap::Wide(U64CountMap::new(cap))
                }
            });
            *active = Some(ActivePairDict {
                values0: d0.values,
                values0_valid: v0_valid,
                values1: d1.values,
                values1_valid: v1_valid,
                map,
            });
        }
        let Some(acc) = active.as_mut() else {
            return Err(exec_datafusion_err!("active pair dict not initialized"));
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

        // Defer `values0_valid` and `values1_valid` checks to flush time so dictionaries that
        // contain a nullable entry still hit the direct zero-copy integer pair fast path.
        if v0.all_true() && v1.all_true() {
            match &mut acc.map {
                PairCountMap::Compact(m) => {
                    match_each_integer_ptype!(c0_prim.ptype(), |P0| {
                        let s0 = c0_prim.as_slice::<P0>();
                        match_each_integer_ptype!(c1_prim.ptype(), |P1| {
                            let s1 = c1_prim.as_slice::<P1>();
                            for (&a, &b) in s0.iter().zip(s1.iter()) {
                                m.add_one(((a as u32) << 16) | (b as u32));
                            }
                        });
                    });
                }
                PairCountMap::Wide(m) => {
                    match_each_integer_ptype!(c0_prim.ptype(), |P0| {
                        let s0 = c0_prim.as_slice::<P0>();
                        match_each_integer_ptype!(c1_prim.ptype(), |P1| {
                            let s1 = c1_prim.as_slice::<P1>();
                            for (&a, &b) in s0.iter().zip(s1.iter()) {
                                m.add(((a as u64) << 32) | (b as u64), 1);
                            }
                        });
                    });
                }
            }
        } else {
            decode_prim_codes_to_u32(
                &c0_prim,
                &v0,
                &acc.values0_valid,
                acc.values0.len(),
                code_buf0,
            );
            decode_prim_codes_to_u32(
                &c1_prim,
                &v1,
                &acc.values1_valid,
                acc.values1.len(),
                code_buf1,
            );
            match &mut acc.map {
                PairCountMap::Compact(m) => {
                    for (&c0, &c1) in code_buf0.iter().zip(code_buf1.iter()) {
                        let k0 = if c0 == NULL_CODE_U32 {
                            u32::from(u16::MAX)
                        } else {
                            c0
                        };
                        let k1 = if c1 == NULL_CODE_U32 {
                            u32::from(u16::MAX)
                        } else {
                            c1
                        };
                        m.add_one((k0 << 16) | k1);
                    }
                }
                PairCountMap::Wide(m) => {
                    for (&c0, &c1) in code_buf0.iter().zip(code_buf1.iter()) {
                        m.add(((c0 as u64) << 32) | (c1 as u64), 1);
                    }
                }
            }
        }
        return Ok(());
    }

    let a0 = execute_arrow_dt(arr0, type0, ctx)?;
    let a1 = execute_arrow_dt(arr1, type1, ctx)?;
    ingest_pair_arrow(&a0, &a1, fallback);
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn ingest_hour_column(
    str_arr: ArrayRef,
    ts_slice: &[i64],
    ts_valid: &Mask,
    utf8_type: &DataType,
    num_counts: usize,
    active: &mut Option<ActiveHourDict>,
    fallback: &mut HashMap<(Option<String>, Option<i32>), i64>,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if str_arr.is_empty() {
        return Ok(());
    }
    if let Some(chunked) = str_arr.as_opt::<Chunked>() {
        let mut off = 0usize;
        for piece in chunked.chunks() {
            let n = piece.len();
            let sub_valid = ts_valid.slice(off..off + n);
            ingest_hour_column(
                piece,
                &ts_slice[off..off + n],
                &sub_valid,
                utf8_type,
                num_counts,
                active,
                fallback,
                schema,
                ctx,
                out,
            )?;
            off += n;
        }
        return Ok(());
    }

    if let Some(dict) =
        try_unwrap_dict(str_arr.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?
    {
        let same = active
            .as_ref()
            .is_some_and(|a| ArrayRef::ptr_eq(&a.values, &dict.values));
        if !same {
            if let Some(prev) = active.take() {
                flush_hour_dict(prev, utf8_type, num_counts, schema, ctx, out)?;
            }
            let vlen = dict.values.len();
            let values_valid = dict
                .values
                .validity()
                .and_then(|v| v.execute_mask(vlen, ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            *active = Some(ActiveHourDict {
                values: dict.values,
                values_valid,
                counts: vec![0i64; (vlen + 1) * HOUR_SLOTS],
                has_data: false,
            });
        }
        let Some(acc) = active.as_mut() else {
            return Err(exec_datafusion_err!("active hour dict not initialized"));
        };
        let vlen = acc.values.len();
        acc.has_data = true;
        accumulate_hour_direct(
            dict.codes,
            dict.extra_mask,
            ts_slice,
            ts_valid,
            vlen,
            &mut acc.counts,
            ctx,
        )
        .map_err(|e| exec_datafusion_err!("{e}"))?;
        return Ok(());
    }

    let a0 = execute_arrow_dt(str_arr, utf8_type, ctx)?;
    for i in 0..a0.len() {
        let s = arrow_str_at(&a0, i).map(str::to_owned);
        let h = ts_valid
            .value(i)
            .then(|| hour_of_micros(ts_slice[i]) as i32);
        *fallback.entry((s, h)).or_insert(0) += 1;
    }
    Ok(())
}

fn decode_prim_codes_to_u32(
    codes_prim: &PrimitiveArray,
    valid: &Mask,
    values_valid: &Mask,
    values_len: usize,
    out: &mut Vec<u32>,
) {
    let len = codes_prim.len();
    out.clear();
    out.reserve(len);
    if valid.all_false() {
        out.resize(len, NULL_CODE_U32);
        return;
    }
    let values_all_valid = values_valid.all_true();
    match_each_integer_ptype!(codes_prim.ptype(), |P| {
        let slice = codes_prim.as_slice::<P>();
        if valid.all_true() && values_all_valid {
            out.extend(slice.iter().map(|&c| c as u32));
        } else if valid.all_true() {
            out.extend(slice.iter().map(|&c| {
                let idx = c as usize;
                if idx < values_len && values_valid.value(idx) {
                    idx as u32
                } else {
                    NULL_CODE_U32
                }
            }));
        } else if values_all_valid {
            for (i, &c) in slice.iter().enumerate() {
                out.push(if valid.value(i) {
                    c as u32
                } else {
                    NULL_CODE_U32
                });
            }
        } else {
            for (i, &c) in slice.iter().enumerate() {
                let idx = c as usize;
                out.push(
                    if valid.value(i) && idx < values_len && values_valid.value(idx) {
                        idx as u32
                    } else {
                        NULL_CODE_U32
                    },
                );
            }
        }
    });
}

fn execute_arrow_dt(
    array: ArrayRef,
    output_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> DFResult<ArrowArrayRef> {
    let field = Field::new("", output_type.clone(), true);
    array
        .execute_arrow(Some(&field), ctx)
        .map_err(|e| exec_datafusion_err!("{e}"))
}

fn execute_i64_aggs(
    aggs: &[AggSpec],
    struct_arr: &StructArray,
    column_indices: &[usize],
    ctx: &mut ExecutionCtx,
) -> DFResult<Vec<Option<(PrimitiveArray, Mask)>>> {
    let mut result: Vec<Option<(PrimitiveArray, Mask)>> = Vec::with_capacity(aggs.len());
    let mut executed_cols: Vec<(usize, usize)> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            AggSpec::CountAll => result.push(None),
            AggSpec::MinI64 { col_idx, .. } | AggSpec::MaxI64 { col_idx, .. } => {
                if let Some(&(_, prev_idx)) = executed_cols.iter().find(|&&(c, _)| c == *col_idx) {
                    result.push(result[prev_idx].clone());
                    continue;
                }
                let prim = struct_arr
                    .unmasked_field(column_indices[*col_idx])
                    .clone()
                    .execute::<PrimitiveArray>(ctx)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let valid = prim
                    .validity()
                    .and_then(|v| v.execute_mask(prim.len(), ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                executed_cols.push((*col_idx, result.len()));
                result.push(Some((prim, valid)));
            }
        }
    }
    Ok(result)
}

fn take_dict_values_arrow(
    values: &ArrayRef,
    codes: Vec<u32>,
    valid: Option<Vec<bool>>,
    output_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> DFResult<ArrowArrayRef> {
    // Zero-copy fast path when taking all entries 0..vlen in order with no nulls
    // (common after TakeSource::compact_take in Q3/Q4).
    if valid.is_none()
        && codes.len() == values.len()
        && codes.iter().enumerate().all(|(i, &c)| c as usize == i)
    {
        return execute_arrow_dt(values.clone(), output_type, ctx);
    }

    // For dense or duplicate-heavy gathers into Utf8View (e.g. PairUtf8Count where the same `did`
    // appears under multiple collections), decode `values` once to StringViewArray and gather
    // 16-byte views directly sharing the same underlying byte buffers (zero re-decompression).
    if *output_type == DataType::Utf8View && codes.len().saturating_mul(2) >= values.len() {
        let decoded = execute_arrow_dt(values.clone(), output_type, ctx)?;
        let sv = decoded.as_string_view();
        let src_views = sv.views();
        let mut out_views = Vec::with_capacity(codes.len());
        let nulls = match valid {
            Some(bits) => {
                let mut out_valid = Vec::with_capacity(codes.len());
                for (&c, is_valid) in codes.iter().zip(bits.iter()) {
                    let idx = c as usize;
                    if *is_valid && sv.is_valid(idx) {
                        out_views.push(src_views[idx]);
                        out_valid.push(true);
                    } else {
                        out_views.push(0u128);
                        out_valid.push(false);
                    }
                }
                Some(NullBuffer::from(out_valid))
            }
            None if sv.null_count() == 0 => {
                for &c in &codes {
                    out_views.push(src_views[c as usize]);
                }
                None
            }
            None => {
                let mut out_valid = Vec::with_capacity(codes.len());
                for &c in &codes {
                    let idx = c as usize;
                    if sv.is_valid(idx) {
                        out_views.push(src_views[idx]);
                        out_valid.push(true);
                    } else {
                        out_views.push(0u128);
                        out_valid.push(false);
                    }
                }
                Some(NullBuffer::from(out_valid))
            }
        };
        let buffers = sv.data_buffers().to_vec();
        // SAFETY: Every view in `out_views` was copied verbatim from the already-validated `sv`
        // (with 0u128 only at null positions marked invalid in `nulls`), and `buffers` is `sv`'s
        // exact data buffer list.
        let arr = unsafe {
            StringViewArray::new_unchecked(ScalarBuffer::from(out_views), buffers.into(), nulls)
        };
        return Ok(Arc::new(arr));
    }

    let validity = match valid {
        Some(bits) => Validity::Array(BoolArray::from_iter(bits).into_array()),
        None => Validity::NonNullable,
    };
    let take_indices = PrimitiveArray::new(Buffer::from(codes), validity).into_array();
    let taken = values
        .take(take_indices)
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    execute_arrow_dt(taken, output_type, ctx)
}

fn merge_single_slot(dst: &mut SingleSlot, src: &SingleSlot, aggs: &[AggSpec]) {
    dst.count += src.count;
    for (a_idx, spec) in aggs.iter().enumerate() {
        let bit = 1u64 << a_idx;
        if src.valid_mask & bit != 0 {
            let v = src.values[a_idx];
            if dst.valid_mask & bit == 0 {
                dst.values[a_idx] = v;
                dst.valid_mask |= bit;
            } else {
                match spec {
                    AggSpec::MinI64 { .. } => dst.values[a_idx] = dst.values[a_idx].min(v),
                    AggSpec::MaxI64 { .. } => dst.values[a_idx] = dst.values[a_idx].max(v),
                    AggSpec::CountAll => {}
                }
            }
        }
    }
}

fn flush_single_dict(
    acc: ActiveSingleDict,
    output_type: &DataType,
    aggs: &[AggSpec],
    all_counts: bool,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if !acc.has_data {
        return Ok(());
    }
    let vlen = acc.values.len();
    let values_all_valid = acc.values_valid.all_true();
    if all_counts {
        let mut active_codes: Vec<u32> = Vec::new();
        let mut counts: Vec<i64> = Vec::new();
        let mut null_cnt = acc.counts_only[vlen];
        for (code, &cnt) in acc.counts_only[..vlen].iter().enumerate() {
            if cnt > 0 {
                if values_all_valid || acc.values_valid.value(code) {
                    active_codes.push(code as u32);
                    counts.push(cnt);
                } else {
                    null_cnt += cnt;
                }
            }
        }
        let valid_bits = (null_cnt > 0).then(|| {
            let mut bits = vec![true; active_codes.len()];
            active_codes.push(0);
            bits.push(false);
            counts.push(null_cnt);
            bits
        });
        if counts.is_empty() {
            return Ok(());
        }
        let row_count = counts.len();
        let key_col =
            take_dict_values_arrow(&acc.values, active_codes, valid_bits, output_type, ctx)?;
        let count_arr: ArrowArrayRef = Arc::new(Int64Array::from(counts));
        let mut cols = Vec::with_capacity(1 + aggs.len());
        cols.push(key_col);
        for _ in 0..aggs.len() {
            cols.push(Arc::clone(&count_arr));
        }
        out.push_back(RecordBatch::try_new_with_options(
            Arc::clone(schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?);
    } else {
        let mut active_codes: Vec<u32> = Vec::new();
        let mut active_slots: Vec<SingleSlot> = Vec::new();
        let mut null_slot = acc.slots[vlen];
        for (code, slot) in acc.slots.into_iter().take(vlen).enumerate() {
            if slot.count > 0 {
                if values_all_valid || acc.values_valid.value(code) {
                    active_codes.push(code as u32);
                    active_slots.push(slot);
                } else {
                    merge_single_slot(&mut null_slot, &slot, aggs);
                }
            }
        }
        let valid_bits = (null_slot.count > 0).then(|| {
            let mut bits = vec![true; active_codes.len()];
            active_codes.push(0);
            bits.push(false);
            active_slots.push(null_slot);
            bits
        });
        if active_slots.is_empty() {
            return Ok(());
        }
        let row_count = active_slots.len();
        let key_col =
            take_dict_values_arrow(&acc.values, active_codes, valid_bits, output_type, ctx)?;
        let mut cols = Vec::with_capacity(1 + aggs.len());
        cols.push(key_col);
        append_agg_columns_from_slots(&active_slots, aggs, &mut cols);
        out.push_back(RecordBatch::try_new_with_options(
            Arc::clone(schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?);
    }
    Ok(())
}

fn flush_pair_dict(
    acc: &ActivePairDict,
    type0: &DataType,
    type1: &DataType,
    num_counts: usize,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if acc.map.is_empty() {
        return Ok(());
    }
    let n = match &acc.map {
        PairCountMap::Compact(m) => m.len,
        PairCountMap::Wide(m) => m.len,
    };
    let mut codes0 = Vec::with_capacity(n);
    let mut codes1 = Vec::with_capacity(n);
    let mut valid0 = Vec::with_capacity(n);
    let mut valid1 = Vec::with_capacity(n);
    let mut has_null0 = false;
    let mut has_null1 = false;
    let mut counts = Vec::with_capacity(n);

    let v0_all_valid = acc.values0_valid.all_true();
    let v1_all_valid = acc.values1_valid.all_true();
    let v0_len = acc.values0.len();
    let v1_len = acc.values1.len();

    match &acc.map {
        PairCountMap::Compact(m) => {
            let null16 = u32::from(u16::MAX);
            for &(key, count) in &m.entries {
                if count == 0 {
                    continue;
                }
                let c0 = key >> 16;
                let c1 = key & 0xffff;
                if c0 == null16
                    || (!v0_all_valid
                        && ((c0 as usize) >= v0_len || !acc.values0_valid.value(c0 as usize)))
                {
                    codes0.push(0);
                    valid0.push(false);
                    has_null0 = true;
                } else {
                    codes0.push(c0);
                    valid0.push(true);
                }
                if c1 == null16
                    || (!v1_all_valid
                        && ((c1 as usize) >= v1_len || !acc.values1_valid.value(c1 as usize)))
                {
                    codes1.push(0);
                    valid1.push(false);
                    has_null1 = true;
                } else {
                    codes1.push(c1);
                    valid1.push(true);
                }
                counts.push(i64::from(count));
            }
        }
        PairCountMap::Wide(m) => {
            for &(key, count) in &m.entries {
                if count == 0 {
                    continue;
                }
                let c0 = (key >> 32) as u32;
                let c1 = key as u32;
                if c0 == NULL_CODE_U32
                    || (!v0_all_valid
                        && ((c0 as usize) >= v0_len || !acc.values0_valid.value(c0 as usize)))
                {
                    codes0.push(0);
                    valid0.push(false);
                    has_null0 = true;
                } else {
                    codes0.push(c0);
                    valid0.push(true);
                }
                if c1 == NULL_CODE_U32
                    || (!v1_all_valid
                        && ((c1 as usize) >= v1_len || !acc.values1_valid.value(c1 as usize)))
                {
                    codes1.push(0);
                    valid1.push(false);
                    has_null1 = true;
                } else {
                    codes1.push(c1);
                    valid1.push(true);
                }
                counts.push(count);
            }
        }
    }

    let row_count = counts.len();
    let col0 = take_dict_values_arrow(
        &acc.values0,
        codes0,
        has_null0.then_some(valid0),
        type0,
        ctx,
    )?;
    let col1 = take_dict_values_arrow(
        &acc.values1,
        codes1,
        has_null1.then_some(valid1),
        type1,
        ctx,
    )?;
    let count_arr: ArrowArrayRef = Arc::new(Int64Array::from(counts));
    let mut cols = Vec::with_capacity(2 + num_counts);
    cols.push(col0);
    cols.push(col1);
    for _ in 0..num_counts {
        cols.push(Arc::clone(&count_arr));
    }
    out.push_back(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(row_count)),
    )?);
    Ok(())
}

fn flush_hour_dict(
    mut acc: ActiveHourDict,
    utf8_type: &DataType,
    num_counts: usize,
    schema: &SchemaRef,
    ctx: &mut ExecutionCtx,
    out: &mut VecDeque<RecordBatch>,
) -> DFResult<()> {
    if !acc.has_data {
        return Ok(());
    }
    let vlen = acc.values.len();
    if !acc.values_valid.all_true() {
        let null_base = vlen * HOUR_SLOTS;
        for c_slot in 0..vlen {
            if !acc.values_valid.value(c_slot) {
                let base = c_slot * HOUR_SLOTS;
                for h in 0..HOUR_SLOTS {
                    acc.counts[null_base + h] += acc.counts[base + h];
                    acc.counts[base + h] = 0;
                }
            }
        }
    }
    let mut codes = Vec::new();
    let mut valid_bits = Vec::new();
    let mut has_null = false;
    let mut hours: Vec<Option<i32>> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();

    for c_slot in 0..=vlen {
        let base = c_slot * HOUR_SLOTS;
        for h in 0..HOUR_SLOTS {
            let cnt = acc.counts[base + h];
            if cnt > 0 {
                if c_slot < vlen {
                    codes.push(c_slot as u32);
                    valid_bits.push(true);
                } else {
                    codes.push(0);
                    valid_bits.push(false);
                    has_null = true;
                }
                hours.push((h < HOURS_PER_DAY).then_some(h as i32));
                counts.push(cnt);
            }
        }
    }
    if counts.is_empty() {
        return Ok(());
    }
    let row_count = counts.len();
    let col0 = take_dict_values_arrow(
        &acc.values,
        codes,
        has_null.then_some(valid_bits),
        utf8_type,
        ctx,
    )?;
    let col1: ArrowArrayRef = Arc::new(Int32Array::from(hours));
    let count_arr: ArrowArrayRef = Arc::new(Int64Array::from(counts));
    let mut cols = Vec::with_capacity(2 + num_counts);
    cols.push(col0);
    cols.push(col1);
    for _ in 0..num_counts {
        cols.push(Arc::clone(&count_arr));
    }
    out.push_back(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(row_count)),
    )?);
    Ok(())
}

fn append_agg_columns_from_slots(
    slots: &[SingleSlot],
    aggs: &[AggSpec],
    cols: &mut Vec<ArrowArrayRef>,
) {
    for (a_idx, spec) in aggs.iter().enumerate() {
        let bit = 1u64 << a_idx;
        match spec {
            AggSpec::CountAll => {
                let arr: Int64Array = slots.iter().map(|s| s.count).collect();
                cols.push(Arc::new(arr));
            }
            AggSpec::MinI64 { output_type, .. } | AggSpec::MaxI64 { output_type, .. } => {
                let iter = slots
                    .iter()
                    .map(|s| (s.valid_mask & bit != 0).then_some(s.values[a_idx]));
                match output_type {
                    DataType::Timestamp(TimeUnit::Microsecond, None) => {
                        cols.push(Arc::new(TimestampMicrosecondArray::from_iter(iter)));
                    }
                    _ => {
                        cols.push(Arc::new(Int64Array::from_iter(iter)));
                    }
                }
            }
        }
    }
}

fn build_string_array(values: &[Option<String>], output_type: &DataType) -> ArrowArrayRef {
    match output_type {
        DataType::Utf8View => Arc::new(StringViewArray::from_iter(
            values.iter().map(|v| v.as_deref()),
        )),
        _ => Arc::new(StringArray::from_iter(values.iter().map(|v| v.as_deref()))),
    }
}

fn arrow_str_at(arr: &ArrowArrayRef, idx: usize) -> Option<&str> {
    if !arr.is_valid(idx) {
        return None;
    }
    match arr.data_type() {
        DataType::Utf8View => Some(arr.as_string_view().value(idx)),
        DataType::Utf8 => Some(arr.as_string::<i32>().value(idx)),
        _ => None,
    }
}

fn ingest_single_arrow_slices(
    key_arr: &ArrowArrayRef,
    aggs: &[AggSpec],
    all_counts: bool,
    slices: &[Option<(&[i64], &Mask)>],
    fallback: &mut HashMap<Option<String>, SingleSlot>,
) {
    for row in 0..key_arr.len() {
        let key = arrow_str_at(key_arr, row).map(str::to_owned);
        let slot = fallback.entry(key).or_insert(SingleSlot::EMPTY);
        slot.count += 1;
        if !all_counts {
            for (a_idx, spec) in aggs.iter().enumerate() {
                if let Some((slice, valid)) = slices[a_idx]
                    && valid.value(row)
                {
                    let v = slice[row];
                    let bit = 1u64 << a_idx;
                    if slot.valid_mask & bit == 0 {
                        slot.values[a_idx] = v;
                        slot.valid_mask |= bit;
                    } else {
                        match spec {
                            AggSpec::MinI64 { .. } => {
                                slot.values[a_idx] = slot.values[a_idx].min(v)
                            }
                            AggSpec::MaxI64 { .. } => {
                                slot.values[a_idx] = slot.values[a_idx].max(v)
                            }
                            AggSpec::CountAll => {}
                        }
                    }
                }
            }
        }
    }
}

fn ingest_single_arrow_key_owned(
    key_arr: &ArrowArrayRef,
    aggs: &[AggSpec],
    all_counts: bool,
    agg_arrays: &[Option<(Vec<i64>, Mask)>],
    fallback: &mut HashMap<Option<String>, SingleSlot>,
) {
    for row in 0..key_arr.len() {
        let key = arrow_str_at(key_arr, row).map(str::to_owned);
        let slot = fallback.entry(key).or_insert(SingleSlot::EMPTY);
        slot.count += 1;
        if !all_counts {
            for (a_idx, spec) in aggs.iter().enumerate() {
                if let Some((slice, valid)) = &agg_arrays[a_idx]
                    && valid.value(row)
                {
                    let v = slice[row];
                    let bit = 1u64 << a_idx;
                    if slot.valid_mask & bit == 0 {
                        slot.values[a_idx] = v;
                        slot.valid_mask |= bit;
                    } else {
                        match spec {
                            AggSpec::MinI64 { .. } => {
                                slot.values[a_idx] = slot.values[a_idx].min(v)
                            }
                            AggSpec::MaxI64 { .. } => {
                                slot.values[a_idx] = slot.values[a_idx].max(v)
                            }
                            AggSpec::CountAll => {}
                        }
                    }
                }
            }
        }
    }
}

fn ingest_pair_arrow(
    a0: &ArrowArrayRef,
    a1: &ArrowArrayRef,
    fallback: &mut HashMap<(Option<String>, Option<String>), i64>,
) {
    for row in 0..a0.len() {
        let k0 = arrow_str_at(a0, row).map(str::to_owned);
        let k1 = arrow_str_at(a1, row).map(str::to_owned);
        *fallback.entry((k0, k1)).or_insert(0) += 1;
    }
}

/// Which outer aggregate [`VortexDistinctCountExec`] computes.
#[derive(Debug, Clone, Copy)]
enum DistinctOuterAgg {
    SumCount,
    CountDistinct,
}

/// Fused execution plan replacing DataFusion's two-stage `SingleDistinctToGroupBy` pattern:
///
/// ```text
/// AggregateExec(Partial, gby=[k0], aggr=[sum(c), count(k1)])
///   AggregateExec(FinalPartitioned, gby=[k0, k1], aggr=[count(1) as c])
///     RepartitionExec(Hash([k0, k1]))
///       VortexPartialAggregateExec(...)
/// ```
///
/// Because the input is already hash-partitioned on `(k0, k1)`, each partition deduplicates
/// `(g0, k1)` directly in a compact flat open-addressing arena without materializing an
/// intermediate `(k0, k1, count)` Arrow `RecordBatch` or calling `libc::memcmp` through
/// `ByteViewGroupValueBuilder`.
pub struct VortexDistinctCountExec {
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    k0_idx: usize,
    k0_output_type: DataType,
    k1_idx: usize,
    count_col_idx: Option<usize>,
    outer_aggs: Vec<DistinctOuterAgg>,
}

impl fmt::Debug for VortexDistinctCountExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexDistinctCountExec")
            .field("k0_idx", &self.k0_idx)
            .field("k1_idx", &self.k1_idx)
            .field("count_col_idx", &self.count_col_idx)
            .field("outer_aggs", &self.outer_aggs)
            .finish()
    }
}

fn has_vortex_leaf(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.downcast_ref::<VortexPartialAggregateExec>().is_some() {
        return true;
    }
    if let Some(ds) = plan.downcast_ref::<DataSourceExec>()
        && let Some(fsc) = ds.data_source().downcast_ref::<FileScanConfig>()
        && fsc.file_source().downcast_ref::<VortexSource>().is_some()
    {
        return true;
    }
    plan.children().into_iter().any(has_vortex_leaf)
}

impl VortexDistinctCountExec {
    /// Attempts to fuse a `Partial` outer [`AggregateExec`] directly above a `FinalPartitioned`
    /// inner [`AggregateExec`] over a Vortex scan (the plan produced by `SingleDistinctToGroupBy`).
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
        if !has_vortex_leaf(inner_agg.input()) {
            return Ok(None);
        }

        // Inner aggregate must group by 2 Utf8/Utf8View columns and optionally compute 1 count(*).
        let inner_gby = inner_agg.group_expr().expr();
        if inner_gby.len() != 2 {
            return Ok(None);
        }
        let Some(k0_in_idx) = match_column_opt(inner_gby[0].0.as_ref()) else {
            return Ok(None);
        };
        let Some(k1_in_idx) = match_column_opt(inner_gby[1].0.as_ref()) else {
            return Ok(None);
        };
        let inner_in_schema = inner_agg.input().schema();
        let inner_out_schema = inner_agg.schema();
        if !matches!(
            inner_in_schema.field(k0_in_idx).data_type(),
            DataType::Utf8View | DataType::Utf8
        ) || !matches!(
            inner_in_schema.field(k1_in_idx).data_type(),
            DataType::Utf8View | DataType::Utf8
        ) {
            return Ok(None);
        }

        // Verify inner aggregates: 0 or 1 `count(...)` over a non-null literal (i.e. COUNT(*)).
        let count_col_idx = match inner_agg.aggr_expr() {
            [] => None,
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
                if lit.value().is_null() {
                    return Ok(None);
                }
                // In FinalPartitioned mode, the partial count state is at column `2` of the input.
                if inner_in_schema.fields().len() <= 2
                    || *inner_in_schema.field(2).data_type() != DataType::Int64
                    || *inner_out_schema.field(2).data_type() != DataType::Int64
                {
                    return Ok(None);
                }
                Some(2usize)
            }
            _ => return Ok(None),
        };

        // Outer aggregate must group by column 0 of inner_agg (k0).
        let outer_gby = outer_agg.group_expr().expr();
        if outer_gby.len() != 1 {
            return Ok(None);
        }
        if match_column_opt(outer_gby[0].0.as_ref()) != Some(0) {
            return Ok(None);
        }
        let outer_out_schema = outer_agg.schema();
        let k0_output_type = outer_out_schema.field(0).data_type().clone();
        if !matches!(k0_output_type, DataType::Utf8View | DataType::Utf8) {
            return Ok(None);
        }

        // Parse outer aggregates: each must be `sum(col 2)` or `count(col 1)`.
        let mut outer_aggs = Vec::with_capacity(outer_agg.aggr_expr().len());
        for (idx, aggr) in outer_agg.aggr_expr().iter().enumerate() {
            if aggr.is_distinct() || !aggr.order_bys().is_empty() {
                return Ok(None);
            }
            let Ok(state_fields) = aggr.state_fields() else {
                return Ok(None);
            };
            if state_fields.len() != 1 {
                return Ok(None);
            }
            let out_dt = outer_out_schema.field(1 + idx).data_type();
            if *out_dt != DataType::Int64 {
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
                "sum" if count_col_idx.is_some() && col == 2 => {
                    outer_aggs.push(DistinctOuterAgg::SumCount);
                }
                "count" if col == 1 => {
                    outer_aggs.push(DistinctOuterAgg::CountDistinct);
                }
                _ => return Ok(None),
            }
        }
        if outer_aggs.is_empty() {
            return Ok(None);
        }

        Ok(Some(Arc::new(Self {
            input: Arc::clone(inner_agg.input()),
            schema: outer_out_schema,
            properties: Arc::clone(outer_agg.properties()),
            k0_idx: k0_in_idx,
            k0_output_type,
            k1_idx: k1_in_idx,
            count_col_idx,
            outer_aggs,
        })))
    }
}

impl DisplayAs for VortexDistinctCountExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "VortexDistinctCountExec: aggs={}", self.outer_aggs.len())
            }
        }
    }
}

impl ExecutionPlan for VortexDistinctCountExec {
    fn name(&self) -> &'static str {
        "VortexDistinctCountExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(exec_datafusion_err!(
                "VortexDistinctCountExec expects 1 child, got {}",
                children.len()
            ));
        }
        Ok(Arc::new(Self {
            input: children.remove(0),
            schema: Arc::clone(&self.schema),
            properties: Arc::clone(&self.properties),
            k0_idx: self.k0_idx,
            k0_output_type: self.k0_output_type.clone(),
            k1_idx: self.k1_idx,
            count_col_idx: self.count_col_idx,
            outer_aggs: self.outer_aggs.clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context)?;
        let schema = Arc::clone(&self.schema);
        let k0_idx = self.k0_idx;
        let k0_output_type = self.k0_output_type.clone();
        let k1_idx = self.k1_idx;
        let count_col_idx = self.count_col_idx;
        let outer_aggs = self.outer_aggs.clone();

        let fut = async move {
            let mut input_stream = input_stream;
            let mut k0_keys: Vec<Option<String>> = Vec::new();
            let mut k0_map: HashMap<String, u32> = HashMap::default();
            let mut null_g0: Option<u32> = None;
            let mut group_sums: Vec<Option<i64>> = Vec::new();
            let mut group_distinct: Vec<i64> = Vec::new();
            let mut distinct_set = DistinctByteSet::new(65_536);
            let mut last_g0: Option<u32> = None;

            while let Some(batch) = input_stream.try_next().await? {
                let n = batch.num_rows();
                if n == 0 {
                    continue;
                }
                let col0 = batch.column(k0_idx);
                let col1 = batch.column(k1_idx);
                let cnt_col = count_col_idx.map(|i| batch.column(i).as_primitive::<Int64Type>());

                // Fast path when both columns are StringViewArray (standard Vortex Utf8View output).
                if let (Some(sv0), Some(sv1)) = (
                    col0.as_any().downcast_ref::<StringViewArray>(),
                    col1.as_any().downcast_ref::<StringViewArray>(),
                ) {
                    let has_nulls0 = sv0.null_count() > 0;
                    let has_nulls1 = sv1.null_count() > 0;
                    const BATCH: usize = 16;
                    let mut g0_buf = [0u32; BATCH];
                    let mut hash_buf = [0u64; BATCH];
                    let mut bytes_buf: [&[u8]; BATCH] = [&[]; BATCH];
                    let mut valid_buf = [false; BATCH];

                    let mut base = 0usize;
                    while base < n {
                        let chunk_len = (n - base).min(BATCH);
                        for i in 0..chunk_len {
                            let row = base + i;
                            let g0 = if has_nulls0 && !sv0.is_valid(row) {
                                match null_g0 {
                                    Some(id) => id,
                                    None => {
                                        let id = k0_keys.len() as u32;
                                        k0_keys.push(None);
                                        group_sums.push(None);
                                        group_distinct.push(0);
                                        null_g0 = Some(id);
                                        id
                                    }
                                }
                            } else {
                                let s = sv0.value(row);
                                if let Some(prev_id) = last_g0
                                    && k0_keys[prev_id as usize].as_deref() == Some(s)
                                {
                                    prev_id
                                } else {
                                    let id = if let Some(&id) = k0_map.get(s) {
                                        id
                                    } else {
                                        let id = k0_keys.len() as u32;
                                        k0_keys.push(Some(s.to_owned()));
                                        k0_map.insert(s.to_owned(), id);
                                        group_sums.push(None);
                                        group_distinct.push(0);
                                        id
                                    };
                                    last_g0 = Some(id);
                                    id
                                }
                            };

                            let g0_usize = g0 as usize;
                            if let Some(cnts) = cnt_col
                                && cnts.is_valid(row)
                            {
                                let c = cnts.value(row);
                                group_sums[g0_usize] = Some(group_sums[g0_usize].unwrap_or(0) + c);
                            }

                            g0_buf[i] = g0;
                            if !has_nulls1 || sv1.is_valid(row) {
                                let bytes = sv1.value(row).as_bytes();
                                bytes_buf[i] = bytes;
                                hash_buf[i] = DistinctByteSet::hash_key(g0, bytes);
                                valid_buf[i] = true;
                            } else {
                                valid_buf[i] = false;
                            }
                        }

                        // Ensure capacity once per 16-row batch so slot pointers stay valid during prefetch.
                        distinct_set.ensure_capacity_for(chunk_len);

                        // Phase 1: prefetch all `slots[idx]` lines in parallel across CPU LFBs.
                        for i in 0..chunk_len {
                            if valid_buf[i] {
                                distinct_set.prefetch_slot(hash_buf[i]);
                            }
                        }

                        // Phase 2: prefetch `arena` lines for matching candidates in parallel.
                        for i in 0..chunk_len {
                            if valid_buf[i] {
                                distinct_set.prefetch_arena_if_hit(
                                    hash_buf[i],
                                    g0_buf[i],
                                    bytes_buf[i].len(),
                                );
                            }
                        }

                        // Phase 3: probe and insert (both `slots` and `arena` lines now warm in L1).
                        for i in 0..chunk_len {
                            if valid_buf[i]
                                && distinct_set.insert_prehashed(
                                    g0_buf[i],
                                    bytes_buf[i],
                                    hash_buf[i],
                                )
                            {
                                group_distinct[g0_buf[i] as usize] += 1;
                            }
                        }

                        base += chunk_len;
                    }
                } else {
                    for row in 0..n {
                        let g0 = match arrow_str_at(col0, row) {
                            None => match null_g0 {
                                Some(id) => id,
                                None => {
                                    let id = k0_keys.len() as u32;
                                    k0_keys.push(None);
                                    group_sums.push(None);
                                    group_distinct.push(0);
                                    null_g0 = Some(id);
                                    id
                                }
                            },
                            Some(s) => {
                                if let Some(&id) = k0_map.get(s) {
                                    id
                                } else {
                                    let id = k0_keys.len() as u32;
                                    k0_keys.push(Some(s.to_owned()));
                                    k0_map.insert(s.to_owned(), id);
                                    group_sums.push(None);
                                    group_distinct.push(0);
                                    id
                                }
                            }
                        };
                        let g0_usize = g0 as usize;
                        if let Some(cnts) = cnt_col
                            && cnts.is_valid(row)
                        {
                            let c = cnts.value(row);
                            group_sums[g0_usize] = Some(group_sums[g0_usize].unwrap_or(0) + c);
                        }
                        if let Some(s1) = arrow_str_at(col1, row)
                            && distinct_set.insert(g0, s1.as_bytes())
                        {
                            group_distinct[g0_usize] += 1;
                        }
                    }
                }
            }

            if k0_keys.is_empty() {
                return Ok::<_, datafusion_common::DataFusionError>(stream::iter(Vec::new()));
            }

            let row_count = k0_keys.len();
            let mut cols: Vec<ArrowArrayRef> = Vec::with_capacity(1 + outer_aggs.len());
            cols.push(build_string_array(&k0_keys, &k0_output_type));
            for agg in &outer_aggs {
                match agg {
                    DistinctOuterAgg::SumCount => {
                        cols.push(Arc::new(Int64Array::from_iter(group_sums.iter().copied())));
                    }
                    DistinctOuterAgg::CountDistinct => {
                        cols.push(Arc::new(Int64Array::from(group_distinct.clone())));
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

/// Compact 16-byte-per-slot open-addressing hash set for `(g0: u32, bytes: &[u8])` backed by a
/// single contiguous byte arena, avoiding `libc::memcmp` and `ByteViewGroupValueBuilder` overhead.
#[derive(Clone, Copy)]
struct DistinctSlot {
    /// 64-bit hash (`0` marks an empty slot).
    hash: u64,
    /// Byte offset into `arena`.
    offset: u32,
    /// Low 16 bits = byte length, high 16 bits = `g0`.
    len_g0: u32,
}

impl DistinctSlot {
    const EMPTY: Self = Self {
        hash: 0,
        offset: 0,
        len_g0: 0,
    };
}

struct DistinctByteSet {
    slots: Vec<DistinctSlot>,
    mask: usize,
    len: usize,
    grow_at: usize,
    arena: Vec<u8>,
    overflow: HashSet<(u32, Vec<u8>)>,
}

impl DistinctByteSet {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            slots: vec![DistinctSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 6) / 10,
            arena: Vec::with_capacity(cap * 24),
            overflow: Default::default(),
        }
    }

    #[inline]
    fn hash_key(g0: u32, bytes: &[u8]) -> u64 {
        let mut hash = (u64::from(g0).wrapping_add(1)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (bytes.len() as u64);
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
    fn bytes_eq_fast(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        if a.len() == 32 {
            // Inline 4x u64 compare for 32-byte identifiers (avoids libc::memcmp call overhead).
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
            // SAFETY: `idx` is in bounds of `self.slots`; prefetch is a non-faulting hint.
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
    fn prefetch_arena_if_hit(&self, h: u64, g0: u32, len: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            if g0 <= u32::from(u16::MAX) && len <= usize::from(u16::MAX) {
                let idx = (h as usize) & self.mask;
                // SAFETY: `idx` is masked to `0..self.slots.len()`.
                let slot = unsafe { *self.slots.get_unchecked(idx) };
                let expected_len_g0 = (g0 << 16) | (len as u32);
                if slot.hash == h && slot.len_g0 == expected_len_g0 {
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
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (h, g0, len);
    }

    /// Returns `true` if `(g0, bytes)` was newly inserted, `false` if already present.
    #[inline]
    fn insert(&mut self, g0: u32, bytes: &[u8]) -> bool {
        let h = Self::hash_key(g0, bytes);
        self.insert_prehashed(g0, bytes, h)
    }

    /// Returns `true` if `(g0, bytes)` (with precomputed `h`) was newly inserted.
    #[inline]
    fn insert_prehashed(&mut self, g0: u32, bytes: &[u8], h: u64) -> bool {
        if g0 > u32::from(u16::MAX)
            || bytes.len() > usize::from(u16::MAX)
            || self.arena.len().saturating_add(bytes.len()) > u32::MAX as usize
        {
            return self.overflow.insert((g0, bytes.to_vec()));
        }
        if self.len >= self.grow_at {
            self.grow();
        }
        let expected_len_g0 = (g0 << 16) | (bytes.len() as u32);
        let mut idx = (h as usize) & self.mask;
        loop {
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.hash == 0 {
                let offset = self.arena.len() as u32;
                self.arena.extend_from_slice(bytes);
                slot.hash = h;
                slot.offset = offset;
                slot.len_g0 = expected_len_g0;
                self.len += 1;
                return true;
            }
            if slot.hash == h && slot.len_g0 == expected_len_g0 {
                let start = slot.offset as usize;
                let existing = &self.arena[start..start + bytes.len()];
                if Self::bytes_eq_fast(existing, bytes) {
                    return false;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![DistinctSlot::EMPTY; new_cap];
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
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::RecordBatch;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::tree_node::Transformed;
    use datafusion::common::tree_node::TreeNode;
    use datafusion::config::ConfigOptions;
    use datafusion::datasource::file_format::FileFormat;
    use datafusion::datasource::listing::ListingOptions;
    use datafusion::datasource::listing::ListingTable;
    use datafusion::datasource::listing::ListingTableConfig;
    use datafusion::datasource::listing::ListingTableUrl;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::prelude::SessionConfig;
    use datafusion::prelude::SessionContext;
    use datafusion_common::Result as DFResult;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::aggregates::AggregateExec;
    use datafusion_physical_plan::displayable;
    use datafusion_physical_plan::sorts::sort::SortExec;
    use tempfile::TempDir;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::validity::Validity;
    use vortex::buffer::Buffer;
    use vortex::dtype::DType;
    use vortex::dtype::FieldNames;
    use vortex::dtype::Nullability;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::session::VortexSession;

    use crate::VortexDistinctCountExec;
    use crate::VortexFormat;
    use crate::VortexFusedDistinctExec;
    use crate::VortexFusedSingleAggExec;
    use crate::VortexPartialAggregateExec;
    use crate::VortexTableOptions;

    #[derive(Debug)]
    struct TestAggPushdownRule;

    impl PhysicalOptimizerRule for TestAggPushdownRule {
        fn optimize(
            &self,
            plan: Arc<dyn ExecutionPlan>,
            _config: &ConfigOptions,
        ) -> DFResult<Arc<dyn ExecutionPlan>> {
            Ok(plan
                .transform_up(|node| {
                    if let Some(agg) = node.downcast_ref::<AggregateExec>() {
                        if let Some(fused) = VortexPartialAggregateExec::try_from_aggregate(agg)? {
                            return Ok(Transformed::yes(fused));
                        }
                        if let Some(fused) = VortexFusedDistinctExec::try_from_aggregate(agg)? {
                            return Ok(Transformed::yes(fused));
                        }
                        if let Some(fused) = VortexFusedSingleAggExec::try_from_aggregate(agg)? {
                            return Ok(Transformed::yes(fused));
                        }
                        if let Some(fused) = VortexDistinctCountExec::try_from_aggregate(agg)? {
                            return Ok(Transformed::yes(fused));
                        }
                    }
                    if let Some(sort) = node.downcast_ref::<SortExec>()
                        && let Some(updated) = VortexFusedSingleAggExec::try_push_top_k(sort)?
                    {
                        return Ok(Transformed::yes(updated));
                    }
                    Ok(Transformed::no(node))
                })?
                .data)
        }

        fn name(&self) -> &str {
            "test_vortex_agg_pushdown"
        }

        fn schema_check(&self) -> bool {
            true
        }
    }

    async fn write_test_vortex_table(dir: &TempDir) -> String {
        let session = VortexSession::default();

        // Chunk 1: Dict-encoded col0 & col1 with NULL codes and NULL dict values, plus
        // negative/zero/positive/NULL timestamps in microseconds.
        let dict0_vals = VarBinViewArray::from_iter(
            [
                Some("post"),
                Some("like"),
                None, // null inside dict values!
                Some("repost"),
            ],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let dict0_codes = PrimitiveArray::from_option_iter([
            Some(0u16),
            Some(1),
            Some(2), // points to NULL in dict values
            None,    // NULL code
            Some(0),
            Some(3),
            Some(1),
            Some(0),
        ])
        .into_array();
        let col0_c1 = DictArray::try_new(dict0_codes, dict0_vals)
            .unwrap()
            .into_array();

        let dict1_vals = VarBinViewArray::from_iter(
            [Some("did:plc:alice"), Some("did:plc:bob"), None],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let dict1_codes = PrimitiveArray::from_option_iter([
            Some(0u16),
            Some(1),
            Some(0),
            Some(2), // points to NULL in dict values
            Some(0),
            None, // NULL code
            Some(1),
            Some(1),
        ])
        .into_array();
        let col1_c1 = DictArray::try_new(dict1_codes, dict1_vals)
            .unwrap()
            .into_array();

        // Microseconds:
        // -1 => 1969-12-31 23:59:59.999999 -> hour 23
        // 0 => 1970-01-01 00:00:00 -> hour 0
        // 3_600_000_000 * 5 + 123 -> hour 5
        // -3_600_000_000 * 2 -> hour 22
        let ts_c1 = PrimitiveArray::from_option_iter([
            Some(1_700_000_000_000_000i64),
            Some(-1i64),
            Some(0i64),
            None,
            Some(3_600_000_000 * 5 + 123),
            Some(-3_600_000_000 * 2),
            Some(1_700_000_000_000_000i64 + 86_400_000_000 - 1),
            Some(3_600_000_000 * 23 + 999_999),
        ])
        .into_array();

        let chunk1 = StructArray::try_new(
            FieldNames::from(["collection", "did", "time_us"]),
            vec![col0_c1, col1_c1, ts_c1],
            8,
            Validity::NonNullable,
        )
        .unwrap()
        .into_array();

        // Chunk 2: Different dictionary for col0/col1 plus another non-dict plain string chunk
        // to exercise both dict transitions and fallback path.
        let dict0_vals2 = VarBinViewArray::from_iter(
            [Some("like"), Some("post")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let dict0_codes2 =
            PrimitiveArray::new(Buffer::from(vec![0u16, 1, 1, 0]), Validity::NonNullable)
                .into_array();
        let col0_c2 = DictArray::try_new(dict0_codes2, dict0_vals2)
            .unwrap()
            .into_array();

        let dict1_vals2 = VarBinViewArray::from_iter(
            [Some("did:plc:carol"), Some("did:plc:alice")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let dict1_codes2 =
            PrimitiveArray::from_option_iter([Some(0u16), Some(1), Some(0), None]).into_array();
        let col1_c2 = DictArray::try_new(dict1_codes2, dict1_vals2)
            .unwrap()
            .into_array();

        let ts_c2 = PrimitiveArray::from_option_iter([
            Some(3_600_000_000 * 12),
            Some(100i64),
            None,
            Some(3_600_000_000 * 12 + 500),
        ])
        .into_array();

        let chunk2 = StructArray::try_new(
            FieldNames::from(["collection", "did", "time_us"]),
            vec![col0_c2, col1_c2, ts_c2],
            4,
            Validity::NonNullable,
        )
        .unwrap()
        .into_array();

        let chunked: ArrayRef = ChunkedArray::from_iter([chunk1, chunk2]).into_array();
        let path = dir.path().join("events.vortex");
        let mut f = tokio::fs::File::create(&path).await.unwrap();
        session
            .write_options()
            .write(&mut f, chunked.to_array_stream())
            .await
            .unwrap();
        dir.path().to_string_lossy().to_string()
    }

    async fn make_ctx(dir: &str, with_pushdown: bool) -> SessionContext {
        let mut builder = SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_target_partitions(2))
            .with_default_features();
        if with_pushdown {
            builder = builder.with_physical_optimizer_rule(Arc::new(TestAggPushdownRule));
        }
        let ctx = SessionContext::new_with_state(builder.build());

        let opts = VortexTableOptions {
            scan_v2: true,
            ..Default::default()
        };
        let format: Arc<dyn FileFormat> = Arc::new(VortexFormat::new_with_options(
            VortexSession::default(),
            opts,
        ));
        let table_path = ListingTableUrl::parse(format!("file://{dir}/")).unwrap();
        let listing_options = ListingOptions::new(format).with_file_extension(".vortex");
        let schema = Arc::new(Schema::new(vec![
            Field::new("collection", DataType::Utf8View, true),
            Field::new("did", DataType::Utf8View, true),
            Field::new("time_us", DataType::Int64, true),
        ]));
        let config = ListingTableConfig::new(table_path)
            .with_listing_options(listing_options)
            .with_schema(schema);
        let table = Arc::new(ListingTable::try_new(config).unwrap());
        ctx.register_table("events", table).unwrap();
        ctx
    }

    fn format_batches(batches: &[RecordBatch]) -> String {
        pretty_format_batches(batches).unwrap().to_string()
    }

    #[tokio::test]
    async fn test_vortex_partial_aggregate_matches_standard_datafusion() {
        let dir = TempDir::new().unwrap();
        let dir_str = write_test_vortex_table(&dir).await;

        let baseline = make_ctx(&dir_str, false).await;
        let pushed = make_ctx(&dir_str, true).await;

        let queries = [
            // Q0 shape: SingleUtf8 COUNT(*)
            "SELECT collection, COUNT(*) AS cnt FROM events GROUP BY collection ORDER BY cnt DESC, collection ASC NULLS FIRST",
            // Q1 shape: PairUtf8Count COUNT(*) + COUNT(DISTINCT)
            "SELECT collection, COUNT(*) AS cnt, COUNT(DISTINCT did) AS users FROM events GROUP BY collection ORDER BY cnt DESC, collection ASC NULLS FIRST",
            // Q2 shape: Utf8AndHourCount with negative, zero, positive, and NULL timestamps
            "SELECT collection, date_part('HOUR', to_timestamp_micros(time_us)) AS hr, COUNT(*) AS cnt FROM events GROUP BY collection, hr ORDER BY hr ASC NULLS FIRST, collection ASC NULLS FIRST",
            // Q3 shape: SingleUtf8 MIN(to_timestamp_micros(time_us))
            "SELECT did, MIN(to_timestamp_micros(time_us)) AS first_ts FROM events GROUP BY did ORDER BY first_ts ASC NULLS LAST, did ASC NULLS FIRST",
            // Q4 shape: SingleUtf8 MAX(time_us) and MIN(time_us)
            "SELECT did, MAX(time_us) / 1000 - MIN(time_us) / 1000 AS span FROM events GROUP BY did ORDER BY span DESC NULLS LAST, did ASC NULLS FIRST",
        ];

        for (idx, sql) in queries.iter().enumerate() {
            let df_pushed = pushed.sql(sql).await.unwrap();
            let plan = df_pushed.clone().create_physical_plan().await.unwrap();
            let plan_str = displayable(plan.as_ref()).indent(true).to_string();
            if idx == 1 {
                assert!(
                    plan_str.contains("VortexFusedDistinctExec"),
                    "Query 1 did not use VortexFusedDistinctExec:\n{plan_str}"
                );
            } else if idx == 3 || idx == 4 {
                assert!(
                    plan_str.contains("VortexFusedSingleAggExec"),
                    "Query {idx} did not use VortexFusedSingleAggExec:\n{plan_str}"
                );
            } else {
                assert!(
                    plan_str.contains("VortexPartialAggregateExec"),
                    "Query {idx} did not use VortexPartialAggregateExec:\n{plan_str}"
                );
            }

            let expected = baseline.sql(sql).await.unwrap().collect().await.unwrap();
            let actual = df_pushed.collect().await.unwrap();
            assert_eq!(
                format_batches(&actual),
                format_batches(&expected),
                "Mismatch on query {idx}: {sql}"
            );
        }
    }

    type EventRow<'a> = (Option<&'a str>, Option<&'a str>, Option<i64>);

    async fn write_multifile_events(dir: &TempDir, files: &[Vec<EventRow<'_>>]) -> String {
        use vortex::editions::EditionSessionExt;
        use vortex::editions::UNSTABLE;
        use vortex::file::WriteStrategyBuilder;

        let session = VortexSession::default();
        session.enable_edition(UNSTABLE).unwrap();
        for (file_idx, rows) in files.iter().enumerate() {
            let col0 = VarBinViewArray::from_iter(
                rows.iter().map(|r| r.0),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let col1 = VarBinViewArray::from_iter(
                rows.iter().map(|r| r.1),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let col2 = PrimitiveArray::from_option_iter(rows.iter().map(|r| r.2)).into_array();
            let chunk = StructArray::try_new(
                FieldNames::from(["collection", "did", "time_us"]),
                vec![col0, col1, col2],
                rows.len(),
                Validity::NonNullable,
            )
            .unwrap()
            .into_array();
            let path = dir.path().join(format!("part_{file_idx:04}.vortex"));
            let mut f = tokio::fs::File::create(&path).await.unwrap();
            let strategy = WriteStrategyBuilder::from_session(&session)
                .with_row_block_size(2)
                .with_file_stats_zone_maps()
                .build();
            session
                .write_options()
                .with_strategy(strategy)
                .exclude_legacy_statistics()
                .write(&mut f, chunk.to_array_stream())
                .await
                .unwrap();
        }
        dir.path().to_string_lossy().to_string()
    }

    #[tokio::test]
    async fn test_fused_single_top_k_and_bound_pruning_matches_datafusion() {
        let long_key = "did:plc:very-long-identifier-exceeding-thirty-six-bytes-inline-limit";

        // 5 sorted files with boundary ties, nulls, and >36-byte keys.
        let sorted_files: Vec<Vec<EventRow<'_>>> = vec![
            // File 0: earliest timestamps [1_000 .. 2_000]
            vec![
                (Some("post"), Some("did:plc:u1"), Some(1_000)),
                (Some("post"), Some("did:plc:u2"), Some(1_000)), // tie on MIN with u1
                (Some("post"), Some("did:plc:u3"), Some(1_500)),
                (Some("post"), Some(long_key), Some(1_200)),
                (Some("post"), None, Some(1_100)),
            ],
            // File 1: [2_000 .. 3_000] — contains a tie at 2_000 and another earlier-tie user
            vec![
                (Some("post"), Some("did:plc:u4"), Some(2_000)),
                (Some("post"), Some("did:plc:u1"), Some(2_500)),
                (Some("post"), Some("did:plc:u5"), None),
                (Some("like"), Some("did:plc:u9"), Some(2_100)),
            ],
            // File 2: middle file [4_000 .. 6_000] — prunable for both Q3 (MIN) and Q4 (Span)
            vec![
                (Some("post"), Some("did:plc:mid1"), Some(4_000)),
                (Some("post"), Some("did:plc:mid2"), Some(5_000)),
                (Some("post"), Some("did:plc:mid1"), Some(6_000)),
                (Some("post"), Some("did:plc:u2"), Some(5_500)),
            ],
            // File 3: [7_000 .. 8_000] — prunable middle file
            vec![
                (Some("post"), Some("did:plc:mid3"), Some(7_000)),
                (Some("post"), Some("did:plc:mid3"), Some(8_000)),
                (Some("post"), Some(long_key), Some(7_500)),
            ],
            // File 4: latest timestamps [9_000 .. 10_000] — boundary file for Q4 Span
            vec![
                (Some("post"), Some("did:plc:u1"), Some(10_000)), // span 9_000
                (Some("post"), Some("did:plc:u2"), Some(10_000)), // span 9_000 (tie with u1)
                (Some("post"), Some(long_key), Some(9_200)),      // span 8_000
                (Some("post"), Some("did:plc:u3"), Some(9_500)),  // span 8_000 (tie with long_key)
                (Some("post"), Some("did:plc:late"), Some(9_900)),
            ],
        ];

        // 4 overlapping / unsorted files to verify non-pruning fallback exactness.
        let unsorted_files: Vec<Vec<EventRow<'_>>> = vec![
            vec![
                (Some("post"), Some("did:plc:a"), Some(5_000)),
                (Some("post"), Some("did:plc:b"), Some(1_000)),
                (Some("post"), Some(long_key), Some(9_000)),
            ],
            vec![
                (Some("post"), Some("did:plc:a"), Some(1_000)),
                (Some("post"), Some("did:plc:c"), Some(8_000)),
                (Some("post"), Some("did:plc:b"), Some(9_000)),
            ],
            vec![
                (Some("post"), Some("did:plc:c"), Some(2_000)),
                (Some("post"), Some(long_key), Some(1_000)),
                (Some("post"), Some("did:plc:d"), None),
            ],
            vec![
                (Some("post"), Some("did:plc:a"), Some(9_500)),
                (Some("post"), Some("did:plc:e"), Some(3_000)),
                (Some("post"), None, Some(500)),
            ],
        ];

        let queries = [
            // Q3 shape: MIN ASC NULLS LAST LIMIT 3 (exercises SingleExtreme + ties)
            "SELECT did, MIN(to_timestamp_micros(time_us)) AS first_ts \
             FROM events WHERE collection = 'post' \
             GROUP BY did ORDER BY first_ts ASC NULLS LAST, did ASC NULLS FIRST LIMIT 3",
            // MAX DESC NULLS LAST LIMIT 3 (reverse SingleExtreme)
            "SELECT did, MAX(time_us) AS last_ts \
             FROM events WHERE collection = 'post' \
             GROUP BY did ORDER BY last_ts DESC NULLS LAST, did ASC NULLS FIRST LIMIT 3",
            // Q4 shape: scaled MAX/1000 - MIN/1000 DESC NULLS LAST LIMIT 3 (exercises Span + ties)
            "SELECT did, MAX(time_us) / 1000 - MIN(time_us) / 1000 AS span \
             FROM events WHERE collection = 'post' \
             GROUP BY did ORDER BY span DESC NULLS LAST, did ASC NULLS FIRST LIMIT 3",
            // Unscaled span with LIMIT 2
            "SELECT did, MAX(time_us) - MIN(time_us) AS span \
             FROM events WHERE collection = 'post' \
             GROUP BY did ORDER BY span DESC NULLS LAST, did ASC NULLS FIRST LIMIT 2",
        ];

        for (dataset_name, files) in [("sorted", &sorted_files), ("unsorted", &unsorted_files)] {
            let dir = TempDir::new().unwrap();
            let dir_str = write_multifile_events(&dir, files).await;
            let baseline = make_ctx(&dir_str, false).await;
            let pushed = make_ctx(&dir_str, true).await;

            for (idx, sql) in queries.iter().enumerate() {
                let df_pushed = pushed.sql(sql).await.unwrap();
                let plan = df_pushed.clone().create_physical_plan().await.unwrap();
                let plan_str = displayable(plan.as_ref()).indent(true).to_string();
                assert!(
                    plan_str.contains("VortexFusedSingleAggExec"),
                    "[{dataset_name}] Query {idx} did not use VortexFusedSingleAggExec:\n{plan_str}"
                );
                let expected = baseline.sql(sql).await.unwrap().collect().await.unwrap();
                let actual = df_pushed.collect().await.unwrap();
                assert_eq!(
                    format_batches(&actual),
                    format_batches(&expected),
                    "[{dataset_name}] Mismatch on query {idx}: {sql}"
                );
            }
        }
    }
}
