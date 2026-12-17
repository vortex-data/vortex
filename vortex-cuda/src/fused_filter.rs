// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Two-wave filtering for resident scans, independent of layout-level selection.

#[cfg(test)]
#[path = "fused_filter/tests.rs"]
mod tests;

#[path = "fused_filter/fallback.rs"]
mod fallback;
#[path = "fused_filter/positional.rs"]
pub(crate) mod positional;
#[path = "fused_filter/strings.rs"]
mod strings;
#[cfg(feature = "_test-harness")]
#[path = "fused_filter/timing.rs"]
pub mod timing;

use std::sync::Arc;

use parking_lot::Mutex;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Constant;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Extension;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::Struct;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::WidenArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::slice::SliceReduce;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrays::varbinview::VarBinViewDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::validity::Validity;
use vortex::dtype::DecimalType;
use vortex::dtype::PType;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex::encodings::decimal_byte_parts::msp_ptype;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::encodings::sequence::Sequence;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaAllocation;
use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::executor::execute_validity_cuda;
use crate::kernel::narrow::CarrierSink;
use crate::kernel::narrow::decode_checked_carrier;
use crate::kernel::narrow::decode_integer_carrier;
use crate::kernel::narrow::supports_integer_carrier;
use crate::kernel::string::device_sms;

// The selector publishes its checked error flag followed by the exact survivor count.
const FUSED_STATUS_WORDS: usize = 2;

fn finish_access<'a, T>(
    guards: impl IntoIterator<Item = vortex_cuda_driver::SyncOnDrop<'a>>,
    result: VortexResult<T>,
) -> VortexResult<T> {
    let mut reads = crate::CudaReadGuards::new();
    for guard in guards {
        reads.push(guard);
    }
    reads.finish_after(result, "fused kernel arguments")
}

fn device<T: vortex_cuda_driver::DeviceRepr + std::fmt::Debug + Send + Sync + 'static>(
    allocation: CudaAllocation<T>,
) -> BufferHandle {
    BufferHandle::new_device(Arc::new(crate::CudaDeviceBuffer::from_allocation(
        allocation,
    )))
}

/// Inclusive decoded-domain bounds. Names refer to the exported struct fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedRange {
    pub name: String,
    pub lo: i64,
    pub hi: i64,
}

/// Stream-local host step between recorded key decode and mask combination. All device work
/// must be enqueued on `stream`, without synchronization. `Ok(false)` stands the source down.
/// Arguments are device keys, physical key type, rows, optional prior words, stream, output words.
pub type FusedProbe =
    Arc<dyn Fn(u64, PType, usize, u64, u64, u64) -> VortexResult<bool> + Send + Sync>;

/// Dynamic join filter. The callback and context are runtime arguments, never plan identity.
#[derive(Clone)]
pub struct FusedMembership {
    pub name: String,
    pub probe: FusedProbe,
    pub selectivity_rank: u8,
    pub num_keys: u64,
    /// Process-unique immutable filter (or filter-set version) identity, stable across scans.
    /// None or zero disables predicate history; never reuse an identity for changed contents.
    pub generation: Option<u64>,
}
impl std::fmt::Debug for FusedMembership {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedMembership")
            .field("name", &self.name)
            .field("selectivity_rank", &self.selectivity_rank)
            .field("num_keys", &self.num_keys)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}
/// Dictionary string equality; values are byte-exact UTF8 constants, ORed within this source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedEquality {
    pub name: String,
    pub values: Vec<Vec<u8>>,
}

/// Per-scan arguments, deliberately excluded from the prepared plan except for field names.
#[derive(Clone, Debug)]
pub struct FusedFilterRequest {
    pub ranges: Vec<FusedRange>,
    pub equalities: Vec<FusedEquality>,
    pub membership: Vec<FusedMembership>,
    /// Optional subset in source-field order; None selects every source field.
    /// `filter_only_fields` can still omit fields after whole-filter compaction.
    pub projected_fields: Option<Vec<String>>,
    /// Projected fields omitted from a batch only after whole-filter compaction.
    /// Each field must have a range predicate and must not supply an equality answer.
    pub filter_only_fields: Vec<String>,
    pub whole_filter: bool,
    pub max_selectivity: f64,
    pub full_route_max_selectivity: f64,
}
impl FusedFilterRequest {
    pub(crate) fn field_key(&self) -> Vec<String> {
        self.ranges
            .iter()
            .map(|r| format!("range:{}", r.name))
            .chain(
                self.equalities
                    .iter()
                    .map(|e| format!("equality:{}", e.name)),
            )
            .chain(
                self.membership
                    .iter()
                    .map(|m| format!("membership:{}", m.name)),
            )
            .chain(
                self.filter_only_fields
                    .iter()
                    .map(|n| format!("filter_only:{n}")),
            )
            .collect()
    }
    fn filter_only(&self, name: &str) -> bool {
        self.whole_filter
            && self.membership.is_empty()
            && self.filter_only_fields.iter().any(|n| n == name)
    }
    pub(crate) fn output_dtype(&self, dtype: &vortex::dtype::DType) -> vortex::dtype::DType {
        let vortex::dtype::DType::Struct(fields, nullable) = dtype else {
            return dtype.clone();
        };
        let names = fields
            .names()
            .iter()
            .filter(|n| self.projects(n.as_ref()))
            .cloned()
            .collect::<Vec<_>>()
            .into();
        let types = fields
            .names()
            .iter()
            .zip(fields.fields())
            .filter(|(n, _)| self.projects(n.as_ref()))
            .map(|(n, dtype)| {
                if self
                    .equalities
                    .iter()
                    .any(|e| e.name.as_str() == n.as_ref())
                {
                    vortex::dtype::DType::Bool(dtype.nullability())
                } else {
                    dtype
                }
            })
            .collect();
        vortex::dtype::DType::Struct(vortex::dtype::StructFields::new(names, types), *nullable)
    }
    fn projects(&self, name: &str) -> bool {
        self.projected_fields
            .as_ref()
            .is_none_or(|fields| fields.iter().any(|n| n == name))
    }
    pub(crate) fn validate(&self) -> VortexResult<()> {
        vortex_ensure!(
            (1..=8).contains(&(self.ranges.len() + self.equalities.len() + self.membership.len())),
            "fused filter needs 1..8 sources"
        );
        vortex_ensure!(
            self.max_selectivity.is_finite()
                && self.max_selectivity > 0.0
                && self.full_route_max_selectivity.is_finite()
                && self.full_route_max_selectivity > 0.0,
            "invalid fused selectivity thresholds"
        );
        for (i, range) in self.ranges.iter().enumerate() {
            vortex_ensure!(
                !self.ranges[..i].iter().any(|r| r.name == range.name),
                "duplicate fused predicate field"
            );
        }
        for (i, field) in self.filter_only_fields.iter().enumerate() {
            vortex_ensure!(
                self.projects(field)
                    && self.ranges.iter().any(|r| r.name == *field)
                    && !self.equalities.iter().any(|e| e.name == *field)
                    && !self.filter_only_fields[..i].contains(field),
                "filter-only field must be a unique projected range without an equality answer"
            );
        }
        for (i, equality) in self.equalities.iter().enumerate() {
            vortex_ensure!(
                !equality.values.is_empty()
                    && !self.equalities[..i].iter().any(|e| e.name == equality.name),
                "invalid or duplicate equality source"
            );
        }
        Ok(())
    }
}

/// Exact request values used only for decline memory, independent of callback addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeclineKey {
    ranges: Vec<(i64, i64)>,
    equalities: Vec<Vec<Vec<u8>>>,
    members: Vec<(u8, u64, u64)>,
    thresholds: (u64, u64),
}
impl FusedFilterRequest {
    fn decline_key(&self) -> Option<DeclineKey> {
        let members = self
            .membership
            .iter()
            .map(|m| {
                let generation = m.generation.filter(|&g| g != 0)?;
                Some((m.selectivity_rank, m.num_keys, generation))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(DeclineKey {
            ranges: self.ranges.iter().map(|r| (r.lo, r.hi)).collect(),
            equalities: self
                .equalities
                .iter()
                .map(|e| {
                    let mut values = e.values.clone();
                    values.sort_unstable();
                    values.dedup();
                    values
                })
                .collect(),
            members,
            thresholds: (
                self.max_selectivity.to_bits(),
                self.full_route_max_selectivity.to_bits(),
            ),
        })
    }
}

pub(crate) async fn plain_output(
    source: ArrayRef,
    request: &FusedFilterRequest,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    ctx.fused_binary_dictionaries.clear();
    let source = strings::substitute(source, request, ctx).await?;
    let Some(projected) = &request.projected_fields else {
        return Ok(source);
    };
    let table = source.as_::<Struct>();
    let names = table
        .names()
        .iter()
        .filter(|n| projected.iter().any(|p| p.as_str() == n.as_ref()))
        .cloned()
        .collect::<Vec<_>>()
        .into();
    let fields = table
        .names()
        .iter()
        .zip(table.iter_unmasked_fields())
        .filter(|(n, _)| projected.iter().any(|p| p.as_str() == n.as_ref()))
        .map(|(_, a)| a.clone())
        .collect::<Vec<_>>();
    Ok(StructArray::try_new(names, fields, source.len(), table.as_ref().validity()?)?.into_array())
}

/// Whole-stream outcome; only a stream whose every batch compacted can consume the residual.
#[derive(Clone, Copy, Debug, Default)]
pub struct FusedFilterOutcome {
    pub input_rows: u64,
    pub survivors: u64,
    pub batches: u64,
    pub compacted_batches: u64,
    /// Sum of fields omitted after whole-filter compaction, counted per batch.
    pub filter_only_columns: u64,
    pub whole_filter: bool,
    pub selection_unprofitable: bool,
    pub predicates_enforced: bool,
}
impl FusedFilterOutcome {
    pub fn row_filtered(&self) -> bool {
        self.batches != 0 && self.batches == self.compacted_batches && self.whole_filter
    }
}

// Binary search uses the original division/comparison, including its rounding at
// the boundary. floor(rows * threshold) can disagree by one survivor.
fn selectivity_capacity(rows: usize, threshold: f64) -> usize {
    let (mut lo, mut hi) = (0, rows);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mid as f64 / rows as f64 <= threshold {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn config(items: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            u32::try_from(items.div_ceil(256))
                .unwrap_or(u32::MAX)
                .clamp(1, 4096),
            1,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

// Capacity is only an allocation bound. Kernels read the device count before
// visiting indices; a small grid also bounds the cost of empty selections.
fn selection_config(items: usize, ctx: &CudaExecutionCtx) -> VortexResult<LaunchConfig> {
    let sms = device_sms(ctx.stream().context())?;
    let mut launch = config(items);
    launch.grid_dim.0 = launch.grid_dim.0.min(sms * 4);
    Ok(launch)
}
// Peel only wrappers the existing checked carrier supports. In particular an MSP with
// lower decimal parts is not an unscaled integer and must never be range-tested as one.
fn storage(array: &ArrayRef) -> Option<ArrayRef> {
    if let Some(ext) = array.as_opt::<Extension>() {
        return storage(ext.storage_array());
    }
    if let Some(decimal) = array.as_opt::<DecimalByteParts>() {
        return decimal
            .lower_parts()
            .is_empty()
            .then(|| WidenArray::to_stored_integer(decimal.msp()))
            .and_then(|a| storage(&a));
    }
    PType::try_from(array.dtype())
        .ok()
        .filter(|p| p.is_int())
        .filter(|_| supports_integer_carrier(array))
        .map(|_| array.clone())
}
fn compact_lookup(array: &ArrayRef) -> bool {
    if array.is::<BitPacked>() {
        return true;
    }
    if let Some(a) = array.as_opt::<Slice>() {
        return compact_lookup(a.child());
    }
    if let Some(a) = array.as_opt::<FoR>() {
        return compact_lookup(a.encoded());
    }
    if let Some(a) = array.as_opt::<Dict>() {
        return primitive_or_packed(a.codes()) || compact_lookup(a.codes());
    }
    false
}
fn compact_root(array: &ArrayRef) -> bool {
    compact_delta(array)
        || compact_lookup(array)
        || array.is::<RunEnd>()
        || array.is::<Sequence>()
        || array.is::<Constant>()
        || array
            .as_opt::<Slice>()
            .is_some_and(|a| compact_root(a.child()))
}
fn primitive_or_packed(array: &ArrayRef) -> bool {
    array.is::<Primitive>()
        || array.is::<BitPacked>()
        || array
            .as_opt::<Slice>()
            .is_some_and(|a| primitive_or_packed(a.child()))
}
fn compact_delta(array: &ArrayRef) -> bool {
    if let Some(slice) = array.as_opt::<Slice>() {
        return compact_delta(slice.child());
    }
    let Some(delta) = array.as_opt::<Delta>() else {
        return false;
    };
    let mut child = delta.deltas().clone();
    while let Some(slice) = child.as_opt::<Slice>() {
        child = slice.child().clone();
    }
    if primitive_or_packed(&child) {
        return true;
    }
    let Some(dict) = child.as_opt::<Dict>() else {
        return false;
    };
    let mut codes = dict.codes().clone();
    while let Some(slice) = codes.as_opt::<Slice>() {
        codes = slice.child().clone();
    }
    // These are the Delta producer's encoded code routes. Other children would
    // record a full-width child decoder before the live-chunk prefix kernel.
    (primitive_or_packed(&codes)
        && (codes.is::<Primitive>() || codes.dtype().as_ptype().byte_width() <= 4))
        || codes
            .as_opt::<RunEnd>()
            .is_some_and(|a| primitive_or_packed(a.ends()) && primitive_or_packed(a.values()))
}

struct CarrierSource {
    array: ArrayRef,
    target: PType,
    positional: bool,
}

impl CarrierSource {
    async fn run(
        &self,
        ctx: &mut CudaExecutionCtx,
        words: [u64; 6],
        status: &mut CudaAllocation<u32>,
    ) -> VortexResult<()> {
        decode_checked_carrier(
            self.array.clone(),
            self.target,
            Some(CarrierSink {
                words,
                positional: self.positional,
            }),
            status,
            ctx,
        )
        .await?;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FullBuffer {
    None,
    Scratch,
    Prepared,
}

struct OutputSelection<'a> {
    compact: bool,
    count: usize,
    indices: &'a CudaAllocation<i32>,
    offsets: &'a CudaAllocation<i32>,
    mask: &'a CudaAllocation<u32>,
}

struct Carrier {
    prepared_full: bool,
    program: CarrierSource,
    validity: Validity,
    target: PType,
    // Retained decoded values are valid for this immutable batch.
    full: CudaAllocation<u8>,
    direct: bool,
    delta_chunks: bool,
}
impl Carrier {
    async fn prepare(
        array: &ArrayRef,
        name: &str,
        full_buffer: FullBuffer,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        let Some(storage) = storage(array) else {
            return Ok(None);
        };
        let target = if let Some(decimal_dtype) = array.dtype().as_decimal_opt() {
            match ctx
                .decimal_export_fields
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| *t)
                .unwrap_or_else(|| crate::arrow::cuda_decimal_value_type(*decimal_dtype))
            {
                DecimalType::I32 => PType::I32,
                DecimalType::I64 => PType::I64,
                _ => storage.dtype().as_ptype(),
            }
        } else {
            ctx.integer_export_fields
                .iter()
                .find(|(n, _)| n == name)
                .map_or_else(|| storage.dtype().as_ptype(), |(_, p)| *p)
        };
        let target = if let Some(decimal) = array.as_opt::<DecimalByteParts>()
            && target.byte_width() > decimal.msp().dtype().as_ptype().byte_width()
        {
            decimal.msp().dtype().as_ptype()
        } else {
            target
        };
        let mut full = ctx.device_alloc::<u8>(if full_buffer != FullBuffer::None {
            array
                .len()
                .checked_mul(target.byte_width())
                .ok_or_else(|| vortex_err!("fused output extent overflow"))?
        } else {
            0
        })?;
        // Validate requested narrowing for the entire logical column, even for rows
        // later skipped by a compact producer. Membership keys can reuse that decode.
        let prepared_full = full_buffer == FullBuffer::Prepared;
        let validity = if prepared_full || target != storage.dtype().as_ptype() {
            let values = decode_integer_carrier(storage.clone(), target, ctx)
                .await?
                .into_primitive();
            if prepared_full {
                ctx.stream()
                    .memcpy_dtod(&values.buffer_handle().cuda_view::<u8>()?, &mut full)
                    .map_err(|e| vortex_err!("prepare fused key: {e}"))?;
            }
            values.validity()?
        } else if let Some(dict) = storage.as_opt::<Dict>() {
            crate::kernel::execute_dict_validity(dict.codes().clone(), dict.values().clone(), ctx)
                .await?
        } else {
            execute_validity_cuda(storage.validity()?, storage.len(), ctx).await?
        };
        let validity = freeze_validity(validity, ctx).await?;
        let program = CarrierSource {
            array: storage.clone(),
            target,
            positional: false,
        };
        Ok(Some(Self {
            prepared_full,
            program,
            validity,
            direct: compact_root(&storage),
            delta_chunks: compact_delta(&storage),
            target,
            full,
        }))
    }
    async fn write_output(
        &self,
        selection: &OutputSelection<'_>,
        output: &mut CudaAllocation<u8>,
        status: &mut CudaAllocation<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()> {
        let stream = ctx.stream().clone();
        let (out, out_guard) = output
            .device_ptr_mut(&stream)
            .map_err(vortex::error::VortexError::external)?;
        let (mask_ptr, mask_guard) = selection
            .mask
            .device_ptr(&stream)
            .map_err(vortex::error::VortexError::external)?;
        let (offsets_ptr, offsets_guard) = selection
            .offsets
            .device_ptr(&stream)
            .map_err(vortex::error::VortexError::external)?;
        // Compact output reads survivor indices and the device count from the last offset.
        let (indices_ptr, count_ptr, indices_guard, mode) = if selection.compact {
            let (indices_ptr, guard) = selection
                .indices
                .device_ptr(&stream)
                .map_err(vortex::error::VortexError::external)?;
            let count_ptr = offsets_ptr + ((selection.offsets.len() - 1) * size_of::<i32>()) as u64;
            (indices_ptr, count_ptr, Some(guard), 2)
        } else {
            (0, 0, None, 3)
        };
        let sink = [out, mask_ptr, offsets_ptr, indices_ptr, count_ptr, mode];
        let result = self.program.run(ctx, sink, status).await;
        let mut guards = vec![mask_guard, offsets_guard, out_guard];
        guards.extend(indices_guard);
        finish_access(guards, result)
    }
}

/// Pin-scoped prepared batches and fixed scratch. The cache lock serializes submissions;
/// tracked write/read guards order reuse across export streams as well as on the host.
#[derive(Default)]
pub(crate) struct FusedScan {
    pub(crate) batches: Vec<FusedBatch>,
    pub(crate) complete: bool,
    claimed: bool,
    structural_decline: Option<String>,
    declines: Vec<(DeclineKey, String)>,
}
impl FusedScan {
    async fn run_batch(
        &mut self,
        index: usize,
        request: &FusedFilterRequest,
        outcome: &mut FusedFilterOutcome,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let batch = &mut self.batches[index];
        batch.run(request, outcome, ctx).await
    }

    pub(crate) fn memo(&self, request: &FusedFilterRequest) -> Option<String> {
        self.structural_decline.clone().or_else(|| {
            let key = request.decline_key()?;
            self.declines
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, r)| r.clone())
        })
    }
    fn remember(&mut self, request: &FusedFilterRequest, structural: bool, reason: String) {
        if structural {
            self.structural_decline = Some(reason);
            return;
        }
        let Some(key) = request.decline_key() else {
            return;
        };
        if key.equalities.iter().flatten().map(Vec::len).sum::<usize>() > 64 * 1024 {
            return;
        }
        if self.declines.iter().any(|(k, _)| *k == key) {
            return;
        }
        if self.declines.len() == 16 {
            self.declines.remove(0);
        }
        self.declines.push((key, reason));
    }
}
pub(crate) struct FusedBatch {
    source: ArrayRef,
    rows: usize,
    names: Vec<String>,
    carriers: Vec<Option<Carrier>>,
    full_decoders: Vec<Option<fallback::FullDecoder>>,
    strings: Vec<Option<strings::StringRoute>>,
    predicate_slots: Vec<usize>,
    membership_slots: Vec<usize>,
    projected: Vec<bool>,
    filter_only: Vec<bool>,
    masks: Vec<CudaAllocation<u32>>,
    offsets: CudaAllocation<i32>,
    select_state: CudaAllocation<u64>,
    #[cfg(feature = "_test-harness")]
    counts: CudaAllocation<i32>,
    status: CudaAllocation<u32>,
    decline: Option<String>,
    last_selection_decline: Option<String>,
    prediction: Option<f64>,
}
impl FusedBatch {
    pub(crate) async fn prepare(
        source: ArrayRef,
        request: &FusedFilterRequest,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        let table = source
            .as_opt::<Struct>()
            .ok_or_else(|| vortex_err!("fused filter requires a struct projection"))?;
        let names = table
            .names()
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>();
        let mut carriers = Vec::new();
        let mut full_decoders = Vec::new();
        let mut strings = Vec::new();
        let mut decline = None;
        let mut predicate_slots = Vec::new();
        for range in &request.ranges {
            let slot = names.iter().position(|n| *n == range.name).ok_or_else(|| {
                vortex_err!("fused predicate field not projected: {}", range.name)
            })?;
            if storage(table.unmasked_field(slot)).is_none() {
                decline = Some(format!("unsupported predicate tree: {}", range.name));
            }
            predicate_slots.push(slot);
        }
        vortex_ensure!(
            request.equalities.iter().all(|e| names.contains(&e.name)),
            "equality field not projected"
        );
        let membership_slots = request
            .membership
            .iter()
            .map(|member| {
                let slot = names
                    .iter()
                    .position(|n| *n == member.name)
                    .ok_or_else(|| {
                        vortex_err!("membership field not projected: {}", member.name)
                    })?;
                if storage(table.unmasked_field(slot)).is_none() {
                    decline = Some(format!("unsupported membership key: {}", member.name));
                }
                Ok(slot)
            })
            .collect::<VortexResult<Vec<_>>>()?;
        if let Some(fields) = &request.projected_fields {
            vortex_ensure!(
                fields.iter().all(|f| names.contains(f)),
                "fused projection field is absent"
            );
        }
        if !matches!(
            table.as_ref().validity()?,
            Validity::NonNullable | Validity::AllValid
        ) {
            decline = Some("nullable struct projection".to_owned());
        }
        let projected = names
            .iter()
            .map(|name| request.projects(name))
            .collect::<Vec<_>>();
        for (i, name) in names.iter().enumerate() {
            if decline.is_some() || source.is_empty() {
                carriers.push(None);
                full_decoders.push(None);
                strings.push(None);
                continue;
            }
            let field = table.unmasked_field(i);
            let equality = request.equalities.iter().any(|e| e.name == *name);
            let string = if ctx.cuda_session().integration_options().fused_strings
                && (projected[i] || equality)
            {
                strings::StringRoute::prepare(field, equality, ctx).await?
            } else {
                None
            };
            if equality && string.is_none() {
                decline = Some(format!("unsupported equality dictionary: {name}"));
            }
            let membership_key = membership_slots.contains(&i);
            let range_key = predicate_slots.contains(&i);
            let full_buffer = if membership_key && !range_key {
                FullBuffer::Prepared
            } else if membership_key
                || (projected[i] && (range_key || storage(field).is_none_or(|a| !compact_root(&a))))
            {
                FullBuffer::Scratch
            } else {
                FullBuffer::None
            };
            let carrier = if projected[i] || range_key || membership_key {
                Carrier::prepare(field, name, full_buffer, ctx).await?
            } else {
                None
            };
            let full = if carrier.is_none() && string.is_none() && projected[i] {
                let full = fallback::FullDecoder::prepare(field, ctx).await?;
                if full.is_none() {
                    decline = Some(format!("unsupported fused payload: {name}"));
                }
                full
            } else {
                None
            };
            carriers.push(carrier);
            full_decoders.push(full);
            strings.push(string);
        }
        let chunks = source.len().div_ceil(1024).max(1);
        let mut masks = Vec::new();
        for _ in 0..(request.ranges.len() + request.equalities.len() + request.membership.len()) {
            masks.push(ctx.device_alloc::<u32>(chunks * 32)?);
        }
        let rows = source.len();
        // Keep only schema on an accepted plan. In the host tier retaining the first
        // pulled trees here would also retain their first compressed GPU uploads.
        let source = if decline.is_none() && rows != 0 {
            let fields = table
                .iter_unmasked_fields()
                .map(|a| Canonical::empty(a.dtype()).into_array())
                .collect::<Vec<_>>();
            StructArray::try_new(table.names().clone(), fields, 0, Validity::NonNullable)?
                .into_array()
        } else {
            source
        };
        Ok(Self {
            filter_only: vec![false; names.len()],
            source,
            rows,
            names,
            carriers,
            full_decoders,
            strings,
            predicate_slots,
            membership_slots,
            projected,
            masks,
            offsets: ctx.device_alloc::<i32>(chunks + 1)?,
            select_state: ctx.device_alloc::<u64>(rows.div_ceil(8192) + 1)?,
            #[cfg(feature = "_test-harness")]
            counts: ctx.device_alloc::<i32>(chunks)?,
            status: ctx.device_alloc::<u32>(FUSED_STATUS_WORDS)?,
            prediction: None,
            decline,
            last_selection_decline: None,
        })
    }

    pub(crate) async fn run(
        &mut self,
        request: &FusedFilterRequest,
        outcome: &mut FusedFilterOutcome,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        ctx.fused_binary_dictionaries.clear();
        self.last_selection_decline = None;
        for (i, name) in self.names.iter().enumerate() {
            self.filter_only[i] = request.filter_only(name);
        }
        for carrier in self.carriers.iter_mut().flatten() {
            carrier.program.positional = positional::choose(self.prediction, carrier.delta_chunks);
        }
        let rows = self.rows;
        outcome.batches += 1;
        outcome.input_rows += rows as u64;
        outcome.whole_filter = request.whole_filter && request.membership.is_empty();
        if self.decline.is_some() {
            outcome.predicates_enforced = false;
            outcome.survivors += rows as u64;
            let answered = strings::substitute(self.source.clone(), request, ctx).await?;
            let table = answered.as_::<Struct>();
            let names = table
                .names()
                .iter()
                .enumerate()
                .filter(|(i, _)| self.projected[*i])
                .map(|(_, n)| n.clone())
                .collect::<Vec<_>>()
                .into();
            let fields = table
                .iter_unmasked_fields()
                .enumerate()
                .filter(|(i, _)| self.projected[*i])
                .map(|(_, a)| a.clone())
                .collect::<Vec<_>>();
            return Ok(
                StructArray::try_new(names, fields, rows, table.as_ref().validity()?)?.into_array(),
            );
        }
        if rows == 0 {
            return self.empty_output(request, outcome);
        }
        vortex_ensure!(
            rows <= i32::MAX as usize,
            "fused batch exceeds int32 row indices"
        );
        let full_route = self.carriers.iter().enumerate().any(|(i, c)| {
            self.projected[i]
                && !self.filter_only[i]
                && self.strings[i].is_none()
                && c.as_ref().is_none_or(|c| !c.direct)
        });
        let dict_codes = self.strings.iter().enumerate().any(|(i, s)| {
            self.projected[i]
                && s.is_some()
                && !request.equalities.iter().any(|e| e.name == self.names[i])
        });
        let threshold = if full_route {
            request.full_route_max_selectivity
        } else if dict_codes {
            1.0
        } else {
            request.max_selectivity
        };
        let threshold_capacity = selectivity_capacity(rows, threshold);
        let extent_capacity = self
            .full_decoders
            .iter()
            .flatten()
            .filter_map(|d| d.string_stride())
            .filter(|&stride| stride > 12)
            .fold(rows, |limit, stride| limit.min(u32::MAX as usize / stride));
        let capacity = threshold_capacity.min(extent_capacity);
        // The prepared carrier holds immutable source values. Membership probes
        // still use the current callback and produce a new result on every scan.
        let mut full_materialized: Vec<_> = self
            .carriers
            .iter()
            .map(|carrier| carrier.as_ref().is_some_and(|c| c.prepared_full))
            .collect();
        let static_sources = self
            .evaluate_static_predicates(request, &mut full_materialized, ctx)
            .await?;
        let applied_members = self
            .probe_membership(request, static_sources, &mut full_materialized, ctx)
            .await?;
        let all_sources_declined = static_sources == 0 && applied_members == 0;
        let mut indices = ctx.device_alloc::<i32>(capacity)?;
        self.select_survivors(
            if request.membership.is_empty() {
                static_sources
            } else {
                1
            },
            &mut indices,
            ctx,
        )?;
        let speculative = self
            .output_fields(
                request,
                !all_sources_declined,
                if all_sources_declined { rows } else { capacity },
                &indices,
                &mut full_materialized,
                ctx,
            )
            .await?;
        // The only accepted-path host boundary is after both waves. It checks all
        // producers and gathers, as well as the exact (untruncated) selection count.
        let survivors = self.read_selection(ctx).await?;
        outcome.survivors += survivors as u64;
        let threshold_compact = survivors <= threshold_capacity;
        let string_extent = survivors <= extent_capacity;
        let compact = threshold_compact && string_extent && !all_sources_declined;
        let fields = if compact {
            speculative
                .into_iter()
                .map(|field| {
                    // Keep survivor codes paired with their prepared dictionary for Arrow export.
                    if let Some(dict) = field.as_opt::<Dict>()
                        && let Some(field) = <Dict as SliceReduce>::slice(dict, 0..survivors)?
                    {
                        return Ok(field);
                    }
                    field.slice(0..survivors)
                })
                .collect::<VortexResult<Vec<_>>>()?
        } else {
            outcome.selection_unprofitable |= !threshold_compact && !all_sources_declined;
            if !threshold_compact && !all_sources_declined {
                self.last_selection_decline = Some(
                    if full_route {
                        "tierb_max_selectivity"
                    } else {
                        "max_selectivity"
                    }
                    .to_owned(),
                );
            }
            if all_sources_declined {
                speculative
            } else {
                drop(speculative);
                let output = self
                    .output_fields(request, false, rows, &indices, &mut full_materialized, ctx)
                    .await?;
                // Declines materialize full outputs after the decision, so their stores
                // require a second checked boundary. The memo avoids this next scan.
                self.read_selection(ctx).await?;
                output
            }
        };
        let count = if compact { survivors } else { rows };
        let source = self.source.clone();
        let table = source.as_::<Struct>();
        if outcome.batches == 1 {
            outcome.predicates_enforced = !request.equalities.is_empty();
        }
        outcome.predicates_enforced &= compact;
        if compact {
            outcome.compacted_batches += 1;
            outcome.filter_only_columns += self.filter_only.iter().filter(|&&v| v).count() as u64;
        }
        let names = table
            .names()
            .iter()
            .enumerate()
            .filter(|(i, _)| self.projected[*i] && !(compact && self.filter_only[*i]))
            .map(|(_, n)| n.clone())
            .collect::<Vec<_>>()
            .into();
        let result =
            StructArray::try_new(names, fields, count, Validity::NonNullable)?.into_array();
        Ok(result)
    }

    fn empty_output(
        &self,
        request: &FusedFilterRequest,
        outcome: &mut FusedFilterOutcome,
    ) -> VortexResult<ArrayRef> {
        outcome.compacted_batches += 1;
        outcome.filter_only_columns += self.filter_only.iter().filter(|&&v| v).count() as u64;
        let table = self.source.as_::<Struct>();
        let names = table
            .names()
            .iter()
            .enumerate()
            .filter(|(i, _)| self.projected[*i] && !self.filter_only[*i])
            .map(|(_, n)| n.clone())
            .collect::<Vec<_>>()
            .into();
        let fields = table
            .names()
            .iter()
            .zip(table.iter_unmasked_fields())
            .enumerate()
            .filter(|(i, _)| self.projected[*i] && !self.filter_only[*i])
            .map(|(_, (name, field))| {
                if request
                    .equalities
                    .iter()
                    .any(|e| e.name.as_str() == name.as_ref())
                {
                    Canonical::empty(&vortex::dtype::DType::Bool(field.dtype().nullability()))
                        .into_array()
                } else {
                    field.clone()
                }
            })
            .collect::<Vec<_>>();
        if outcome.batches == 1 {
            outcome.predicates_enforced = !request.equalities.is_empty();
        }
        Ok(StructArray::try_new(names, fields, 0, Validity::NonNullable)?.into_array())
    }

    async fn evaluate_static_predicates(
        &mut self,
        request: &FusedFilterRequest,
        full_materialized: &mut [bool],
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<usize> {
        ctx.stream()
            .memset_zeros(&mut self.status)
            .map_err(|e| vortex_err!("fused status: {e}"))?;
        for route in self.strings.iter_mut().flatten() {
            route.begin(&mut self.status, ctx).await?;
        }
        for (i, &slot) in self.predicate_slots.iter().enumerate() {
            ctx.stream()
                .memset_zeros(&mut self.masks[i])
                .map_err(|e| vortex_err!("fused mask: {e}"))?;
            let carrier = self.carriers[slot]
                .as_mut()
                .ok_or_else(|| vortex_err!("missing predicate carrier"))?;
            // Split the full buffer borrow from the command sequence's borrow.
            let stream = ctx.stream().clone();
            let (mut output, write) = carrier
                .full
                .device_ptr_mut(&stream)
                .map_err(vortex::error::VortexError::external)?;
            if (!self.projected[slot] || self.filter_only[slot])
                && !self.membership_slots.contains(&slot)
            {
                output = 0;
            }
            let (mask, mask_write) = self.masks[i]
                .device_ptr_mut(&stream)
                .map_err(vortex::error::VortexError::external)?;
            let sink = [
                output,
                mask,
                0,
                request.ranges[i].lo as u64,
                request.ranges[i].hi as u64,
                1,
            ];
            let result = carrier.program.run(ctx, sink, &mut self.status).await;
            finish_access([write, mask_write], result)?;
            full_materialized[slot] |= output != 0;
        }
        let range_sources = request.ranges.len();
        for (e, equality) in request.equalities.iter().enumerate() {
            let slot = self
                .names
                .iter()
                .position(|n| *n == equality.name)
                .ok_or_else(|| vortex_err!("missing equality slot"))?;
            self.strings[slot]
                .as_mut()
                .ok_or_else(|| vortex_err!("missing equality route"))?
                .equality(
                    equality,
                    &mut self.masks[range_sources + e],
                    &mut self.status,
                    ctx,
                )
                .await?;
        }
        let static_sources = range_sources + request.equalities.len();
        // Probes consume the static prefix. Without probes, selection combines all
        // static masks itself, without a separate AND launch.
        if !request.membership.is_empty() && static_sources > 1 {
            self.combine_masks(static_sources, ctx)?;
        }
        Ok(static_sources)
    }

    async fn probe_membership(
        &mut self,
        request: &FusedFilterRequest,
        static_sources: usize,
        full_materialized: &mut [bool],
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<usize> {
        let rows = self.rows;
        let chunks = rows.div_ceil(1024);
        let mut applied_members = 0usize;
        for (m, &slot) in self.membership_slots.iter().enumerate() {
            let carrier = self.carriers[slot]
                .as_mut()
                .ok_or_else(|| vortex_err!("missing membership carrier"))?;
            let stream = ctx.stream().clone();
            // Share a range's full carrier, or the first probe's decode on this key.
            if !full_materialized[slot] {
                let (out, guard) = carrier
                    .full
                    .device_ptr_mut(&stream)
                    .map_err(vortex::error::VortexError::external)?;
                let result = carrier
                    .program
                    .run(ctx, [out, 0, 0, 0, 0, 3], &mut self.status)
                    .await;
                finish_access(vec![guard], result)?;
                full_materialized[slot] = true;
            }
            let mask_index = static_sources + m;
            let (keys, key_guard) = carrier
                .full
                .device_ptr(&stream)
                .map_err(vortex::error::VortexError::external)?;
            let (prior, prior_guard, out, out_guard) = if static_sources != 0 {
                // A static prefix guarantees mask_index > 0. Borrow the prior and
                // callback destination from disjoint slices through their launch guards.
                let (first, rest) = self.masks.split_at_mut(mask_index);
                let (p, pg) = first[0]
                    .device_ptr(&stream)
                    .map_err(vortex::error::VortexError::external)?;
                let (o, og) = rest[0]
                    .device_ptr_mut(&stream)
                    .map_err(vortex::error::VortexError::external)?;
                (p, Some(pg), o, og)
            } else {
                let (o, og) = self.masks[mask_index]
                    .device_ptr_mut(&stream)
                    .map_err(vortex::error::VortexError::external)?;
                (0, None, o, og)
            };
            let result = (request.membership[m].probe)(
                keys,
                carrier.target,
                rows,
                prior,
                stream.cu_stream() as u64,
                out,
            );
            let mut guards = vec![key_guard, out_guard];
            guards.extend(prior_guard);
            let applied = match result {
                Ok(applied) => {
                    finish_access(guards, Ok(()))?;
                    applied
                }
                Err(error) => {
                    finish_access(guards, Err(error))?;
                    false
                }
            };
            applied_members += usize::from(applied);
            // The ABI words and the ballot strips both use bit row%32, word row/32.
            // Normalize tail/padding and key validity here, including a declined source's
            // identity: it must not reject null keys when it has stood down.
            let (bitmap, bit_offset, all_invalid) = if applied {
                validity_bitmap(carrier.validity.clone(), rows, ctx).await?
            } else {
                (None, 0, false)
            };
            let bitmap = bitmap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
            let kernel = ctx.load_function_with_suffixes("narrow", &["fused_member_clean"])?;
            let rows_arg = rows as u64;
            let words = (chunks * 32) as u64;
            let null = 0u64;
            ctx.launch_kernel_config(&kernel, config(chunks * 32), rows, |a| {
                a.arg(&mut self.masks[mask_index])
                    .arg(&rows_arg)
                    .arg(&words)
                    .arg(&applied);
                if let Some(bits) = &bitmap {
                    a.arg(bits);
                } else {
                    a.arg(&null);
                }
                a.arg(&bit_offset).arg(&all_invalid);
            })?;
            if mask_index != 0 {
                let (first, rest) = self.masks.split_at_mut(mask_index);
                let kernel = ctx.load_function_with_suffixes("narrow", &["fused_and"])?;
                let words = (chunks * 8) as u64;
                ctx.launch_kernel_config(&kernel, config(chunks * 8), rows, |a| {
                    a.arg(&mut first[0]).arg(&rest[0]).arg(&words);
                })?;
            }
        }
        Ok(applied_members)
    }

    async fn output_fields(
        &mut self,
        request: &FusedFilterRequest,
        compact: bool,
        count: usize,
        indices: &CudaAllocation<i32>,
        full_materialized: &mut [bool],
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Vec<ArrayRef>> {
        let rows = self.rows;
        let mut fields = Vec::new();
        let source = self.source.clone();
        let table = source.as_::<Struct>();
        let device_count = self.offsets.slice(self.offsets.len() - 1..);
        for i in 0..self.names.len() {
            if !self.projected[i] || (compact && self.filter_only[i]) {
                continue;
            }
            let original = table.unmasked_field(i);
            if count == 0 {
                let dtype = if request.equalities.iter().any(|e| e.name == self.names[i]) {
                    vortex::dtype::DType::Bool(original.dtype().nullability())
                } else {
                    original.dtype().clone()
                };
                fields.push(Canonical::empty(&dtype).into_array());

                continue;
            }
            let selection = OutputSelection {
                compact,
                count,
                indices,
                offsets: &self.offsets,
                mask: &self.masks[0],
            };
            if let Some(string) = &mut self.strings[i] {
                fields.push(string.output(&selection, &mut self.status, ctx).await?);

                continue;
            }
            if let Some(carrier) = &mut self.carriers[i] {
                let predicate = self.predicate_slots.contains(&i);
                let mut output = ctx.device_alloc::<u8>(
                    count
                        .checked_mul(carrier.target.byte_width())
                        .ok_or_else(|| vortex_err!("fused output overflow"))?,
                )?;
                if count != 0 {
                    if full_materialized[i] && !compact {
                        ctx.stream()
                            .memcpy_dtod(&carrier.full, &mut output)
                            .map_err(|e| vortex_err!("fused copy: {e}"))?;
                    } else if compact && (full_materialized[i] || (!carrier.direct && !predicate)) {
                        if !full_materialized[i] {
                            let stream = ctx.stream().clone();
                            let (out, write) = carrier
                                .full
                                .device_ptr_mut(&stream)
                                .map_err(vortex::error::VortexError::external)?;
                            let result = carrier
                                .program
                                .run(ctx, [out, 0, 0, 0, 0, 3], &mut self.status)
                                .await;
                            finish_access(vec![write], result)?;
                            full_materialized[i] = true;
                        }
                        gather_into(
                            &carrier.full,
                            indices,
                            &mut output,
                            carrier.target.byte_width(),
                            count,
                            &device_count,
                            ctx,
                        )?;
                    } else {
                        carrier
                            .write_output(&selection, &mut output, &mut self.status, ctx)
                            .await?;
                    }
                }
                let validity = if compact && predicate {
                    if matches!(carrier.validity, Validity::NonNullable) {
                        Validity::NonNullable
                    } else {
                        Validity::AllValid
                    }
                } else if compact {
                    gather_validity(
                        carrier.validity.clone(),
                        rows,
                        count,
                        indices,
                        &device_count,
                        ctx,
                    )
                    .await?
                } else {
                    carrier.validity.clone()
                };
                let values =
                    PrimitiveArray::from_buffer_handle(device(output), carrier.target, validity);
                fields.push(wrap_carrier(original, values)?);
            } else {
                let decoder = self.full_decoders[i]
                    .as_mut()
                    .ok_or_else(|| vortex_err!("missing full-route decoder"))?;
                let decoded = decoder.run(&mut self.status, ctx).await?;
                let stride = decoder.string_stride();
                fields.push(if compact {
                    gather_canonical(
                        decoded,
                        count,
                        indices,
                        &device_count,
                        stride,
                        &mut self.status,
                        ctx,
                    )
                    .await?
                    .into_array()
                } else {
                    copy_canonical(decoded, ctx).await?.into_array()
                });
            }
        }
        Ok(fields)
    }

    async fn read_selection(&mut self, ctx: &mut CudaExecutionCtx) -> VortexResult<usize> {
        ctx.validate_selection().await?;
        let words = ctx
            .cuda_session()
            .pinned_buffer_pool()
            .get(self.status.len() * size_of::<u32>())?
            .read_bytes(
                &self.status,
                ctx.stream(),
                vortex::buffer::Alignment::of::<u32>(),
            )
            .await?;
        let status = u32::from_le_bytes(
            words[..4]
                .try_into()
                .map_err(|_| vortex_err!("invalid fused status"))?,
        );
        let survivors = u32::from_le_bytes(
            words[4..8]
                .try_into()
                .map_err(|_| vortex_err!("invalid fused count"))?,
        ) as usize;
        vortex_ensure!(
            status == 0 && survivors <= self.rows,
            "fused predicate overflow, invalid index or survivor count"
        );
        if self.rows != 0 {
            self.prediction = Some(survivors as f64 / self.rows as f64);
        }
        Ok(survivors)
    }

    fn combine_masks(&mut self, sources: usize, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
        let stream = ctx.stream().clone();
        let (first, rest) = self.masks.split_at_mut(1);
        let mut pointers = [0u64; 7];
        let mut guards = Vec::new();
        for (pointer, mask) in pointers.iter_mut().zip(&rest[..sources - 1]) {
            let (ptr, guard) = mask
                .device_ptr(&stream)
                .map_err(vortex::error::VortexError::external)?;
            *pointer = ptr;
            guards.push(guard);
        }
        let extra = u32::try_from(sources - 1)?;
        let word_count = first[0].len();
        let words = word_count as u64;
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_and_many"])?;
        let result = ctx.launch_kernel_config(&kernel, config(word_count), self.rows, |a| {
            a.arg(&mut first[0]).arg(&pointers).arg(&extra).arg(&words);
        });
        finish_access(guards, result)
    }

    fn select_survivors(
        &mut self,
        sources: usize,
        indices: &mut CudaAllocation<i32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()> {
        ctx.stream()
            .memset_zeros(&mut self.select_state)
            .map_err(|e| vortex_err!("fused select state: {e}"))?;
        let stream = ctx.stream().clone();
        let (first, rest) = self.masks.split_at_mut(1);
        let mut pointers = [0u64; 7];
        let mut guards = Vec::new();
        for (pointer, mask) in pointers.iter_mut().zip(&rest[..sources - 1]) {
            let (ptr, guard) = mask
                .device_ptr(&stream)
                .map_err(vortex::error::VortexError::external)?;
            *pointer = ptr;
            guards.push(guard);
        }
        let extra = u32::try_from(sources - 1)?;
        let rows = self.rows as u64;
        let capacity = u32::try_from(indices.len())?;
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_select"])?;
        let launch = LaunchConfig {
            grid_dim: (
                u32::try_from(self.rows.div_ceil(8192))?
                    .min(device_sms(ctx.stream().context())? * 4),
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let result = ctx.launch_kernel_config(&kernel, launch, self.rows, |a| {
            a.arg(&mut first[0])
                .arg(&pointers)
                .arg(&extra)
                .arg(&rows)
                .arg(&capacity)
                .arg(&mut self.offsets)
                .arg(indices)
                .arg(&mut self.select_state)
                .arg(&mut self.status);
        });
        finish_access(guards, result)
    }
    // The unfused benchmark baseline counts each chunk and prefix-scans the counts.
    #[cfg(feature = "_test-harness")]
    fn count_survivors(&mut self, chunks: usize, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
        let chunk_count = chunks as u64;
        {
            let kernel = ctx.load_function_with_suffixes("narrow", &["fused_count"])?;
            ctx.launch_kernel_config(&kernel, config(chunks * 32), self.rows, |a| {
                a.arg(&self.masks[0])
                    .arg(&mut self.counts)
                    .arg(&chunk_count);
            })?;
            self.scan(chunks, ctx)?;
            let kernel = ctx.load_function_with_suffixes("narrow", &["fused_tail"])?;
            ctx.launch_kernel(&kernel, 1, |a| {
                a.arg(&self.counts)
                    .arg(&mut self.offsets)
                    .arg(&chunk_count)
                    .arg(&self.status);
            })?;
        }
        Ok(())
    }
    #[cfg(feature = "_test-harness")]
    fn scan(&mut self, chunks: usize, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
        let scanned = crate::prefix_scan::exclusive_sum_i32_view(self.counts.slice(..chunks), ctx)?;
        ctx.stream()
            .memcpy_dtod(&scanned, &mut self.offsets.slice_mut(..chunks))
            .map_err(vortex::error::VortexError::external)
    }
}

fn wrap_carrier(original: &ArrayRef, values: PrimitiveArray) -> VortexResult<ArrayRef> {
    if let Some(ext) = original.as_opt::<Extension>() {
        if PType::try_from(ext.storage_array().dtype())
            .is_ok_and(|p| p != values.dtype().as_ptype())
        {
            return Ok(values.into_array()); // Explicit DATE carrier; the consumer restores SQL metadata.
        }
        return Ok(ExtensionArray::try_new(
            ext.ext_dtype().clone(),
            wrap_carrier(ext.storage_array(), values)?,
        )?
        .into_array());
    }
    if let Some(dtype) = original.dtype().as_decimal_opt() {
        if DecimalType::try_from(values.ptype())? != dtype.canonical_values_type() {
            let msp = values.into_array();
            let logical =
                vortex::dtype::DType::Primitive(msp_ptype(*dtype), msp.dtype().nullability());
            let msp = if msp.dtype() == &logical {
                msp
            } else {
                WidenArray::try_new(msp, logical)?.into_array()
            };
            return Ok(DecimalByteParts::try_new(msp, *dtype)?.into_array());
        }
        let p = values.into_data_parts();
        return Ok(DecimalArray::try_new_handle_from_trusted_values(
            p.buffer,
            p.ptype.try_into()?,
            *dtype,
            p.validity,
        )?
        .into_array());
    }
    Ok(values.into_array())
}
fn gather_into<T: vortex_cuda_driver::DeviceRepr>(
    input: &CudaAllocation<T>,
    indices: &CudaAllocation<i32>,
    output: &mut CudaAllocation<u8>,
    width: usize,
    count: usize,
    device_count: &CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<()> {
    let kernel = ctx.load_function_with_suffixes("narrow", &["fused_gather"])?;
    let (count_arg, width_arg) = (count as u64, u32::try_from(width)?);
    ctx.launch_kernel_config(&kernel, selection_config(count, ctx)?, count, |a| {
        a.arg(input)
            .arg(indices)
            .arg(output)
            .arg(&count_arg)
            .arg(device_count)
            .arg(&width_arg);
    })
}
async fn gather_buffer(
    input: BufferHandle,
    width: usize,
    count: usize,
    indices: &CudaAllocation<i32>,
    device_count: &CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let input = ctx.ensure_on_device(input)?;
    let view = input.cuda_view::<u8>()?;
    let mut output = ctx.device_alloc::<u8>(
        count
            .checked_mul(width)
            .ok_or_else(|| vortex_err!("fused gather overflow"))?,
    )?;
    if count != 0 {
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_gather"])?;
        let (count_arg, width_arg) = (count as u64, u32::try_from(width)?);
        ctx.launch_kernel_config(&kernel, selection_config(count, ctx)?, count, |a| {
            a.arg(&view)
                .arg(indices)
                .arg(&mut output)
                .arg(&count_arg)
                .arg(device_count)
                .arg(&width_arg);
        })?;
    }
    Ok(device(output))
}
async fn freeze_validity(validity: Validity, ctx: &mut CudaExecutionCtx) -> VortexResult<Validity> {
    let Validity::Array(bits) = validity else {
        return Ok(validity);
    };
    let bits = bits.execute_cuda(ctx).await?.into_bool();
    let rows = bits.len();
    let BoolDataParts { bits, meta } = bits.into_data().into_parts(rows);
    let bits = ctx.ensure_on_device(bits)?;
    let output = ctx.stream().clone_dtod::<u8, _>(&bits.cuda_view::<u8>()?)?;
    Ok(Validity::Array(
        BoolArray::new_handle(device(output), meta.offset(), rows, Validity::NonNullable)
            .into_array(),
    ))
}

async fn gather_validity(
    validity: Validity,
    rows: usize,
    count: usize,
    indices: &CudaAllocation<i32>,
    device_count: &CudaView<'_, i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Validity> {
    let validity = execute_validity_cuda(validity, rows, ctx).await?;
    let Validity::Array(bits) = validity else {
        return Ok(validity);
    };
    let bits = bits.execute_cuda(ctx).await?.into_bool();
    let n = bits.len();
    let BoolDataParts { bits, meta } = bits.into_data().into_parts(n);
    let bits = ctx.ensure_on_device(bits)?;
    let view = bits.cuda_view::<u8>()?;
    let mut out = ctx.device_alloc::<u32>(count.div_ceil(32))?;
    if count != 0 {
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_validity"])?;
        let (offset_arg, count_arg) = (meta.offset() as u64, count as u64);
        ctx.launch_kernel_config(&kernel, selection_config(count, ctx)?, count, |a| {
            a.arg(&view)
                .arg(&offset_arg)
                .arg(indices)
                .arg(&mut out)
                .arg(&count_arg)
                .arg(device_count);
        })?;
    }
    Ok(Validity::Array(
        BoolArray::new_handle(device(out), 0, count, Validity::NonNullable).into_array(),
    ))
}
fn gather_canonical<'a>(
    canonical: Canonical,
    count: usize,
    indices: &'a CudaAllocation<i32>,
    device_count: &'a CudaView<'a, i32>,
    string_stride: Option<usize>,
    status: &'a mut CudaAllocation<u32>,
    ctx: &'a mut CudaExecutionCtx,
) -> futures::future::BoxFuture<'a, VortexResult<Canonical>> {
    Box::pin(async move {
        let rows = canonical.len();
        match canonical {
            Canonical::Primitive(a) => {
                let p = a.into_data_parts();
                let validity =
                    gather_validity(p.validity, rows, count, indices, device_count, ctx).await?;
                Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
                    gather_buffer(
                        p.buffer,
                        p.ptype.byte_width(),
                        count,
                        indices,
                        device_count,
                        ctx,
                    )
                    .await?,
                    p.ptype,
                    validity,
                )))
            }
            Canonical::Decimal(a) => {
                let p = a.into_data_parts();
                let validity =
                    gather_validity(p.validity, rows, count, indices, device_count, ctx).await?;
                Ok(Canonical::Decimal(
                    DecimalArray::try_new_handle_from_trusted_values(
                        gather_buffer(
                            p.values,
                            p.values_type.byte_width(),
                            count,
                            indices,
                            device_count,
                            ctx,
                        )
                        .await?,
                        p.values_type,
                        p.decimal_dtype,
                        validity,
                    )?,
                ))
            }
            Canonical::VarBinView(a) => {
                let mut parts = a.into_data_parts();
                parts.validity =
                    gather_validity(parts.validity, rows, count, indices, device_count, ctx)
                        .await?;
                gather_strings(
                    parts,
                    count,
                    indices,
                    device_count,
                    string_stride.ok_or_else(|| vortex_err!("missing string stride"))?,
                    status,
                    ctx,
                )
                .await
            }
            Canonical::Bool(a) => {
                let validity = a.as_ref().validity()?;
                let BoolDataParts { bits, meta } = a.into_data().into_parts(rows);
                let validity =
                    gather_validity(validity, rows, count, indices, device_count, ctx).await?;
                let bits = ctx.ensure_on_device(bits)?;
                let view = bits.cuda_view::<u8>()?;
                let mut out = ctx.device_alloc::<u32>(count.div_ceil(32))?;
                if count != 0 {
                    let kernel = ctx.load_function_with_suffixes("narrow", &["fused_validity"])?;
                    let (offset_arg, count_arg) = (meta.offset() as u64, count as u64);
                    ctx.launch_kernel_config(&kernel, selection_config(count, ctx)?, count, |a| {
                        a.arg(&view)
                            .arg(&offset_arg)
                            .arg(indices)
                            .arg(&mut out)
                            .arg(&count_arg)
                            .arg(device_count);
                    })?;
                }
                Ok(Canonical::Bool(BoolArray::new_handle(
                    device(out),
                    0,
                    count,
                    validity,
                )))
            }
            Canonical::Extension(a) => {
                let decoded = a.storage_array().clone().execute_cuda(ctx).await?;
                let values = gather_canonical(
                    decoded,
                    count,
                    indices,
                    device_count,
                    string_stride,
                    status,
                    ctx,
                )
                .await?;
                Ok(Canonical::Extension(ExtensionArray::try_new(
                    a.ext_dtype().clone(),
                    values.into_array(),
                )?))
            }
            other => vortex_bail!("fused full-route gather unsupported for {}", other.dtype()),
        }
    })
}

pub(crate) struct FusedStream {
    plan: Arc<Mutex<FusedScan>>,
    request: FusedFilterRequest,
    pub(crate) outcome: FusedFilterOutcome,
    pub(crate) uses_prepared_batches: bool,
    index: usize,
    finished: bool,
    cacheable: bool,
    prediction: Option<f64>,
}
impl FusedStream {
    pub(crate) fn new(plan: Option<Arc<Mutex<FusedScan>>>, request: FusedFilterRequest) -> Self {
        let mut cacheable = plan.is_some();
        let mut plan = plan.unwrap_or_default();
        let uses_prepared_batches = {
            let mut state = plan.lock();
            if !state.complete && state.claimed {
                drop(state);
                plan = Arc::default();
                cacheable = false;
                false
            } else {
                state.claimed = true;
                state.complete
            }
        };
        Self {
            plan,
            request,
            outcome: FusedFilterOutcome::default(),
            uses_prepared_batches,
            index: 0,
            finished: false,
            cacheable,
            prediction: None,
        }
    }
    pub(crate) fn pull(
        &mut self,
        input: &mut dyn Iterator<Item = VortexResult<ArrayRef>>,
        runtime: &CurrentThreadRuntime,
        ctx: &mut CudaExecutionCtx,
    ) -> Option<VortexResult<ArrayRef>> {
        if self.finished {
            return None;
        }
        let mut plan = self.plan.lock();
        if !self.uses_prepared_batches {
            match input.next() {
                Some(Ok(array)) => {
                    let batch =
                        match runtime.block_on(FusedBatch::prepare(array, &self.request, ctx)) {
                            Ok(batch) => batch,
                            Err(error) => return Some(Err(error)),
                        };
                    plan.batches.push(batch);
                }
                Some(Err(error)) => return Some(Err(error)),
                None => {
                    plan.complete = self.cacheable;
                    if !self.cacheable {
                        plan.batches.clear();
                        plan.claimed = false;
                    }
                    self.finished = true;
                    return None;
                }
            }
        }
        if self.index == plan.batches.len() {
            self.finished = true;
            return None;
        }
        let index = self.index;
        self.index += 1;
        plan.batches[index].prediction = self.prediction;
        let result = runtime.block_on(plan.run_batch(index, &self.request, &mut self.outcome, ctx));
        let batch = &plan.batches[index];
        self.prediction = batch.prediction;
        self.cacheable &= batch.decline.is_none();
        let structural = batch.decline.clone();
        let selectivity_decline = batch.last_selection_decline.clone();
        if result.is_ok() && ctx.cuda_session().integration_options().fused_decline_memo {
            if let Some(reason) = structural {
                plan.remember(&self.request, true, reason);
            } else if let Some(reason) = selectivity_decline {
                plan.remember(&self.request, false, reason);
            }
        }
        if !self.cacheable && !self.uses_prepared_batches {
            plan.batches.clear();
            self.index = 0;
        }
        Some(result)
    }
}
impl Drop for FusedStream {
    fn drop(&mut self) {
        if !self.finished && !self.uses_prepared_batches {
            let mut plan = self.plan.lock();
            plan.batches.clear();
            plan.claimed = false;
        }
    }
}

async fn copy_buffer(
    buffer: BufferHandle,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let buffer = ctx.ensure_on_device(buffer)?;
    Ok(device(
        ctx.stream()
            .clone_dtod::<u8, _>(&buffer.cuda_view::<u8>()?)?,
    ))
}
fn copy_canonical(
    canonical: Canonical,
    ctx: &mut CudaExecutionCtx,
) -> futures::future::BoxFuture<'_, VortexResult<Canonical>> {
    Box::pin(async move {
        let rows = canonical.len();
        let validity = match canonical.clone().into_array().validity()? {
            Validity::Array(bits) => {
                let bits = bits.execute_cuda(ctx).await?.into_bool();
                let len = bits.len();
                let BoolDataParts { bits, meta } = bits.into_data().into_parts(len);
                Validity::Array(
                    BoolArray::new_handle(
                        copy_buffer(bits, ctx).await?,
                        meta.offset(),
                        len,
                        Validity::NonNullable,
                    )
                    .into_array(),
                )
            }
            v => v,
        };
        Ok(match canonical {
            Canonical::Primitive(a) => {
                let p = a.into_data_parts();
                Canonical::Primitive(PrimitiveArray::from_buffer_handle(
                    copy_buffer(p.buffer, ctx).await?,
                    p.ptype,
                    validity,
                ))
            }
            Canonical::Decimal(a) => {
                let p = a.into_data_parts();
                Canonical::Decimal(DecimalArray::try_new_handle_from_trusted_values(
                    copy_buffer(p.values, ctx).await?,
                    p.values_type,
                    p.decimal_dtype,
                    validity,
                )?)
            }
            Canonical::VarBinView(a) => {
                let VarBinViewDataParts {
                    views,
                    buffers,
                    dtype,
                    ..
                } = a.into_data_parts();
                let mut heaps = Vec::new();
                for buffer in buffers.iter().cloned() {
                    heaps.push(copy_buffer(buffer, ctx).await?);
                }
                Canonical::VarBinView(VarBinViewArray::new_handle(
                    copy_buffer(views, ctx).await?,
                    heaps.into(),
                    dtype,
                    validity,
                ))
            }
            Canonical::Bool(a) => {
                let BoolDataParts { bits, meta } = a.into_data().into_parts(rows);
                Canonical::Bool(BoolArray::new_handle(
                    copy_buffer(bits, ctx).await?,
                    meta.offset(),
                    rows,
                    validity,
                ))
            }
            Canonical::Extension(a) => {
                let storage = a.storage_array().clone().execute_cuda(ctx).await?;
                Canonical::Extension(ExtensionArray::try_new(
                    a.ext_dtype().clone(),
                    copy_canonical(storage, ctx).await?.into_array(),
                )?)
            }
            c => vortex_bail!("unsupported fused full output: {}", c.dtype()),
        })
    })
}

async fn validity_bitmap(
    validity: Validity,
    rows: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(Option<BufferHandle>, u64, bool)> {
    let validity = execute_validity_cuda(validity, rows, ctx).await?;
    if let Validity::Array(bits) = validity {
        let bits = bits.execute_cuda(ctx).await?.into_bool();
        let n = bits.len();
        let BoolDataParts { bits, meta } = bits.into_data().into_parts(n);
        return Ok((
            Some(ctx.ensure_on_device(bits)?),
            meta.offset() as u64,
            false,
        ));
    }
    Ok((None, 0, matches!(validity, Validity::AllInvalid)))
}

async fn gather_strings(
    parts: VarBinViewDataParts,
    rows: usize,
    indices: &CudaAllocation<i32>,
    device_count: &CudaView<'_, i32>,
    stride: usize,
    status: &mut CudaAllocation<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let VarBinViewDataParts {
        views,
        buffers,
        dtype,
        validity,
    } = parts;
    let heap_bytes = if stride > 12 {
        rows.checked_mul(stride)
            .ok_or_else(|| vortex_err!("fused string heap overflow"))?
    } else {
        0
    };
    vortex_ensure!(
        heap_bytes <= u32::MAX as usize,
        "fused survivor string heap exceeds view offset range"
    );
    let mut chars = ctx.device_alloc::<u8>(heap_bytes)?;
    let mut output = ctx.device_alloc::<u8>(
        rows.checked_mul(16)
            .ok_or_else(|| vortex_err!("fused string views overflow"))?,
    )?;
    if rows != 0 {
        let views = ctx.ensure_on_device(views)?;
        let view = views.cuda_view::<u8>()?;
        let (bitmap, bit_offset, all_invalid) =
            validity_bitmap(validity.clone(), rows, ctx).await?;
        let bitmap = bitmap.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
        let kernel = ctx.load_function_with_suffixes("narrow", &["fused_strings"])?;
        let buffer_count = u32::try_from(buffers.len())?;
        let stride_arg = u32::try_from(stride)?;
        let rows_arg = rows as u64;
        for index in 0..buffers.len().max(1) {
            let buffer = buffers.get(index).cloned();
            let buffer = match buffer {
                Some(b) => Some(ctx.ensure_on_device(b)?),
                None => None,
            };
            let heap = buffer.as_ref().map(|b| b.cuda_view::<u8>()).transpose()?;
            let bytes = buffer.as_ref().map_or(0, |b| b.len()) as u64;
            let null = 0u64;
            let index_arg = u32::try_from(index)?;
            ctx.launch_kernel_config(&kernel, selection_config(rows, ctx)?, rows, |a| {
                a.arg(&view);
                if let Some(heap) = &heap {
                    a.arg(heap);
                } else {
                    a.arg(&null);
                }
                a.arg(&bytes).arg(&index_arg).arg(&buffer_count);
                a.arg(indices)
                    .arg(&mut output)
                    .arg(&mut chars)
                    .arg(&rows_arg)
                    .arg(device_count)
                    .arg(&stride_arg)
                    .arg(&mut *status);
                if let Some(bitmap) = &bitmap {
                    a.arg(bitmap);
                } else {
                    a.arg(&null);
                }
                a.arg(&bit_offset).arg(&all_invalid);
            })?;
        }
    }
    Ok(Canonical::VarBinView(VarBinViewArray::new_handle(
        device(output),
        vec![device(chars)].into(),
        dtype,
        validity,
    )))
}

/// Prepared two-wave decode for an immutable struct batch, also used by the microbenchmark.
/// Bounds, coverage and thresholds can change between executions; predicate/projection fields cannot.
pub struct PreparedFusedFilter {
    batch: FusedBatch,
    shape: Vec<String>,
    projection: Option<Vec<String>>,
}
impl PreparedFusedFilter {
    /// Record producers and allocate fixed scratch. Full-decoder fallbacks decode
    /// into that scratch on every scan.
    pub async fn prepare(
        source: ArrayRef,
        request: &FusedFilterRequest,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        request.validate()?;
        let batch = FusedBatch::prepare(source, request, ctx).await?;
        Ok(Self {
            batch,
            shape: request.field_key(),
            projection: request.projected_fields.clone(),
        })
    }
    /// Decode under new bounds, returning independently owned output buffers and the exact outcome.
    pub async fn execute(
        &mut self,
        request: &FusedFilterRequest,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<(ArrayRef, FusedFilterOutcome)> {
        request.validate()?;
        vortex_ensure!(
            self.shape == request.field_key() && self.projection == request.projected_fields,
            "fused plan field structure changed"
        );
        let mut outcome = FusedFilterOutcome::default();
        let result = self.batch.run(request, &mut outcome, ctx).await?;
        ctx.validate_selection().await?;
        Ok((result, outcome))
    }
}

/// Decode each integer storage field at full width for the benchmark's unfiltered floor.
#[cfg(feature = "_test-harness")]
pub async fn benchmark_decode_only(
    source: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Vec<Canonical>> {
    let mut output = Vec::new();
    for field in source.as_::<Struct>().iter_unmasked_fields() {
        let input =
            storage(field).ok_or_else(|| vortex_err!("benchmark requires integer storage"))?;
        output.push(input.execute_cuda(ctx).await?);
    }
    Ok(output)
}

#[cfg(feature = "_test-harness")]
#[path = "fused_filter/benchmark.rs"]
mod benchmark;
#[cfg(feature = "_test-harness")]
pub use benchmark::NarrowCarrierBenchmark;
#[cfg(feature = "_test-harness")]
pub use benchmark::UnfusedFilterBenchmark;
#[cfg(feature = "_test-harness")]
pub use benchmark::benchmark_narrow_carrier;

/// Synthetic device in-list probe for fused tests/benchmarks. The host key set is uploaded
/// once; the callback honors a static prior and never synchronizes the supplied stream.
#[cfg(any(test, feature = "_test-harness"))]
pub async fn synthetic_membership_probe(
    keys: Vec<i64>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<FusedProbe> {
    use vortex::buffer::Buffer;
    let set = ctx.ensure_on_device(BufferHandle::new_host(
        Buffer::from(keys).into_byte_buffer(),
    ))?;
    let function = ctx.load_function_with_suffixes("narrow", &["fused_test_member"])?;
    let stream = ctx.stream().clone();
    Ok(Arc::new(
        move |keys, ptype, rows, prior, raw_stream, out| {
            vortex_ensure!(
                stream.cu_stream() as u64 == raw_stream,
                "test probe stream changed"
            );
            let set_view = set.cuda_view::<i64>()?;
            let (set_ptr, guard) = set_view
                .device_ptr(&stream)
                .map_err(vortex::error::VortexError::external)?;
            let count = (set.len() / 8) as u64;
            let rows_arg = rows as u64;
            let width = u32::try_from(ptype.byte_width())?;
            let signed = ptype.is_signed_int();
            let result = {
                let mut args = stream.launch_builder(&function);
                args.arg(&keys)
                    .arg(&width)
                    .arg(&signed)
                    .arg(&rows_arg)
                    .arg(&set_ptr)
                    .arg(&count)
                    .arg(&prior)
                    .arg(&out);
                // SAFETY: FusedBatch retains tracked keys/masks through this callback;
                // this closure retains the immutable set on the same supplied stream.
                unsafe { args.launch(config(rows.div_ceil(32) * 32)) }
                    .map(|_| ())
                    .map_err(|e| vortex_err!("test membership kernel: {e}"))
            };
            finish_access(vec![guard], result)?;
            Ok(true)
        },
    ))
}

/// Include the production fused Arrow offsets/chars exporter in standalone benchmarks.
#[cfg(feature = "_test-harness")]
pub async fn benchmark_export_fused(
    output: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<crate::arrow::ArrowDeviceArray> {
    use crate::arrow::DeviceArrayExt;
    let old = std::mem::replace(&mut ctx.fused_export_active, true);
    let result = output.export_device_array(ctx).await;
    ctx.fused_export_active = old;
    result
}
