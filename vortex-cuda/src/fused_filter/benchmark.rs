// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Same prepared carrier producers on both sides; the difference is the output route.

use vortex::array::match_each_unsigned_integer_ptype;

use super::*;
use crate::filter::FilterPlan;
use crate::filter::FilterScratch;
use crate::kernel::narrow::decode_carrier;

/// Benchmark-only full-width decode/compare/packed-filter route, with reusable scratch.
/// Fixtures must have integer storage and no nulls. Returned selected buffers are independently owned.
pub struct UnfusedFilterBenchmark {
    batch: FusedBatch,
    plans: Vec<(FilterPlan, FilterScratch)>,
}
impl UnfusedFilterBenchmark {
    /// Prepare the same unfiltered producers and carriers used by the fused case.
    pub async fn prepare(
        source: ArrayRef,
        request: &FusedFilterRequest,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        request.validate()?;
        vortex_ensure!(
            !source.is_empty() && source.len() <= i32::MAX as usize,
            "benchmark needs a nonempty i32-sized batch"
        );
        let mut full_request = request.clone();
        full_request.projected_fields = None;
        let mut batch = FusedBatch::prepare(source, &full_request, ctx).await?;
        vortex_ensure!(
            batch.decline.is_none(),
            "unfused benchmark shape declined: {:?}",
            batch.decline
        );
        let mut plans = Vec::new();
        for carrier in &mut batch.carriers {
            let carrier = carrier
                .as_mut()
                .ok_or_else(|| vortex_err!("benchmark requires integer storage"))?;
            vortex_ensure!(
                matches!(carrier.validity, Validity::NonNullable | Validity::AllValid),
                "benchmark requires non-nullable fields"
            );
            if carrier.full.is_empty() {
                carrier.full = ctx.device_alloc::<u8>(batch.rows * carrier.target.byte_width())?;
            }
            let plan = match_each_unsigned_integer_ptype!(carrier.target.to_unsigned(), |U| {
                FilterPlan::new::<U>(batch.rows)?
            });
            let scratch = plan.allocate(ctx)?;
            plans.push((plan, scratch));
        }
        Ok(Self { batch, plans })
    }
    /// Decode every source field at full width into the benchmark's fixed output buffers.
    pub async fn decode_only(&mut self, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
        ctx.stream()
            .memset_zeros(&mut self.batch.status)
            .map_err(|e| vortex_err!("fused benchmark status: {e}"))?;
        let stream = ctx.stream().clone();
        for carrier in self.batch.carriers.iter_mut().flatten() {
            let (out, write) = carrier
                .full
                .device_ptr_mut(&stream)
                .map_err(vortex::error::VortexError::external)?;
            let submitted = carrier
                .program
                .run(ctx, [out, 0, 0, 0, 0, 3], &mut self.batch.status)
                .await;
            finish_access(vec![write], submitted)?;
        }
        Ok(())
    }
    /// Full decode, separate range comparison, combined device mask, and CUB compaction.
    pub async fn filter(
        &mut self,
        request: &FusedFilterRequest,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Vec<BufferHandle>> {
        request.validate()?;
        vortex_ensure!(
            request.ranges.len() == self.batch.predicate_slots.len()
                && request
                    .ranges
                    .iter()
                    .zip(&self.batch.predicate_slots)
                    .all(|(r, i)| r.name == self.batch.names[*i]),
            "benchmark predicate field structure changed"
        );
        self.decode_only(ctx).await?;
        let rows = self.batch.rows;
        let chunks = rows.div_ceil(1024);
        let (rows_arg, words) = (rows as u64, chunks as u64 * 8);
        for (i, range) in request.ranges.iter().enumerate() {
            let carrier = self.batch.carriers[self.batch.predicate_slots[i]]
                .as_ref()
                .ok_or_else(|| vortex_err!("missing benchmark carrier"))?;
            let kernel = ctx.load_function_with_suffixes("narrow", &["fused_compare"])?;
            let (width_arg, signed_arg) = (
                u32::try_from(carrier.target.byte_width())?,
                carrier.target.is_signed_int(),
            );
            ctx.launch_kernel_config(&kernel, config(chunks * 1024), rows, |a| {
                a.arg(&carrier.full)
                    .arg(&width_arg)
                    .arg(&signed_arg)
                    .arg(&rows_arg)
                    .arg(&range.lo)
                    .arg(&range.hi)
                    .arg(&mut self.batch.masks[i]);
            })?;
        }
        for i in 1..self.batch.masks.len() {
            let (first, rest) = self.batch.masks.split_at_mut(i);
            let kernel = ctx.load_function_with_suffixes("narrow", &["fused_and"])?;
            ctx.launch_kernel_config(&kernel, config(chunks * 8), rows, |a| {
                a.arg(&mut first[0]).arg(&rest[0]).arg(&words);
            })?;
        }
        self.batch.count_survivors(chunks, ctx)?;
        let view = unsafe {
            self.batch
                .offsets
                .as_view()
                .slice(chunks..chunks + 1)
                .transmute::<u32>(1)
        }
        .ok_or_else(|| vortex_err!("benchmark count extent"))?;
        let count = ctx
            .cuda_session()
            .pinned_buffer_pool()
            .get(4)?
            .read_u32(&view, ctx.stream())
            .await? as usize;
        vortex_ensure!(
            count <= rows,
            "unfused benchmark checked output or count failure"
        );
        let mut output = Vec::new();
        for (i, carrier) in self.batch.carriers.iter().enumerate() {
            if !request.projects(&self.batch.names[i]) {
                continue;
            }
            let carrier = carrier
                .as_ref()
                .ok_or_else(|| vortex_err!("missing benchmark carrier"))?;
            match_each_unsigned_integer_ptype!(carrier.target.to_unsigned(), |U| {
                let mut out = ctx.device_alloc::<U>(count)?;
                if count != 0 {
                    // SAFETY: `carrier.full` holds `rows` values of `carrier.target`, and
                    // `masks[0]` holds `chunks * 32` `u32` words covering `rows` bits.
                    let input = unsafe { carrier.full.as_view().transmute::<U>(rows) }
                        .ok_or_else(|| vortex_err!("benchmark carrier view extent"))?;
                    let mask = unsafe {
                        self.batch.masks[0]
                            .as_view()
                            .transmute::<u8>(chunks * 32 * 4)
                    }
                    .ok_or_else(|| vortex_err!("benchmark mask view extent"))?;
                    let (plan, scratch) = &mut self.plans[i];
                    // SAFETY: `count` came from counting set bits in `masks[0]` over `rows`.
                    unsafe { plan.enqueue(ctx, input, mask, 0, &mut out, scratch)? };
                }
                output.push(device(out));
            });
        }
        Ok(output)
    }
}

/// Launch the physical carrier producer in full-output sink mode for kernel timing.
/// Inputs should already be device resident. This includes checked status validation.
pub async fn benchmark_narrow_carrier(
    input: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let target = input.dtype().as_ptype();
    let mut output = ctx.device_alloc::<u8>(input.len() * target.byte_width())?;
    let stream = ctx.stream().clone();
    let (ptr, guard) = output
        .device_ptr_mut(&stream)
        .map_err(vortex::error::VortexError::external)?;
    let sink = CarrierSink {
        words: [ptr, 0, 0, 0, 0, 3],
        positional: false,
    };
    let submitted = decode_carrier(input, target, Some(sink), ctx).await;
    finish_access(vec![guard], submitted.map(|_| ()))?;
    Ok(device(output))
}

/// Prepared full or compact sink for A/B timings of checked and nullable producers.
/// Mask/prefix uploads and the fixed output allocation happen before timing.
pub struct NarrowCarrierBenchmark {
    input: ArrayRef,
    target: PType,
    mask: Option<BufferHandle>,
    offsets: Option<BufferHandle>,
    output: CudaAllocation<u8>,
    survivors: Option<usize>,
}
impl NarrowCarrierBenchmark {
    /// Select `percent` of logical rows using a repeating 100-row mask, or full output with `None`.
    pub async fn prepare(
        input: ArrayRef,
        target: PType,
        percent: Option<u32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        Self::prepare_pattern(input, target, percent, false, ctx).await
    }

    /// Select 10% of rows in contiguous 1024-row clusters separated by empty chunks.
    pub async fn prepare_clustered(
        input: ArrayRef,
        target: PType,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        Self::prepare_pattern(input, target, Some(10), true, ctx).await
    }

    async fn prepare_pattern(
        input: ArrayRef,
        target: PType,
        percent: Option<u32>,
        clustered: bool,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Self> {
        let rows = input.len();
        vortex_ensure!(rows <= i32::MAX as usize, "benchmark needs i32-sized rows");
        let (mask, offsets, survivors) = if let Some(percent) = percent {
            vortex_ensure!(
                (1..=100).contains(&percent),
                "invalid benchmark selectivity"
            );
            let chunks = rows.div_ceil(1024);
            let mut words = vec![0u32; chunks * 32];
            let mut offsets = vec![0u32; chunks + 1];
            let mut count = 0u32;
            for row in 0..rows {
                let selected = if clustered {
                    row % 10240 < 1024
                } else {
                    row % 100 < percent as usize
                };
                if selected {
                    words[row / 32] |= 1 << (row % 32);
                    count += 1;
                }
                offsets[row / 1024 + 1] = count;
            }
            (
                Some(ctx.copy_to_device(&words)?),
                Some(ctx.copy_to_device(&offsets)?),
                Some(count as usize),
            )
        } else {
            (None, None, None)
        };
        let output = ctx.device_alloc::<u8>(survivors.unwrap_or(rows) * target.byte_width())?;
        Ok(Self {
            input,
            target,
            mask,
            offsets,
            output,
            survivors,
        })
    }

    /// Whether `run` decodes survivors only (mode 2), using the context's compact arm.
    pub fn compact(&self) -> bool {
        self.survivors.is_some()
    }

    /// Submit the actual carrier with the prepared sink and checked status validation.
    pub async fn run(&mut self, ctx: &mut CudaExecutionCtx) -> VortexResult<()> {
        let stream = ctx.stream().clone();
        let (out, output_guard) = self
            .output
            .device_ptr_mut(&stream)
            .map_err(vortex::error::VortexError::external)?;
        let mask = self
            .mask
            .as_ref()
            .map(|b| b.cuda_view::<u32>())
            .transpose()?;
        let offsets = self
            .offsets
            .as_ref()
            .map(|b| b.cuda_view::<u32>())
            .transpose()?;
        let mask_access = mask
            .as_ref()
            .map(|v| v.device_ptr(&stream))
            .transpose()
            .map_err(vortex::error::VortexError::external)?;
        let offsets_access = offsets
            .as_ref()
            .map(|v| v.device_ptr(&stream))
            .transpose()
            .map_err(vortex::error::VortexError::external)?;
        let sink = [
            out,
            mask_access.as_ref().map_or(0, |(p, _)| *p),
            offsets_access.as_ref().map_or(0, |(p, _)| *p),
            0,
            0,
            if self.survivors.is_some() { 2 } else { 3 },
        ];
        let sink = CarrierSink {
            words: sink,
            positional: false,
        };
        let submitted = decode_carrier(self.input.clone(), self.target, Some(sink), ctx).await;
        let mut guards = vec![output_guard];
        guards.extend(mask_access.map(|(_, guard)| guard));
        guards.extend(offsets_access.map(|(_, guard)| guard));
        finish_access(guards, submitted.map(|_| ()))
    }
}
