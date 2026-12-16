// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exercise the plan hook independently of the stream scheduler.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

use super::CompressionPlan;
use super::Decision;
use super::PlanState;
use crate::CascadingCompressor;
use crate::scheme::Child;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::Encoded;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;

static SAMPLES: AtomicUsize = AtomicUsize::new(0);

/// The outer dictionary's values repeat, so the inner dictionary can compress them.
/// Padding the inner values changes the ratio without changing the decoded rows.
#[derive(Debug)]
enum NestedDict {
    Outer,
    Inner,
}

impl Scheme for NestedDict {
    fn scheme_name(&self) -> &'static str {
        match self {
            Self::Outer => "test.outer",
            Self::Inner => "test.inner",
        }
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn num_children(&self) -> usize {
        2
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        match self {
            Self::Outer => CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse),
            Self::Inner if ctx.cascade_history().is_empty() => {
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            }
            Self::Inner => CompressionEstimate::Deferred(DeferredEstimate::Sample),
        }
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let input = data.array_as_primitive();
        let values = input.as_slice::<i64>();
        let offset = values[0] / 8 * 8;
        if matches!(self, Self::Outer) {
            let codes: Buffer<u8> = values
                .iter()
                .map(|v| u8::try_from(v % 8).unwrap())
                .collect();
            let table: Buffer<i64> = (0..2048).map(|i| offset + i % 8).collect();
            return Ok(Encoded::new(
                vec![Child::new(self, 0, table.into_array())],
                vec![Child::new(self, 1, codes.into_array())],
                |children, _| {
                    let [table] = children.compressed()?;
                    let [codes] = children.kept()?;
                    Ok(DictArray::try_new(codes, table)?.into_array())
                },
            ));
        }

        let previous = ctx.previous_state::<usize>().copied();
        if ctx.is_sample() {
            assert!(previous.is_none());
            SAMPLES.fetch_add(1, Ordering::Relaxed);
        }
        let width = match (offset, previous) {
            (8, Some(_)) => 128,
            (16, Some(_)) => 192,
            (8, None) => 160,
            _ => 48,
        };
        let codes: Buffer<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();
        let table: Buffer<i64> = (0..width).collect();
        Ok(Encoded::new(
            Vec::new(),
            vec![
                Child::new(self, 0, table.into_array()),
                Child::new(self, 1, codes.into_array()),
            ],
            move |children, _| {
                if offset == 24 && previous.is_some() {
                    vortex_bail!("reject after proposing replay state");
                }
                let [table, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, table)?.into_array())
            },
        )
        .with_state(if ctx.is_sample() {
            99
        } else {
            previous.unwrap_or_default() + 1
        }))
    }
}

#[test]
fn replay_keeps_the_output_and_state_of_the_winning_child() -> VortexResult<()> {
    let compressor = CascadingCompressor::new(vec![&NestedDict::Outer, &NestedDict::Inner]);
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let mut plan: Option<Arc<CompressionPlan>> = None;
    let path = [(NestedDict::Outer.id(), 0)];
    for (offset, width, generation, samples) in [
        (0, 48, 1usize, 1), // Initial selection.
        (0, 48, 2, 0),      // Replay skips sampling.
        (8, 128, 3, 1),     // Drift. Replay beats the fresh 160-entry table.
        (16, 48, 1, 1),     // Drift. The challenger wins and starts fresh.
        (24, 48, 1, 1),     // Failed replay cannot publish its proposed generation.
        (0, 48, 2, 0),      // The replacement is replayable.
    ] {
        let input: Buffer<i64> = (0..4096).map(|i| offset + i % 8).collect();
        let input = input.into_array();
        let state = Arc::new(PlanState::new(plan, 0.1));
        SAMPLES.store(0, Ordering::Relaxed);
        let output = compressor.compress_in_plan(&input, Arc::clone(&state), &mut ctx)?;
        assert_arrays_eq!(output, input, &mut ctx);
        assert_eq!(SAMPLES.load(Ordering::Relaxed), samples, "offset {offset}");
        let child = output.as_::<Dict>().values().as_::<Dict>();
        assert_eq!(child.values().len(), width);
        let recorded = Arc::into_inner(state)
            .expect("all contexts dropped")
            .into_recorded();
        let node = &recorded.plan.decisions[&path[..]];
        assert_eq!(node.decision, Decision::Scheme(NestedDict::Inner.id()));
        assert_eq!(
            node.state.as_ref().and_then(|s| s.downcast_ref::<usize>()),
            Some(&generation)
        );
        plan = Some(Arc::new(recorded.plan));
    }
    Ok(())
}
