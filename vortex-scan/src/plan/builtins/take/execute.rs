// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Looking codes up in dictionary values.

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexResult;

use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::join_inlet;
use crate::execution::pipeline::DEFAULT_CAPACITY;
use crate::execution::pipeline::ValueCache;
use crate::plan::TakePlan;

/// Wraps each batch of codes as a dictionary over the values, once the values inlet has ended.
pub(crate) struct TakeSource {
    plan: TakePlan,
    /// The values, once their inlet has ended.
    values: Option<ArrayRef>,
    /// The values decoded, once a dense take needed them.
    canonical: Option<ArrayRef>,
    /// Where values joined from the inlet are kept for the split's later scans.
    cache: Option<ValueCache>,
}

const CODES: usize = 0;
const VALUES: usize = 1;

impl TakeSource {
    /// A take over `values`, or over what its values inlet produces when `None`, keeping those
    /// in `cache`.
    pub(crate) fn new(plan: TakePlan, values: Option<ArrayRef>, cache: Option<ValueCache>) -> Self {
        Self {
            plan,
            values,
            canonical: None,
            cache,
        }
    }

    /// The batches inlet `inlet` holds: the values are taken whole, so they never block.
    pub(crate) fn capacity(inlet: usize) -> usize {
        if inlet == VALUES {
            UNBOUNDED
        } else {
            DEFAULT_CAPACITY
        }
    }
}

impl Source for TakeSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        if self.values.is_none() && !cx.inlet(VALUES).closed() {
            return Ok(SourceReady::Blocked(SourceBlocked::Inlet(VALUES)));
        }
        let codes = cx.inlet(CODES);
        Ok(if codes.is_empty() && !codes.closed() {
            SourceReady::Blocked(SourceBlocked::Inlet(CODES))
        } else {
            SourceReady::Ready
        })
    }
}

impl Operator for TakeSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        let values = match &self.values {
            Some(values) => values.clone(),
            None => {
                let values_plan = self.plan.values()?;
                let values =
                    join_inlet(cx, VALUES, values_plan.dtype())?.optimize_ctx(cx.session())?;
                let values = match &self.cache {
                    Some(cache) => cache.insert(&values_plan, values),
                    None => values,
                };
                self.values = Some(values.clone());
                values
            }
        };
        let Some(codes) = cx.inlet(CODES).take() else {
            return Ok(Step::End);
        };
        // A sparse string take gathers from the encoded values, so the take kernel decodes only
        // the rows it takes. A dense take looks its codes up in the values decoded: they are
        // registered with the scan's canonical slots, which the scan's context carries, so every
        // batch and every scan sharing the slots decodes them once.
        let values = if (values.dtype().is_utf8() || values.dtype().is_binary())
            && values.len() >= 1024
            && codes.len().saturating_mul(16) < values.len()
        {
            values
        } else {
            match &self.canonical {
                Some(canonical) => canonical.clone(),
                None => {
                    let canonical = values.execute::<Canonical>(cx.exec())?.into_array();
                    self.canonical = Some(canonical.clone());
                    canonical
                }
            }
        };
        Ok(Step::Final(DictArray::try_new(codes, values)?.into_array()))
    }
}
