// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Static rewrite rules for physical plans.

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::rules::*;
use crate::plan::Concat;
use crate::plan::Eval;
use crate::plan::ListPack;
use crate::plan::Pack;
use crate::plan::PlanRef;
use crate::plan::Take;
use crate::plan::Zoned;
use crate::plan::builtins::EvalEvalRule;
use crate::plan::builtins::EvalIdentityRule;
use crate::plan::builtins::EvalPackRule;
use crate::plan::builtins::ExpressionConcatRule;
use crate::plan::builtins::ExpressionListPackRule;
use crate::plan::builtins::ExpressionPackRule;
use crate::plan::builtins::ExpressionTakeRule;
use crate::plan::builtins::ExpressionZonedRule;
use crate::plan::builtins::ZonedDataRule;

/// Whether the optimizer must preserve exact values or only true pruning proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OptimizeMode {
    /// Preserves the exact value of every row.
    Exact,
    /// May weaken a pruning proof from `true` to `false` or `null`, but never turn `false` or
    /// `null` into `true`.
    Pruning,
}

static EVAL_IDENTITY_RULE: PlanReduceRuleAdapter<Eval, EvalIdentityRule> =
    PlanReduceRuleAdapter::new(EvalIdentityRule);

static ZONED_DATA_RULE: PlanReduceRuleAdapter<Zoned, ZonedDataRule> =
    PlanReduceRuleAdapter::new(ZonedDataRule);

static PLAN_RULES: PlanRuleSet = PlanRuleSet::new(&[
    &EVAL_IDENTITY_RULE,
    &PlanReduceRuleAdapter::new(EvalPackRule),
    &ZONED_DATA_RULE,
]);

static EXPRESSION_CONCAT_RULE: PlanParentReduceRuleAdapter<Concat, ExpressionConcatRule> =
    PlanParentReduceRuleAdapter::new(ExpressionConcatRule);
static EXPRESSION_TAKE_RULE: PlanParentReduceRuleAdapter<Take, ExpressionTakeRule> =
    PlanParentReduceRuleAdapter::new(ExpressionTakeRule);
static EXPRESSION_PACK_RULE: PlanParentReduceRuleAdapter<Pack, ExpressionPackRule> =
    PlanParentReduceRuleAdapter::new(ExpressionPackRule::Exact);
static PRUNING_EXPRESSION_PACK_RULE: PlanParentReduceRuleAdapter<Pack, ExpressionPackRule> =
    PlanParentReduceRuleAdapter::new(ExpressionPackRule::Pruning);
static EXPRESSION_ZONED_RULE: PlanParentReduceRuleAdapter<Zoned, ExpressionZonedRule> =
    PlanParentReduceRuleAdapter::new(ExpressionZonedRule);

static EXPRESSION_LIST_PACK_RULE: PlanParentReduceRuleAdapter<ListPack, ExpressionListPackRule> =
    PlanParentReduceRuleAdapter::new(ExpressionListPackRule);

static PARENT_RULES: PlanParentRuleSet = PlanParentRuleSet::new(&[
    &PlanParentReduceRuleAdapter::new(EvalEvalRule),
    &EXPRESSION_CONCAT_RULE,
    &EXPRESSION_TAKE_RULE,
    &EXPRESSION_PACK_RULE,
    &EXPRESSION_ZONED_RULE,
    &EXPRESSION_LIST_PACK_RULE,
]);

static PRUNING_PARENT_RULES: PlanParentRuleSet = PlanParentRuleSet::new(&[
    &PlanParentReduceRuleAdapter::new(EvalEvalRule),
    &EXPRESSION_CONCAT_RULE,
    &EXPRESSION_TAKE_RULE,
    &PRUNING_EXPRESSION_PACK_RULE,
    &EXPRESSION_ZONED_RULE,
    &EXPRESSION_LIST_PACK_RULE,
]);

/// Attempts a static rewrite for `plan`.
pub(crate) fn reduce_plan(
    plan: &PlanRef,
    session: &VortexSession,
) -> VortexResult<Option<PlanRef>> {
    match PLAN_RULES.evaluate(plan, session)? {
        Some(plan) => Ok(Some(plan)),
        None => plan.reduce(session),
    }
}

/// Attempts a static rewrite for `parent` and `child`, its child in `slot`.
pub(crate) fn reduce_parent(
    child: &PlanRef,
    parent: &PlanRef,
    slot: usize,
    session: &VortexSession,
    mode: OptimizeMode,
) -> VortexResult<Option<PlanRef>> {
    let rules = match mode {
        OptimizeMode::Exact => &PARENT_RULES,
        OptimizeMode::Pruning => &PRUNING_PARENT_RULES,
    };

    match rules.evaluate(child, parent, slot, session)? {
        Some(plan) => Ok(Some(plan)),
        None => child.reduce_parent(parent, slot, session),
    }
}
