// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Static rewrite rules for physical plans.

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::OptimizeMode;
use super::rules::*;
use crate::plan::Concat;
use crate::plan::Eval;
use crate::plan::Pack;
use crate::plan::PlanRef;
use crate::plan::Take;
use crate::plan::Zoned;
use crate::plan::builtins::EvalEvalRule;
use crate::plan::builtins::EvalIdentityRule;
use crate::plan::builtins::EvalPackRule;
use crate::plan::builtins::ExpressionConcatRule;
use crate::plan::builtins::ExpressionPackRule;
use crate::plan::builtins::ExpressionTakeRule;
use crate::plan::builtins::ExpressionZonedRule;
use crate::plan::builtins::ZonedDataRule;

static EVAL_IDENTITY_RULE: PlanReduceRuleAdapter<Eval, EvalIdentityRule> =
    PlanReduceRuleAdapter::new(EvalIdentityRule);

static ZONED_DATA_RULE: PlanReduceRuleAdapter<Zoned, ZonedDataRule> =
    PlanReduceRuleAdapter::new(ZonedDataRule);

static PLAN_RULES: PlanRuleSet = PlanRuleSet::new(&[
    &EVAL_IDENTITY_RULE,
    &PlanReduceRuleAdapter::new(EvalPackRule),
    &ZONED_DATA_RULE,
]);

static FILE_STATS_PLAN_RULES: PlanRuleSet = PlanRuleSet::new(&[
    &EVAL_IDENTITY_RULE,
    &PlanReduceRuleAdapter::new(EvalPackRule),
]);

static EXPRESSION_CONCAT_RULE: PlanParentReduceRuleAdapter<Concat, ExpressionConcatRule> =
    PlanParentReduceRuleAdapter::new(ExpressionConcatRule);
static EXPRESSION_TAKE_RULE: PlanParentReduceRuleAdapter<Take, ExpressionTakeRule> =
    PlanParentReduceRuleAdapter::new(ExpressionTakeRule);
static EXPRESSION_PACK_RULE: PlanParentReduceRuleAdapter<Pack, ExpressionPackRule> =
    PlanParentReduceRuleAdapter::new(ExpressionPackRule);
static EXPRESSION_ZONED_RULE: PlanParentReduceRuleAdapter<Zoned, ExpressionZonedRule> =
    PlanParentReduceRuleAdapter::new(ExpressionZonedRule);

static PARENT_RULES: PlanParentRuleSet = PlanParentRuleSet::new(&[
    &PlanParentReduceRuleAdapter::new(EvalEvalRule),
    &EXPRESSION_CONCAT_RULE,
    &EXPRESSION_TAKE_RULE,
    &EXPRESSION_PACK_RULE,
    &EXPRESSION_ZONED_RULE,
]);

static NON_ZONED_PARENT_RULES: PlanParentRuleSet = PlanParentRuleSet::new(&[
    &PlanParentReduceRuleAdapter::new(EvalEvalRule),
    &EXPRESSION_CONCAT_RULE,
    &EXPRESSION_TAKE_RULE,
    &EXPRESSION_PACK_RULE,
]);

/// Attempts a static rewrite for `plan` in `mode`.
pub(crate) fn reduce_plan(
    plan: &PlanRef,
    mode: OptimizeMode,
    session: &VortexSession,
) -> VortexResult<Option<PlanRef>> {
    let rules = match mode {
        OptimizeMode::Scan | OptimizeMode::FilePruning => &PLAN_RULES,
        OptimizeMode::FileStats => &FILE_STATS_PLAN_RULES,
    };
    match rules.evaluate(plan, session)? {
        Some(plan) => Ok(Some(plan)),
        None => plan.reduce_with_mode(mode, session),
    }
}

/// Attempts a static rewrite for `parent` and `child`, its child in `slot`, in `mode`.
pub(crate) fn reduce_parent(
    child: &PlanRef,
    parent: &PlanRef,
    slot: usize,
    mode: OptimizeMode,
    session: &VortexSession,
) -> VortexResult<Option<PlanRef>> {
    let rules = match mode {
        OptimizeMode::Scan => &PARENT_RULES,
        OptimizeMode::FileStats => &NON_ZONED_PARENT_RULES,
        OptimizeMode::FilePruning => {
            if let Some(zoned) = child.as_opt::<Zoned>()
                && zoned.zone_len() < zoned.row_count()
            {
                &NON_ZONED_PARENT_RULES
            } else {
                &PARENT_RULES
            }
        }
    };
    match rules.evaluate(child, parent, slot, session)? {
        Some(plan) => Ok(Some(plan)),
        None => child.reduce_parent_with_mode(parent, slot, mode, session),
    }
}
