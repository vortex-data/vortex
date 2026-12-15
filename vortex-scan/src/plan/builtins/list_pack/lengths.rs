// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Answering expressions over a list from its offsets and validity, without its elements.

use std::borrow::Cow;
use std::ops::Range;

use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::validity::Validity;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_expr::bound::not;
use vortex_functions::is_null::IsNull;
use vortex_functions::list_length::ListLength;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::ListPack;
use crate::execution::operator::Cx;
use crate::execution::operator::Input;
use crate::execution::operator::Operator;
use crate::execution::operator::Source;
use crate::execution::operator::SourceBlocked;
use crate::execution::operator::SourceReady;
use crate::execution::operator::Step;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::join_inlet;
use crate::plan::Eval;
use crate::plan::EvalPlan;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::pipeline::Chain;
use crate::plan::pipeline::Compiler;
use crate::plan::selection::selected_slice;

const OFFSETS: usize = 0;
const VALIDITY: usize = 1;

/// The lengths of a list's rows, from slots `[offsets, validity]`: `u64`, null where the list is.
#[derive(Clone, Debug)]
pub struct ListLengths;

/// A plan producing the lengths of a list's rows.
pub type ListLengthsPlan = Plan<ListLengths>;

fn lengths_dtype(nullability: Nullability) -> DType {
    DType::Primitive(PType::U64, nullability)
}

impl ListLengthsPlan {
    fn new(row_count: u64, offsets: PlanRef, validity: Option<PlanRef>) -> Self {
        let nullability = Nullability::from(validity.is_some());
        PlanParts {
            vtable: ListLengths,
            dtype: lengths_dtype(nullability),
            row_count,
            slots: [Some(offsets), validity].into_iter().collect(),
            data: (),
        }
        .into_typed()
    }
}

impl PlanVTable for ListLengths {
    type PlanData = ();
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.list_lengths");
        *ID
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        Some(EmptyMetadata)
    }

    fn with_slots(
        _plan: &Plan<Self>,
        slots: &PlanSlots,
        _data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("ListLengths", VALIDITY + 1)?;
        slots.required(OFFSETS)?;
        Ok(())
    }

    fn slot_name(_plan: &Plan<Self>, slot: usize) -> Cow<'_, str> {
        match slot {
            OFFSETS => Cow::Borrowed("offsets"),
            VALIDITY => Cow::Borrowed("validity"),
            _ => Cow::Owned(format!("slot[{slot}]")),
        }
    }

    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        let Some((span, mask)) = selected_slice(mask, 0..mask.len()) else {
            return Ok(None);
        };
        let rows = rows.start + span.start as u64..rows.start + span.end as u64;
        let offsets = plan.slot_required(OFFSETS)?;
        let Some(offsets_chain) = compiler.compile(
            &offsets,
            rows.start..rows.end + 1,
            &Mask::new_true(mask.len() + 1),
        )?
        else {
            vortex_bail!("ListLengths offsets compiled to nothing");
        };
        let mut chains = vec![offsets_chain];
        let validity = plan.slot(VALIDITY)?;
        if let Some(validity) = &validity {
            let Some(chain) = compiler.compile(validity, rows, &mask)? else {
                vortex_bail!("ListLengths validity compiled to nothing");
            };
            chains.push(chain);
        }
        let source = LengthsSource {
            offsets_dtype: offsets.dtype().clone(),
            nullable: validity.is_some(),
            mask,
            done: false,
        };
        Ok(Some(compiler.join_with(chains, |_| UNBOUNDED, source)))
    }
}

struct LengthsSource {
    offsets_dtype: DType,
    nullable: bool,
    mask: Mask,
    done: bool,
}

impl Source for LengthsSource {
    fn ready(&mut self, cx: &mut Cx<'_>) -> VortexResult<SourceReady> {
        for index in 0..1 + usize::from(self.nullable) {
            if !cx.inlet(index).closed() {
                return Ok(SourceReady::Blocked(SourceBlocked::Inlet(index)));
            }
        }
        Ok(SourceReady::Ready)
    }
}

impl Operator for LengthsSource {
    fn compute(&mut self, _input: Input, cx: &mut Cx<'_>) -> VortexResult<Step> {
        if self.done {
            return Ok(Step::End);
        }
        self.done = true;
        let stored = join_inlet(cx, OFFSETS, &self.offsets_dtype)?
            .cast(lengths_dtype(Nullability::NonNullable))?
            .execute::<PrimitiveArray>(cx.exec())?;
        vortex_ensure_eq!(stored.len(), self.mask.len() + 1);
        let stored = stored.as_slice::<u64>();
        let mut lengths = BufferMut::<u64>::with_capacity(self.mask.true_count());
        let mut add = |start: usize, end: usize| {
            lengths.extend(
                stored[start..=end]
                    .windows(2)
                    .map(|pair| pair[1] - pair[0]),
            );
        };
        match self.mask.slices() {
            AllOr::All => add(0, self.mask.len()),
            AllOr::None => {}
            AllOr::Some(slices) => {
                for &(start, end) in slices {
                    add(start, end);
                }
            }
        }
        let validity = if self.nullable {
            Validity::Array(join_inlet(
                cx,
                VALIDITY,
                &DType::Bool(Nullability::NonNullable),
            )?)
        } else {
            Validity::NonNullable
        };
        Ok(Step::Final(
            PrimitiveArray::new(lengths.freeze(), validity).into_array(),
        ))
    }
}

/// The list children an expression over a list needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Needs {
    /// `is_null` and `is_not_null` of the list.
    Validity,
    /// `list_length` of the list.
    Lengths,
    /// The list itself.
    Elements,
}

fn is_fn_of_root<F: 'static>(expr: &BoundExpression) -> bool
where
    BoundExpression: IsFn<F>,
{
    expr.is_fn() && expr.children().len() == 1 && expr.children()[0].is_root()
}

/// Whether an expression's root node is the scalar function `F`.
trait IsFn<F> {
    fn is_fn(&self) -> bool;
}

impl IsFn<IsNull> for BoundExpression {
    fn is_fn(&self) -> bool {
        self.as_scalar().is_some_and(|f| f.is::<IsNull>())
    }
}

impl IsFn<IsNotNull> for BoundExpression {
    fn is_fn(&self) -> bool {
        self.as_scalar().is_some_and(|f| f.is::<IsNotNull>())
    }
}

impl IsFn<ListLength> for BoundExpression {
    fn is_fn(&self) -> bool {
        self.as_scalar().is_some_and(|f| f.is::<ListLength>())
    }
}

fn needs(expr: &BoundExpression) -> Needs {
    if is_fn_of_root::<IsNull>(expr) || is_fn_of_root::<IsNotNull>(expr) {
        return Needs::Validity;
    }
    if is_fn_of_root::<ListLength>(expr) {
        return Needs::Lengths;
    }
    if expr.is_root() {
        return Needs::Elements;
    }
    expr.children()
        .iter()
        .map(needs)
        .max()
        .unwrap_or(Needs::Validity)
}

/// `expr` over the list's validity, true where the list is valid.
fn over_validity(expr: &BoundExpression) -> VortexResult<BoundExpression> {
    let root = || BoundExpression::new_root(DType::Bool(Nullability::NonNullable));
    if is_fn_of_root::<IsNotNull>(expr) {
        return Ok(root());
    }
    if is_fn_of_root::<IsNull>(expr) {
        return Ok(not(root()));
    }
    let children = expr
        .children()
        .iter()
        .map(over_validity)
        .collect::<VortexResult<Vec<_>>>()?;
    expr.clone().with_children(children)
}

/// `expr` over the list's lengths, which are null where the list is.
fn over_lengths(expr: &BoundExpression, lengths: &DType) -> VortexResult<BoundExpression> {
    if is_fn_of_root::<ListLength>(expr) || expr.is_root() {
        return Ok(BoundExpression::new_root(lengths.clone()));
    }
    let children = expr
        .children()
        .iter()
        .map(|child| over_lengths(child, lengths))
        .collect::<VortexResult<Vec<_>>>()?;
    expr.clone().with_children(children)
}

/// Evaluates an expression that reads only a list's validity or lengths over those, so its
/// elements are never read.
#[derive(Debug)]
pub(crate) struct ExpressionListPackRule;

impl PlanParentReduceRule<ListPack> for ExpressionListPackRule {
    type Parent = Eval;

    fn reduce_parent(
        &self,
        child: &Plan<ListPack>,
        parent: &Plan<Eval>,
        _child_idx: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        let expression = parent.expression();
        let validity = child.validity()?;
        Ok(match needs(expression) {
            Needs::Elements => None,
            Needs::Validity => match validity {
                Some(validity) => {
                    Some(EvalPlan::try_new(over_validity(expression)?, validity)?.into_plan())
                }
                // Left to the list: a non-nullable list has no child that says so.
                None => None,
            },
            Needs::Lengths => {
                let lengths =
                    ListLengthsPlan::new(child.row_count(), child.offsets()?, validity).into_plan();
                let expression = over_lengths(expression, lengths.dtype())?;
                Some(EvalPlan::try_new(expression, lengths)?.into_plan())
            }
        })
    }
}
