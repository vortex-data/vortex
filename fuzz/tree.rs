// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Code to generate a BoundExpression tree. We take entropy as input, generate
//! a deterministic hash chain from it, and build the tree top-bottom.
//! On every step we decide whether we want to extend the tree or make a leaf.
//! In both cases, we supply a list of candidate dtypes and pick an expression
//! from Registry which works with these dtypes.

use std::cell::RefCell;
use std::rc::Rc;

use arbitrary::Error::IncorrectFormat;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use itertools::Itertools;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use rand::seq::IndexedRandom;
use vortex::expr as vx;
use vortex::expr::BoundExpression;
use vortex_array::ArrayRef;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_error::VortexExpect;
use vortex_expr::ArrayExprExt;

use crate::SESSION;
use crate::registry::Call;
use crate::registry::REGISTRY;
use crate::registry::TYPE_DEPTH;
use crate::registry::Weight;
use crate::registry::function;
use crate::registry::hole;

pub(crate) const MAX_DEPTH: usize = 6;
pub(crate) const SLOT_BYTES: usize = 4;
const BRANCHING: u64 = 4;
const TERMINAL: usize = 100;
const POOL: usize = 32;
const TARGETS: usize = 4;

type Entry = (Weight, Vec<Call>);

pub(crate) struct Table {
    goals: Vec<DType>,
    pool: Vec<DType>,
    synth: Vec<(DType, Entry)>,
    check: RefCell<Vec<(DType, Rc<Vec<Entry>>)>>,
}

impl Table {
    pub(crate) fn new(leaves: &[BoundExpression], u: &mut Unstructured<'_>) -> Self {
        let types = REGISTRY.types.iter();
        let drawn = types
            .filter_map(|(_, dtype, _)| dtype(u, TYPE_DEPTH).ok())
            .collect_vec();
        let leaves = leaves.iter().map(|leaf| leaf.dtype().clone()).collect_vec();
        let elements = leaves
            .iter()
            .filter_map(|leaf| leaf.as_list_element_opt())
            .map(|element| element.as_ref().clone())
            .collect_vec();
        let pool = drawn
            .into_iter()
            .chain(leaves)
            .chain(elements)
            .unique()
            .take(POOL)
            .collect_vec();

        let mut synth = Vec::new();
        for (weight, rule) in &REGISTRY.synths {
            let mut groups: Vec<(DType, Vec<Call>)> = Vec::new();
            for call in rule(&pool) {
                let Some(result) = supported(&call) else {
                    continue;
                };
                let result = result.as_nullable();
                match groups.iter_mut().find(|(dtype, _)| *dtype == result) {
                    Some((_, calls)) => calls.push(call),
                    None => groups.push((result, vec![call])),
                }
            }
            let entries = groups.into_iter();
            synth.extend(entries.map(|(result, calls)| (result, (*weight, calls))));
        }
        let results = synth.iter().map(|(result, _)| result.clone());
        let targets = (0..TARGETS).filter_map(|_| u.arbitrary::<DType>().ok());
        let goals = pool.iter().cloned().chain(results).chain(targets);
        Self {
            goals: goals.unique().collect_vec(),
            pool,
            synth,
            check: RefCell::new(Vec::new()),
        }
    }

    fn candidates(&self, goal: &DType) -> Rc<Vec<Entry>> {
        let cached = self.check.borrow();
        if let Some((_, entries)) = cached.iter().find(|(dtype, _)| dtype == goal) {
            return Rc::clone(entries);
        }
        drop(cached);

        let returns =
            |call: &Call| supported(call).is_some_and(|result| result.eq_ignore_nullability(goal));
        let checks = REGISTRY.checks.iter().map(|(weight, rule)| {
            let calls = rule(goal, &self.pool).into_iter().filter(returns);
            (*weight, calls.collect_vec())
        });
        let synths = self
            .synth
            .iter()
            .filter(|(result, _)| result.eq_ignore_nullability(goal))
            .map(|(_, entry)| entry.clone());
        let entries = checks.chain(synths).filter(|(_, calls)| !calls.is_empty());
        let entries = Rc::new(entries.collect_vec());
        self.check
            .borrow_mut()
            .push((goal.clone(), Rc::clone(&entries)));
        entries
    }
}

fn supported(call: &Call) -> Option<DType> {
    if !SESSION.kernels().supports(&call.function, &call.args) {
        return None;
    }
    let bound = call.function.clone().bind_options(&call.args).ok()?;
    bound.return_dtype(&call.args).ok()
}

fn bind(function: &ScalarFnRef, children: Vec<BoundExpression>) -> Option<BoundExpression> {
    let args = children.iter().map(|child| child.dtype().clone());
    if !SESSION.kernels().supports(function, &args.collect_vec()) {
        return None;
    }
    let bound = BoundExpression::try_new(function.clone(), children);
    Some(bound.vortex_expect("supported arguments must bind"))
}

pub(crate) fn leaves(scope: &DType) -> Vec<BoundExpression> {
    let mut leaves = vec![BoundExpression::new_root(scope.clone())];
    let mut index = 0;
    while index < leaves.len() && leaves.len() < 64 {
        let parent = leaves[index].clone();
        index += 1;
        let Some(fields) = parent.dtype().as_struct_fields_opt() else {
            continue;
        };
        leaves.extend(fields.names().iter().unique().filter_map(|name| {
            let get_item = function(vx::get_item(name.clone(), hole()));
            bind(&get_item, vec![parent.clone()])
        }));
    }
    leaves
}

pub(crate) fn build(mut node: Node<'_>, goal: &DType) -> AResult<BoundExpression> {
    let rules = node.table.candidates(goal);
    let total = rules.iter().map(|(weight, _)| weight).sum::<usize>();
    if node.depth > 0
        && node.below(total + TERMINAL) < total
        && let Ok((_, calls)) = rules.choose_weighted(&mut node.rng, |(weight, _)| *weight)
    {
        let call = node.pick(calls);
        let children = call.args.iter().map(|arg| node.arg(arg));
        if let Some(expr) = bind(&call.function, children.collect::<AResult<_>>()?) {
            return Ok(expr);
        }
    }
    let matching = node
        .leaves
        .iter()
        .filter(|leaf| leaf.dtype().eq_ignore_nullability(goal))
        .collect_vec();
    if !matching.is_empty() && node.below(4) != 0 {
        return Ok(node.pick(&matching).clone());
    }
    if !matching.is_empty() && !node.data.is_empty() && node.coin() {
        let leaf = node.pick(&matching);
        let row = node.below(node.data.len());
        let mut ctx = SESSION.create_execution_ctx();
        let value = node.data.clone().apply_bound(leaf);
        if let Ok(value) = value.and_then(|values| values.execute_scalar(row, &mut ctx)) {
            return bind(&function(vx::lit(value)), vec![]).ok_or(IncorrectFormat);
        }
    }
    let literal = node.draw(|u| REGISTRY.value(u, goal))?;
    bind(&function(vx::lit(literal)), vec![]).ok_or(IncorrectFormat)
}

pub(crate) struct Node<'a> {
    table: &'a Table,
    leaves: &'a [BoundExpression],
    data: &'a ArrayRef,
    depth: usize,
    slots: &'a [u8],
    index: u64,
    children: u64,
    pub(crate) rng: Xoshiro256PlusPlus,
}

impl<'a> Node<'a> {
    pub(crate) fn new(
        table: &'a Table,
        leaves: &'a [BoundExpression],
        data: &'a ArrayRef,
        depth: usize,
        slots: &'a [u8],
        index: u64,
        seed: u64,
    ) -> Self {
        let seed = usize::try_from(index)
            .ok()
            .and_then(|index| slots.get(index.checked_mul(SLOT_BYTES)?..))
            .and_then(|rest| rest.first_chunk::<SLOT_BYTES>())
            .map_or(seed, |slot| {
                u64::from(u32::from_le_bytes(*slot)) | index << 32
            });
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        Self {
            table,
            leaves,
            data,
            depth,
            slots,
            index,
            children: 0,
            rng,
        }
    }

    pub(crate) fn child(&mut self) -> Self {
        self.children += 1;
        let index = self
            .index
            .saturating_mul(BRANCHING)
            .saturating_add(self.children);
        let depth = self.depth.saturating_sub(1);
        Self::new(
            self.table,
            self.leaves,
            self.data,
            depth,
            self.slots,
            index,
            self.rng.random(),
        )
    }

    pub(crate) fn below(&mut self, bound: usize) -> usize {
        self.rng.random_range(0..bound)
    }

    pub(crate) fn goal(&mut self) -> DType {
        let table = self.table;
        self.pick(&table.goals)
    }

    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }

    fn coin(&mut self) -> bool {
        self.below(2) == 0
    }

    fn draw<T>(
        &mut self,
        make: impl for<'b> FnOnce(&mut Unstructured<'b>) -> AResult<T>,
    ) -> AResult<T> {
        let mut bytes = [0u8; 256];
        self.rng.fill(&mut bytes);
        make(&mut Unstructured::new(&bytes))
    }

    fn arg(&mut self, goal: &DType) -> AResult<BoundExpression> {
        build(self.child(), goal)
    }
}
