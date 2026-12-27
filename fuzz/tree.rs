// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Generate BoundExpressions bottom-up. Start from leaves of input array.
//! On every step pick a rule from Registry, ask it for calls over dtypes we
//! have, pick one call and bind it to existing expressions or literals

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
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_error::VortexExpect;
use vortex_expr::ArrayExprExt;

use crate::SESSION;
use crate::registry::REGISTRY;
use crate::registry::TYPE_DEPTH;
use crate::registry::function;
use crate::registry::hole;

pub(crate) const SLOT_BYTES: usize = 4;
const MAX_LEAVES: usize = 64;
const MAX_RULES: u64 = 16;
const MAX_RULE_ATTEMPTS: usize = 16;
/// How many distinct dtypes we generate per Array
const ARRAY_DISTINCT_DTYPE_LIMIT: usize = 32;
const LITERAL_DTYPES: usize = 4;

pub(crate) fn grow(data: &ArrayRef, slots: &[u8], seed: u64) -> Vec<BoundExpression> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let leaves = leaves(data.dtype());
    let literals = (0..LITERAL_DTYPES).filter_map(|_| {
        let bytes: [u8; 64] = rng.random();
        let u = &mut Unstructured::new(&bytes);
        REGISTRY.dtype(u, TYPE_DEPTH).ok()
    });
    let fixed = leaves.iter().flat_map(|leaf| inner(leaf.dtype()));
    let fixed = literals.chain(fixed).collect_vec();

    let mut expressions = leaves.clone();
    let start = rng.random_range(0..expressions.len());
    expressions.swap(start, leaves.len() - 1);
    let mut slots = slots.as_chunks::<SLOT_BYTES>().0.iter();
    for step in 0..rng.random_range(1..=MAX_RULES) {
        if let Some(slot) = slots.next() {
            let seed = u64::from(u32::from_le_bytes(*slot)) | step << 32;
            rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        let built = expressions.iter().rev().map(|built| built.dtype().clone());
        let pool = built.chain(fixed.iter().cloned()).unique();
        let pool = pool.take(ARRAY_DISTINCT_DTYPE_LIMIT).collect_vec();
        if let Some(expr) = grow_step(&leaves, &expressions, &pool, data, &mut rng) {
            expressions.push(expr);
        }
    }
    expressions.split_off(leaves.len())
}

fn grow_step(
    leaves: &[BoundExpression],
    expressions: &[BoundExpression],
    pool: &[DType],
    data: &ArrayRef,
    rng: &mut Xoshiro256PlusPlus,
) -> Option<BoundExpression> {
    let current = expressions[expressions.len() - 1].clone();
    for _ in 0..MAX_RULE_ATTEMPTS {
        let Ok((_, rule)) = REGISTRY.rules.choose_weighted(rng, |(weight, _)| *weight) else {
            return None;
        };
        let calls = rule(pool)
            .into_iter()
            .filter(|call| {
                call.matching_arg_indices(current.dtype()).next().is_some()
                    && SESSION.kernels().supports(&call.function, &call.args)
            })
            .collect_vec();
        let Some(call) = calls.choose(rng) else {
            continue;
        };
        let indices = call.matching_arg_indices(current.dtype()).collect_vec();
        let current_index = indices.choose(rng).copied();
        let literal_indices = call.function.signature().literal_indices();
        let children = call.args.iter().enumerate().map(|(index, arg)| {
            if Some(index) == current_index {
                return Some(current.clone());
            }
            if literal_indices.contains(&index) {
                return literal(leaves, data, rng, arg);
            }

            let allow_same = rng.random_range(0..20) == 0;
            let same = |built: &&BoundExpression| {
                built.dtype().eq_ignore_nullability(arg) && (**built != current || allow_same)
            };

            let matching = expressions.iter().filter(same).collect_vec();
            let Some(candidate) = matching.choose(rng) else {
                return literal(leaves, data, rng, arg);
            };
            if rng.random_range(0..4) == 0 {
                return literal(leaves, data, rng, arg);
            }
            Some((*candidate).clone())
        });
        let Some(children) = children.collect::<Option<Vec<_>>>() else {
            continue;
        };
        if let Some(expr) = bind(&call.function, children) {
            return Some(expr);
        }
    }
    None
}

fn literal(
    leaves: &[BoundExpression],
    data: &ArrayRef,
    rng: &mut Xoshiro256PlusPlus,
    dtype: &DType,
) -> Option<BoundExpression> {
    let bytes: [u8; 256] = rng.random();
    let sample = |u: &mut Unstructured<'_>, dtype: &DType| sample(leaves, data, u, dtype);
    let value = REGISTRY.value(&mut Unstructured::new(&bytes), dtype, &sample);
    bind(&function(vx::lit(value.ok()?)), vec![])
}

fn bind(function: &ScalarFnRef, children: Vec<BoundExpression>) -> Option<BoundExpression> {
    let args = children.iter().map(|child| child.dtype().clone());
    if !SESSION.kernels().supports(function, &args.collect_vec()) {
        return None;
    }
    let bound = BoundExpression::try_new(function.clone(), children);
    Some(bound.vortex_expect("supported arguments must bind"))
}

fn leaves(scope: &DType) -> Vec<BoundExpression> {
    let mut leaves = vec![BoundExpression::new_root(scope.clone())];
    let mut index = 0;
    while index < leaves.len() && leaves.len() < MAX_LEAVES {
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

fn sample(
    leaves: &[BoundExpression],
    data: &ArrayRef,
    u: &mut Unstructured<'_>,
    dtype: &DType,
) -> Option<Scalar> {
    let same = |other: &DType| other.eq_ignore_nullability(dtype);
    let holds =
        |leaf: &&BoundExpression| same(leaf.dtype()) || inner(leaf.dtype()).iter().any(same);
    let sources = leaves.iter().filter(holds).collect_vec();
    let leaf = *u.choose(&sources).ok()?;
    let row = u.choose_index(data.len()).ok()?;
    let mut ctx = SESSION.create_execution_ctx();
    let column = data.clone().apply_bound(leaf).ok()?;
    let scalar = column.execute_scalar(row, &mut ctx).ok()?;
    if same(leaf.dtype()) {
        return scalar.cast(dtype).ok();
    }
    let parts = parts(&scalar);
    let parts = parts.iter().filter(|part| same(part.dtype())).collect_vec();
    u.choose(&parts).ok()?.cast(dtype).ok()
}

/// If this is a nested dtype like List, its element dtypes
fn inner(dtype: &DType) -> Vec<DType> {
    match dtype {
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            vec![element.as_ref().clone()]
        }
        DType::Map(map, _) => vec![map.key_dtype(), map.value_dtype()],
        DType::Struct(fields, _) => fields.fields().collect(),
        _ => Vec::new(),
    }
}

fn parts(scalar: &Scalar) -> Vec<Scalar> {
    if let Some(list) = scalar.as_list_opt() {
        return list.elements().unwrap_or_default();
    }
    if let Some(map) = scalar.as_map_opt() {
        return map.keys().chain(map.values()).collect();
    }
    let fields = scalar.as_struct_opt();
    let fields = fields.as_ref().and_then(|fields| fields.fields_iter());
    fields.map_or_else(Vec::new, Iterator::collect)
}
