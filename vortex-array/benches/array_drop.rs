// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The cost of dropping array trees of different shapes.
//!
//! Only the drop is timed: each tree is built in the setup of its sample.

#![expect(clippy::unwrap_used)]

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

/// Rows per leaf. Small, so the drop of the tree and not the free of the buffers dominates.
const LEN: usize = 16;

fn primitive_column() -> ArrayRef {
    PrimitiveArray::from_iter(0..i32::try_from(LEN).unwrap()).into_array()
}

/// `not((column + 1) > 5)`: a lazy predicate a few levels deep, as a scan builds per column.
fn lazy_predicate() -> ArrayRef {
    let constant = |value: i32| ConstantArray::new(value, LEN).into_array();
    primitive_column()
        .numeric(constant(1), NumericOperator::Add)
        .unwrap()
        .compare(constant(5), CompareOperator::Gt, CompareMode::TOTAL_ORDER)
        .unwrap()
        .not()
        .unwrap()
}

/// A struct of `fields` lazy predicates.
fn lazy_struct(fields: usize) -> ArrayRef {
    let names: Vec<String> = (0..fields).map(|i| format!("f{i}")).collect();
    let columns: Vec<(&str, ArrayRef)> = names
        .iter()
        .map(|name| (name.as_str(), lazy_predicate()))
        .collect();
    StructArray::from_fields(&columns).unwrap().into_array()
}

/// A chain of `depth` nested `not` nodes over a boolean leaf.
fn not_chain(depth: usize) -> ArrayRef {
    let mut array = BoolArray::from_iter((0..LEN).map(|i| i % 2 == 0)).into_array();
    for _ in 0..depth {
        array = array.not().unwrap();
    }
    array
}

/// Fields of the lazy struct.
const FIELDS: usize = 64;

/// Depth of the deep chain, which drops mostly iteratively.
const DEEP_CHAIN_DEPTH: usize = 1000;

#[divan::bench]
fn drop_lazy_struct(bencher: Bencher) {
    bencher
        .with_inputs(|| lazy_struct(FIELDS))
        .bench_values(drop);
}

/// Kept shallow enough that a recursive drop fits the main thread's stack, so the benchmark also
/// runs against a recursive drop.
#[divan::bench]
fn drop_deep_chain(bencher: Bencher) {
    bencher
        .with_inputs(|| not_chain(DEEP_CHAIN_DEPTH))
        .bench_values(drop);
}
