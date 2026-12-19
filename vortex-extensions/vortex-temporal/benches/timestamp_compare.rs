// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ExtensionArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Nullability;
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::test_harness::mark_optimized;
use vortex_buffer::Buffer;
use vortex_session::VortexSession;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<KernelSession>()
        .with::<MemorySession>();
    vortex_array::initialize(&session);
    vortex_temporal::initialize(&session);
    session
});

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

const LEN: u32 = 4_096;

fn bench_compare(bencher: Bencher, lhs: ArrayRef, constant: Scalar, op: CompareOperator) {
    let rhs = vortex_array::arrays::ConstantArray::new(constant, lhs.len()).into_array();
    mark_optimized(&lhs, &SESSION).unwrap();
    mark_optimized(&rhs, &SESSION).unwrap();

    bencher
        .counter(ItemsCount::new(lhs.len()))
        .with_inputs(|| (&lhs, &rhs, SESSION.create_execution_ctx()))
        .bench_refs(|input| {
            input
                .0
                .clone()
                .compare(input.1.clone(), op, CompareMode::TOTAL_ORDER)
                .unwrap()
                .execute::<Canonical>(&mut input.2)
                .unwrap()
        });
}

fn ints() -> Buffer<i64> {
    (0..LEN).map(|i| i64::from(i) * 3).collect()
}

fn needle() -> i64 {
    i64::from(LEN / 2) * 3 + 1
}

#[divan::bench]
fn timestamp_gte(bencher: Bencher) {
    let dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased();
    let array = ExtensionArray::new(dtype.clone(), ints().into_array()).into_array();
    let constant = Scalar::extension_ref(dtype, needle().into());
    bench_compare(bencher, array, constant, CompareOperator::Gte);
}
