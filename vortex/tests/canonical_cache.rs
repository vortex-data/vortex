// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Filter units over Vortex Compact data decode their shared column once.
//!
//! The conjuncts of one filter unit read the same column. Compact encodings such as Zstd and
//! Pco have no compute kernels, so every conjunct decodes the column to canonical. The scalar
//! functions of a unit execute their inputs iteratively, so the whole unit runs in one
//! `execute_until`, which executes a slot child shared by several parents once and reuses the
//! result for the others.

#![cfg(feature = "zstd")]
#![allow(clippy::tests_outside_test_module)]

use std::ops::BitAnd;

use rstest::rstest;
use vortex::VortexSessionDefault;
use vortex::array::AnyCanonical;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::test_harness::trace::TraceOptions;
use vortex::array::test_harness::trace::TraceResolution;
use vortex::array::test_harness::trace::trace_op_with;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::error::VortexResult;
use vortex::expr::ArrayExprExt;
use vortex::expr::Expression;
use vortex::expr::gt;
use vortex::expr::like;
use vortex::expr::lit;
use vortex::expr::lt;
use vortex::expr::not_like;
use vortex::expr::root;
use vortex::mask::Mask;
use vortex_session::VortexSession;

const ROWS: usize = 256 * 1024;

fn strings() -> ArrayRef {
    VarBinViewArray::from_iter_str((0..ROWS as u64).map(|i| {
        format!(
            "user-{}-{}",
            i.wrapping_mul(2_654_435_761) % 1_000_003,
            i % 13
        )
    }))
    .into_array()
}

fn integers() -> ArrayRef {
    PrimitiveArray::from_iter((0..ROWS as u64).map(|i| i.wrapping_mul(2_654_435_761) % 1_000_003))
        .into_array()
}

/// Conjuncts over one string column, as JOB's `mc.note LIKE … AND mc.note NOT LIKE …`.
fn string_conjuncts() -> [Expression; 2] {
    [like(root(), lit("user-1%")), not_like(root(), lit("%-12"))]
}

/// Conjuncts over one integer column that `find_between` does not merge.
fn integer_conjuncts() -> [Expression; 2] {
    [gt(root(), lit(1_000u64)), lt(root(), lit(900_000u64))]
}

fn compact(session: &VortexSession, array: &ArrayRef) -> VortexResult<ArrayRef> {
    BtrBlocksCompressorBuilder::from_session(session)
        .with_compact()
        .build()
        .compress(array, &mut session.create_execution_ctx())
}

/// Evaluates `filter` over `array` to a mask, as the flat reader evaluates a filter unit.
fn evaluate(session: &VortexSession, array: &ArrayRef, filter: &Expression) -> VortexResult<Mask> {
    let bound = filter.bind(array.dtype())?;
    array
        .clone()
        .apply_bound(&bound)?
        .fill_null(false)?
        .execute::<Mask>(&mut session.create_execution_ctx())
}

/// Runs `f` under a trace and counts how often it executed `encoding` and reused an executed
/// shared slot child instead of executing it again.
fn decodes<T>(
    encoding: &str,
    f: impl FnOnce() -> VortexResult<T>,
) -> VortexResult<(T, Executions)> {
    let traced = trace_op_with(
        TraceOptions {
            resolution: TraceResolution::Attempts,
        },
        f,
    )?;
    let trace = traced.trace.to_string();
    let executed = format!("execute encoding={encoding}");
    let executions = Executions {
        decodes: trace
            .lines()
            .filter(|line| line.trim_start().starts_with(&executed))
            .count(),
        reused: trace
            .lines()
            .filter(|line| line.contains("ExecuteSlotCached"))
            .count(),
    };
    Ok((traced.output, executions))
}

/// How often a traced operation executed an encoding, and reused a shared slot child's result.
#[derive(Debug)]
struct Executions {
    decodes: usize,
    reused: usize,
}

#[rstest]
#[case::compact_strings(strings(), string_conjuncts())]
#[case::compact_integers(integers(), integer_conjuncts())]
fn filter_unit_decodes_compact_column_once(
    #[case] array: ArrayRef,
    #[case] conjuncts: [Expression; 2],
) -> VortexResult<()> {
    let session = VortexSession::default();
    let compressed = compact(&session, &array)?;
    assert!(
        !compressed.is::<AnyCanonical>(),
        "the compact compressor left the column canonical"
    );
    let encoding = compressed.encoding_id().to_string();
    let unit = vortex::expr::and_collect(conjuncts.iter().cloned()).expect("two conjuncts");

    // One unit, executed once: the second conjunct reuses the first one's decode.
    let (actual, unit) = decodes(&encoding, || evaluate(&session, &compressed, &unit))?;
    assert_eq!(unit.decodes, 1, "{unit:?}");
    assert!(unit.reused > 0, "{unit:?}");

    // Conjuncts executed one by one share nothing, so each decodes the column.
    let (separate, separate_executions) = decodes(&encoding, || {
        conjuncts
            .iter()
            .map(|conjunct| evaluate(&session, &compressed, conjunct))
            .collect::<VortexResult<Vec<_>>>()
    })?;
    assert_eq!(separate_executions.decodes, 2, "{separate_executions:?}");
    let expected = separate
        .into_iter()
        .reduce(|lhs, rhs| lhs.bitand(&rhs))
        .expect("two conjuncts");
    assert_eq!(actual, expected);

    Ok(())
}

/// Evaluates `filter` over the rows of `array` that `mask` keeps, as the flat reader does when
/// the incoming mask is sparse.
fn evaluate_sparse(
    session: &VortexSession,
    array: &ArrayRef,
    filter: &Expression,
    mask: &Mask,
) -> VortexResult<Mask> {
    let bound = filter.bind(array.dtype())?;
    array
        .clone()
        .apply_bound(&bound)?
        .filter(mask.clone())?
        .fill_null(false)?
        .execute::<Mask>(&mut session.create_execution_ctx())
}

#[rstest]
#[case::compact_strings(strings(), string_conjuncts())]
#[case::compact_integers(integers(), integer_conjuncts())]
fn sparse_filter_unit_decodes_compact_column_once(
    #[case] array: ArrayRef,
    #[case] conjuncts: [Expression; 2],
) -> VortexResult<()> {
    let session = VortexSession::default();
    let compressed = compact(&session, &array)?;
    let unit = vortex::expr::and_collect(conjuncts.iter().cloned()).expect("two conjuncts");
    let mask = Mask::from_indices(ROWS, (0..ROWS).step_by(10));

    let encoding = compressed.encoding_id().to_string();
    let (actual, executions) = decodes(&encoding, || {
        evaluate_sparse(&session, &compressed, &unit, &mask)
    })?;
    assert_eq!(executions.decodes, 1, "{executions:?}");
    let expected = evaluate_sparse(&session, &array, &unit, &mask)?;
    assert_eq!(actual, expected);
    Ok(())
}
