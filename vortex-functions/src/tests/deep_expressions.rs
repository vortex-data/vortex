// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Walks over expression trees deeper than a worker thread's stack would allow if they recursed.

use std::thread;

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::gt;
use vortex_expr::lit;
use vortex_expr::root;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_expr::traversal::pre_order_visit_down;
use vortex_session::VortexSession;

use crate::case_when::CaseWhen;
use crate::expr::case_when;

const DEEP: usize = 100_000;

/// A left-nested chain `case_when(root > k, k, previous)`, `depth` levels deep, with no shared
/// subtrees so every walk is linear in the depth.
fn deep_case_when_chain(depth: usize) -> Expression {
    let mut expr = lit(0i32);
    for level in 1..=depth {
        let level = i32::try_from(level).vortex_expect("depth fits in i32");
        expr = case_when(gt(root(), lit(level)), lit(level), expr);
    }
    expr
}

/// Runs `f` on a thread with the 2 MiB stack of a Tokio worker.
fn run_on_small_stack(name: &'static str, f: impl FnOnce() -> VortexResult<()> + Send + 'static) {
    const STACK_SIZE: usize = 2 << 20;

    let worker = thread::Builder::new()
        .name(name.to_string())
        .stack_size(STACK_SIZE)
        .spawn(f)
        .vortex_expect("spawn");
    let Ok(result) = worker.join() else {
        panic!("{name}: a tree of depth {DEEP} exhausted a {STACK_SIZE} byte stack");
    };
    result.vortex_expect("the walk over a deep tree failed");
}

#[test]
fn deep_expression_binds_within_a_small_stack() {
    run_on_small_stack("bind", || {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let bound = deep_case_when_chain(DEEP).bind(&dtype)?;
        assert_eq!(bound.dtype(), &dtype);
        Ok(())
    });
}

#[test]
fn deep_expression_walks_within_a_small_stack() {
    run_on_small_stack("walk", || {
        let expr = deep_case_when_chain(DEEP);

        let mut literals = 0usize;
        pre_order_visit_down(&expr, |node| {
            literals += usize::from(node.is::<Literal>());
            Ok(TraversalOrder::Continue)
        })?;
        // One literal per level for the branch, one per condition, and the innermost one.
        assert_eq!(literals, 2 * DEEP + 1);

        let rewritten = expr.transform_down(|node| {
            Ok(if node.is::<Literal>() {
                Transformed::yes(lit(1i32))
            } else {
                Transformed::no(node)
            })
        })?;
        assert!(rewritten.changed);
        assert!(rewritten.value.contains::<CaseWhen>()?);
        Ok(())
    });
}

#[test]
fn deep_expression_applies_within_a_small_stack() {
    run_on_small_stack("apply", || {
        let expr = deep_case_when_chain(DEEP);
        let array = PrimitiveArray::from_iter([0i32, 1, 2]).into_array();
        let applied = array.apply(&expr)?;
        assert_eq!(applied.len(), 3);
        Ok(())
    });
}

#[test]
fn deep_and_chain_executes_within_a_small_stack() {
    run_on_small_stack("execute", || {
        let mut expr = root();
        for _ in 0..DEEP {
            expr = and(expr, root());
        }

        let array = BoolArray::from_iter([true, false, true]).into_array();
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let result = array.apply(&expr)?.execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);
        Ok(())
    });
}
