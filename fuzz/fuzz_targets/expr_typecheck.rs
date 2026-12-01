// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks expression type inference against binding, optimization, serialization and execution.
//!
//! Synthesizes a well-typed expression of a target dtype over an arbitrary array, then asserts
//! that every stage agrees on that dtype, and that the expression evaluates to the same values
//! when optimized, on a compressed copy of the array, and on a slice of it. A compressed copy runs
//! each function's encoding-specific kernels on the same values, so it checks those kernels
//! against the canonical ones.

#![no_main]

use std::ops::Range;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex::expr::Expression;
use vortex::expr::proto::ExprSerializeProtoExt;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CompressionSessionExt;
use vortex_btrblocks::SchemeExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_expr::ArrayExprExt;
use vortex_expr::arbitrary::random_scalar_dtype;
use vortex_fuzz::SESSION;
use vortex_fuzz::expr::synthesizer;
use vortex_fuzz::file::has_duplicate_field_names;

#[derive(Debug)]
struct TypecheckInput {
    array: ArrayRef,
    target: DType,
    expr: Expression,
    /// Whether the expression may use functions that legitimately error at runtime.
    fallible: bool,
    /// Bit `i % 32` excludes the session's `i`th compression scheme from the compressed copy.
    scheme_mask: u32,
    /// The rows of the sliced copy.
    slice: Range<usize>,
}

impl<'a> Arbitrary<'a> for TypecheckInput {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let fallible = u.arbitrary()?;
        let array = ArbitraryArray::arbitrary_with_config(
            u,
            &ArbitraryArrayConfig {
                dtype: None,
                len: 0..=1024,
            },
        )?
        .0;
        let mut synthesizer = synthesizer(array.dtype());
        if fallible {
            synthesizer = synthesizer.with_fallible();
        }
        // Mostly target the dtype of a scope path, which expressions can build from the input.
        let target = match u.int_in_range(0..=5)? {
            0 => u.arbitrary()?,
            1 => random_scalar_dtype(u)?,
            _ => u.choose(synthesizer.paths())?.1.clone(),
        };
        let expr = synthesizer.synthesize(u, &target)?;
        let scheme_mask = u.arbitrary()?;
        let start = u.int_in_range(0..=array.len())?;
        let end = u.int_in_range(start..=array.len())?;
        Ok(Self {
            array,
            target,
            expr,
            fallible,
            scheme_mask,
            slice: start..end,
        })
    }
}

/// Whether every scalar function in `expr` has a wire form.
fn is_serializable(expr: &Expression) -> bool {
    let own = match expr {
        Expression::Scalar { scalar_fn, .. } => {
            matches!(scalar_fn.options().serialize(), Ok(Some(_)))
        }
        _ => true,
    };
    own && expr.children().iter().all(is_serializable)
}

/// Compresses `array` with BtrBlocks, excluding the schemes that `scheme_mask` selects.
fn compress(array: &ArrayRef, scheme_mask: u32, ctx: &mut ExecutionCtx) -> ArrayRef {
    let excluded = SESSION
        .compression()
        .schemes()
        .iter()
        .enumerate()
        .filter(|(index, _)| scheme_mask >> (index % 32) & 1 != 0)
        .map(|(_, scheme)| scheme.id())
        .collect::<Vec<_>>();
    BtrBlocksCompressorBuilder::from_session(&SESSION)
        .exclude_schemes(excluded)
        .build()
        .compress(array, ctx)
        .vortex_expect("compress")
}

fn execute(array: VortexResult<ArrayRef>) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    Ok(array?.execute::<Canonical>(&mut ctx)?.into_array())
}

fuzz_target!(|input: TypecheckInput| -> Corpus {
    let TypecheckInput {
        array,
        target,
        expr,
        fallible,
        scheme_mask,
        slice,
    } = input;
    let scope = array.dtype();
    if has_duplicate_field_names(scope) {
        return Corpus::Reject;
    }

    // Type inference, binding and optimization agree on the synthesized dtype.
    let inferred = expr.return_dtype(scope).vortex_expect("return_dtype");
    assert_eq!(inferred, target, "return_dtype of {expr}");
    let bound = expr.bind(scope).vortex_expect("bind");
    assert_eq!(bound.dtype(), &target, "bound dtype of {expr}");
    let optimized = bound.optimize().vortex_expect("optimize");
    assert_eq!(
        optimized.dtype(),
        &target,
        "optimize changed dtype of {expr}"
    );
    let optimized = bound
        .optimize_recursive()
        .vortex_expect("optimize_recursive");
    assert_eq!(
        optimized.dtype(),
        &target,
        "optimize_recursive changed dtype of {expr} to {optimized}"
    );

    // Serialization round trips the expression, unless one of its functions has no wire form.
    if is_serializable(&expr) {
        let proto = expr.serialize_proto().vortex_expect("serialize_proto");
        let decoded = Expression::from_proto(&proto, &SESSION).vortex_expect("from_proto");
        assert_eq!(decoded, expr, "proto round trip");
    }

    // Execution produces the inferred dtype, and optimization preserves values.
    let baseline = match execute(array.clone().apply(&expr)) {
        Ok(baseline) => baseline,
        Err(_) if fallible => return Corpus::Keep,
        Err(err) => vortex_panic!("infallible {expr} failed: {err}"),
    };
    assert_eq!(baseline.dtype(), &target, "executed dtype of {expr}");
    assert_eq!(baseline.len(), array.len(), "executed len of {expr}");
    let from_optimized = execute(array.clone().apply_bound(&optimized))
        .unwrap_or_else(|err| vortex_panic!("optimized {optimized} failed: {err}"));
    let mut ctx = SESSION.create_execution_ctx();
    assert_arrays_eq!(from_optimized, baseline, &mut ctx);

    // Encoded input runs each function's encoding-specific kernels on the same values.
    let compressed = compress(&array, scheme_mask, &mut ctx);
    let from_compressed = execute(compressed.clone().apply(&expr)).unwrap_or_else(|err| {
        vortex_panic!("{expr} failed on compressed input {compressed}: {err}")
    });
    assert_arrays_eq!(from_compressed, baseline, &mut ctx);

    // A slice evaluates to the same slice of the result.
    let sliced = array.slice(slice.clone()).vortex_expect("slice input");
    let from_sliced = execute(sliced.apply(&expr))
        .unwrap_or_else(|err| vortex_panic!("{expr} failed on rows {slice:?}: {err}"));
    let expected = baseline.slice(slice).vortex_expect("slice result");
    assert_arrays_eq!(from_sliced, expected, &mut ctx);

    Corpus::Keep
});
