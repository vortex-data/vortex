// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks that expressions evaluate to the same values on regular and compressed arrays.
//!
//! Synthesizes well-typed expressions over an arbitrary canonical array and evaluates each on that
//! array and on a BtrBlocks-compressed copy of it, which runs each function's encoding-specific
//! kernels on the same values. Both results must have the expression's declared dtype and equal
//! values. Runtime errors are not checked: an expression whose evaluation errors on either side is
//! skipped. Each input compresses its array once and checks many expressions against it, since
//! compression costs more than evaluation.

#![no_main]

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex::expr::Expression;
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
use vortex_expr::ArrayExprExt;
use vortex_expr::arbitrary::Synthesizer;
use vortex_expr::arbitrary::random_scalar_dtype;
use vortex_fuzz::SESSION;
use vortex_fuzz::expr::synthesizer;
use vortex_fuzz::file::has_duplicate_field_names;

/// Most expressions checked against one compressed array.
const MAX_EXPRS: usize = 32;

#[derive(Debug)]
struct CompressedInput {
    array: ArrayRef,
    exprs: Vec<Expression>,
    /// Bit `i % 32` excludes the session's `i`th compression scheme from the compressed copy.
    scheme_mask: u32,
}

impl<'a> Arbitrary<'a> for CompressedInput {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let array = ArbitraryArray::arbitrary_with_config(
            u,
            &ArbitraryArrayConfig {
                dtype: None,
                len: 0..=1024,
            },
        )?
        .0;
        // Runtime errors are skipped, so functions that can error are synthesized too.
        let synthesizer = synthesizer(array.dtype()).with_fallible();
        let scheme_mask = u.arbitrary()?;
        let mut exprs = vec![synthesize(&synthesizer, u)?];
        while exprs.len() < MAX_EXPRS && !u.is_empty() {
            exprs.push(synthesize(&synthesizer, u)?);
        }
        Ok(Self {
            array,
            exprs,
            scheme_mask,
        })
    }
}

/// Synthesizes an expression, mostly of the dtype of a scope path, which expressions can build
/// from the input.
fn synthesize(
    synthesizer: &Synthesizer,
    u: &mut Unstructured<'_>,
) -> arbitrary::Result<Expression> {
    let target: DType = match u.int_in_range(0..=5)? {
        0 => u.arbitrary()?,
        1 => random_scalar_dtype(u)?,
        _ => u.choose(synthesizer.paths())?.1.clone(),
    };
    synthesizer.synthesize(u, &target)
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

/// Applies `expr` to `array` and executes the result to a canonical array.
fn evaluate(array: ArrayRef, expr: &Expression) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    Ok(array
        .apply(expr)?
        .execute::<Canonical>(&mut ctx)?
        .into_array())
}

fuzz_target!(|input: CompressedInput| -> Corpus {
    let CompressedInput {
        array,
        exprs,
        scheme_mask,
    } = input;
    if has_duplicate_field_names(array.dtype()) {
        return Corpus::Reject;
    }
    let mut ctx = SESSION.create_execution_ctx();
    let compressed = compress(&array, scheme_mask, &mut ctx);

    for expr in &exprs {
        let dtype = expr
            .return_dtype(array.dtype())
            .vortex_expect("synthesized expressions type check");
        let (Ok(regular), Ok(from_compressed)) = (
            evaluate(array.clone(), expr),
            evaluate(compressed.clone(), expr),
        ) else {
            continue;
        };
        assert_eq!(regular.dtype(), &dtype, "dtype of {expr} on regular input");
        assert_eq!(
            from_compressed.dtype(),
            &dtype,
            "dtype of {expr} on compressed input {compressed}"
        );
        assert_arrays_eq!(from_compressed, regular, &mut ctx);
    }
    Corpus::Keep
});
