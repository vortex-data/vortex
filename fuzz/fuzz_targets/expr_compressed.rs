// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Checks that expressions evaluate to the same values on regular and compressed arrays.
//!
//! Synthesizes a well-typed expression over an arbitrary canonical array and evaluates it on that
//! array and on a BtrBlocks-compressed copy of it, which runs each function's encoding-specific
//! kernels on the same values. Both results must have the expression's declared dtype and equal
//! values. Runtime errors are not checked: an input whose evaluation errors on either side is
//! skipped.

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
use vortex_expr::arbitrary::random_scalar_dtype;
use vortex_fuzz::SESSION;
use vortex_fuzz::expr::synthesizer;
use vortex_fuzz::file::has_duplicate_field_names;

#[derive(Debug)]
struct CompressedInput {
    array: ArrayRef,
    expr: Expression,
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
        // Mostly target the dtype of a scope path, which expressions can build from the input.
        let target: DType = match u.int_in_range(0..=5)? {
            0 => u.arbitrary()?,
            1 => random_scalar_dtype(u)?,
            _ => u.choose(synthesizer.paths())?.1.clone(),
        };
        let expr = synthesizer.synthesize(u, &target)?;
        Ok(Self {
            array,
            expr,
            scheme_mask: u.arbitrary()?,
        })
    }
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
        expr,
        scheme_mask,
    } = input;
    if has_duplicate_field_names(array.dtype()) {
        return Corpus::Reject;
    }
    let dtype = expr
        .return_dtype(array.dtype())
        .vortex_expect("synthesized expressions type check");

    let mut ctx = SESSION.create_execution_ctx();
    let compressed = compress(&array, scheme_mask, &mut ctx);
    let (Ok(regular), Ok(from_compressed)) =
        (evaluate(array, &expr), evaluate(compressed.clone(), &expr))
    else {
        return Corpus::Keep;
    };

    assert_eq!(regular.dtype(), &dtype, "dtype of {expr} on regular input");
    assert_eq!(
        from_compressed.dtype(),
        &dtype,
        "dtype of {expr} on compressed input {compressed}"
    );
    assert_arrays_eq!(from_compressed, regular, &mut ctx);
    Corpus::Keep
});
