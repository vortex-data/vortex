// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzzer module for testing compressed encoding canonicalization.
//!
//! This module generates arbitrary instances of compressed encodings (DictArray, etc.),
//! then checks canonicalization against the original encoding's scalar lookups.

#![no_main]

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::constant::ArbitraryConstantArray;
use vortex_array::arrays::dict::ArbitraryDictArray;
use vortex_array::arrays::runend::ArbitraryRunEndArray;
use vortex_error::vortex_panic;
use vortex_fuzz::SESSION;
use vortex_fuzz::error::Backtrace;
use vortex_fuzz::error::VortexFuzzError;
use vortex_fuzz::error::VortexFuzzResult;

/// Which compressed encoding to generate.
#[derive(Debug, Clone, Copy)]
enum EncodingKind {
    Dict,
    Constant,
    RunEnd,
}

impl<'a> Arbitrary<'a> for EncodingKind {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        match u.int_in_range(0..=2)? {
            0 => Ok(EncodingKind::Dict),
            1 => Ok(EncodingKind::Constant),
            2 => Ok(EncodingKind::RunEnd),
            _ => unreachable!(),
        }
    }
}

/// Input for the compressed encoding canonicalization fuzzer.
#[derive(Debug)]
struct FuzzCompressRoundtrip {
    array: ArrayRef,
}

impl<'a> Arbitrary<'a> for FuzzCompressRoundtrip {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let kind: EncodingKind = u.arbitrary()?;

        let array = match kind {
            EncodingKind::Dict => ArbitraryDictArray::arbitrary(u)?.0.into_array(),
            EncodingKind::Constant => ArbitraryConstantArray::arbitrary(u)?.0.into_array(),
            EncodingKind::RunEnd => ArbitraryRunEndArray::arbitrary(u)?.0.into_array(),
        };

        Ok(FuzzCompressRoundtrip { array })
    }
}

/// Run the compressed encoding canonicalization fuzzer.
///
/// Returns:
/// - `Ok(true)` - keep in corpus
/// - `Ok(false)` - reject from corpus
/// - `Err(_)` - a bug was found
#[expect(clippy::result_large_err)]
fn run_compress_roundtrip(fuzz: FuzzCompressRoundtrip) -> VortexFuzzResult<bool> {
    let FuzzCompressRoundtrip { array } = fuzz;

    // Store original properties
    let original_len = array.len();
    let original_dtype = array.dtype().clone();

    let mut ctx = SESSION.create_execution_ctx();

    // Encoded point lookups use a different path from batch canonicalization.
    let expected = (0..original_len)
        .map(|idx| array.execute_scalar(idx, &mut ctx))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;

    // Try to canonicalize - this is the main thing we're testing
    let canonical = match array.clone().execute::<Canonical>(&mut ctx) {
        Ok(c) => c,
        Err(e) => {
            // Canonicalization failed - this is a bug
            return Err(VortexFuzzError::VortexError(e, Backtrace::capture()));
        }
    };

    let canonical_array: ArrayRef = canonical.into_array();

    // Verify dtype is preserved
    if &original_dtype != canonical_array.dtype() {
        return Err(VortexFuzzError::DTypeMismatch(
            array,
            canonical_array,
            0,
            Backtrace::capture(),
        ));
    }

    // Verify len is preserved
    if original_len != canonical_array.len() {
        return Err(VortexFuzzError::LengthMismatch(
            original_len,
            canonical_array.len(),
            array,
            canonical_array,
            0,
            Backtrace::capture(),
        ));
    }

    for (idx, expected_scalar) in expected.into_iter().enumerate() {
        let actual_scalar = canonical_array
            .execute_scalar(idx, &mut ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
        if expected_scalar != actual_scalar {
            return Err(VortexFuzzError::ArrayNotEqual(
                expected_scalar,
                actual_scalar,
                idx,
                array,
                canonical_array,
                0,
                Backtrace::capture(),
            ));
        }
    }

    Ok(true)
}

fuzz_target!(|fuzz: FuzzCompressRoundtrip| -> Corpus {
    match run_compress_roundtrip(fuzz) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => {
            vortex_panic!("{e}");
        }
    }
});
