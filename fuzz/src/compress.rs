// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fuzzer module for testing compressed encoding canonicalization and BtrBlocks round-trips.
//!
//! Generates arbitrary standalone compressed encodings (`Dict`, `Constant`, `RunEnd`) as well as
//! `BtrBlocksCompressor` outputs (default, compact, and with random scheme exclusions), then
//! verifies `RecursiveCanonical`, `slice`, `take`, and `filter` equivalence against canonical
//! reference execution.

use std::ops::Range;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex_array::ArrayEq;
use vortex_array::ArrayRef;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::arrays::constant::ArbitraryConstantArray;
use vortex_array::arrays::dict::ArbitraryDictArray;
use vortex_array::arrays::runend::ArbitraryRunEndArray;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CompressionSessionExt;
use vortex_btrblocks::SchemeExt;
use vortex_buffer::BitBuffer;
use vortex_mask::Mask;

use crate::FUZZ_ARRAY_MAX_LEN;
use crate::SESSION;
use crate::error::Backtrace;
use crate::error::VortexFuzzError;
use crate::error::VortexFuzzResult;

/// Maximum number of take indices drawn per compress round-trip case.
const MAX_TAKE_INDICES: usize = 64;

/// Which compressed encoding strategy to generate.
#[derive(Debug, Clone, Copy)]
pub enum EncodingKind {
    Dict,
    Constant,
    RunEnd,
    BtrBlocksDefault,
    BtrBlocksCompact,
    BtrBlocksExcluded,
}

impl<'a> Arbitrary<'a> for EncodingKind {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        match u.int_in_range(0..=5)? {
            0 => Ok(EncodingKind::Dict),
            1 => Ok(EncodingKind::Constant),
            2 => Ok(EncodingKind::RunEnd),
            3 => Ok(EncodingKind::BtrBlocksDefault),
            4 => Ok(EncodingKind::BtrBlocksCompact),
            5 => Ok(EncodingKind::BtrBlocksExcluded),
            _ => unreachable!(),
        }
    }
}

/// Source array or pre-built encoded array for [`FuzzCompressRoundtrip`].
#[derive(Debug)]
pub enum CompressTarget {
    /// Standalone encoded array (`Dict`, `Constant`, `RunEnd`).
    Encoded(ArrayRef),
    /// Arbitrary canonical array to compress with `BtrBlocksCompressor`.
    BtrBlocks {
        source: ArrayRef,
        compact: bool,
        scheme_mask: u32,
    },
}

impl CompressTarget {
    fn len(&self) -> usize {
        match self {
            CompressTarget::Encoded(array) => array.len(),
            CompressTarget::BtrBlocks { source, .. } => source.len(),
        }
    }
}

/// Input for the compressed encoding canonicalization and BtrBlocks round-trip fuzzer.
#[derive(Debug)]
pub struct FuzzCompressRoundtrip {
    pub target: CompressTarget,
    pub slice_range: Range<usize>,
    pub take_indices: Vec<u32>,
    pub filter_mask: Mask,
}

impl<'a> Arbitrary<'a> for FuzzCompressRoundtrip {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let kind: EncodingKind = u.arbitrary()?;

        let target = match kind {
            EncodingKind::Dict => {
                CompressTarget::Encoded(ArbitraryDictArray::arbitrary(u)?.0.into_array())
            }
            EncodingKind::Constant => {
                CompressTarget::Encoded(ArbitraryConstantArray::arbitrary(u)?.0.into_array())
            }
            EncodingKind::RunEnd => {
                CompressTarget::Encoded(ArbitraryRunEndArray::arbitrary(u)?.0.into_array())
            }
            EncodingKind::BtrBlocksDefault => CompressTarget::BtrBlocks {
                source: arbitrary_btrblocks_input(u)?,
                compact: false,
                scheme_mask: 0,
            },
            EncodingKind::BtrBlocksCompact => CompressTarget::BtrBlocks {
                source: arbitrary_btrblocks_input(u)?,
                compact: true,
                scheme_mask: 0,
            },
            EncodingKind::BtrBlocksExcluded => {
                let scheme_mask: u32 = u.arbitrary()?;
                let compact: bool = u.arbitrary()?;
                CompressTarget::BtrBlocks {
                    source: arbitrary_btrblocks_input(u)?,
                    compact,
                    scheme_mask,
                }
            }
        };

        let len = target.len();
        let slice_start = u.int_in_range(0..=len)?;
        let slice_end = u.int_in_range(slice_start..=len)?;
        let slice_range = slice_start..slice_end;

        let take_indices = if len == 0 {
            Vec::new()
        } else {
            let take_len = u.int_in_range(0..=len.min(MAX_TAKE_INDICES))?;
            let max_idx = u32::try_from(len - 1).map_err(|_| arbitrary::Error::IncorrectFormat)?;
            (0..take_len)
                .map(|_| u.int_in_range(0..=max_idx))
                .collect::<arbitrary::Result<Vec<_>>>()?
        };

        let filter_mask = if len == 0 {
            Mask::new_true(0)
        } else {
            let pattern: u64 = u.arbitrary()?;
            let bits = BitBuffer::from_iter((0..len).map(|idx| (pattern >> (idx % 64)) & 1 != 0));
            Mask::from_buffer(bits)
        };

        Ok(FuzzCompressRoundtrip {
            target,
            slice_range,
            take_indices,
            filter_mask,
        })
    }
}

fn arbitrary_btrblocks_input(u: &mut Unstructured<'_>) -> arbitrary::Result<ArrayRef> {
    Ok(ArbitraryArray::arbitrary_with_config(
        u,
        &ArbitraryArrayConfig {
            dtype: None,
            len: 0..=FUZZ_ARRAY_MAX_LEN,
        },
    )?
    .0)
}

#[expect(clippy::result_large_err)]
fn assert_arrays_equivalent(
    expected: &ArrayRef,
    actual: &ArrayRef,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexFuzzResult<()> {
    if expected.dtype() != actual.dtype() {
        return Err(VortexFuzzError::DTypeMismatch(
            expected.clone(),
            actual.clone(),
            step,
            Backtrace::capture(),
        ));
    }

    if expected.len() != actual.len() {
        return Err(VortexFuzzError::LengthMismatch(
            expected.len(),
            actual.len(),
            expected.clone(),
            actual.clone(),
            step,
            Backtrace::capture(),
        ));
    }

    if actual.array_eq(expected, EqMode::Value) {
        return Ok(());
    }

    let equal = all_non_distinct(actual, expected, ctx)
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
    if equal {
        return Ok(());
    }

    for idx in 0..expected.len() {
        let expected_scalar = expected
            .execute_scalar(idx, ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
        let actual_scalar = actual
            .execute_scalar(idx, ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
        if expected_scalar != actual_scalar {
            return Err(VortexFuzzError::ArrayNotEqual(
                expected_scalar,
                actual_scalar,
                idx,
                expected.clone(),
                actual.clone(),
                step,
                Backtrace::capture(),
            ));
        }
    }

    Ok(())
}

/// Run the compressed encoding canonicalization and BtrBlocks round-trip fuzzer.
///
/// Returns:
/// - `Ok(true)` - keep in corpus
/// - `Ok(false)` - reject from corpus
/// - `Err(_)` - a bug was found
#[expect(clippy::result_large_err)]
pub fn run_compress_roundtrip(fuzz: FuzzCompressRoundtrip) -> VortexFuzzResult<bool> {
    let FuzzCompressRoundtrip {
        target,
        slice_range,
        take_indices,
        filter_mask,
    } = fuzz;

    let mut ctx = SESSION.create_execution_ctx();

    let (array, reference) = match target {
        CompressTarget::Encoded(array) => {
            // Encoded point lookups use a different path from batch canonicalization.
            let expected_scalars = (0..array.len())
                .map(|idx| array.execute_scalar(idx, &mut ctx))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;

            let canonical = array
                .clone()
                .execute::<RecursiveCanonical>(&mut ctx)
                .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
                .0
                .into_array();

            if array.dtype() != canonical.dtype() {
                return Err(VortexFuzzError::DTypeMismatch(
                    array,
                    canonical,
                    0,
                    Backtrace::capture(),
                ));
            }
            if array.len() != canonical.len() {
                return Err(VortexFuzzError::LengthMismatch(
                    array.len(),
                    canonical.len(),
                    array,
                    canonical,
                    0,
                    Backtrace::capture(),
                ));
            }
            for (idx, expected_scalar) in expected_scalars.into_iter().enumerate() {
                let actual_scalar = canonical
                    .execute_scalar(idx, &mut ctx)
                    .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
                if expected_scalar != actual_scalar {
                    return Err(VortexFuzzError::ArrayNotEqual(
                        expected_scalar,
                        actual_scalar,
                        idx,
                        array,
                        canonical,
                        0,
                        Backtrace::capture(),
                    ));
                }
            }
            (array, canonical)
        }
        CompressTarget::BtrBlocks {
            source,
            compact,
            scheme_mask,
        } => {
            let mut builder = BtrBlocksCompressorBuilder::from_session(&SESSION);
            if compact {
                builder = builder.with_compact();
            }
            if scheme_mask != 0 {
                let excluded = SESSION
                    .compression()
                    .schemes()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| (scheme_mask >> (index % 32)) & 1 != 0)
                    .map(|(_, scheme)| scheme.id())
                    .collect::<Vec<_>>();
                builder = builder.exclude_schemes(excluded);
            }
            let compressor = builder.build();
            let compressed = compressor
                .compress(&source, &mut ctx)
                .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;

            let reference = source
                .execute::<RecursiveCanonical>(&mut ctx)
                .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
                .0
                .into_array();
            let canonical = compressed
                .clone()
                .execute::<RecursiveCanonical>(&mut ctx)
                .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
                .0
                .into_array();
            assert_arrays_equivalent(&reference, &canonical, 0, &mut ctx)?;
            (compressed, reference)
        }
    };

    // Step 1: slice equivalence.
    let expected_slice = reference
        .slice(slice_range.clone())
        .and_then(|sliced| sliced.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    let actual_slice = array
        .slice(slice_range)
        .and_then(|sliced| sliced.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    assert_arrays_equivalent(&expected_slice, &actual_slice, 1, &mut ctx)?;

    // Step 2: take equivalence.
    let indices = PrimitiveArray::from_iter(take_indices).into_array();
    let expected_take = reference
        .take(indices.clone())
        .and_then(|taken| taken.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    let actual_take = array
        .take(indices)
        .and_then(|taken| taken.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    assert_arrays_equivalent(&expected_take, &actual_take, 2, &mut ctx)?;

    // Step 3: filter equivalence.
    let expected_filter = reference
        .filter(filter_mask.clone())
        .and_then(|filtered| filtered.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    let actual_filter = array
        .filter(filter_mask)
        .and_then(|filtered| filtered.execute::<RecursiveCanonical>(&mut ctx))
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?
        .0
        .into_array();
    assert_arrays_equivalent(&expected_filter, &actual_filter, 3, &mut ctx)?;

    Ok(true)
}
