// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::ops::Range;
use std::ops::RangeInclusive;

use arbitrary::Arbitrary;
use arbitrary::Error::IncorrectFormat;
use arbitrary::Unstructured;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use tracing::debug;
use vortex::expr::BoundExpression;
use vortex_aggregates::first::first;
use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::is_sorted::is_sorted;
use vortex_aggregates::last::last;
use vortex_aggregates::min_max::min_max;
use vortex_aggregates::nan_count::nan_count;
use vortex_aggregates::null_count::null_count;
use vortex_array::ArrayEq;
use vortex_array::ArrayRef;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::aggregate_fn::fns::all_non_distinct::variant_scalars_equal;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::dtype::DType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_btrblocks::BtrBlocksCompressor;
#[cfg(feature = "zstd")]
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_expr::ArrayExprExt;
use vortex_mask::Mask;

use crate::SESSION;
use crate::registry::REGISTRY;
use crate::registry::TYPE_DEPTH;
use crate::tree::grow;

const ARRAY_MAX_LEN: usize = 2048;
const ACTION_ENTROPY_BYTES: usize = 16 * 1024;
const MAX_STEPS: usize = 4;
const MAX_TAKE_INDICES: usize = 64;
/// CHECKED_ROWS random rows are checked in every fuzz input. execute_scalar
/// results for these rows must match among lazy and in-memory evaluation.
const CHECKED_ROWS: usize = 5;

#[derive(Debug)]
pub struct Input {
    array: ArrayRef,
    expression: BoundExpression,
    strategy: CompressorStrategy,
    steps: Vec<Step>,
    scalar_rows: Vec<usize>,
}

#[derive(Debug, Clone)]
enum Step {
    Slice(Range<usize>),
    Take(Vec<Option<u64>>),
    Filter(Mask),
    Compress(CompressorStrategy),
}

impl Step {
    fn takes_nulls(&self) -> bool {
        matches!(self, Step::Take(indices) if indices.contains(&None))
    }
}

#[derive(Debug, Clone, Copy)]
pub enum CompressorStrategy {
    Default,
    #[cfg(feature = "zstd")]
    Compact,
}

impl<'a> Arbitrary<'a> for CompressorStrategy {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        #[cfg(feature = "zstd")]
        {
            if u.arbitrary()? {
                Ok(CompressorStrategy::Default)
            } else {
                Ok(CompressorStrategy::Compact)
            }
        }
        #[cfg(not(feature = "zstd"))]
        {
            let _ = u;
            Ok(CompressorStrategy::Default)
        }
    }
}

pub fn arbitrary_array(
    u: &mut Unstructured<'_>,
    len: RangeInclusive<usize>,
) -> arbitrary::Result<ArrayRef> {
    let dtype = REGISTRY.dtype(u, TYPE_DEPTH)?;
    let config = ArbitraryArrayConfig {
        dtype,
        len,
        ext_generators: &REGISTRY.ext_generators,
    };
    Ok(ArbitraryArray::arbitrary_with_config(u, &config)?.0)
}

impl<'a> Arbitrary<'a> for Input {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let seed: u32 = u.arbitrary()?;
        let array = arbitrary_array(u, 0..=ARRAY_MAX_LEN)?;
        let mut entropy = [0u8; ACTION_ENTROPY_BYTES];
        Xoshiro256PlusPlus::seed_from_u64(seed.into()).fill(&mut entropy);
        let u = &mut Unstructured::new(&entropy);

        let expressions = grow(&array, &[], seed.into());
        let expression = expressions.last().cloned().ok_or(IncorrectFormat)?;

        let strategy = CompressorStrategy::arbitrary(u)?;
        let mut len = array.len();

        let mut steps = Vec::new();
        for _ in 0..u.int_in_range(1..=MAX_STEPS)? {
            let (step, next) = step(u, len)?;
            steps.push(step);
            len = next;
        }
        let scalar_rows = if len == 0 {
            vec![]
        } else {
            let rows = (0..CHECKED_ROWS).map(|_| u.int_in_range(0..=len - 1));
            rows.collect::<arbitrary::Result<_>>()?
        };
        Ok(Self {
            array,
            expression,
            strategy,
            steps,
            scalar_rows,
        })
    }
}

fn step(u: &mut Unstructured<'_>, len: usize) -> arbitrary::Result<(Step, usize)> {
    Ok(match u.int_in_range(0..=3u8)? {
        0 if len > 0 => {
            let count = u.int_in_range(1..=MAX_TAKE_INDICES)?;
            let indices = (0..count).map(|_| {
                let null = u.int_in_range(0..=7u8)? == 7;
                let index = u.int_in_range(0..=len - 1)? as u64;
                Ok((!null).then_some(index))
            });
            (
                Step::Take(indices.collect::<arbitrary::Result<_>>()?),
                count,
            )
        }
        1 => {
            let mask = (0..len).map(|_| bool::arbitrary(u));
            let mask = mask.collect::<arbitrary::Result<Vec<_>>>()?;
            let kept = mask.iter().filter(|keep| **keep).count();
            (Step::Filter(Mask::from_iter(mask)), kept)
        }
        2 => (Step::Compress(CompressorStrategy::arbitrary(u)?), len),
        _ => {
            let start = u.int_in_range(0..=len)?;
            let stop = u.int_in_range(start..=len)?;
            (Step::Slice(start..stop), stop - start)
        }
    })
}

#[cfg(feature = "zstd")]
pub fn compress_array(
    array: &ArrayRef,
    strategy: CompressorStrategy,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    match strategy {
        CompressorStrategy::Default => BtrBlocksCompressor::from_session(ctx.session())
            .compress(array, ctx)
            .vortex_expect("BtrBlocksCompressor compress should succeed in fuzz test"),
        CompressorStrategy::Compact => BtrBlocksCompressorBuilder::from_session(ctx.session())
            .with_compact()
            .build()
            .compress(array, ctx)
            .vortex_expect("Compact compress should succeed in fuzz test"),
    }
}

#[cfg(not(feature = "zstd"))]
pub(crate) fn compress_array(
    array: &ArrayRef,
    _strategy: CompressorStrategy,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    BtrBlocksCompressor::from_session(ctx.session())
        .compress(array, ctx)
        .vortex_expect("BtrBlocksCompressor compress should succeed in fuzz test")
}

pub fn fuzz(input: Input) -> VortexResult<bool> {
    let Input {
        array,
        expression,
        strategy,
        steps,
        scalar_rows,
    } = input;
    let mut ctx = SESSION.create_execution_ctx();

    debug!(
        "Initial array:\nTree:\n{}Values:\n{:#}\nExpression: {expression}",
        array.display_tree(),
        array.display_values(&ctx)
    );

    let plain = evaluate(&array, &expression, &mut ctx);

    let optimized = expression
        .optimize_recursive()
        .and_then(|optimized| evaluate(&array, &optimized, &mut ctx));
    agree(&plain, optimized, "optimized expression", 0, &mut ctx)?;

    let canonical = canonicalize(&array, &mut ctx)?;
    let compressed = compress_array(&canonical, strategy, &mut ctx);

    let (mut input, mut reference, mut plain) = (compressed, canonical, plain.ok());
    for (index, step) in steps.iter().enumerate() {
        let number = index + 2;
        let next = advance(&input, step, &mut ctx)?;
        let expected = select_canonical(&reference, step, &mut ctx)?;
        array_eq(&expected, &next, number, &mut ctx)?;
        check_aggregates(&expected, &next, number, &mut ctx)?;
        plain = if step.takes_nulls() {
            if expected.dtype() == array.dtype() {
                let expected = evaluate(&expected, &expression, &mut ctx);
                let actual = evaluate(&next, &expression, &mut ctx);
                agree(&expected, actual, "input after step", number, &mut ctx)?;
                expected.ok()
            } else {
                None
            }
        } else if let Some(result) = plain {
            let result = select_canonical(&result, step, &mut ctx)?;
            if !matches!(step, Step::Compress(_)) {
                let lazy = input.clone().apply_bound(&expression)?;
                let pushed = select(&lazy, step, &mut ctx)?;
                let pushed = pushed
                    .execute::<RecursiveCanonical>(&mut ctx)
                    .map(|pushed| pushed.0.into_array());
                let name = "selection over lazy result";
                agree(&Ok(result.clone()), pushed, name, number, &mut ctx)?;
            }
            let actual = evaluate(&next, &expression, &mut ctx);
            agree(
                &Ok(result.clone()),
                actual,
                "input after step",
                number,
                &mut ctx,
            )?;
            Some(result)
        } else {
            None
        };
        (input, reference) = (next, expected);
    }

    let Some(plain) = plain else {
        return Ok(true);
    };
    let step = steps.len() + 2;
    let lazy = input.apply_bound(&expression)?;
    check_aggregates(&plain, &lazy, step, &mut ctx)?;
    for row in scalar_rows {
        let expected = plain.execute_scalar(row, &mut ctx)?;
        let actual = lazy.execute_scalar(row, &mut ctx)?;
        let same_dtype = expected.dtype().eq_ignore_nullability(actual.dtype());
        // variant_scalars_equal is != for non-Variants
        vortex_ensure!(
            same_dtype && variant_scalars_equal(&expected, &actual),
            "scalar mismatch at step {step} index {row}
             expected {expected}
             actual {actual}"
        );
    }
    Ok(true)
}

fn check_aggregates(
    expected: &ArrayRef,
    actual: &ArrayRef,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if has_variant(expected.dtype()) {
        return Ok(());
    }
    let options = NumericalAggregateOpts::default;
    let low_high = min_max(expected, ctx, options());
    same(low_high, min_max(actual, ctx, options()), "min_max", step)?;
    same(
        null_count(expected, ctx),
        null_count(actual, ctx),
        "null_count",
        step,
    )?;
    same(
        nan_count(expected, ctx),
        nan_count(actual, ctx),
        "nan_count",
        step,
    )?;
    same(
        is_constant(expected, ctx),
        is_constant(actual, ctx),
        "is_constant",
        step,
    )?;
    same(
        is_sorted(expected, ctx),
        is_sorted(actual, ctx),
        "is_sorted",
        step,
    )?;
    same(first(expected, ctx), first(actual, ctx), "first", step)?;
    same(last(expected, ctx), last(actual, ctx), "last", step)
}

<<<<<<< HEAD
fn has_variant(dtype: &DType) -> bool {
    match dtype {
        DType::Variant(_) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => has_variant(element),
        DType::Map(map, _) => has_variant(&map.key_dtype()) || has_variant(&map.value_dtype()),
        DType::Struct(fields, _) => fields.fields().any(|field| has_variant(&field)),
        DType::Union(variants, _) => variants.variants().any(|variant| has_variant(&variant)),
        DType::Extension(extension) => has_variant(extension.storage_dtype()),
        _ => false,
    }
}

#[expect(clippy::result_large_err)]
||||||| parent of b6c7aef8ce (initial)
#[expect(clippy::result_large_err)]
=======
>>>>>>> b6c7aef8ce (initial)
fn same<T: PartialEq + Debug>(
    expected: VortexResult<T>,
    actual: VortexResult<T>,
    name: &str,
    step: usize,
) -> VortexResult<()> {
    match (expected, actual) {
        (Err(_), Err(_)) => Ok(()),
        (Ok(expected), Ok(actual)) if expected == actual => Ok(()),
        (Ok(expected), Ok(actual)) => {
            vortex_bail!("{name} mismatch in step {step}: {expected:?} != {actual:?}")
        }
        (Ok(_), Err(error)) => vortex_bail!("{name} failed only on actual: {error}"),
        (Err(error), Ok(_)) => vortex_bail!("{name} failed only on expected: {error}"),
    }
}

fn advance(input: &ArrayRef, step: &Step, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let Step::Compress(strategy) = step else {
        return select(input, step, ctx);
    };
    Ok(compress_array(&canonicalize(input, ctx)?, *strategy, ctx))
}

fn canonicalize(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let array = array.clone().execute::<RecursiveCanonical>(ctx)?;
    Ok(array.0.into_array())
}

fn evaluate(
    input: &ArrayRef,
    expression: &BoundExpression,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let applied = input.clone().apply_bound(expression)?;
    Ok(applied.execute::<RecursiveCanonical>(ctx)?.0.into_array())
}

fn take_indices(indices: &[Option<u64>]) -> ArrayRef {
    if indices.contains(&None) {
        PrimitiveArray::from_option_iter(indices.iter().copied()).into_array()
    } else {
        PrimitiveArray::from_iter(indices.iter().flatten().copied()).into_array()
    }
}

fn select_canonical(
    array: &ArrayRef,
    step: &Step,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let selected = match step {
        Step::Slice(range) => array.slice(range.clone()),
        Step::Take(indices) => array.take(take_indices(indices)),
        Step::Filter(mask) => array.filter(mask.clone()),
        Step::Compress(_) => return Ok(array.clone()),
    };
    canonicalize(&selected?, ctx)
}

fn select(array: &ArrayRef, step: &Step, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let selected = match step {
        Step::Slice(range) => array.slice(range.clone()),
        Step::Take(indices) => {
            let indices = take_indices(indices);
            let compressor = BtrBlocksCompressor::from_session(&SESSION);
            array.take(compressor.compress(&indices, ctx)?)
        }
        Step::Filter(mask) => array.filter(mask.clone()),
        Step::Compress(_) => Ok(array.clone()),
    };
    selected.and_then(|selected| selected.optimize_ctx(&*ctx))
}

fn agree(
    expected: &VortexResult<ArrayRef>,
    actual: VortexResult<ArrayRef>,
    name: &str,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    match (expected, actual) {
        (Err(_), Err(_)) => Ok(()),
        (Ok(expected), Ok(actual)) => array_eq(expected, &actual, step, ctx),
        (Ok(_), Err(error)) => vortex_bail!("only {name} failed: {error}"),
        (Err(error), Ok(_)) => vortex_bail!("only {name} succeeded, plain failed with: {error}"),
    }
}

pub fn array_eq(
    expected: &ArrayRef,
    actual: &ArrayRef,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    debug!("actual={}", actual.display_values(ctx));
    debug!("expected={}", expected.display_values(ctx));

    vortex_ensure!(
        expected.dtype() == actual.dtype(),
        "dtype mismatch at step {step}
        expected {}
        actual {}",
        expected.dtype(),
        actual.dtype()
    );

    vortex_ensure!(
        expected.len() == actual.len(),
        "length mismatch at step {step}
        expected {}
        actual {}",
        expected.len(),
        actual.len()
    );

    if expected.array_eq(actual, EqMode::Value) {
        return Ok(());
    }

    // Fast path: buffer-level comparison.
    let identical = all_non_distinct(expected, actual, ctx)?;
    if identical {
        return Ok(());
    }

    for idx in 0..expected.len() {
        let expected = expected.execute_scalar(idx, ctx)?;
        let actual = actual.execute_scalar(idx, ctx)?;
        // variant_scalars_equal is != for non-Variants
        vortex_ensure!(
            variant_scalars_equal(&expected, &actual),
            "scalar mismatch at step {step} index {idx}
             expected {expected}
             actual {actual}"
        );
    }
    Ok(())
}
