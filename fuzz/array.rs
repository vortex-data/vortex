// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::iter;
use std::ops::Range;
use std::ops::RangeInclusive;
use std::sync::Arc;

use arbitrary::Arbitrary;
use arbitrary::Error::EmptyChoose;
use arbitrary::Unstructured;
use itertools::Itertools;
use num_traits::CheckedAdd;
use num_traits::Zero;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use strum::EnumCount;
use strum::EnumDiscriminants;
use strum::EnumIter;
use strum::IntoEnumIterator;
use tracing::debug;
use vortex_aggregates::min_max::MinMaxResult;
use vortex_aggregates::min_max::min_max;
use vortex_aggregates::sum::sum;
use vortex_array::ArrayEq;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::UnionArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::map::MapArrayExt;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::union::UnionArrayExt;
use vortex_array::arrays::union::UnionArraySlotsExt;
use vortex_array::arrays::varbin::varbin_scalar;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::BigCast;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::MAX_PRECISION;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::dtype::i256;
use vortex_array::match_each_decimal_value_type;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_native_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::patches::Patches;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::compare::scalar_cmp;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::search_sorted::SearchResult;
use vortex_array::search_sorted::SearchSorted;
use vortex_array::search_sorted::SearchSortedArray;
use vortex_array::search_sorted::SearchSortedSide;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressor;
#[cfg(feature = "zstd")]
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_utils::aliases::hash_set::HashSet;

use crate::SESSION;
use crate::error::Backtrace;
use crate::error::VortexFuzzError;
use crate::error::VortexFuzzResult;

pub const FUZZ_ARRAY_MAX_LEN: usize = 2048;
const ACTION_ENTROPY_BYTES: usize = 16 * 1024;

#[derive(Debug)]
pub struct FuzzArrayAction {
    pub array: ArrayRef,
    pub actions: Vec<(Action, ExpectedValue)>,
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

#[derive(Debug, EnumCount, EnumDiscriminants)]
#[strum_discriminants(derive(Hash, EnumIter))]
#[strum_discriminants(name(ActionType))]
pub enum Action {
    MinMax,
    // Here we want to try multiple values.
    ScalarAt(Vec<usize>),
    Slice(Range<usize>),
    Sum,
    Filter(Mask),
    FillNull(Scalar),
    Mask(Mask),
    Cast(DType),
    Take(ArrayRef),
    Compare(Scalar, CompareOperator),
    SearchSorted(Scalar, SearchSortedSide),
    Compress(CompressorStrategy),
    /// Wraps the array in a `Patched` array that replaces the rows at the sorted positions with
    /// the values.
    Patch(Vec<usize>, ArrayRef),
}

#[derive(Debug, Clone)]
pub enum ExpectedValue {
    Array(ArrayRef),
    Search(SearchResult),
    Scalar(Scalar),
    MinMax(Option<MinMaxResult>),
    ScalarVec(Vec<Scalar>),
}

impl ExpectedValue {
    pub fn array(self) -> ArrayRef {
        match self {
            ExpectedValue::Array(array) => array,
            _ => vortex_panic!("expected array"),
        }
    }

    pub fn search(self) -> SearchResult {
        match self {
            ExpectedValue::Search(s) => s,
            _ => vortex_panic!("expected search"),
        }
    }

    pub fn scalar(self) -> Scalar {
        match self {
            ExpectedValue::Scalar(s) => s,
            _ => vortex_panic!("expected scalar"),
        }
    }

    pub fn min_max(self) -> Option<MinMaxResult> {
        match self {
            ExpectedValue::MinMax(m) => m,
            _ => vortex_panic!("expected min_max"),
        }
    }

    pub fn scalar_vec(self) -> Vec<Scalar> {
        match self {
            ExpectedValue::ScalarVec(v) => v,
            _ => vortex_panic!("expected scalar_vec"),
        }
    }
}

pub fn arbitrary_array(
    u: &mut Unstructured<'_>,
    len: RangeInclusive<usize>,
) -> arbitrary::Result<ArrayRef> {
    let dtype = u.arbitrary()?;
    let dtype = with_timestamps(u, dtype)?;
    Ok(ArbitraryArray::arbitrary_with_config(u, &ArbitraryArrayConfig { dtype, len })?.0)
}

fn with_timestamps(u: &mut Unstructured<'_>, dtype: DType) -> arbitrary::Result<DType> {
    Ok(match dtype {
        DType::Primitive(PType::I64, nullability) => {
            let as_timestamp: bool = u.arbitrary()?;
            if as_timestamp {
                random_timestamp(u, nullability)?
            } else {
                DType::Primitive(PType::I64, nullability)
            }
        }
        DType::Struct(fields, nullability) => {
            let dtypes = fields
                .fields()
                .map(|field| with_timestamps(u, field))
                .collect::<arbitrary::Result<_>>()?;
            DType::Struct(
                StructFields::new(fields.names().clone(), dtypes),
                nullability,
            )
        }
        DType::List(element, nullability) => DType::List(
            Arc::new(with_timestamps(u, element.as_ref().clone())?),
            nullability,
        ),
        DType::FixedSizeList(element, size, nullability) => DType::FixedSizeList(
            Arc::new(with_timestamps(u, element.as_ref().clone())?),
            size,
            nullability,
        ),
        dtype => dtype,
    })
}

fn random_timestamp(
    u: &mut Unstructured<'_>,
    nullability: Nullability,
) -> arbitrary::Result<DType> {
    let unit = *u.choose(&[
        TimeUnit::Seconds,
        TimeUnit::Milliseconds,
        TimeUnit::Microseconds,
        TimeUnit::Nanoseconds,
    ])?;
    let has_time_zone: bool = u.arbitrary()?;
    let time_zone = has_time_zone.then(|| Arc::from("UTC"));
    let timestamp = Timestamp::new_with_tz(unit, time_zone, nullability);
    Ok(DType::Extension(timestamp.erased()))
}

impl<'a> Arbitrary<'a> for FuzzArrayAction {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let seed: u32 = u.arbitrary()?;
        let array = arbitrary_array(u, 0..=FUZZ_ARRAY_MAX_LEN)?;
        let mut entropy = [0u8; ACTION_ENTROPY_BYTES];
        Xoshiro256PlusPlus::seed_from_u64(seed.into()).fill(&mut entropy);
        Self::with_random_actions(array, &mut Unstructured::new(&entropy))
    }
}

impl FuzzArrayAction {
    pub fn with_random_actions(
        array: ArrayRef,
        u: &mut Unstructured<'_>,
    ) -> arbitrary::Result<Self> {
        let mut current_array = array.clone();

        let mut ctx = SESSION.create_execution_ctx();

        let mut valid_actions = actions_for_dtype(current_array.dtype())
            .into_iter()
            .collect::<Vec<_>>();
        valid_actions.sort_unstable_by_key(|a| *a as usize);

        let mut actions = Vec::new();
        let action_count = u.int_in_range(1..=4.min(valid_actions.len()))?;
        for _ in 0..action_count {
            let action_type = random_action_from_list(u, valid_actions.as_slice())?;

            actions.push(match action_type {
                ActionType::Compress => {
                    if actions
                        .last()
                        .map(|(l, _)| matches!(l, Action::Compress(_)))
                        .unwrap_or(false)
                    {
                        return Err(EmptyChoose);
                    }
                    let strategy = CompressorStrategy::arbitrary(u)?;
                    (
                        Action::Compress(strategy),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::Patch => {
                    // An earlier cast or compare can change the dtype.
                    let dtype = current_array.dtype();
                    if !(dtype.is_int() || dtype.is_float()) || current_array.is_empty() {
                        return Err(EmptyChoose);
                    }

                    let count = u.int_in_range(1..=current_array.len().min(64))?;
                    let positions = (0..count)
                        .map(|_| u.choose_index(current_array.len()))
                        .collect::<arbitrary::Result<Vec<_>>>()?
                        .into_iter()
                        .sorted_unstable()
                        .dedup()
                        .collect::<Vec<_>>();
                    let mut values = builder_with_capacity_in(
                        current_array.dtype(),
                        positions.len(),
                        ctx.allocator(),
                    );
                    for _ in &positions {
                        values
                            .append_scalar(&random_scalar(u, current_array.dtype())?)
                            .vortex_expect("random scalar matches the array dtype");
                    }
                    let values = values.finish();

                    current_array =
                        patch_canonical_array(&current_array, &positions, &values, &mut ctx)
                            .vortex_expect("patch_canonical_array should succeed in fuzz test");
                    (
                        Action::Patch(positions, values),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::Slice => {
                    let start = u.choose_index(current_array.len())?;
                    let stop = u.int_in_range(start..=current_array.len())?;
                    current_array = slice_canonical_array(&current_array, start, stop, &mut ctx)
                        .vortex_expect("slice_canonical_array should succeed in fuzz test");

                    (
                        Action::Slice(start..stop),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::Take => {
                    if current_array.is_empty() {
                        return Err(EmptyChoose);
                    }

                    let indices = random_vec_in_range(u, 0, current_array.len() - 1)?;
                    let nullable = indices.contains(&None);

                    current_array = take_canonical_array(&current_array, &indices, &mut ctx)
                        .vortex_expect("take_canonical_array should succeed in fuzz test");
                    let indices_array = if nullable {
                        PrimitiveArray::from_option_iter(
                            indices.iter().map(|i| i.map(|i| i as u64)),
                        )
                        .into_array()
                    } else {
                        PrimitiveArray::from_iter(
                            indices
                                .iter()
                                .map(|i| i.vortex_expect("must be present"))
                                .map(|i| i as u64),
                        )
                        .into_array()
                    };

                    let compressed = BtrBlocksCompressor::from_session(&SESSION)
                        .compress(&indices_array, &mut ctx)
                        .vortex_expect("BtrBlocksCompressor compress should succeed in fuzz test");
                    (
                        Action::Take(compressed),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::SearchSorted => {
                    if current_array.dtype().is_struct() {
                        return Err(EmptyChoose);
                    }

                    let scalar = if u.arbitrary()? {
                        current_array
                            .execute_scalar(u.choose_index(current_array.len())?, &mut ctx)
                            .vortex_expect("scalar_at")
                    } else {
                        random_scalar(u, current_array.dtype())?
                    };

                    if scalar.is_null() {
                        return Err(EmptyChoose);
                    }

                    let sorted = sort_canonical_array(&current_array, &mut ctx)
                        .vortex_expect("sort_canonical_array should succeed in fuzz test");

                    let side = if u.arbitrary()? {
                        SearchSortedSide::Left
                    } else {
                        SearchSortedSide::Right
                    };
                    (
                        Action::SearchSorted(scalar.clone(), side),
                        ExpectedValue::Search(
                            search_sorted_canonical_array(&sorted, &scalar, side, &mut ctx)
                                .vortex_expect(
                                    "search_sorted_canonical_array should succeed in fuzz test",
                                ),
                        ),
                    )
                }
                ActionType::Filter => {
                    let mask = (0..current_array.len())
                        .map(|_| bool::arbitrary(u))
                        .collect::<arbitrary::Result<Vec<_>>>()?;
                    current_array = filter_canonical_array(&current_array, &mask, &mut ctx)
                        .vortex_expect("filter_canonical_array should succeed in fuzz test");
                    (
                        Action::Filter(Mask::from_iter(mask)),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::Compare => {
                    let scalar = if u.arbitrary()? {
                        current_array
                            .execute_scalar(u.choose_index(current_array.len())?, &mut ctx)
                            .vortex_expect("scalar_at")
                    } else {
                        // We can compare arrays with different nullability
                        let null: Nullability = u.arbitrary()?;
                        random_scalar(u, &current_array.dtype().union_nullability(null))?
                    };

                    let op = u.arbitrary()?;
                    current_array = compare_canonical_array(&current_array, &scalar, op, &mut ctx);
                    (
                        Action::Compare(scalar, op),
                        ExpectedValue::Array(current_array.clone()),
                    )
                }
                ActionType::Cast => {
                    let to: DType = u.arbitrary()?;
                    let Some(result) = cast_canonical_array(&current_array, &to, &mut ctx)
                        .vortex_expect("cast oracle should succeed")
                    else {
                        return Err(EmptyChoose);
                    };

                    current_array = result.clone();
                    (Action::Cast(to), ExpectedValue::Array(result))
                }
                ActionType::Sum => {
                    // Do not try to fuzz float operations, they have unpredictable error behavior
                    if current_array.dtype().is_float() {
                        return Err(EmptyChoose);
                    }

                    let Some(sum_result) = sum_canonical_array(&current_array, &mut ctx)
                        .vortex_expect("sum_canonical_array should succeed in fuzz test")
                    else {
                        // Reject sums whose overflow can depend on grouping or addition order.
                        return Err(EmptyChoose);
                    };
                    (Action::Sum, ExpectedValue::Scalar(sum_result))
                }
                ActionType::MinMax => {
                    let current_array_canonical = current_array
                        .clone()
                        .execute::<Canonical>(&mut ctx)
                        .vortex_expect("execute canonical should succeed in fuzz test");
                    let min_max_result = min_max_canonical_array(current_array_canonical, &mut ctx)
                        .vortex_expect("min_max_canonical_array should succeed in fuzz test");
                    (Action::MinMax, ExpectedValue::MinMax(min_max_result))
                }
                ActionType::FillNull => {
                    if !current_array.dtype().nullability().is_nullable() {
                        return Err(EmptyChoose);
                    }
                    let fill_value = if u.arbitrary()? && !current_array.is_empty() {
                        current_array
                            .execute_scalar(u.choose_index(current_array.len())?, &mut ctx)
                            .vortex_expect("scalar_at")
                    } else {
                        random_scalar(
                            u,
                            &current_array
                                .dtype()
                                .with_nullability(Nullability::NonNullable),
                        )?
                    };

                    if fill_value.is_null() {
                        return Err(EmptyChoose);
                    }

                    let current_array_canonical = current_array
                        .clone()
                        .execute::<Canonical>(&mut ctx)
                        .vortex_expect("execute canonical should succeed in fuzz test");
                    let expected_result =
                        fill_null_canonical_array(current_array_canonical, &fill_value, &mut ctx)
                            .vortex_expect("fill_null_canonical_array should succeed in fuzz test");
                    current_array = expected_result.clone();
                    (
                        Action::FillNull(fill_value),
                        ExpectedValue::Array(expected_result),
                    )
                }
                ActionType::Mask => {
                    let mask = (0..current_array.len())
                        .map(|_| bool::arbitrary(u))
                        .collect::<arbitrary::Result<Vec<_>>>()?;

                    let current_array_canonical = current_array
                        .clone()
                        .execute::<Canonical>(&mut ctx)
                        .vortex_expect("execute canonical should succeed in fuzz test");
                    let expected_result = mask_canonical_array(
                        current_array_canonical,
                        &Mask::from_iter(mask.clone()),
                        &mut ctx,
                    )
                    .vortex_expect("mask_canonical_array should succeed in fuzz test");
                    current_array = expected_result.clone();
                    (
                        Action::Mask(Mask::from_iter(mask)),
                        ExpectedValue::Array(expected_result),
                    )
                }
                ActionType::ScalarAt => {
                    if current_array.is_empty() {
                        return Err(EmptyChoose);
                    }

                    let num_indices = u.int_in_range(1..=5.min(current_array.len()))?;
                    let indices_vec = (0..num_indices)
                        .map(|_| {
                            u.choose_index(current_array.len())
                                .ok()
                                .vortex_expect("cannot pick")
                        })
                        .unique()
                        .collect::<Vec<_>>();

                    let expected_scalars: Vec<Scalar> = indices_vec
                        .iter()
                        .map(|&idx| {
                            let canonical = current_array
                                .clone()
                                .execute::<Canonical>(&mut ctx)
                                .vortex_expect("execute canonical should succeed in fuzz test");
                            scalar_at_canonical_array(canonical, idx, &mut ctx).vortex_expect(
                                "scalar_at_canonical_array should succeed in fuzz test",
                            )
                        })
                        .collect();

                    (
                        Action::ScalarAt(indices_vec),
                        ExpectedValue::ScalarVec(expected_scalars),
                    )
                }
            })
        }

        Ok(Self { array, actions })
    }
}

fn actions_for_dtype(dtype: &DType) -> HashSet<ActionType> {
    use ActionType::*;

    match dtype {
        DType::Primitive(..) => ActionType::iter().collect(),
        // Only integer and float arrays can be patched.
        DType::Bool(_) | DType::Decimal(..) => ActionType::iter()
            .filter(|action| *action != Patch)
            .collect(),
        DType::Utf8(_) | DType::Binary(_) => [
            Compress,
            Slice,
            Take,
            SearchSorted,
            Filter,
            Compare,
            Cast,
            MinMax,
            Mask,
            ScalarAt,
        ]
        .into(),
        DType::List(..) | DType::FixedSizeList(..) => {
            [Compress, Slice, Take, Filter, MinMax, Mask, ScalarAt].into()
        }
        DType::Struct(sdt, _) => {
            let struct_actions = [Compress, Slice, Take, Filter, MinMax, Mask, ScalarAt];
            sdt.fields()
                .map(|child| actions_for_dtype(&child))
                .fold(struct_actions.into(), |acc, actions| {
                    acc.intersection(&actions).copied().collect()
                })
        }
        DType::Null | DType::FixedSizeBinary(..) | DType::Map(..) | DType::Extension(_) => {
            [Compress, Slice, Take, Filter, Mask, ScalarAt].into()
        }
        DType::Union(variants, _) => variants
            .variants()
            .map(|variant| actions_for_dtype(&variant))
            .fold([Compress, Slice, Take, Filter].into(), |acc, actions| {
                acc.intersection(&actions).copied().collect()
            }),
        DType::Variant(_) => unreachable!("Variant dtype shouldn't be fuzzed"),
    }
}

fn random_vec_in_range(
    u: &mut Unstructured<'_>,
    min: usize,
    max: usize,
) -> arbitrary::Result<Vec<Option<usize>>> {
    iter::from_fn(|| {
        u.arbitrary().unwrap_or(false).then(|| {
            if u.arbitrary()? {
                Ok(None)
            } else {
                Ok(Some(u.int_in_range(min..=max)?))
            }
        })
    })
    .collect::<arbitrary::Result<Vec<_>>>()
}

fn random_action_from_list(
    u: &mut Unstructured<'_>,
    actions: &[ActionType],
) -> arbitrary::Result<ActionType> {
    u.choose_iter(actions).copied()
}

/// Replaces the rows of `array` at the sorted `positions` with the rows of `values`, one scalar at
/// a time.
fn patch_canonical_array(
    array: &ArrayRef,
    positions: &[usize],
    values: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut builder = builder_with_capacity_in(array.dtype(), array.len(), ctx.allocator());
    let mut patches = positions.iter().copied().enumerate().peekable();
    for row in 0..array.len() {
        let scalar = match patches.next_if(|&(_, position)| position == row) {
            Some((patch, _)) => values.execute_scalar(patch, ctx)?,
            None => array.execute_scalar(row, ctx)?,
        };
        builder.append_scalar(&scalar)?;
    }
    Ok(builder.finish())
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
pub fn compress_array(
    array: &ArrayRef,
    _strategy: CompressorStrategy,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    BtrBlocksCompressor::from_session(ctx.session())
        .compress(array, ctx)
        .vortex_expect("BtrBlocksCompressor compress should succeed in fuzz test")
}

/// Run a fuzz action and return whether to keep it in the corpus.
///
/// Returns:
/// - `Ok(true)` - keep in corpus
/// - `Ok(false)` - reject from corpus
/// - `Err(_)` - a bug was found
#[expect(clippy::result_large_err)]
pub fn run_fuzz_action(fuzz_action: FuzzArrayAction) -> VortexFuzzResult<bool> {
    let FuzzArrayAction { array, actions } = fuzz_action;
    let mut current_array = array;

    let mut ctx = SESSION.create_execution_ctx();

    debug!(
        "Initial array:\nTree:\n{}Values:\n{:#}",
        current_array.display_tree(),
        current_array.display_values(&ctx)
    );

    for (i, (action, expected)) in actions.into_iter().enumerate() {
        debug!(id = i, action = ?action);
        match action {
            Action::Compress(strategy) => {
                let canonical = current_array
                    .clone()
                    .execute::<Canonical>(&mut ctx)
                    .vortex_expect("execute canonical should succeed in fuzz test");
                current_array = compress_array(&canonical.into_array(), strategy, &mut ctx);
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::Patch(positions, values) => {
                let indices =
                    PrimitiveArray::from_iter(positions.iter().map(|&p| p as u64)).into_array();
                let patches = Patches::new(current_array.len(), 0, indices, values, None, &mut ctx)
                    .vortex_expect("fuzz patches are sorted and in bounds");
                current_array = Patched::from_array_and_patches(current_array, &patches, &mut ctx)
                    .vortex_expect("patching an integer or float array should succeed")
                    .into_array();
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::Slice(range) => {
                current_array = current_array
                    .slice(range)
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("slice operation should succeed in fuzz test");
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::Take(indices) => {
                if indices.is_empty() {
                    return Ok(false);
                }
                current_array = current_array
                    .take(indices)
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("take operation should succeed in fuzz test");
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::SearchSorted(s, side) => {
                let mut sorted = sort_canonical_array(&current_array, &mut ctx)
                    .vortex_expect("sort_canonical_array should succeed in fuzz test");

                if !current_array.is_canonical() {
                    sorted = compress_array(&sorted, CompressorStrategy::Default, &mut ctx);
                }
                assert_search_sorted(sorted, s, side, expected.search(), i, &mut ctx)?;
            }
            Action::Filter(mask_val) => {
                current_array = current_array
                    .filter(mask_val)
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("filter operation should succeed in fuzz test");
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::Compare(v, op) => {
                let compare_result = current_array
                    .compare(
                        ConstantArray::new(v.clone(), current_array.len()).into_array(),
                        op,
                        CompareMode::TOTAL_ORDER,
                    )
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("compare operation should succeed in fuzz test");
                if let Err(e) = assert_array_eq(&expected.array(), &compare_result, i, &mut ctx) {
                    vortex_panic!(
                        "Failed to compare {}with {op} {v}\nError: {e}",
                        current_array.display_tree()
                    )
                }
                current_array = compare_result;
            }
            Action::Cast(to) => {
                let cast_result = current_array
                    .cast(to.clone())
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("cast operation should succeed in fuzz test");
                if let Err(e) = assert_array_eq(&expected.array(), &cast_result, i, &mut ctx) {
                    vortex_panic!(
                        "Failed to cast {} to dtype {to}\nError: {e}",
                        current_array.display_tree()
                    )
                }
                current_array = cast_result;
            }
            Action::Sum => {
                let sum_result = sum(&current_array, &mut ctx)
                    .vortex_expect("sum operation should succeed in fuzz test");
                assert_scalar_eq(&expected.scalar(), &sum_result, i)?;
            }
            Action::MinMax => {
                let min_max_result =
                    min_max(&current_array, &mut ctx, NumericalAggregateOpts::default())
                        .vortex_expect("min_max operation should succeed in fuzz test");
                assert_min_max_eq(expected.min_max().as_ref(), min_max_result.as_ref(), i)?;
            }
            Action::FillNull(fill_value) => {
                current_array = current_array
                    .fill_null(fill_value)
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("fill_null operation should succeed in fuzz test");
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::Mask(mask_val) => {
                current_array = current_array
                    .mask(mask_val.into_array())
                    .and_then(|array| array.optimize_ctx(&ctx))
                    .vortex_expect("mask operation should succeed in fuzz test");
                assert_array_eq(&expected.array(), &current_array, i, &mut ctx)?;
            }
            Action::ScalarAt(indices) => {
                let expected_scalars = expected.scalar_vec();
                for (j, &idx) in indices.iter().enumerate() {
                    let scalar = current_array
                        .execute_scalar(idx, &mut ctx)
                        .vortex_expect("scalar_at");
                    assert_scalar_eq(&expected_scalars[j], &scalar, i)?;
                }
            }
        }
    }
    Ok(true)
}

#[expect(clippy::result_large_err)]
fn assert_search_sorted(
    array: ArrayRef,
    s: Scalar,
    side: SearchSortedSide,
    expected: SearchResult,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexFuzzResult<()> {
    let search_result = SearchSortedArray::new(&array, ctx)
        .search_sorted(&s, side)
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
    if search_result != expected {
        Err(VortexFuzzError::SearchSortedError(
            s,
            expected,
            array,
            side,
            search_result,
            step,
            Backtrace::capture(),
        ))
    } else {
        Ok(())
    }
}

/// Assert two arrays are equal.
///
/// Uses `all_non_distinct` for an efficient buffer-level comparison on the happy path.
/// Falls back to element-wise scalar comparison only on mismatch to produce a detailed error.
#[expect(clippy::result_large_err)]
pub fn assert_array_eq(
    lhs: &ArrayRef,
    rhs: &ArrayRef,
    step: usize,
    ctx: &mut ExecutionCtx,
) -> VortexFuzzResult<()> {
    if lhs.dtype() != rhs.dtype() {
        return Err(VortexFuzzError::DTypeMismatch(
            lhs.clone(),
            rhs.clone(),
            step,
            Backtrace::capture(),
        ));
    }

    if lhs.len() != rhs.len() {
        return Err(VortexFuzzError::LengthMismatch(
            lhs.len(),
            rhs.len(),
            lhs.clone(),
            rhs.clone(),
            step,
            Backtrace::capture(),
        ));
    }

    if lhs.array_eq(rhs, EqMode::Value) {
        return Ok(());
    }

    // Fast path: buffer-level comparison.
    let identical = all_non_distinct(lhs, rhs, ctx)
        .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
    if identical {
        return Ok(());
    }

    // Slow path: find the first differing element for a detailed error message.
    for idx in 0..lhs.len() {
        let l = lhs
            .execute_scalar(idx, ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
        let r = rhs
            .execute_scalar(idx, ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;

        if l != r {
            return Err(VortexFuzzError::ArrayNotEqual(
                l,
                r,
                idx,
                lhs.clone(),
                rhs.clone(),
                step,
                Backtrace::capture(),
            ));
        }
    }
    Ok(())
}

#[expect(clippy::result_large_err)]
pub fn assert_scalar_eq(lhs: &Scalar, rhs: &Scalar, step: usize) -> VortexFuzzResult<()> {
    if lhs != rhs {
        return Err(VortexFuzzError::ScalarMismatch(
            lhs.clone(),
            rhs.clone(),
            step,
            Backtrace::capture(),
        ));
    }
    Ok(())
}

#[expect(clippy::result_large_err)]
pub fn assert_min_max_eq(
    lhs: Option<&MinMaxResult>,
    rhs: Option<&MinMaxResult>,
    step: usize,
) -> VortexFuzzResult<()> {
    if lhs != rhs {
        return Err(VortexFuzzError::MinMaxMismatch(
            lhs.cloned(),
            rhs.cloned(),
            step,
            Backtrace::capture(),
        ));
    }
    Ok(())
}

fn cast_canonical_array(
    array: &ArrayRef,
    target: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    // TODO(joe): support more casting options
    let is_int_to_int = target.is_int() && array.dtype().is_int();
    let is_float_to_float = target.is_float() && array.dtype().is_float();

    if !is_int_to_int && !is_float_to_float {
        return Ok(None);
    }
    // TODO(joe): handle fallible casts.
    if allowed_casting(array.dtype(), target) != Some(CastOutcome::Infallible) {
        return Ok(None);
    }

    if is_int_to_int {
        Ok(Some(match_each_integer_ptype!(
            array.dtype().as_ptype(),
            |In| {
                match_each_integer_ptype!(target.as_ptype(), |Out| {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                        PrimitiveArray::new(
                            prim.as_slice::<In>()
                                .iter()
                                .map(|v| *v as Out)
                                .collect::<Buffer<Out>>(),
                            Validity::from_mask(
                                array.validity()?.execute_mask(array.len(), ctx)?,
                                target.nullability(),
                            ),
                        )
                        .into_array()
                    }
                })
            }
        )))
    } else {
        // Float to float casting (F32 <-> F64 only, skip F16 for now)
        use vortex_array::dtype::PType;
        let from_ptype = array.dtype().as_ptype();
        let to_ptype = target.as_ptype();

        // Skip F16 casts for now as they require special handling
        if from_ptype == PType::F16 || to_ptype == PType::F16 {
            return Ok(None);
        }

        match (from_ptype, to_ptype) {
            (PType::F32, PType::F64) => {
                let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                Ok(Some(
                    PrimitiveArray::new(
                        prim.as_slice::<f32>()
                            .iter()
                            .map(|v| *v as f64)
                            .collect::<Buffer<f64>>(),
                        Validity::from_mask(
                            array.validity()?.execute_mask(array.len(), ctx)?,
                            target.nullability(),
                        ),
                    )
                    .into_array(),
                ))
            }
            (PType::F64, PType::F32) => {
                let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
                #[expect(clippy::cast_possible_truncation)]
                Ok(Some(
                    PrimitiveArray::new(
                        prim.as_slice::<f64>()
                            .iter()
                            .map(|v| *v as f32)
                            .collect::<Buffer<f32>>(),
                        Validity::from_mask(
                            array.validity()?.execute_mask(array.len(), ctx)?,
                            target.nullability(),
                        ),
                    )
                    .into_array(),
                ))
            }
            _ => Ok(None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CastOutcome {
    Fallible,
    Infallible,
}

fn allowed_casting(from: &DType, to: &DType) -> Option<CastOutcome> {
    if from.is_nullable() && !to.is_nullable() {
        return Some(CastOutcome::Fallible);
    }
    // Can cast to include nullability
    if &from.with_nullability(Nullability::Nullable) == to {
        return Some(CastOutcome::Infallible);
    }
    match (from, to) {
        (DType::Primitive(from_ptype, _), DType::Primitive(to_ptype, _)) => {
            allowed_casting_ptype(*from_ptype, *to_ptype)
        }
        _ => None,
    }
}

fn allowed_casting_ptype(from: PType, to: PType) -> Option<CastOutcome> {
    use CastOutcome::*;
    use PType::*;

    match (from, to) {
        // Identity casts
        (a, b) if a == b => Some(Infallible),

        // Integer widening (always infallible)
        (U8, U16 | U32 | U64)
        | (U16, U32 | U64)
        | (U32, U64)
        | (I8, I16 | I32 | I64)
        | (I16, I32 | I64)
        | (I32, I64) => Some(Infallible),

        // Integer narrowing (may truncate)
        (U16 | U32 | U64, U8)
        | (U32 | U64, U16)
        | (U64, U32)
        | (I16 | I32 | I64, I8)
        | (I32 | I64, I16)
        | (I64, I32) => Some(Fallible),

        // Between signed and unsigned (fallible if negative or too big)
        (I8 | I16 | I32 | I64, U8 | U16 | U32 | U64)
        | (U8 | U16 | U32 | U64, I8 | I16 | I32 | I64) => Some(Fallible),

        // TODO(joe): shall we allow float/int casting?
        // Integer -> Float
        // (U8 | U16 | U32 | U64 | I8 | I16 | I32 | I64, F16 | F32 | F64) => Some(Fallible),

        // Float -> Integer (truncates, overflows possible)
        // (F16 | F32 | F64, U8 | U16 | U32 | U64 | I8 | I16 | I32 | I64) => Some(Fallible),

        // Float widening (safe)
        (F16, F32 | F64) | (F32, F64) => Some(Infallible),

        // Float narrowing (lossy)
        (F64, F32 | F16) | (F32, F16) => Some(Fallible),

        _ => None,
    }
}

fn compare_canonical_array(
    array: &ArrayRef,
    value: &Scalar,
    operator: CompareOperator,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    if value.is_null() {
        return BoolArray::new(BitBuffer::new_unset(array.len()), Validity::AllInvalid)
            .into_array();
    }

    let result_nullability = array.dtype().nullability() | value.dtype().nullability();

    match array.dtype() {
        DType::FixedSizeBinary(..) => vortex_panic!("FixedSizeBinary is not supported yet"),
        DType::Bool(_) => {
            let bool = value
                .as_bool()
                .value()
                .vortex_expect("nulls handled before");
            let bool_array = array
                .clone()
                .execute::<BoolArray>(ctx)
                .vortex_expect("to bool");
            compare_to(
                bool_array
                    .to_bit_buffer()
                    .iter()
                    .zip(
                        array
                            .validity()
                            .vortex_expect("validity_mask")
                            .execute_mask(array.len(), ctx)
                            .vortex_expect("Failed to compute validity mask")
                            .to_bit_buffer()
                            .iter(),
                    )
                    .map(|(b, v)| v.then_some(b)),
                bool,
                operator,
                result_nullability,
            )
        }
        DType::Primitive(p, _) => {
            let primitive = value.as_primitive();
            let primitive_array = array
                .clone()
                .execute::<PrimitiveArray>(ctx)
                .vortex_expect("to primitive");
            match_each_native_ptype!(p, |P| {
                let pval = primitive
                    .typed_value::<P>()
                    .vortex_expect("nulls handled before");
                compare_to(
                    primitive_array
                        .as_slice::<P>()
                        .iter()
                        .copied()
                        .zip(
                            array
                                .validity()
                                .vortex_expect("validity_mask")
                                .execute_mask(array.len(), ctx)
                                .vortex_expect("Failed to compute validity mask")
                                .to_bit_buffer()
                                .iter(),
                        )
                        .map(|(b, v)| v.then_some(NativeValue(b))),
                    NativeValue(pval),
                    operator,
                    result_nullability,
                )
            })
        }
        DType::Decimal(..) => {
            let decimal = value.as_decimal();
            let decimal_array = array
                .clone()
                .execute::<DecimalArray>(ctx)
                .vortex_expect("to decimal");
            match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                let dval = decimal
                    .decimal_value()
                    .vortex_expect("nulls handled before")
                    .cast::<D>()
                    .unwrap_or_else(|| vortex_panic!("todo: handle upcast of decimal array"));
                let buf = decimal_array.buffer::<D>();
                compare_to(
                    buf.as_slice()
                        .iter()
                        .copied()
                        .zip(
                            array
                                .validity()
                                .vortex_expect("validity_mask")
                                .execute_mask(array.len(), ctx)
                                .vortex_expect("Failed to compute validity mask")
                                .to_bit_buffer()
                                .iter(),
                        )
                        .map(|(b, v)| v.then_some(b)),
                    dval,
                    operator,
                    result_nullability,
                )
            })
        }
        DType::Utf8(_) => {
            let varbinview = array
                .clone()
                .execute::<VarBinViewArray>(ctx)
                .vortex_expect("to varbinview");
            let mask = varbinview
                .validity()
                .vortex_expect("validity")
                .execute_mask(varbinview.len(), ctx)
                .vortex_expect("varbinview mask");
            let values: Vec<Option<ByteBuffer>> = (0..varbinview.len())
                .map(|i| mask.value(i).then(|| varbinview.bytes_at(i)))
                .collect();
            let utf8_value = value.as_utf8();
            compare_to(
                values.iter().map(|v| {
                    v.as_ref()
                        .map(|b| unsafe { str::from_utf8_unchecked(b.as_slice()) })
                }),
                utf8_value.value().vortex_expect("nulls handled before"),
                operator,
                result_nullability,
            )
        }
        DType::Binary(_) => {
            let varbinview = array
                .clone()
                .execute::<VarBinViewArray>(ctx)
                .vortex_expect("to varbinview");
            let mask = varbinview
                .validity()
                .vortex_expect("validity")
                .execute_mask(varbinview.len(), ctx)
                .vortex_expect("varbinview mask");
            let values: Vec<Option<ByteBuffer>> = (0..varbinview.len())
                .map(|i| mask.value(i).then(|| varbinview.bytes_at(i)))
                .collect();
            let binary_value = value.as_binary();
            compare_to(
                values.iter().map(|v| v.as_deref()),
                binary_value.value().vortex_expect("nulls handled before"),
                operator,
                result_nullability,
            )
        }
        DType::List(..) | DType::FixedSizeList(..) | DType::Struct(..) => {
            let scalar_vals: Vec<Scalar> = (0..array.len())
                .map(|i| array.execute_scalar(i, ctx).vortex_expect("scalar_at"))
                .collect();
            BoolArray::from_iter(scalar_vals.iter().map(|v| {
                scalar_cmp(v, value, operator)
                    .vortex_expect("tried to compare different typed scalars")
                    .as_bool()
                    .value()
            }))
            .into_array()
        }
        d @ (DType::Null
        | DType::Map(..)
        | DType::Union(..)
        | DType::Variant(_)
        | DType::Extension(_)) => {
            unreachable!("DType {d} not supported for fuzzing")
        }
    }
}

fn compare_to<T: PartialOrd>(
    values: impl Iterator<Item = Option<T>>,
    cmp_value: T,
    operator: CompareOperator,
    nullability: Nullability,
) -> ArrayRef {
    let eval_fn = |v| match operator {
        CompareOperator::Eq => v == cmp_value,
        CompareOperator::NotEq => v != cmp_value,
        CompareOperator::Gt => v > cmp_value,
        CompareOperator::Gte => v >= cmp_value,
        CompareOperator::Lt => v < cmp_value,
        CompareOperator::Lte => v <= cmp_value,
    };

    if !nullability.is_nullable() {
        BoolArray::from_iter(
            values
                .map(|val| val.vortex_expect("non nullable"))
                .map(eval_fn),
        )
        .into_array()
    } else {
        BoolArray::from_iter(values.map(|val| val.map(eval_fn))).into_array()
    }
}

/// Apply fill_null on the canonical form of the array to get a consistent baseline.
/// This implementation manually fills null values for each canonical type
/// without using the fill_null method, to serve as an independent baseline for testing.
fn fill_null_canonical_array(
    canonical: Canonical,
    fill_value: &Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let result_nullability = fill_value.dtype().nullability();

    Ok(match canonical {
        Canonical::Null(array) => ConstantArray::new(fill_value.clone(), array.len()).into_array(),
        Canonical::Bool(array) => fill_bool_array(array, fill_value, result_nullability, ctx),
        Canonical::Primitive(array) => {
            fill_primitive_array(array, fill_value, result_nullability, ctx)
        }
        Canonical::Decimal(array) => fill_decimal_array(array, fill_value, result_nullability, ctx),
        Canonical::VarBinView(array) => {
            fill_varbinview_array(array, fill_value, result_nullability, ctx)
        }
        Canonical::FixedSizeBinary(_)
        | Canonical::Struct(_)
        | Canonical::List(_)
        | Canonical::Map(_)
        | Canonical::FixedSizeList(_)
        | Canonical::Extension(_) => canonical.into_array().fill_null(fill_value.clone())?,
        Canonical::Union(_) => {
            vortex_bail!("TODO(connor)[Union]: support Union arrays in the fill_null fuzzer")
        }
        Canonical::Variant(_) => unreachable!("Variant arrays are not fuzzed"),
    })
}

fn fill_bool_array(
    array: BoolArray,
    fill_value: &Scalar,
    result_nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let fill_bool = fill_value
        .as_bool()
        .value()
        .vortex_expect("cannot have null fill value");

    match array
        .validity()
        .vortex_expect("bool validity should be derivable in fuzz baseline")
    {
        Validity::NonNullable | Validity::AllValid => {
            BoolArray::new(array.into_bit_buffer(), result_nullability.into()).into_array()
        }
        Validity::AllInvalid => ConstantArray::new(fill_value.clone(), array.len()).into_array(),
        Validity::Array(validity_array) => {
            let validity_bool = validity_array
                .execute::<BoolArray>(ctx)
                .vortex_expect("validity to bool");
            let validity_bits = validity_bool.into_bit_buffer();
            let data_bits = array.into_bit_buffer();

            let new_bits = match data_bits.try_into_mut() {
                Ok(mut buf) => {
                    (!validity_bits)
                        .set_indices()
                        .for_each(|i| buf.set_to(i, fill_bool));
                    buf.freeze()
                }
                Err(data_bits) => {
                    if fill_bool {
                        data_bits | !validity_bits
                    } else {
                        data_bits & validity_bits
                    }
                }
            };

            BoolArray::new(new_bits, result_nullability.into()).into_array()
        }
    }
}

#[expect(clippy::cognitive_complexity)]
fn fill_primitive_array(
    array: PrimitiveArray,
    fill_value: &Scalar,
    result_nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    match_each_native_ptype!(array.ptype(), |T| {
        let fill_val = T::try_from(fill_value)
            .vortex_expect("fill value conversion should succeed in fuzz test");

        match array
            .validity()
            .vortex_expect("primitive validity should be derivable in fuzz baseline")
        {
            Validity::NonNullable | Validity::AllValid => {
                PrimitiveArray::new(array.to_buffer::<T>(), result_nullability.into()).into_array()
            }
            Validity::AllInvalid => {
                ConstantArray::new(fill_value.clone(), array.len()).into_array()
            }
            Validity::Array(validity_array) => {
                let validity_bool_array = validity_array
                    .execute::<BoolArray>(ctx)
                    .vortex_expect("validity to bool");
                let validity_bits = validity_bool_array.to_bit_buffer();
                let data_slice = array.as_slice::<T>();

                let mut new_data = Vec::with_capacity(array.len());
                for i in 0..array.len() {
                    if validity_bits.value(i) {
                        new_data.push(data_slice[i]);
                    } else {
                        new_data.push(fill_val);
                    }
                }

                PrimitiveArray::new::<T>(Buffer::from(new_data), result_nullability.into())
                    .into_array()
            }
        }
    })
}

fn fill_decimal_array(
    array: DecimalArray,
    fill_value: &Scalar,
    result_nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let decimal_dtype = array.decimal_dtype();
    let decimal_scalar = fill_value.as_decimal();

    match_each_decimal_value_type!(array.values_type(), |D| {
        let fill_val = D::try_from(decimal_scalar)
            .vortex_expect("decimal fill value conversion should succeed in fuzz test");

        match array
            .validity()
            .vortex_expect("decimal validity should be derivable in fuzz baseline")
        {
            Validity::NonNullable | Validity::AllValid => DecimalArray::new(
                array.buffer::<D>(),
                decimal_dtype,
                result_nullability.into(),
                ctx,
            )
            .into_array(),
            Validity::AllInvalid => {
                ConstantArray::new(fill_value.clone(), array.len()).into_array()
            }
            Validity::Array(validity_array) => {
                let validity_bool_array = validity_array
                    .execute::<BoolArray>(ctx)
                    .vortex_expect("validity to bool");
                let validity_bits = validity_bool_array.to_bit_buffer();
                let data_buffer = array.buffer::<D>();

                let mut new_data = BufferMut::with_capacity(array.len());
                for i in 0..array.len() {
                    if validity_bits.value(i) {
                        new_data.push(data_buffer[i]);
                    } else {
                        new_data.push(fill_val);
                    }
                }

                DecimalArray::try_new(
                    new_data.freeze(),
                    decimal_dtype,
                    result_nullability.into(),
                    ctx,
                )
                .vortex_expect("DecimalArray creation should succeed in fuzz test")
                .into_array()
            }
        }
    })
}

fn fill_varbinview_array(
    array: VarBinViewArray,
    fill_value: &Scalar,
    result_nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let array_ref = array.clone().into_array();
    match array
        .validity()
        .vortex_expect("varbinview validity should be derivable in fuzz baseline")
    {
        Validity::NonNullable | Validity::AllValid => array.into_array(),
        Validity::AllInvalid => ConstantArray::new(fill_value.clone(), array.len()).into_array(),
        Validity::Array(validity_array) => {
            let validity_bool_array = validity_array
                .execute::<BoolArray>(ctx)
                .vortex_expect("validity to bool");
            let validity_bits = validity_bool_array.to_bit_buffer();

            match array.dtype() {
                DType::Utf8(_) => {
                    let fill_str = fill_value
                        .as_utf8()
                        .value()
                        .vortex_expect("cannot have null fill value");
                    let strings: Vec<String> = (0..array.len())
                        .map(|i| {
                            if validity_bits.value(i) {
                                array_ref
                                    .execute_scalar(i, ctx)
                                    .vortex_expect("scalar_at")
                                    .as_utf8()
                                    .value()
                                    .vortex_expect("cannot have null valid value")
                                    .to_string()
                            } else {
                                fill_str.to_string()
                            }
                        })
                        .collect();
                    let string_refs: Vec<&str> = strings.iter().map(|s| s.as_str()).collect();
                    let result = VarBinViewArray::from_iter_str(string_refs).into_array();
                    if result_nullability == Nullability::Nullable {
                        let result_vbv = result
                            .clone()
                            .execute::<VarBinViewArray>(ctx)
                            .vortex_expect("to varbinview");
                        VarBinViewArray::new_handle(
                            result_vbv.views_handle().clone(),
                            Arc::clone(result_vbv.data_buffers()),
                            result.dtype().as_nullable(),
                            result_nullability.into(),
                        )
                        .into_array()
                    } else {
                        result
                    }
                }
                DType::Binary(_) => {
                    let fill_bytes = fill_value
                        .as_binary()
                        .value()
                        .vortex_expect("cannot have null fill value");
                    let binaries: Vec<Vec<u8>> = (0..array.len())
                        .map(|i| {
                            if validity_bits.value(i) {
                                array_ref
                                    .execute_scalar(i, ctx)
                                    .vortex_expect("scalar_at")
                                    .as_binary()
                                    .value()
                                    .vortex_expect("cannot have null valid value")
                                    .to_vec()
                            } else {
                                fill_bytes.to_vec()
                            }
                        })
                        .collect();
                    let binary_refs: Vec<&[u8]> = binaries.iter().map(|b| b.as_slice()).collect();
                    let result = VarBinViewArray::from_iter_bin(binary_refs).into_array();
                    if result_nullability == Nullability::Nullable {
                        let result_vbv = result
                            .clone()
                            .execute::<VarBinViewArray>(ctx)
                            .vortex_expect("to varbinview");
                        VarBinViewArray::new_handle(
                            result_vbv.views_handle().clone(),
                            Arc::clone(result_vbv.data_buffers()),
                            result.dtype().as_nullable(),
                            result_nullability.into(),
                        )
                        .into_array()
                    } else {
                        result
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

fn filter_canonical_array(
    array: &ArrayRef,
    filter: &[bool],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = if array.dtype().is_nullable() {
        let validity_buff = array
            .validity()?
            .execute_mask(array.len(), ctx)?
            .to_bit_buffer();
        Validity::from_iter(
            filter
                .iter()
                .zip(validity_buff.iter())
                .filter(|(f, _)| **f)
                .map(|(_, v)| v),
        )
    } else {
        Validity::NonNullable
    };

    match array.dtype() {
        DType::Bool(_) => {
            let bool_array = array.clone().execute::<BoolArray>(ctx)?;
            Ok(BoolArray::new(
                BitBuffer::from_iter(
                    filter
                        .iter()
                        .zip(bool_array.to_bit_buffer().iter())
                        .filter(|(f, _)| **f)
                        .map(|(_, v)| v),
                ),
                validity,
            )
            .into_array())
        }
        DType::Primitive(p, _) => match_each_native_ptype!(p, |P| {
            let primitive_array = array.clone().execute::<PrimitiveArray>(ctx)?;
            Ok(PrimitiveArray::new(
                filter
                    .iter()
                    .zip(primitive_array.as_slice::<P>().iter().copied())
                    .filter(|(f, _)| **f)
                    .map(|(_, v)| v)
                    .collect::<Buffer<_>>(),
                validity,
            )
            .into_array())
        }),
        DType::Decimal(d, _) => {
            let decimal_array = array.clone().execute::<DecimalArray>(ctx)?;
            match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                let buf = decimal_array.buffer::<D>();
                Ok(DecimalArray::new(
                    filter
                        .iter()
                        .zip(buf.as_slice().iter().copied())
                        .filter(|(f, _)| **f)
                        .map(|(_, v)| v)
                        .collect::<Buffer<_>>(),
                    *d,
                    validity,
                    ctx,
                )
                .into_array())
            })
        }
        DType::Utf8(_) | DType::Binary(_) => {
            let utf8 = array.clone().execute::<VarBinViewArray>(ctx)?;
            let mask = utf8.validity()?.execute_mask(utf8.len(), ctx)?;
            let values = (0..utf8.len())
                .zip(filter.iter())
                .filter(|(_, f)| **f)
                .map(|(i, _)| mask.value(i).then(|| utf8.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            Ok(VarBinViewArray::from_iter(values, array.dtype().clone()).into_array())
        }
        DType::List(..) | DType::FixedSizeList(..) => {
            let mut indices = Vec::new();
            for (idx, bool) in filter.iter().enumerate() {
                if *bool {
                    indices.push(idx);
                }
            }
            take_canonical_array_non_nullable_indices(array, indices.as_slice(), ctx)
        }
        DType::Struct(..) => {
            let struct_array = array.clone().execute::<StructArray>(ctx)?;
            let filtered_children = struct_array
                .iter_unmasked_fields()
                .map(|c| filter_canonical_array(c, filter, ctx))
                .collect::<VortexResult<Vec<_>>>()?;

            StructArray::try_new_with_dtype(
                filtered_children,
                struct_array.struct_fields().clone(),
                filter.iter().filter(|b| **b).map(|b| *b as usize).sum(),
                validity,
            )
            .map(|a| a.into_array())
        }
        DType::Null | DType::FixedSizeBinary(..) | DType::Map(..) | DType::Extension(_) => {
            let mut builder = builder_with_capacity_in(
                array.dtype(),
                filter.iter().filter(|b| **b).count(),
                ctx.allocator(),
            );
            for (idx, keep) in filter.iter().enumerate() {
                if *keep {
                    builder.append_scalar(&array.execute_scalar(idx, ctx)?)?;
                }
            }
            Ok(builder.finish())
        }
        DType::Union(..) => {
            let kept = (0..filter.len())
                .filter(|&idx| filter[idx])
                .collect::<Vec<_>>();
            take_canonical_array_non_nullable_indices(array, &kept, ctx)
        }
        d @ DType::Variant(_) => unreachable!("DType {d} not supported for fuzzing"),
    }
}

/// Apply a logical AND of a validity and a mask.
/// This needs to be coherent with applications of Mask.
/// The result is always nullable. The result has the same length as self.
#[inline]
fn mask_validity(validity: &Validity, mask: &Mask, ctx: &mut ExecutionCtx) -> Validity {
    let out = match mask.bit_buffer() {
        AllOr::All => validity.clone().into_nullable(),
        AllOr::None => Validity::AllInvalid,
        AllOr::Some(make_valid) => match validity {
            Validity::AllInvalid => Validity::AllInvalid,
            Validity::NonNullable | Validity::AllValid => {
                Validity::from_bit_buffer(make_valid.clone(), Nullability::Nullable)
            }
            Validity::Array(is_valid) => {
                let is_valid = is_valid
                    .clone()
                    .execute::<BoolArray>(ctx)
                    .vortex_expect("validity to bool");
                Validity::from_bit_buffer(
                    is_valid.to_bit_buffer() & make_valid,
                    Nullability::Nullable,
                )
            }
        },
    };

    tracing::debug!(validity = ?validity, mask = ?mask, out = ?out, "generated fuzzer mask");
    out
}

/// Apply mask on the canonical form of the array to get a consistent baseline.
/// This implementation manually applies the mask to each canonical type
/// without using the mask_fn method, to serve as an independent baseline for testing.
fn mask_canonical_array(
    canonical: Canonical,
    mask: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    Ok(match canonical {
        Canonical::Null(array) => {
            // Null arrays are already all invalid, masking has no effect
            array.into_array()
        }
        Canonical::Bool(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            BoolArray::new(array.to_bit_buffer(), new_validity).into_array()
        }
        Canonical::Primitive(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            PrimitiveArray::from_buffer_handle(
                array.buffer_handle().clone(),
                array.ptype(),
                new_validity,
            )
            .into_array()
        }
        Canonical::Decimal(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            match_each_decimal_value_type!(array.values_type(), |D| {
                DecimalArray::new(
                    array.buffer::<D>(),
                    array.decimal_dtype(),
                    new_validity,
                    ctx,
                )
                .into_array()
            })
        }
        Canonical::VarBinView(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            VarBinViewArray::new_handle(
                array.views_handle().clone(),
                Arc::clone(array.data_buffers()),
                array.dtype().with_nullability(new_validity.nullability()),
                new_validity,
            )
            .into_array()
        }
        Canonical::FixedSizeBinary(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            FixedSizeBinaryArray::try_new_handle(
                array.buffer_handle().clone(),
                array.byte_width(),
                new_validity,
                array.len(),
            )?
            .into_array()
        }
        Canonical::List(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);

            // SAFETY: Since we are only masking the validity and everything else comes from an
            // already valid `ListViewArray`, all of the invariants are still upheld.
            unsafe {
                ListViewArray::new_unchecked(
                    array.elements().clone(),
                    array.offsets().clone(),
                    array.sizes().clone(),
                    new_validity,
                )
                .with_zero_copy_to_list(array.is_zero_copy_to_list())
            }
            .into_array()
        }
        Canonical::FixedSizeList(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            FixedSizeListArray::new(
                array.elements().clone(),
                array.list_size(),
                new_validity,
                array.len(),
            )
            .into_array()
        }
        Canonical::Struct(array) => {
            let new_validity = mask_validity(&array.validity()?, mask, ctx);
            StructArray::try_new_with_dtype(
                array.iter_unmasked_fields().cloned(),
                array.struct_fields().clone(),
                array.len(),
                new_validity,
            )
            .vortex_expect("StructArray creation should succeed in fuzz test")
            .into_array()
        }
        Canonical::Map(array) => {
            let result_dtype = array.dtype().as_nullable();
            let mut builder = builder_with_capacity_in(&result_dtype, array.len(), ctx.allocator());
            for idx in 0..array.len() {
                if mask.value(idx) {
                    builder.append_scalar(&array.execute_scalar(idx, ctx)?.cast(&result_dtype)?)?;
                } else {
                    builder.append_null();
                }
            }
            builder.finish()
        }
        Canonical::Extension(array) => {
            let storage_canonical = array.storage_array().clone().execute::<Canonical>(ctx)?;
            let masked_storage = mask_canonical_array(storage_canonical, mask, ctx)
                .vortex_expect("mask_canonical_array should succeed in fuzz test");

            let ext_dtype = array
                .ext_dtype()
                .with_nullability(masked_storage.dtype().nullability());
            ExtensionArray::new(ext_dtype, masked_storage).into_array()
        }
        Canonical::Union(_) => {
            vortex_bail!("TODO(connor)[Union]: support Union arrays in the mask fuzzer")
        }
        Canonical::Variant(_) => unreachable!("Variant arrays are not fuzzed"),
    })
}

/// Compute min_max on the canonical form of the array to get a consistent baseline.
fn min_max_canonical_array(
    canonical: Canonical,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<MinMaxResult>> {
    min_max(
        &canonical.into_array(),
        ctx,
        NumericalAggregateOpts::default(),
    )
}

/// Baseline implementation of scalar_at that works on canonical arrays.
/// This implementation manually extracts the scalar value from each canonical type
/// without using the scalar_at method, to serve as an independent baseline for testing.
fn scalar_at_canonical_array(
    canonical: Canonical,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let canonical_ref = canonical.clone().into_array();
    if canonical_ref.is_invalid(index, ctx)? {
        return Ok(Scalar::null(canonical_ref.dtype().clone()));
    }
    Ok(match canonical {
        Canonical::Null(_array) => Scalar::null(DType::Null),
        Canonical::Bool(array) => Scalar::bool(
            array.to_bit_buffer().value(index),
            array.dtype().nullability(),
        ),
        Canonical::Primitive(array) => {
            match_each_native_ptype!(array.ptype(), |T| {
                Scalar::primitive(array.as_slice::<T>()[index], array.dtype().nullability())
            })
        }
        Canonical::Decimal(array) => {
            match_each_decimal_value_type!(array.values_type(), |D| {
                Scalar::try_decimal(
                    DecimalValue::from(array.buffer::<D>()[index]),
                    array.decimal_dtype(),
                    array.dtype().nullability(),
                )?
            })
        }
        Canonical::VarBinView(array) => varbin_scalar(array.bytes_at(index), array.dtype()),
        Canonical::FixedSizeBinary(array) => Scalar::try_new(
            array.dtype().clone(),
            Some(ScalarValue::Binary(array.value(index).to_vec().into())),
        )?,
        Canonical::List(array) => {
            let list = array.list_elements_at(index, ctx)?;
            let children: Vec<Scalar> = (0..list.len())
                .map(|i| {
                    let canonical = list
                        .clone()
                        .execute::<Canonical>(ctx)
                        .vortex_expect("to_canonical should succeed in fuzz test");
                    scalar_at_canonical_array(canonical, i, ctx)
                        .vortex_expect("scalar_at_canonical_array should succeed in fuzz test")
                })
                .collect();
            Scalar::list(
                Arc::new(list.dtype().clone()),
                children,
                array.dtype().nullability(),
            )
        }
        Canonical::FixedSizeList(array) => {
            let list = array.fixed_size_list_elements_at(index)?;
            let children: Vec<Scalar> = (0..list.len())
                .map(|i| {
                    let canonical = list
                        .clone()
                        .execute::<Canonical>(ctx)
                        .vortex_expect("to_canonical should succeed in fuzz test");
                    scalar_at_canonical_array(canonical, i, ctx)
                        .vortex_expect("scalar_at_canonical_array should succeed in fuzz test")
                })
                .collect();
            Scalar::fixed_size_list(list.dtype().clone(), children, array.dtype().nullability())
        }
        Canonical::Struct(array) => {
            let field_scalars: Vec<Scalar> = array
                .iter_unmasked_fields()
                .map(|field| {
                    let canonical = field
                        .clone()
                        .execute::<Canonical>(ctx)
                        .vortex_expect("to_canonical should succeed in fuzz test");
                    scalar_at_canonical_array(canonical, index, ctx)
                        .vortex_expect("scalar_at_canonical_array should succeed in fuzz test")
                })
                .collect();
            Scalar::struct_(array.dtype().clone(), field_scalars)
        }
        Canonical::Extension(array) => {
            let storage_canonical = array.storage_array().clone().execute::<Canonical>(ctx)?;
            let storage_scalar = scalar_at_canonical_array(storage_canonical, index, ctx)?;
            Scalar::extension_ref(array.ext_dtype().clone(), storage_scalar)
        }
        Canonical::Union(_) => {
            vortex_bail!("TODO(connor)[Union]: support Union arrays in the scalar_at fuzzer")
        }
        Canonical::Map(array) => {
            let entries = array.entries_at(index, ctx)?.execute::<StructArray>(ctx)?;
            let keys = entries
                .unmasked_field(0)
                .clone()
                .execute::<Canonical>(ctx)?;
            let values = entries
                .unmasked_field(1)
                .clone()
                .execute::<Canonical>(ctx)?;
            let pairs = (0..entries.len())
                .map(|entry_index| {
                    Ok((
                        scalar_at_canonical_array(keys.clone(), entry_index, ctx)?,
                        scalar_at_canonical_array(values.clone(), entry_index, ctx)?,
                    ))
                })
                .collect::<VortexResult<Vec<_>>>()?;
            Scalar::try_map(array.dtype().clone(), pairs)?
        }
        Canonical::Variant(_) => unreachable!("Variant arrays are not fuzzed"),
    })
}

// Count the insertion boundary directly instead of reusing production binary search.
fn linear_search(
    comparisons: impl Iterator<Item = Ordering>,
    side: SearchSortedSide,
) -> SearchResult {
    let mut less = 0;
    let mut equal = 0;
    for comparison in comparisons {
        match comparison {
            Ordering::Less => less += 1,
            Ordering::Equal => equal += 1,
            Ordering::Greater => {}
        }
    }
    let index = less
        + if side == SearchSortedSide::Right {
            equal
        } else {
            0
        };
    if equal == 0 {
        SearchResult::NotFound(index)
    } else {
        SearchResult::Found(index)
    }
}

fn search_sorted_canonical_array(
    array: &ArrayRef,
    scalar: &Scalar,
    side: SearchSortedSide,
    ctx: &mut ExecutionCtx,
) -> VortexResult<SearchResult> {
    match array.dtype() {
        DType::FixedSizeBinary(..) => vortex_bail!("FixedSizeBinary is not supported yet"),
        DType::Bool(_) => {
            let bool_array = array.clone().execute::<BoolArray>(ctx)?;
            let validity = bool_array
                .as_ref()
                .validity()?
                .execute_mask(bool_array.as_ref().len(), ctx)?
                .to_bit_buffer();
            let opt_values = bool_array
                .to_bit_buffer()
                .iter()
                .zip(validity.iter())
                .map(|(b, v)| v.then_some(b))
                .collect::<Vec<_>>();
            let to_find = scalar.try_into()?;
            Ok(linear_search(
                opt_values.iter().map(|value| value.cmp(&Some(to_find))),
                side,
            ))
        }
        DType::Primitive(p, _) => {
            let primitive_array = array.clone().execute::<PrimitiveArray>(ctx)?;
            let validity = primitive_array
                .as_ref()
                .validity()?
                .execute_mask(primitive_array.as_ref().len(), ctx)?
                .to_bit_buffer();
            match_each_native_ptype!(p, |P| {
                let opt_values = primitive_array
                    .as_slice::<P>()
                    .iter()
                    .copied()
                    .zip(validity.iter())
                    .map(|(b, v)| v.then_some(b))
                    .collect::<Vec<_>>();
                let to_find: P = scalar.try_into()?;
                Ok(linear_search(
                    opt_values.iter().map(|value| match value {
                        None => Ordering::Less,
                        Some(value) => value.total_compare(to_find),
                    }),
                    side,
                ))
            })
        }
        DType::Decimal(d, _) => {
            let decimal_array = array.clone().execute::<DecimalArray>(ctx)?;
            let validity = decimal_array
                .as_ref()
                .validity()?
                .execute_mask(decimal_array.as_ref().len(), ctx)?
                .to_bit_buffer();
            match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                let buf = decimal_array.buffer::<D>();
                let opt_values = buf
                    .as_slice()
                    .iter()
                    .copied()
                    .zip(validity.iter())
                    .map(|(b, v)| v.then_some(b))
                    .collect::<Vec<_>>();
                let to_find: D = scalar
                    .as_decimal()
                    .decimal_value()
                    .map(|v| {
                        v.cast::<D>().ok_or_else(|| {
                            vortex_err!("cannot cast value {v} to decimal value type {d}")
                        })
                    })
                    .transpose()?
                    .ok_or_else(|| vortex_err!("unexpected null scalar"))?;
                Ok(linear_search(
                    opt_values.iter().map(|value| value.cmp(&Some(to_find))),
                    side,
                ))
            })
        }
        DType::Utf8(_) | DType::Binary(_) => {
            let utf8 = array.clone().execute::<VarBinViewArray>(ctx)?;
            let mask = utf8.validity()?.execute_mask(utf8.len(), ctx)?;
            let opt_values = (0..utf8.len())
                .map(|i| mask.value(i).then(|| utf8.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            let to_find = if matches!(array.dtype(), DType::Utf8(_)) {
                BufferString::try_from(scalar)?.as_str().as_bytes().to_vec()
            } else {
                ByteBuffer::try_from(scalar)?.to_vec()
            };
            let to_find = Some(to_find);
            Ok(linear_search(
                opt_values.iter().map(|value| value.cmp(&to_find)),
                side,
            ))
        }
        DType::List(..) | DType::FixedSizeList(..) | DType::Struct(..) => {
            let scalar_vals = (0..array.len())
                .map(|i| array.execute_scalar(i, ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            scalar_vals.search_sorted(&scalar.cast(array.dtype())?, side)
        }
        d @ (DType::Null
        | DType::Map(..)
        | DType::Union(..)
        | DType::Variant(_)
        | DType::Extension(_)) => {
            unreachable!("DType {d} not supported for fuzzing")
        }
    }
}

fn slice_canonical_array(
    array: &ArrayRef,
    start: usize,
    stop: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = if array.dtype().is_nullable() {
        let bool_buff = array
            .validity()?
            .execute_mask(array.len(), ctx)?
            .to_bit_buffer();
        Validity::from(bool_buff.slice(start..stop))
    } else {
        Validity::NonNullable
    };

    match array.dtype() {
        DType::Bool(_) => {
            let bool_array = array.clone().execute::<BoolArray>(ctx)?;
            let sliced_bools = bool_array.to_bit_buffer().slice(start..stop);
            Ok(BoolArray::new(sliced_bools, validity).into_array())
        }
        DType::Primitive(p, _) => {
            let primitive_array = array.clone().execute::<PrimitiveArray>(ctx)?;
            match_each_native_ptype!(p, |P| {
                Ok(PrimitiveArray::new(
                    primitive_array.to_buffer::<P>().slice(start..stop),
                    validity,
                )
                .into_array())
            })
        }
        DType::Decimal(decimal_dtype, _) => {
            let decimal_array = array.clone().execute::<DecimalArray>(ctx)?;
            Ok(
                match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                    DecimalArray::new(
                        decimal_array.buffer::<D>().slice(start..stop),
                        *decimal_dtype,
                        validity,
                        ctx,
                    )
                })
                .into_array(),
            )
        }
        DType::Utf8(_) | DType::Binary(_) => {
            let utf8 = array.clone().execute::<VarBinViewArray>(ctx)?;
            let mask = utf8.validity()?.execute_mask(utf8.len(), ctx)?;
            let values = (0..utf8.len())
                .map(|i| mask.value(i).then(|| utf8.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            Ok(VarBinViewArray::from_iter(
                values[start..stop].iter().cloned(),
                array.dtype().clone(),
            )
            .into_array())
        }
        DType::List(..) => {
            let list_array = array.clone().execute::<ListViewArray>(ctx)?;

            let offsets = slice_canonical_array(list_array.offsets(), start, stop, ctx)?;
            let sizes = slice_canonical_array(list_array.sizes(), start, stop, ctx)?;

            // Since the list view elements can be stored out of order, we cannot slice it.
            let elements = list_array.elements().clone();

            // SAFETY: If the array was already zero-copyable to list, slicing the offsets and sizes
            // only causes there to be leading and trailing garbage data, which is still
            // zero-copyable to a `ListArray`.
            Ok(unsafe {
                ListViewArray::new_unchecked(elements, offsets, sizes, validity)
                    .with_zero_copy_to_list(list_array.is_zero_copy_to_list())
            }
            .into_array())
        }
        DType::FixedSizeList(..) => {
            let fsl_array = array.clone().execute::<FixedSizeListArray>(ctx)?;
            let list_size = fsl_array.list_size() as usize;
            let elements = slice_canonical_array(
                fsl_array.elements(),
                start * list_size,
                stop * list_size,
                ctx,
            )?;
            let new_len = stop - start;

            FixedSizeListArray::try_new(elements, fsl_array.list_size(), validity, new_len)
                .map(|a| a.into_array())
        }
        DType::Struct(..) => {
            let struct_array = array.clone().execute::<StructArray>(ctx)?;
            let sliced_children = struct_array
                .iter_unmasked_fields()
                .map(|c| slice_canonical_array(c, start, stop, ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            StructArray::try_new_with_dtype(
                sliced_children,
                struct_array.struct_fields().clone(),
                stop - start,
                validity,
            )
            .map(|a| a.into_array())
        }
        DType::Null | DType::FixedSizeBinary(..) | DType::Map(..) | DType::Extension(_) => {
            let mut builder =
                builder_with_capacity_in(array.dtype(), stop - start, ctx.allocator());
            for idx in start..stop {
                builder.append_scalar(&array.execute_scalar(idx, ctx)?)?;
            }
            Ok(builder.finish())
        }
        DType::Union(..) => take_canonical_array_non_nullable_indices(
            array,
            &(start..stop).collect::<Vec<_>>(),
            ctx,
        ),
        d @ DType::Variant(_) => unreachable!("DType {d} not supported for fuzzing"),
    }
}

fn sort_canonical_array(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    match array.dtype() {
        DType::FixedSizeBinary(..) => vortex_bail!("FixedSizeBinary is not supported yet"),
        DType::Bool(_) => {
            let bool_array = array.clone().execute::<BoolArray>(ctx)?;
            let mut opt_values = bool_array
                .to_bit_buffer()
                .iter()
                .zip(
                    bool_array
                        .as_ref()
                        .validity()?
                        .execute_mask(bool_array.as_ref().len(), ctx)?
                        .to_bit_buffer()
                        .iter(),
                )
                .map(|(b, v)| v.then_some(b))
                .collect::<Vec<_>>();
            opt_values.sort();
            Ok(BoolArray::from_iter(opt_values).into_array())
        }
        DType::Primitive(p, _) => {
            let primitive_array = array.clone().execute::<PrimitiveArray>(ctx)?;
            match_each_native_ptype!(p, |P| {
                let mut opt_values = primitive_array
                    .as_slice::<P>()
                    .iter()
                    .copied()
                    .zip(
                        primitive_array
                            .as_ref()
                            .validity()?
                            .execute_mask(primitive_array.as_ref().len(), ctx)?
                            .to_bit_buffer()
                            .iter(),
                    )
                    .map(|(p, v)| v.then_some(p))
                    .collect::<Vec<_>>();
                sort_primitive_slice(&mut opt_values);
                Ok(PrimitiveArray::from_option_iter(opt_values).into_array())
            })
        }
        DType::Decimal(d, _) => {
            let decimal_array = array.clone().execute::<DecimalArray>(ctx)?;
            match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                let buf = decimal_array.buffer::<D>();
                let mut opt_values = buf
                    .as_slice()
                    .iter()
                    .copied()
                    .zip(
                        decimal_array
                            .as_ref()
                            .validity()?
                            .execute_mask(decimal_array.as_ref().len(), ctx)?
                            .to_bit_buffer()
                            .iter(),
                    )
                    .map(|(p, v)| v.then_some(p))
                    .collect::<Vec<_>>();
                opt_values.sort();
                Ok(DecimalArray::from_option_iter(opt_values, *d).into_array())
            })
        }
        DType::Utf8(_) | DType::Binary(_) => {
            let utf8 = array.clone().execute::<VarBinViewArray>(ctx)?;
            let mask = utf8.validity()?.execute_mask(utf8.len(), ctx)?;
            let mut opt_values = (0..utf8.len())
                .map(|i| mask.value(i).then(|| utf8.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            opt_values.sort();
            Ok(VarBinViewArray::from_iter(opt_values, array.dtype().clone()).into_array())
        }
        DType::List(..) | DType::FixedSizeList(..) | DType::Struct(..) => {
            let mut sort_indices = (0..array.len()).collect::<Vec<_>>();
            sort_indices.sort_by(|a, b| {
                let lhs = array.execute_scalar(*a, ctx).vortex_expect("scalar_at");
                let rhs = array.execute_scalar(*b, ctx).vortex_expect("scalar_at");
                lhs.partial_cmp(&rhs)
                    .vortex_expect("must be a valid comparison")
            });
            take_canonical_array_non_nullable_indices(array, &sort_indices, ctx)
        }
        d @ (DType::Null
        | DType::Map(..)
        | DType::Union(..)
        | DType::Variant(_)
        | DType::Extension(_)) => {
            unreachable!("DType {d} not supported for fuzzing")
        }
    }
}

fn sort_primitive_slice<T: NativePType>(values: &mut [Option<T>]) {
    values.sort_by(|a, b| match (a, b) {
        (Some(sa), Some(sb)) => sa.total_compare(*sb),
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
    });
}

/// Reference sum independent of grouping and addition order.
/// Returns `None` for floats or mixed-sign inputs whose positive or negative subtotal overflows
/// the native accumulator or decimal precision. Single-sign overflow returns a null scalar;
/// empty and all-null inputs return zero, matching `sum`.
fn sum_canonical_array(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<Scalar>> {
    match array.dtype() {
        DType::Bool(_) => accumulate::<u64>(array, |_| true, Scalar::from, ctx),
        DType::Primitive(ptype, _) if ptype.is_unsigned_int() => {
            accumulate::<u64>(array, |_| true, Scalar::from, ctx)
        }
        DType::Primitive(ptype, _) if ptype.is_signed_int() => {
            accumulate::<i64>(array, |_| true, Scalar::from, ctx)
        }
        DType::Primitive(..) => Ok(None),
        DType::Decimal(input_dtype, _) => {
            let output_dtype = DecimalDType::new(
                (input_dtype.precision() + 10).min(MAX_PRECISION),
                input_dtype.scale(),
            );
            let limit = i256::from_i128(10)
                .checked_pow(output_dtype.precision().into())
                .vortex_expect("10^76 fits in i256");
            let values_type = output_dtype.canonical_values_type();
            match_each_decimal_value_type!(values_type, |I| {
                let limit = <I as BigCast>::from(limit)
                    .vortex_expect("precision limit fits native accumulator");
                accumulate::<I>(
                    array,
                    |&value| -limit < value && value < limit,
                    |value| match value {
                        Some(value) => Scalar::decimal(
                            DecimalValue::from(value),
                            output_dtype,
                            Nullability::Nullable,
                        ),
                        None => Scalar::null(DType::Decimal(output_dtype, Nullability::Nullable)),
                    },
                    ctx,
                )
            })
        }
        _ => vortex_bail!("Unsupported sum dtype: {}", array.dtype()),
    }
}

/// Sum positive and negative values separately to bound every possible partial sum.
/// Reject overflowing bounds with mixed signs, since cancellation can make overflow depend on
/// grouping or addition order.
fn accumulate<T>(
    array: &ArrayRef,
    fits: impl Fn(&T) -> bool,
    scalar: impl Fn(Option<T>) -> Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>>
where
    T: BigCast + Copy + Zero + CheckedAdd + PartialOrd,
{
    let values = native_values::<T>(array, ctx)?;
    let positive = values
        .iter()
        .copied()
        .filter(|&value| value > T::zero())
        .try_fold(T::zero(), |sum, value| sum.checked_add(&value))
        .filter(&fits);
    let negative = values
        .iter()
        .copied()
        .filter(|&value| value < T::zero())
        .try_fold(T::zero(), |sum, value| sum.checked_add(&value))
        .filter(&fits);

    let value = match (positive, negative) {
        (Some(positive), Some(negative)) => positive.checked_add(&negative),
        (None, Some(negative)) if negative.is_zero() => None,
        (Some(positive), None) if positive.is_zero() => None,
        _ => return Ok(None),
    };
    Ok(Some(scalar(value)))
}

fn native_values<T: BigCast>(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Vec<T>> {
    let canonical = array.clone().execute::<Canonical>(ctx)?;
    let valid = canonical
        .clone()
        .into_array()
        .validity()?
        .execute_mask(canonical.len(), ctx)?
        .to_bit_buffer();
    if valid.true_count() == 0 {
        return Ok(Vec::new());
    }
    Ok(match canonical {
        Canonical::Bool(array) => vec![
            T::from((array.to_bit_buffer() & valid).true_count() as u64)
                .vortex_expect("boolean count fits accumulator"),
        ],
        Canonical::Primitive(array) => match_each_integer_ptype!(array.ptype(), |P| {
            array
                .as_slice::<P>()
                .iter()
                .zip(valid.iter())
                .filter_map(|(&value, valid)| valid.then_some(value))
                .map(|value| T::from(value).vortex_expect("integer value fits accumulator"))
                .collect()
        }),
        Canonical::Decimal(array) => match_each_decimal_value_type!(array.values_type(), |D| {
            array
                .buffer::<D>()
                .iter()
                .zip(valid.iter())
                .filter_map(|(&value, valid)| valid.then_some(value))
                .map(|value| T::from(value).vortex_expect("decimal value fits accumulator"))
                .collect()
        }),
        _ => vortex_bail!("Unsupported sum dtype: {}", array.dtype()),
    })
}

fn take_canonical_array_non_nullable_indices(
    array: &ArrayRef,
    indices: &[usize],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    take_canonical_array(
        array,
        indices
            .iter()
            .map(|i| Some(*i))
            .collect::<Vec<_>>()
            .as_slice(),
        ctx,
    )
}

fn take_canonical_array(
    array: &ArrayRef,
    indices: &[Option<usize>],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullable: Nullability = indices.contains(&None).into();

    let validity = if array.dtype().is_nullable() || nullable == Nullability::Nullable {
        let validity_idx = array
            .validity()?
            .execute_mask(array.len(), ctx)?
            .to_bit_buffer();

        Validity::from_iter(
            indices
                .iter()
                .map(|i| i.is_some_and(|i| validity_idx.value(i))),
        )
    } else {
        Validity::NonNullable
    };

    let indices_non_opt = indices.iter().map(|i| i.unwrap_or(0)).collect::<Vec<_>>();
    let indices_slice_non_opt = indices_non_opt.as_slice();

    match array.dtype() {
        DType::Bool(_) => {
            let bool_array = array.clone().execute::<BoolArray>(ctx)?;
            let vec_values = bool_array.to_bit_buffer().iter().collect::<Vec<_>>();
            Ok(BoolArray::new(
                indices_slice_non_opt
                    .iter()
                    .map(|i| vec_values[*i])
                    .collect(),
                validity,
            )
            .into_array())
        }
        DType::Primitive(p, _) => {
            let primitive_array = array.clone().execute::<PrimitiveArray>(ctx)?;
            match_each_native_ptype!(p, |P| {
                Ok(take_primitive::<P>(
                    primitive_array,
                    validity,
                    indices_slice_non_opt,
                ))
            })
        }
        DType::Decimal(d, _) => {
            let decimal_array = array.clone().execute::<DecimalArray>(ctx)?;

            match_each_decimal_value_type!(decimal_array.values_type(), |D| {
                Ok(take_decimal::<D>(
                    decimal_array,
                    d,
                    validity,
                    indices_slice_non_opt,
                    ctx,
                ))
            })
        }
        DType::Utf8(_) | DType::Binary(_) => {
            let utf8 = array.clone().execute::<VarBinViewArray>(ctx)?;
            let mask = utf8.validity()?.execute_mask(utf8.len(), ctx)?;
            let values = (0..utf8.len())
                .map(|i| mask.value(i).then(|| utf8.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            Ok(VarBinViewArray::from_iter(
                indices
                    .iter()
                    .map(|i| i.and_then(|idx| values[idx].clone())),
                array.dtype().clone().union_nullability(nullable),
            )
            .into_array())
        }
        DType::List(..) | DType::FixedSizeList(..) => {
            let mut builder = builder_with_capacity_in(
                &array.dtype().union_nullability(nullable),
                indices_slice_non_opt.len(),
                ctx.allocator(),
            );
            for idx in indices {
                if let Some(idx) = idx {
                    builder.append_scalar(
                        &array
                            .execute_scalar(*idx, ctx)?
                            .cast(&array.dtype().union_nullability(nullable))
                            .vortex_expect("cannot cast scalar nullability"),
                    )?;
                } else {
                    builder.append_null()
                }
            }
            Ok(builder.finish())
        }
        DType::Struct(..) => {
            let struct_array = array.clone().execute::<StructArray>(ctx)?;
            let taken_children = struct_array
                .iter_unmasked_fields()
                .map(|c| take_canonical_array_non_nullable_indices(c, indices_slice_non_opt, ctx))
                .collect::<VortexResult<Vec<_>>>()?;

            StructArray::try_new(
                struct_array.names().clone(),
                taken_children,
                indices_slice_non_opt.len(),
                validity,
            )
            .map(|a| a.into_array())
        }
        DType::Null | DType::FixedSizeBinary(..) | DType::Map(..) | DType::Extension(_) => {
            let result_dtype = array.dtype().union_nullability(nullable);
            let mut builder =
                builder_with_capacity_in(&result_dtype, indices.len(), ctx.allocator());
            for idx in indices {
                if let Some(idx) = idx {
                    builder
                        .append_scalar(&array.execute_scalar(*idx, ctx)?.cast(&result_dtype)?)?;
                } else {
                    builder.append_null();
                }
            }
            Ok(builder.finish())
        }
        DType::Union(variants, _) => {
            let union = array.clone().execute::<UnionArray>(ctx)?;
            let type_ids = take_canonical_array(union.type_ids(), indices, ctx)?;
            let children = union
                .iter_children()
                .map(|c| take_canonical_array_non_nullable_indices(c, indices_slice_non_opt, ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            UnionArray::try_new(type_ids, variants.clone(), children).map(|a| a.into_array())
        }
        d @ DType::Variant(_) => unreachable!("DType {d} not supported for fuzzing"),
    }
}

fn take_primitive<T: NativePType>(
    primitive_array: PrimitiveArray,
    validity: Validity,
    indices: &[usize],
) -> ArrayRef {
    let vec_values = primitive_array.as_slice::<T>().to_vec();
    PrimitiveArray::new(
        indices
            .iter()
            .map(|i| vec_values[*i])
            .collect::<Buffer<T>>(),
        validity,
    )
    .into_array()
}

fn take_decimal<D: NativeDecimalType>(
    array: DecimalArray,
    decimal_type: &DecimalDType,
    validity: Validity,
    indices: &[usize],
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let buf = array.buffer::<D>();
    let vec_values = buf.as_slice();
    DecimalArray::new(
        indices
            .iter()
            .map(|i| vec_values[*i])
            .collect::<Buffer<D>>(),
        *decimal_type,
        validity,
        ctx,
    )
    .into_array()
}
