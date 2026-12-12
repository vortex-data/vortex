// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sortedness aggregates, with nulls ordered before valid values.
//!
//! The aggregate checks order within batches and at the boundary between adjacent batches.

mod bool;
mod decimal;
mod fixed_size_binary;
mod fixed_size_list;
mod primitive;
mod varbin;

use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;
use std::mem;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::arrays::Constant;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProviderExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use self::bool::check_bool_sorted;
use self::decimal::check_decimal_sorted;
use self::fixed_size_binary::check_fixed_size_binary_sorted;
use self::fixed_size_list::check_fixed_size_list_sorted;
use self::primitive::check_primitive_sorted;
use self::varbin::check_varbinview_sorted;
use crate::fixed_size_bytes::is_fixed_size_bytes;

/// Compute whether an array is sorted in non-decreasing order.
///
/// Nulls sort before valid values. Empty arrays and arrays of length 1 are sorted.
/// Returns `false` for struct, list, extension, and fixed-size list arrays of length 2 or more,
/// whatever their encoding, except fixed-size lists of non-nullable `u8`. Those lists and
/// fixed-size binary arrays are ordered lexicographically by unsigned byte.
pub fn is_sorted(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    is_sorted_impl(array, false, ctx)
}

/// Compute whether an array is strictly sorted in increasing order (no duplicates).
///
/// Uses the same ordering and dtype rules as [`is_sorted`].
pub fn is_strict_sorted(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    is_sorted_impl(array, true, ctx)
}

fn is_sorted_impl(array: &ArrayRef, strict: bool, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    let stat = if strict {
        Stat::IsStrictSorted
    } else {
        Stat::IsSorted
    };

    // Arrays with 0 or 1 elements are (strict) sorted. Check this before the cached
    // statistics so that a stale hint cannot contradict it.
    if array.len() <= 1 {
        return Ok(true);
    }

    // Short-circuit using cached array statistics.
    if !ctx.ignore_stats()
        && let Precision::Exact(value) = array.statistics().get_as::<bool>(stat)
    {
        return Ok(value);
    }

    // Arrays of the null dtype hold only nulls, so they are sorted, but not strict sorted.
    if matches!(array.dtype(), DType::Null) {
        let result = !strict;
        if !ctx.ignore_stats() {
            cache_is_sorted(array, strict, result);
        }
        return Ok(result);
    }

    // Unsupported dtypes, such as structs, lists and extensions, are reported as unsorted whatever
    // their encoding, so that the verdict does not depend on how the values are encoded.
    if IsSorted
        .return_dtype(&IsSortedOptions { strict }, array.dtype())
        .is_none()
    {
        return Ok(false);
    }

    // Constant arrays are always sorted, but not strict sorted.
    if array.is::<Constant>() {
        let result = !strict;
        cache_is_sorted(array, strict, result);
        return Ok(result);
    }

    // Compute using Accumulator<IsSorted>.
    let mut acc =
        Accumulator::try_new(IsSorted, IsSortedOptions { strict }, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    let result_scalar = acc.finish()?;

    let result = result_scalar.as_bool().value().unwrap_or(false);

    // Cache the computed result as statistics.
    if !ctx.ignore_stats() {
        cache_is_sorted(array, strict, result);
    }

    Ok(result)
}

/// Decides whether a non-empty `batch` is sorted from its statistics and validity alone, without
/// decoding its values. Returns `None` when the values must be inspected.
fn batch_is_sorted(
    batch: &ArrayRef,
    strict: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<bool>> {
    if ctx.ignore_stats() {
        return Ok(None);
    }

    let stat = if strict {
        Stat::IsStrictSorted
    } else {
        Stat::IsSorted
    };
    if let Precision::Exact(value) = batch.statistics().get_as::<bool>(stat) {
        return Ok(Some(value));
    }

    // Nulls sort first, and a strictly sorted array holds at most one of them, at its start.
    if strict {
        let unsorted = match batch.invalid_count(ctx)? {
            0 => false,
            1 => !batch.is_invalid(0, ctx)?,
            _ => true,
        };
        if unsorted {
            return Ok(Some(false));
        }
    }
    Ok(None)
}

fn cache_is_sorted(array: &ArrayRef, strict: bool, result: bool) {
    let array_stats = array.statistics();
    if strict {
        if result {
            array_stats.set(Stat::IsSorted, Precision::Exact(true.into()));
            array_stats.set(Stat::IsStrictSorted, Precision::Exact(true.into()));
        } else {
            array_stats.set(Stat::IsStrictSorted, Precision::Exact(false.into()));
        }
    } else if result {
        array_stats.set(Stat::IsSorted, Precision::Exact(true.into()));
    } else {
        array_stats.set(Stat::IsSorted, Precision::Exact(false.into()));
        array_stats.set(Stat::IsStrictSorted, Precision::Exact(false.into()));
    }
}

/// Aggregate function vtable for `is_sorted`.
///
/// Returns `Bool(NonNullable)` scalar.
/// The partial state is a nullable struct `{is_sorted: Bool(NN), first_value: T?, last_value: T?}`.
/// A null struct means the accumulator has seen no data yet (empty).
#[derive(Clone, Debug)]
pub struct IsSorted;

impl IsSorted {
    /// Build a partial scalar from a kernel's `is_sorted` result.
    ///
    /// Kernels that compute `is_sorted` by delegating to child arrays can call this
    /// to package the boolean result into the partial struct format expected by the
    /// accumulator, avoiding duplicated boilerplate.
    pub fn make_partial(
        batch: &ArrayRef,
        is_sorted: bool,
        strict: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let partial_dtype = make_is_sorted_partial_dtype(batch.dtype());
        if batch.is_empty() {
            return Ok(Scalar::null(partial_dtype));
        }
        let first_value = batch.execute_scalar(0, ctx)?.into_nullable();
        let last_value = batch.execute_scalar(batch.len() - 1, ctx)?.into_nullable();
        // SAFETY: We constructed partial_dtype and the children match its field dtypes exactly.
        Ok(unsafe {
            Scalar::struct_unchecked(
                partial_dtype,
                [
                    Scalar::bool(is_sorted, Nullability::NonNullable),
                    Scalar::bool(strict, Nullability::NonNullable),
                    first_value,
                    last_value,
                ],
            )
        })
    }
}

/// Partial accumulator state for is_sorted.
pub struct IsSortedPartial {
    is_sorted: bool,
    /// None = empty (no values seen).
    first_value: Option<Scalar>,
    last_value: Option<Scalar>,
}

impl IsSortedPartial {
    /// The state of a group with no accumulated values.
    fn empty() -> Self {
        Self {
            is_sorted: true,
            first_value: None,
            last_value: None,
        }
    }
}

static NAMES: std::sync::LazyLock<FieldNames> = std::sync::LazyLock::new(|| {
    FieldNames::from(["is_sorted", "strict", "first_value", "last_value"])
});

pub fn make_is_sorted_partial_dtype(element_dtype: &DType) -> DType {
    DType::Struct(
        StructFields::new(
            NAMES.clone(),
            vec![
                DType::Bool(Nullability::NonNullable),
                DType::Bool(Nullability::NonNullable),
                element_dtype.as_nullable(),
                element_dtype.as_nullable(),
            ],
        ),
        Nullability::Nullable,
    )
}

/// Options for the `is_sorted` aggregate function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IsSortedOptions {
    /// If true, check for strictly ascending order (no duplicates).
    pub strict: bool,
}

impl Display for IsSortedOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "strict={}", self.strict)
    }
}

impl AggregateFnVTable for IsSorted {
    type Options = IsSortedOptions;
    type Partial = IsSortedPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.is_sorted");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![u8::from(options.strict)]))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        match metadata {
            [0] => Ok(IsSortedOptions { strict: false }),
            [1] => Ok(IsSortedOptions { strict: true }),
            _ => vortex_bail!("Invalid IsSorted options: expected a single boolean byte"),
        }
    }

    fn return_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        match input_dtype {
            DType::FixedSizeList(..) if is_fixed_size_bytes(input_dtype) => {
                Some(DType::Bool(Nullability::NonNullable))
            }
            DType::Null
            | DType::List(..)
            | DType::FixedSizeList(..)
            | DType::Map(..)
            | DType::Struct(..)
            | DType::Union(..)
            | DType::Variant(..)
            | DType::Extension(_) => None,
            DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
            | DType::FixedSizeBinary(..) => Some(DType::Bool(Nullability::NonNullable)),
        }
    }

    fn partial_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        match input_dtype {
            DType::FixedSizeList(..) if is_fixed_size_bytes(input_dtype) => {
                Some(make_is_sorted_partial_dtype(input_dtype))
            }
            DType::Null
            | DType::List(..)
            | DType::FixedSizeList(..)
            | DType::Map(..)
            | DType::Struct(..)
            | DType::Union(..)
            | DType::Variant(..)
            | DType::Extension(_) => None,
            DType::Bool(_)
            | DType::Primitive(..)
            | DType::Decimal(..)
            | DType::Utf8(_)
            | DType::Binary(_)
            | DType::FixedSizeBinary(..) => Some(make_is_sorted_partial_dtype(input_dtype)),
        }
    }

    fn empty_partial(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
    ) -> VortexResult<Self::Partial> {
        Ok(IsSortedPartial::empty())
    }

    fn partial_from_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        // A null struct means the producing accumulator was empty.
        if scalar.is_null() {
            return Ok(IsSortedPartial::empty());
        }

        let is_sorted = scalar
            .as_struct()
            .field_by_idx(0)
            .map(|s| s.as_bool().value().unwrap_or(false))
            .unwrap_or(false);

        // The scalar's own strict flag is ignored: strictness comes from the options.
        Ok(IsSortedPartial {
            is_sorted,
            first_value: scalar.as_struct().field_by_idx(2),
            last_value: scalar.as_struct().field_by_idx(3),
        })
    }

    fn merge_partials(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        mut acc: Self::Partial,
        partial: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        if !acc.is_sorted {
            return Ok(acc);
        }

        if !partial.is_sorted {
            // An unsorted partial settles the verdict whether or not it observed boundaries.
            acc.is_sorted = false;
            if let Some(last) = partial.last_value.or_else(|| partial.first_value.clone()) {
                acc.last_value = Some(last);
            }
            if acc.first_value.is_none() {
                acc.first_value = partial.first_value;
            }
            return Ok(acc);
        }

        // A sorted partial without a first value is empty and contributes nothing.
        let Some(first) = partial.first_value else {
            return Ok(acc);
        };
        // A partial that saw a single value carries it as both boundaries.
        let last = partial.last_value.unwrap_or_else(|| first.clone());

        if let Some(acc_last) = &acc.last_value {
            if !acc_last.is_null() && !first.is_null() {
                let boundary_ok = if args.options.strict {
                    *acc_last < first
                } else {
                    *acc_last <= first
                };
                if !boundary_ok {
                    acc.is_sorted = false;
                }
            } else if !acc_last.is_null() && first.is_null() {
                // non-null before null violates sort order
                acc.is_sorted = false;
            } else if acc_last.is_null() && first.is_null() && args.options.strict {
                // both null with strict: violates strict sort
                acc.is_sorted = false;
            }
        }

        if acc.first_value.is_none() {
            acc.first_value = Some(first);
        }
        acc.last_value = Some(last);

        Ok(acc)
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let dtype = args.partial_dtype.clone();
        // Only a sorted partial that saw no values is the empty (null) state: an unsorted verdict
        // stands regardless of which boundaries were observed.
        if partial.is_sorted && partial.first_value.is_none() {
            return Ok(Scalar::null(dtype));
        }
        let first_value = partial
            .first_value
            .clone()
            .unwrap_or_else(|| Scalar::null(args.dtype.as_nullable()));
        // A partial that saw a single value carries it as both boundaries.
        let last_value = partial
            .last_value
            .clone()
            .unwrap_or_else(|| first_value.clone());
        Ok(Scalar::struct_(
            dtype,
            vec![
                Scalar::bool(partial.is_sorted, Nullability::NonNullable),
                Scalar::bool(args.options.strict, Nullability::NonNullable),
                first_value,
                last_value,
            ],
        ))
    }

    #[inline]
    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> bool {
        !partial.is_sorted
    }

    fn try_accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        state: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if !state.is_sorted || batch.is_empty() {
            return Ok(true);
        }

        let strict = args.options.strict;
        let Some(is_sorted) = batch_is_sorted(batch, strict, ctx)? else {
            return Ok(false);
        };
        let partial = IsSorted::make_partial(batch, is_sorted, strict, ctx)?;
        let partial = self.partial_from_scalar(args, &partial)?;
        *state =
            self.merge_partials(args, mem::replace(state, IsSortedPartial::empty()), partial)?;
        Ok(true)
    }

    fn accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if !partial.is_sorted {
            return Ok(());
        }

        match batch {
            Columnar::Constant(c) => {
                if c.is_empty() {
                    return Ok(());
                }

                // Constant arrays are sorted but not strict sorted (if len > 1).
                let value = c.scalar().clone().into_nullable();
                if args.options.strict && c.len() > 1 {
                    partial.is_sorted = false;
                }

                // Check boundary with previous chunk.
                if let Some(self_last) = &partial.last_value {
                    if !self_last.is_null() && !value.is_null() {
                        let boundary_ok = if args.options.strict {
                            *self_last < value
                        } else {
                            *self_last <= value
                        };
                        if !boundary_ok {
                            partial.is_sorted = false;
                        }
                    } else if (!self_last.is_null() && value.is_null())
                        || (self_last.is_null() && value.is_null() && args.options.strict)
                    {
                        partial.is_sorted = false;
                    }
                }

                if partial.first_value.is_none() {
                    partial.first_value = Some(value.clone());
                }
                partial.last_value = Some(value);
                Ok(())
            }
            Columnar::Canonical(c) => {
                if c.is_empty() {
                    return Ok(());
                }

                let array_ref = c.clone().into_array();

                // Check boundary with previous chunk.
                let first_value = array_ref.execute_scalar(0, ctx)?.into_nullable();
                if let Some(self_last) = &partial.last_value {
                    if !self_last.is_null() && !first_value.is_null() {
                        let boundary_ok = if args.options.strict {
                            *self_last < first_value
                        } else {
                            *self_last <= first_value
                        };
                        if !boundary_ok {
                            partial.is_sorted = false;
                            partial.last_value = Some(
                                array_ref
                                    .execute_scalar(array_ref.len() - 1, ctx)?
                                    .into_nullable(),
                            );
                            if partial.first_value.is_none() {
                                partial.first_value = Some(first_value);
                            }
                            return Ok(());
                        }
                    } else if (!self_last.is_null() && first_value.is_null())
                        || (self_last.is_null() && first_value.is_null() && args.options.strict)
                    {
                        partial.is_sorted = false;
                        partial.last_value = Some(
                            array_ref
                                .execute_scalar(array_ref.len() - 1, ctx)?
                                .into_nullable(),
                        );
                        if partial.first_value.is_none() {
                            partial.first_value = Some(first_value);
                        }
                        return Ok(());
                    }
                }

                // Check within-batch sortedness.
                let batch_is_sorted = match c {
                    _ if c.len() == 1 => true,
                    Canonical::Primitive(p) => check_primitive_sorted(p, args.options.strict, ctx)?,
                    Canonical::Bool(b) => check_bool_sorted(b, args.options.strict, ctx)?,
                    Canonical::VarBinView(v) => {
                        check_varbinview_sorted(v, args.options.strict, ctx)?
                    }
                    Canonical::Decimal(d) => check_decimal_sorted(d, args.options.strict, ctx)?,
                    Canonical::FixedSizeBinary(f) => {
                        check_fixed_size_binary_sorted(f, args.options.strict, ctx)?
                    }
                    Canonical::FixedSizeList(f) => {
                        check_fixed_size_list_sorted(f, args.options.strict, ctx)?
                    }
                    Canonical::Null(_) => !args.options.strict,
                    // Struct, List, other FixedSizeLists and Extension should have been filtered
                    // out by return_dtype
                    _ => unreachable!(),
                };

                if !batch_is_sorted {
                    partial.is_sorted = false;
                }

                if partial.first_value.is_none() {
                    partial.first_value = Some(first_value);
                }
                partial.last_value = Some(
                    array_ref
                        .execute_scalar(array_ref.len() - 1, ctx)?
                        .into_nullable(),
                );
                Ok(())
            }
        }
    }

    fn finalize(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partials: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        // A null partial is the empty state of an empty or null group, which is vacuously sorted.
        partials
            .get_item(NAMES.get(0).vortex_expect("out of bounds").clone())?
            .fill_null(true)
    }

    fn finalize_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        // The empty state is vacuously sorted, so the verdict stands on its own.
        Ok(Scalar::bool(partial.is_sorted, Nullability::NonNullable))
    }
}

#[expect(
    clippy::wrong_self_convention,
    reason = "is_* naming follows Iterator::is_sorted convention"
)]
/// Helper methods to check sortedness with strictness.
pub trait IsSortedIteratorExt: Iterator
where
    <Self as Iterator>::Item: PartialOrd,
{
    fn is_strict_sorted(self) -> bool
    where
        Self: Sized,
        Self::Item: PartialOrd,
    {
        self.is_sorted_by(|a, b| a < b)
    }
}

impl<T> IsSortedIteratorExt for T
where
    T: Iterator + ?Sized,
    T::Item: PartialOrd,
{
}

fn byte_rows_sorted<'a, I: Iterator<Item = &'a [u8]>>(
    rows: impl FnOnce(Range<usize>) -> I,
    validity: &Mask,
    strict: bool,
) -> bool {
    let nulls = validity.false_count();
    if (strict && nulls > 1) || validity.first().is_some_and(|first| first != nulls) {
        return false;
    }

    let values = rows(nulls..validity.len());
    if strict {
        values.is_strict_sorted()
    } else {
        values.is_sorted()
    }
}

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::DynGroupedAccumulator;
    use vortex_array::aggregate_fn::GroupedAccumulator;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::runend::RunEnd;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_sorted::IsSorted;
    use crate::is_sorted::IsSortedOptions;
    use crate::is_sorted::IsSortedPartial;
    use crate::is_sorted::is_sorted;
    use crate::is_sorted::is_strict_sorted;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn singleton_ignores_stale_sortedness_stats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = buffer![7i32].into_array();
        array
            .statistics()
            .set(Stat::IsSorted, Precision::Exact(false.into()));
        array
            .statistics()
            .set(Stat::IsStrictSorted, Precision::Exact(false.into()));

        assert!(is_sorted(&array, &mut ctx)?);
        assert!(is_strict_sorted(&array, &mut ctx)?);
        Ok(())
    }

    // Tests migrated from compute/is_sorted.rs
    #[test]
    fn test_is_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let arr = PrimitiveArray::new(buffer!(0, 1, 2, 3), Validity::AllValid).into_array();
        assert!(is_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 2, 3),
            Validity::Array(BoolArray::from_iter([false, true, true, true]).into_array()),
        )
        .into_array();
        assert!(is_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 2, 3),
            Validity::Array(BoolArray::from_iter([true, false, true, true]).into_array()),
        )
        .into_array();
        assert!(!is_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(buffer!(0, 1, 3, 2), Validity::AllValid).into_array();
        assert!(!is_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 3, 2),
            Validity::Array(BoolArray::from_iter([false, true, true, true]).into_array()),
        )
        .into_array();
        assert!(!is_sorted(&arr, &mut ctx)?);

        Ok(())
    }

    #[test]
    fn test_is_strict_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let arr = PrimitiveArray::new(buffer!(0, 1, 2, 3), Validity::AllValid).into_array();
        assert!(is_strict_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 2, 3),
            Validity::Array(BoolArray::from_iter([false, true, true, true]).into_array()),
        )
        .into_array();
        assert!(is_strict_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 2, 3),
            Validity::Array(BoolArray::from_iter([true, false, true, true]).into_array()),
        )
        .into_array();
        assert!(!is_strict_sorted(&arr, &mut ctx)?);

        let arr = PrimitiveArray::new(
            buffer!(0, 1, 3, 2),
            Validity::Array(BoolArray::from_iter([false, true, true, true]).into_array()),
        )
        .into_array();
        assert!(!is_strict_sorted(&arr, &mut ctx)?);

        Ok(())
    }

    // Tests migrated from arrays/primitive/compute/is_sorted.rs
    #[rstest]
    #[case(PrimitiveArray::from_iter([1, 2, 3, 4, 5]), true)]
    #[case(PrimitiveArray::from_iter([1, 1, 2, 3, 4, 5]), true)]
    #[case(PrimitiveArray::from_option_iter([None, None, Some(1i32), Some(2)]), true)]
    #[case(PrimitiveArray::from_option_iter([None, None, Some(1i32), Some(1)]), true)]
    #[case(PrimitiveArray::from_option_iter([None, Some(5_u8), None]), false)]
    fn test_primitive_is_sorted(#[case] array: PrimitiveArray, #[case] expected: bool) {
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            is_sorted(&array.into_array(), &mut ctx)
                .vortex_expect("operation should succeed in test"),
            expected
        );
    }

    #[rstest]
    #[case(PrimitiveArray::from_iter([1, 2, 3, 4, 5]), true)]
    #[case(PrimitiveArray::from_iter([1, 1, 2, 3, 4, 5]), false)]
    #[case(PrimitiveArray::from_option_iter([None, None, Some(1i32), Some(2), None]), false)]
    #[case(PrimitiveArray::from_option_iter([None, None, Some(1i32), Some(1), None]), false)]
    #[case(PrimitiveArray::from_option_iter([None, Some(5_u8), None]), false)]
    fn test_primitive_is_strict_sorted(#[case] array: PrimitiveArray, #[case] expected: bool) {
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(
            is_strict_sorted(&array.into_array(), &mut ctx)
                .vortex_expect("operation should succeed in test"),
            expected
        );
    }

    // Tests migrated from arrays/decimal/compute/is_sorted.rs
    #[test]
    fn test_decimal_is_sorted() -> VortexResult<()> {
        use vortex_array::arrays::DecimalArray;
        use vortex_array::dtype::DecimalDType;

        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(19, 2);
        // "100.00" and "200.00" at scale 2.
        let i100 = 10_000i128;
        let i200 = 20_000i128;

        let sorted = buffer![i100, i200, i200];
        let unsorted = buffer![i200, i100, i200];

        let sorted_array = DecimalArray::new(sorted, dtype, Validity::NonNullable, &mut ctx);
        let unsorted_array = DecimalArray::new(unsorted, dtype, Validity::NonNullable, &mut ctx);

        assert!(is_sorted(&sorted_array.into_array(), &mut ctx)?);
        assert!(!is_sorted(&unsorted_array.into_array(), &mut ctx)?);

        Ok(())
    }

    #[test]
    fn test_decimal_is_strict_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // "100.00", "200.00" and "300.00" at scale 2.
        let i100 = 10_000i128;
        let i200 = 20_000i128;
        let i300 = 30_000i128;

        let strict_sorted = buffer![i100, i200, i300];
        let sorted = buffer![i100, i200, i200];

        let dtype = DecimalDType::new(19, 2);

        let strict_sorted_array =
            DecimalArray::new(strict_sorted, dtype, Validity::NonNullable, &mut ctx);
        let sorted_array = DecimalArray::new(sorted, dtype, Validity::NonNullable, &mut ctx);

        assert!(is_strict_sorted(
            &strict_sorted_array.into_array(),
            &mut ctx
        )?);
        assert!(!is_strict_sorted(&sorted_array.into_array(), &mut ctx)?);

        Ok(())
    }

    #[test]
    fn empty_constant_leaves_partial_empty() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ConstantArray::new(Scalar::from(99i32), 0).into_array();
        let options = IsSortedOptions { strict: false };
        let mut acc = Accumulator::try_new(IsSorted, options, array.dtype().clone())?;

        acc.accumulate(&array, &mut ctx)?;

        assert!(acc.partial_scalar()?.is_null());
        Ok(())
    }

    /// Merging an unsorted partial into a materialized empty one must keep the false verdict in
    /// both the finalized result and the partial scalar.
    #[test]
    fn unsorted_merged_into_empty_keeps_verdict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let options = IsSortedOptions { strict: false };
        let mut empty = Accumulator::try_new(IsSorted, options.clone(), dtype.clone())?;
        let mut unsorted = Accumulator::try_new(IsSorted, options, dtype)?;

        // An empty batch materializes the empty partial in place.
        empty.accumulate(
            &PrimitiveArray::new(Buffer::<i32>::empty(), Validity::NonNullable).into_array(),
            &mut ctx,
        )?;
        unsorted.accumulate(&buffer![3i32, 1].into_array(), &mut ctx)?;
        empty.merge_from(&mut unsorted)?;

        assert!(!empty.partial_scalar()?.is_null());
        assert_eq!(
            empty.finish()?,
            Scalar::bool(false, Nullability::NonNullable)
        );
        Ok(())
    }

    /// An unsorted verdict without observed boundaries is not the empty state.
    #[test]
    fn unsorted_partial_without_boundaries_is_not_empty() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let options = IsSortedOptions { strict: false };
        let owned = AggregateDTypes::try_new(&IsSorted, &options, dtype)?;
        let args = owned.args(&options);
        let partial = IsSortedPartial {
            is_sorted: false,
            first_value: None,
            last_value: None,
        };

        let scalar = IsSorted.to_scalar(args, &partial)?;
        assert!(!scalar.is_null());
        let parsed = IsSorted.partial_from_scalar(args, &scalar)?;
        assert_eq!(
            IsSorted.finalize_scalar(args, &parsed)?,
            Scalar::bool(false, Nullability::NonNullable)
        );
        Ok(())
    }

    #[rstest]
    #[case::primitive(PrimitiveArray::from_option_iter([None::<i32>]).into_array())]
    #[case::bool(BoolArray::from_iter([None::<bool>]).into_array())]
    #[case::decimal(
        DecimalArray::new(buffer![0i128], DecimalDType::new(19, 2), Validity::AllInvalid, &mut SESSION.create_execution_ctx()).into_array()
    )]
    #[case::string(VarBinViewArray::from_iter_nullable_str([None::<&str>]).into_array())]
    #[case::constant(ConstantArray::new(Scalar::null_native::<i32>(), 1).into_array())]
    fn singleton_null_is_strict_sorted(#[case] array: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(buffer![0u32].into_array(), array.clone())?.into_array();
        let runend =
            RunEnd::try_new(buffer![1u32].into_array(), array.clone(), &mut ctx)?.into_array();

        for array in [array, dict, runend] {
            let mut acc = Accumulator::try_new(
                IsSorted,
                IsSortedOptions { strict: true },
                array.dtype().clone(),
            )?;
            acc.accumulate(&array, &mut ctx)?;

            assert_eq!(acc.finish()?, Scalar::bool(true, Nullability::NonNullable));
            assert!(is_strict_sorted(&array, &mut ctx)?);
        }

        Ok(())
    }

    #[rstest]
    #[case::empty(vec![], true)]
    #[case::null_then_valid(vec![None, Some(1)], true)]
    #[case::valid_then_null(vec![Some(1), None], false)]
    #[case::duplicate_nulls(vec![None, None], false)]
    #[case::duplicate_values(vec![Some(1), Some(1)], false)]
    #[case::increasing_values(vec![Some(1), Some(2)], true)]
    fn strict_sorted_batch_boundaries(
        #[case] values: Vec<Option<i32>>,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let flat = PrimitiveArray::from_option_iter(values.iter().copied()).into_array();
        let chunks = values
            .into_iter()
            .map(|value| PrimitiveArray::from_option_iter([value]).into_array())
            .collect::<Vec<_>>();
        let mut split = Accumulator::try_new(
            IsSorted,
            IsSortedOptions { strict: true },
            flat.dtype().clone(),
        )?;
        for chunk in &chunks {
            split.accumulate(chunk, &mut ctx)?;
        }

        let expected_scalar = Scalar::bool(expected, Nullability::NonNullable);
        assert_eq!(split.finish()?, expected_scalar);

        let chunked = ChunkedArray::try_new(chunks, flat.dtype().clone())?.into_array();
        for array in [flat, chunked] {
            let mut acc = Accumulator::try_new(
                IsSorted,
                IsSortedOptions { strict: true },
                array.dtype().clone(),
            )?;
            acc.accumulate(&array, &mut ctx)?;

            assert_eq!(acc.finish()?, expected_scalar);
            assert_eq!(is_strict_sorted(&array, &mut ctx)?, expected);
        }

        Ok(())
    }

    #[rstest]
    #[case::non_strict(false, [true, false, true, true,  true])]
    #[case::strict(    true,  [true, false, true, false, true])]
    fn grouped_is_sorted(#[case] strict: bool, #[case] expected: [bool; 5]) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements =
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), Some(3), Some(1), None, None])
                .into_array();
        let dtype = elements.dtype().clone();

        // The groups are `[1, 2, 3]`, `[3, 1]`, `[]`, `[null, null]`, and a null group.
        let groups = ListViewArray::try_new(
            elements,
            buffer![0i32, 2, 0, 4, 0].into_array(),
            buffer![3i32, 2, 0, 2, 0].into_array(),
            Validity::from_iter([true, true, true, true, false]),
            &mut ctx,
        )?
        .into_array();

        let mut acc = GroupedAccumulator::try_new(IsSorted, IsSortedOptions { strict }, dtype)?;
        acc.accumulate_list(&groups, &mut ctx)?;

        assert_arrays_eq!(acc.finish()?, BoolArray::from_iter(expected), &mut ctx);
        Ok(())
    }

    /// A bool array must agree with the equivalent integer array: nulls sort first, so a null
    /// after a valid value is unsorted.
    #[rstest]
    #[case::null_between_values([Some(false), None, Some(true)])]
    #[case::null_first([None, Some(false), Some(true)])]
    #[case::null_last([Some(false), Some(true), None])]
    fn bool_nulls_sort_first_like_primitive(#[case] values: [Option<bool>; 3]) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bools = BoolArray::from_iter(values).into_array();
        let ints = PrimitiveArray::from_option_iter(values.map(|v| v.map(i32::from))).into_array();

        let expected = values[1..].iter().all(|v| v.is_some());
        assert_eq!(is_sorted(&ints, &mut ctx)?, expected);
        assert_eq!(is_sorted(&bools, &mut ctx)?, expected);
        assert_eq!(
            is_strict_sorted(&bools, &mut ctx)?,
            is_strict_sorted(&ints, &mut ctx)?
        );
        Ok(())
    }

    /// Splitting a bool array into chunks must not change the non-strict verdict.
    #[test]
    fn bool_valid_then_null_matches_chunked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let flat = BoolArray::from_iter([Some(true), None]).into_array();
        let chunked = ChunkedArray::try_new(
            vec![
                BoolArray::from_iter([Some(true)]).into_array(),
                BoolArray::from_iter([None::<bool>]).into_array(),
            ],
            flat.dtype().clone(),
        )?
        .into_array();

        assert!(!is_sorted(&flat, &mut ctx)?);
        assert!(!is_sorted(&chunked, &mut ctx)?);
        Ok(())
    }

    /// Sortedness depends on the values and dtype, not on the encoding.
    #[rstest]
    #[case::constant_struct(true)]
    #[case::chunked_null(false)]
    fn sortedness_ignores_encoding(#[case] is_struct: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let (canonical, encoded) = if is_struct {
            let canonical =
                StructArray::from_fields(&[("a", buffer![1i32, 1, 1].into_array())])?.into_array();
            let constant = ConstantArray::new(canonical.execute_scalar(0, &mut ctx)?, 3);
            (canonical, constant.into_array())
        } else {
            let chunks = vec![
                NullArray::new(2).into_array(),
                NullArray::new(1).into_array(),
            ];
            let chunked = ChunkedArray::try_new(chunks, DType::Null)?;
            (NullArray::new(3).into_array(), chunked.into_array())
        };

        assert_eq!(
            is_sorted(&encoded, &mut ctx)?,
            is_sorted(&canonical, &mut ctx)?
        );
        assert_eq!(
            is_strict_sorted(&encoded, &mut ctx)?,
            is_strict_sorted(&canonical, &mut ctx)?
        );
        Ok(())
    }

    #[rstest]
    #[case::empty(0, None, true, true)]
    #[case::single(1, Some(true), true, true)]
    #[case::multiple(3, Some(true), true, false)]
    fn null_array_sorted_and_constant_stats(
        #[case] len: usize,
        #[case] expected_constant: Option<bool>,
        #[case] expected_sorted: bool,
        #[case] expected_strict_sorted: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = NullArray::new(len).into_array();

        assert_eq!(is_sorted(&array, &mut ctx)?, expected_sorted);
        assert_eq!(is_strict_sorted(&array, &mut ctx)?, expected_strict_sorted);

        let fresh = NullArray::new(len).into_array();
        assert_eq!(
            fresh
                .statistics()
                .compute_as::<bool>(Stat::IsConstant, &mut ctx),
            expected_constant
        );
        assert_eq!(
            fresh
                .statistics()
                .compute_as::<bool>(Stat::IsSorted, &mut ctx),
            Some(expected_sorted)
        );
        assert_eq!(
            fresh
                .statistics()
                .compute_as::<bool>(Stat::IsStrictSorted, &mut ctx),
            Some(expected_strict_sorted)
        );
        Ok(())
    }

    #[test]
    fn without_stats_ignores_forged_sortedness_stats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let unsorted = buffer![3u32, 1, 2].into_array();
        unsorted
            .statistics()
            .set(Stat::IsSorted, Precision::exact(true));
        unsorted
            .statistics()
            .set(Stat::IsStrictSorted, Precision::exact(true));

        assert!(is_strict_sorted(&unsorted, &mut ctx)?);
        assert!(!ctx.without_stats(|ctx| is_sorted(&unsorted, ctx))?);
        assert!(!ctx.without_stats(|ctx| is_strict_sorted(&unsorted, ctx))?);

        // Forged stats on nested chunks must also be ignored.
        let chunked = ChunkedArray::try_new(
            vec![unsorted, buffer![4u32, 5].into_array()],
            DType::Primitive(PType::U32, Nullability::NonNullable),
        )?
        .into_array();
        chunked
            .statistics()
            .set(Stat::IsStrictSorted, Precision::exact(true));
        assert!(!ctx.without_stats(|ctx| is_strict_sorted(&chunked, ctx))?);

        // Checking without stats must not populate statistics on a clean array.
        let clean = buffer![1u32, 2, 3].into_array();
        assert!(ctx.without_stats(|ctx| is_strict_sorted(&clean, ctx))?);
        assert!(clean.statistics().to_owned().is_empty());

        Ok(())
    }
}
