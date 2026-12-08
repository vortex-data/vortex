// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod bool;
mod decimal;
mod extension;
mod fixed_size_binary;
mod fixed_size_list;
mod list;
mod map;
pub mod primitive;
mod struct_;
mod supported;
mod varbin;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use self::bool::check_bool_constant;
use self::decimal::check_decimal_constant;
use self::extension::check_extension_constant;
use self::fixed_size_binary::check_fixed_size_binary_constant;
use self::fixed_size_list::check_fixed_size_list_constant;
use self::list::check_listview_constant;
use self::map::check_map_constant;
use self::primitive::check_primitive_constant;
use self::struct_::check_struct_constant;
pub use self::supported::supports_is_constant;
use self::varbin::check_varbinview_constant;
use crate::AnyCanonical;
use crate::ArrayRef;
use crate::Canonical;
use crate::Columnar;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::aggregate_fn::Accumulator;
use crate::aggregate_fn::AggregateArgs;
use crate::aggregate_fn::AggregateFnId;
use crate::aggregate_fn::AggregateFnVTable;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::EmptyOptions;
use crate::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use crate::aggregate_fn::fns::all_non_distinct::has_one_or_fewer_non_null_values;
use crate::arrays::Chunked;
use crate::arrays::Constant;
use crate::arrays::Dict;
use crate::arrays::Null;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::dict::compute::is_constant::dict_is_constant;
use crate::arrays::runend::RunEnd;
use crate::arrays::runend::compute::is_constant::run_end_is_constant;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::FieldNames;
use crate::dtype::Nullability;
use crate::dtype::StructFields;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProvider;
use crate::stats::StatsProviderExt;

/// Check if two arrays of the same length have equal values at every position (null-safe).
///
/// Two positions are considered equal if they are both null, or both non-null with the same value.
// TODO(ngates): move this function out when we have any/all aggregate functions.
fn arrays_value_equal(a: &ArrayRef, b: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    debug_assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return Ok(true);
    }

    // Check validity masks match (null positions must be identical).
    let a_mask = a.validity()?.execute_mask(a.len(), ctx)?;
    let b_mask = b.validity()?.execute_mask(b.len(), ctx)?;
    if a_mask != b_mask {
        return Ok(false);
    }

    let valid_count = a_mask.true_count();
    if valid_count == 0 {
        // Both all-null → equal.
        return Ok(true);
    }

    // Compare values element-wise. Result is null where both inputs are null,
    // true/false where both are valid.
    let eq_result = a.compare(b.clone(), CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    let eq_result = eq_result.fill_null(false)?.execute::<Mask>(ctx)?;

    Ok(eq_result.true_count() == valid_count)
}

/// The result is `true` if the array contains one or more rows and all rows have the same value.
/// Two null rows have the same value.
pub fn is_constant(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    // Short-circuit using cached array statistics.
    if let Precision::Exact(value) = array.statistics().get_as::<bool>(Stat::IsConstant) {
        return Ok(value);
    }

    // Empty arrays are not constant.
    if array.is_empty() {
        return Ok(false);
    }

    // Array of length 1 is always constant.
    if array.len() == 1 {
        array
            .statistics()
            .set(Stat::IsConstant, Precision::Exact(true.into()));
        return Ok(true);
    }

    // Constant and null arrays are always constant.
    if array.is::<Constant>() || array.is::<Null>() {
        array
            .statistics()
            .set(Stat::IsConstant, Precision::Exact(true.into()));
        return Ok(true);
    }

    let all_invalid = array.all_invalid(ctx)?;
    if all_invalid {
        array
            .statistics()
            .set(Stat::IsConstant, Precision::Exact(true.into()));
        return Ok(true);
    }

    let all_valid = array.all_valid(ctx)?;

    // If we have some nulls but not all nulls, array can't be constant.
    if !all_valid && !all_invalid {
        array
            .statistics()
            .set(Stat::IsConstant, Precision::Exact(false.into()));
        return Ok(false);
    }

    // We already know here that the array is all valid, so we check for min/max stats.
    let min_stat = array.statistics().get(Stat::Min);
    let max_stat = array.statistics().get(Stat::Max);

    if let Precision::Exact(min) = min_stat.as_ref()
        && let Precision::Exact(max) = max_stat.as_ref()
        && min == max
        && (Stat::NaNCount.dtype(array.dtype()).is_none()
            || array.statistics().get_as::<u64>(Stat::NaNCount) == Precision::exact(0u64))
    {
        array
            .statistics()
            .set(Stat::IsConstant, Precision::Exact(true.into()));
        return Ok(true);
    }

    // Short-circuit for unsupported dtypes.
    if IsConstant
        .return_dtype(&EmptyOptions, array.dtype())
        .is_none()
    {
        // Null dtype - vacuously false for empty
        return Ok(false);
    }

    let result = if array.dtype().is_nested()
        && supports_is_constant(array.dtype())
        && let Some(result) = try_nested_is_constant(array, ctx)?
    {
        result
    } else {
        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, array.dtype().clone())?;
        acc.accumulate(array, ctx)?;
        acc.finish()?.as_bool().value().unwrap_or(false)
    };

    // Cache the computed is_constant as a statistic.
    array
        .statistics()
        .set(Stat::IsConstant, Precision::Exact(result.into()));

    Ok(result)
}

/// The array must contain one or more rows. None of these rows can be null.
/// Use the accumulator if the result is `None`.
fn try_nested_is_constant(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
    if has_one_or_fewer_non_null_values(array.dtype()) {
        return Ok(Some(true));
    }
    // For a constant array, a partial result from these kernels contains the first row as a scalar.
    if let Some(dict) = array.as_opt::<Dict>() {
        return dict_is_constant(dict, ctx).map(Some);
    }
    if let Some(run_end) = array.as_opt::<RunEnd>() {
        return run_end_is_constant(run_end, ctx).map(Some);
    }
    if let Some(chunked) = array.as_opt::<Chunked>() {
        let mut chunks = chunked.non_empty_chunks();
        let Some(first) = chunks.next() else {
            return Ok(Some(false));
        };
        if !is_constant(first, ctx)? {
            return Ok(Some(false));
        }
        let representative = first.slice(0..1)?;
        for chunk in chunks {
            if !is_constant(chunk, ctx)?
                || !all_non_distinct(&representative, &chunk.slice(0..1)?, ctx)?
            {
                return Ok(Some(false));
            }
        }
        return Ok(Some(true));
    }
    if let Some(canonical) = array.as_opt::<AnyCanonical>()
        && ctx
            .aggregate_kernels()
            .find_aggregate_kernel(array.encoding_id(), IsConstant.id())
            .is_none()
    {
        return canonical_is_constant(&canonical.into(), ctx).map(Some);
    }
    Ok(None)
}

/// The canonical array must contain one or more rows. None of these rows can be null.
fn canonical_is_constant(c: &Canonical, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    Ok(match c {
        Canonical::Primitive(p) => check_primitive_constant(p),
        Canonical::Bool(b) => check_bool_constant(b),
        Canonical::VarBinView(v) => check_varbinview_constant(v),
        Canonical::Decimal(d) => check_decimal_constant(d),
        Canonical::Struct(s) => check_struct_constant(s, ctx)?,
        Canonical::Extension(e) => check_extension_constant(e, ctx)?,
        Canonical::List(l) => check_listview_constant(l, ctx)?,
        Canonical::Map(m) => check_map_constant(m, ctx)?,
        Canonical::FixedSizeList(f) => check_fixed_size_list_constant(f, ctx)?,
        Canonical::Null(_) => true,
        Canonical::FixedSizeBinary(f) => check_fixed_size_binary_constant(f),
        Canonical::Union(_) => {
            // TODO(connor)[Union]: Add IsConstant for union arrays.
            vortex_bail!("IsConstant cannot compare the values in a union array.")
        }
        Canonical::Variant(_) => {
            vortex_bail!("IsConstant cannot compare the values in a variant array.")
        }
    })
}

/// Compute whether an array is constant.
///
/// Returns a `Bool(NonNullable)` scalar.
/// The partial state is a nullable struct `{is_constant: Bool(NN), value: input_dtype?}`.
/// A null struct means the accumulator has seen no data yet (empty).
#[derive(Clone, Debug)]
pub struct IsConstant;

impl IsConstant {
    /// Build a partial scalar from a kernel's `is_constant` result.
    ///
    /// Kernels that compute `is_constant` by delegating to child arrays can call this
    /// to package the boolean result into the partial struct format expected by the
    /// accumulator, avoiding duplicated boilerplate.
    pub fn make_partial(
        batch: &ArrayRef,
        is_constant: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let partial_dtype = make_is_constant_partial_dtype(batch.dtype());
        if batch.is_empty() {
            return Ok(Scalar::null(partial_dtype));
        }

        if is_constant {
            let first_value = batch.execute_scalar(0, ctx)?.into_nullable();
            Ok(Scalar::struct_(
                partial_dtype,
                vec![Scalar::bool(true, Nullability::NonNullable), first_value],
            ))
        } else {
            Ok(Scalar::struct_(
                partial_dtype,
                vec![
                    Scalar::bool(false, Nullability::NonNullable),
                    Scalar::null(batch.dtype().as_nullable()),
                ],
            ))
        }
    }
}

/// Partial accumulator state for is_constant.
pub struct IsConstantPartial {
    is_constant: bool,
    /// None = empty (no values seen), Some(null) = all nulls, Some(v) = first value seen.
    first_value: Option<Scalar>,
}

impl IsConstantPartial {
    /// The state of a group with no accumulated values.
    fn empty() -> Self {
        Self {
            is_constant: true,
            first_value: None,
        }
    }

    fn check_value(&mut self, value: Scalar) {
        if !self.is_constant {
            return;
        }
        match &self.first_value {
            None => {
                self.first_value = Some(value);
            }
            Some(first) => {
                if *first != value {
                    self.is_constant = false;
                }
            }
        }
    }
}

static NAMES: std::sync::LazyLock<FieldNames> =
    std::sync::LazyLock::new(|| FieldNames::from(["is_constant", "value"]));

pub fn make_is_constant_partial_dtype(element_dtype: &DType) -> DType {
    DType::Struct(
        StructFields::new(
            NAMES.clone(),
            vec![
                DType::Bool(Nullability::NonNullable),
                element_dtype.as_nullable(),
            ],
        ),
        Nullability::Nullable,
    )
}

impl AggregateFnVTable for IsConstant {
    type Options = EmptyOptions;
    type Partial = IsConstantPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.is_constant");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![]))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn return_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        match input_dtype {
            DType::Null | DType::Variant(..) => None,
            _ => Some(DType::Bool(Nullability::NonNullable)),
        }
    }

    fn partial_dtype(&self, _options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        match input_dtype {
            DType::Null | DType::Variant(..) => None,
            _ => Some(make_is_constant_partial_dtype(input_dtype)),
        }
    }

    fn empty_partial(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
    ) -> VortexResult<Self::Partial> {
        Ok(IsConstantPartial::empty())
    }

    fn partial_from_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        // A null struct means the producing accumulator was empty.
        if scalar.is_null() {
            return Ok(IsConstantPartial::empty());
        }

        let is_constant = scalar
            .as_struct()
            .field_by_idx(0)
            .map(|s| s.as_bool().value().unwrap_or(false))
            .unwrap_or(false);

        Ok(IsConstantPartial {
            is_constant,
            first_value: scalar.as_struct().field_by_idx(1),
        })
    }

    fn merge_partials(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        mut acc: Self::Partial,
        partial: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        if !partial.is_constant {
            acc.is_constant = false;
        } else if let Some(value) = partial.first_value {
            acc.check_value(value);
        }
        Ok(acc)
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let dtype = args.partial_dtype.clone();
        let element_dtype = args.dtype.as_nullable();
        // Only a constant partial that saw no values is the empty (null) state: a non-constant
        // verdict stands regardless of whether a value was observed.
        let first_value = match &partial.first_value {
            Some(first_value) => first_value.clone().cast(&element_dtype)?,
            None if partial.is_constant => return Ok(Scalar::null(dtype)),
            None => Scalar::null(element_dtype),
        };
        Ok(Scalar::struct_(
            dtype,
            vec![
                Scalar::bool(partial.is_constant, Nullability::NonNullable),
                first_value,
            ],
        ))
    }

    #[inline]
    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> bool {
        !partial.is_constant
    }

    fn accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if !partial.is_constant {
            return Ok(());
        }

        match batch {
            Columnar::Constant(c) => {
                if c.is_empty() {
                    return Ok(());
                }

                partial.check_value(c.scalar().clone().into_nullable());
                Ok(())
            }
            Columnar::Canonical(c) => {
                if c.is_empty() {
                    return Ok(());
                }

                // Convert to ArrayRef for DynArrayData methods.
                let array_ref = c.clone().into_array();

                let all_invalid = array_ref.all_invalid(ctx)?;
                if all_invalid {
                    partial.check_value(Scalar::null(args.dtype.as_nullable()));
                    return Ok(());
                }

                let all_valid = array_ref.all_valid(ctx)?;
                // Mixed nulls → not constant.
                if !all_valid && !all_invalid {
                    partial.is_constant = false;
                    return Ok(());
                }

                // All valid from here. Check batch-level constancy.
                if c.len() == 1 {
                    partial.check_value(array_ref.execute_scalar(0, ctx)?.into_nullable());
                    return Ok(());
                }

                if !canonical_is_constant(c, ctx)? {
                    partial.is_constant = false;
                    return Ok(());
                }

                partial.check_value(array_ref.execute_scalar(0, ctx)?.into_nullable());
                Ok(())
            }
        }
    }

    fn finalize(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partials: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        // A null partial is the empty state of an empty or null group, which is not constant.
        partials
            .get_item(NAMES.get(0).vortex_expect("out of bounds").clone())?
            .fill_null(false)
    }

    fn finalize_scalar(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        if partial.first_value.is_none() {
            // Empty accumulator → return false.
            return Ok(Scalar::bool(false, Nullability::NonNullable));
        }
        Ok(Scalar::bool(partial.is_constant, Nullability::NonNullable))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::IntoArray as _;
    use crate::VortexSessionExecute;
    use crate::aggregate_fn::Accumulator;
    use crate::aggregate_fn::AggregateDTypes;
    use crate::aggregate_fn::AggregateFnVTable;
    use crate::aggregate_fn::DynAccumulator;
    use crate::aggregate_fn::DynGroupedAccumulator;
    use crate::aggregate_fn::EmptyOptions;
    use crate::aggregate_fn::GroupedAccumulator;
    use crate::aggregate_fn::fns::is_constant::IsConstant;
    use crate::aggregate_fn::fns::is_constant::IsConstantPartial;
    use crate::aggregate_fn::fns::is_constant::is_constant;
    use crate::arrays::BoolArray;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::DecimalArray;
    use crate::arrays::DictArray;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::ListArray;
    use crate::arrays::ListViewArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::arrays::runend::RunEnd;
    use crate::assert_arrays_eq;
    use crate::builders::MapBuilder;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::FieldNames;
    use crate::dtype::MapDType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::Scalar;
    use crate::stats::Stat;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    type MapEntryFixture<'a> = (i32, Option<&'a str>);
    type MapRowFixture<'a> = Option<Vec<MapEntryFixture<'a>>>;

    fn map_array_from_rows(rows: &[MapRowFixture<'_>]) -> VortexResult<crate::ArrayRef> {
        let map_dtype = MapDType::try_new(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::Nullable),
            false,
        )?;
        let dtype = DType::Map(map_dtype.clone(), Nullability::Nullable);
        let mut builder = MapBuilder::<u64, u64>::with_capacity_in(
            map_dtype,
            Nullability::Nullable,
            rows.len(),
            vortex_buffer::BufferAllocatorRef::static_ref(),
        );

        for row in rows {
            let scalar = match row {
                Some(entries) => {
                    let entries = entries
                        .iter()
                        .map(|(key, value)| {
                            let key = Scalar::primitive(*key, Nullability::NonNullable);
                            let value = value.map_or_else(
                                || Scalar::null(DType::Utf8(Nullability::Nullable)),
                                |value| Scalar::utf8(value, Nullability::Nullable),
                            );
                            (key, value)
                        })
                        .collect::<Vec<_>>();
                    Scalar::try_map(dtype.clone(), entries)?
                }
                None => Scalar::null(dtype.clone()),
            };
            builder.append_value(scalar.as_map())?;
        }

        Ok(builder.finish_into_map().into_array())
    }

    // Tests migrated from compute/is_constant.rs
    #[test]
    fn is_constant_min_max_no_nan() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let arr = buffer![0, 1].into_array();
        arr.statistics()
            .compute_all(&[Stat::Min, Stat::Max], &mut ctx)?;
        assert!(!is_constant(&arr, &mut ctx)?);

        let arr = buffer![0, 0].into_array();
        arr.statistics()
            .compute_all(&[Stat::Min, Stat::Max], &mut ctx)?;
        assert!(is_constant(&arr, &mut ctx)?);

        let arr = PrimitiveArray::from_option_iter([Some(0), Some(0)]).into_array();
        assert!(is_constant(&arr, &mut ctx)?);
        Ok(())
    }

    #[test]
    fn is_constant_min_max_with_nan() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let arr = PrimitiveArray::from_iter([0.0, 0.0, f32::NAN]).into_array();
        arr.statistics()
            .compute_all(&[Stat::Min, Stat::Max], &mut ctx)?;
        assert!(!is_constant(&arr, &mut ctx)?);

        let arr =
            PrimitiveArray::from_option_iter([Some(f32::NEG_INFINITY), Some(f32::NEG_INFINITY)])
                .into_array();
        arr.statistics()
            .compute_all(&[Stat::Min, Stat::Max], &mut ctx)?;
        assert!(is_constant(&arr, &mut ctx)?);
        Ok(())
    }

    // Tests migrated from arrays/bool/compute/is_constant.rs
    #[rstest]
    #[case(vec![true], true)]
    #[case(vec![false; 65], true)]
    #[case({
        let mut v = vec![true; 64];
        v.push(false);
        v
    }, false)]
    fn test_bool_is_constant(#[case] input: Vec<bool>, #[case] expected: bool) -> VortexResult<()> {
        let array = BoolArray::from_iter(input);
        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(is_constant(&array.into_array(), &mut ctx)?, expected);
        Ok(())
    }

    // Tests migrated from arrays/chunked/compute/is_constant.rs
    #[test]
    fn empty_chunk_is_constant() -> VortexResult<()> {
        let chunked = ChunkedArray::try_new(
            vec![
                Buffer::<u8>::empty().into_array(),
                Buffer::<u8>::empty().into_array(),
                buffer![255u8, 255].into_array(),
                Buffer::<u8>::empty().into_array(),
                buffer![255u8, 255].into_array(),
            ],
            DType::Primitive(PType::U8, Nullability::NonNullable),
        )?
        .into_array();

        let mut ctx = SESSION.create_execution_ctx();
        assert!(is_constant(&chunked, &mut ctx)?);
        Ok(())
    }

    #[rstest]
    #[case(0x7fc0_0001, -0.0, true)]
    #[case(0x7fc0_0002, -0.0, false)]
    #[case(0x7fc0_0001, 0.0, false)]
    fn constant_nested_chunks_compare_float_bits(
        #[case] nan_bits: u32,
        #[case] zero: f32,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let rows = FixedSizeListArray::try_new(
            buffer![
                f32::from_bits(0x7fc0_0001),
                -0.0,
                f32::from_bits(nan_bits),
                zero
            ]
            .into_array(),
            2,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        let dict = DictArray::try_new(buffer![0u8, 0].into_array(), rows.clone())?.into_array();
        let run =
            RunEnd::try_new(buffer![2u32].into_array(), rows.slice(1..2)?, &mut ctx)?.into_array();
        let chunks = ChunkedArray::try_new(vec![dict, run], rows.dtype().clone())?.into_array();
        assert_eq!(is_constant(&chunks, &mut ctx)?, expected);
        Ok(())
    }

    // Tests migrated from arrays/decimal/compute/is_constant.rs
    #[test]
    fn test_decimal_is_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let array = DecimalArray::from_iter([0i128, 1i128, 2i128], DecimalDType::new(19, 0));
        assert!(!is_constant(&array.into_array(), &mut ctx)?);

        let array = DecimalArray::from_iter([100i128, 100i128, 100i128], DecimalDType::new(19, 0));
        assert!(is_constant(&array.into_array(), &mut ctx)?);
        Ok(())
    }

    // Tests migrated from arrays/list/compute/is_constant.rs
    #[test]
    fn test_is_constant_nested_list() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let xs = ListArray::try_new(
            buffer![0i32, 1, 0, 1].into_array(),
            buffer![0u32, 2, 4].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;

        let struct_of_lists = StructArray::try_new(
            FieldNames::from(["xs"]),
            vec![xs.into_array()],
            2,
            Validity::NonNullable,
        )?;
        assert!(is_constant(
            &struct_of_lists.clone().into_array(),
            &mut ctx
        )?);
        assert!(is_constant(&struct_of_lists.into_array(), &mut ctx)?);
        Ok(())
    }

    #[rstest]
    #[case(
        // [1,2], [1, 2], [1, 2]
        vec![1i32, 2, 1, 2, 1, 2],
        vec![0u32, 2, 4, 6],
        true
    )]
    #[case(
        // [1, 2], [3], [4, 5]
        vec![1i32, 2, 3, 4, 5],
        vec![0u32, 2, 3, 5],
        false
    )]
    #[case(
        // [1, 2], [3, 4]
        vec![1i32, 2, 3, 4],
        vec![0u32, 2, 4],
        false
    )]
    #[case(
        // [], [], []
        vec![],
        vec![0u32, 0, 0, 0],
        true
    )]
    fn test_list_is_constant(
        #[case] elements: Vec<i32>,
        #[case] offsets: Vec<u32>,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let list_array = ListArray::try_new(
            PrimitiveArray::from_iter(elements).into_array(),
            PrimitiveArray::from_iter(offsets).into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )?;

        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(is_constant(&list_array.into_array(), &mut ctx)?, expected);
        Ok(())
    }

    #[test]
    fn test_list_is_constant_nested_lists() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let inner_elements = buffer![1i32, 2, 1, 2].into_array();
        let inner_offsets = buffer![0u32, 1, 2, 3, 4].into_array();
        let inner_lists = ListArray::try_new(
            inner_elements,
            inner_offsets,
            Validity::NonNullable,
            &mut ctx,
        )?;

        let outer_offsets = buffer![0u32, 2, 4].into_array();
        let outer_list = ListArray::try_new(
            inner_lists.into_array(),
            outer_offsets,
            Validity::NonNullable,
            &mut ctx,
        )?;

        let mut ctx = SESSION.create_execution_ctx();
        // Both outer lists contain [[1], [2]], so should be constant
        assert!(is_constant(&outer_list.into_array(), &mut ctx)?);
        Ok(())
    }

    #[rstest]
    #[case(
        // 100 identical [1, 2] lists
        [1i32, 2].repeat(100),
        (0..101).map(|i| (i * 2) as u32).collect(),
        true
    )]
    #[case(
        // Difference after threshold: 64 identical [1, 2] + one [3, 4]
        {
            let mut elements = [1i32, 2].repeat(64);
            elements.extend_from_slice(&[3, 4]);
            elements
        },
        (0..66).map(|i| (i * 2) as u32).collect(),
        false
    )]
    #[case(
        // Difference in first 64: first 63 identical [1, 2] + one [3, 4] + rest identical [1, 2]
        {
            let mut elements = [1i32, 2].repeat(63);
            elements.extend_from_slice(&[3, 4]);
            elements.extend([1i32, 2].repeat(37));
            elements
        },
        (0..101).map(|i| (i * 2) as u32).collect(),
        false
    )]
    fn test_list_is_constant_with_threshold(
        #[case] elements: Vec<i32>,
        #[case] offsets: Vec<u32>,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let list_array = ListArray::try_new(
            PrimitiveArray::from_iter(elements).into_array(),
            PrimitiveArray::from_iter(offsets).into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )?;

        let mut ctx = SESSION.create_execution_ctx();
        assert_eq!(is_constant(&list_array.into_array(), &mut ctx)?, expected);
        Ok(())
    }

    #[rstest]
    #[case::leading_unused_elements(
        // [1, 2], [1, 2], after two elements that no list uses
        vec![Some(9i32), Some(9), Some(1), Some(2), Some(1), Some(2)],
        vec![2u32, 4, 6],
        true
    )]
    #[case::difference_in_last_element(
        // [1, 2], [1, 2], [1, 3]
        vec![Some(1i32), Some(2), Some(1), Some(2), Some(1), Some(3)],
        vec![0u32, 2, 4, 6],
        false
    )]
    #[case::rotated_elements(
        // [1, 2], [2, 1]
        vec![Some(1i32), Some(2), Some(2), Some(1)],
        vec![0u32, 2, 4],
        false
    )]
    fn test_list_is_constant_compares_shifted_elements(
        #[case] elements: Vec<Option<i32>>,
        #[case] offsets: Vec<u32>,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let list_array = ListArray::try_new(
            PrimitiveArray::from_option_iter(elements).into_array(),
            PrimitiveArray::from_iter(offsets).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;

        assert_eq!(is_constant(&list_array.into_array(), &mut ctx)?, expected);
        Ok(())
    }

    #[test]
    fn test_list_view_that_is_not_packed_compares_every_list() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // [1, 2], [1, 2], [2, 3]
        let list_view = ListViewArray::try_new(
            buffer![1i32, 2, 3, 1, 2].into_array(),
            buffer![0i32, 3, 1].into_array(),
            buffer![2i32, 2, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert!(!list_view.is_zero_copy_to_list());

        assert!(!is_constant(&list_view.into_array(), &mut ctx)?);
        Ok(())
    }

    #[test]
    fn test_map_is_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let identical = map_array_from_rows(&[
            Some(vec![(1, Some("one")), (2, None)]),
            Some(vec![(1, Some("one")), (2, None)]),
        ])?;
        assert!(is_constant(&identical, &mut ctx)?);

        let different = map_array_from_rows(&[
            Some(vec![(1, Some("one")), (2, None)]),
            Some(vec![(1, Some("one")), (3, None)]),
        ])?;
        assert!(!is_constant(&different, &mut ctx)?);

        let all_null = map_array_from_rows(&[None, None])?;
        assert!(is_constant(&all_null, &mut ctx)?);

        Ok(())
    }

    #[test]
    fn empty_constant_leaves_partial_empty() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = ConstantArray::new(Scalar::from(99i32), 0).into_array();
        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, array.dtype().clone())?;

        acc.accumulate(&array, &mut ctx)?;

        assert!(acc.partial_scalar()?.is_null());
        Ok(())
    }

    /// Merging a non-constant partial into a materialized empty one must keep the false verdict
    /// in the partial scalar rather than collapsing it to the empty state.
    #[test]
    fn non_constant_merged_into_empty_keeps_verdict() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut empty = Accumulator::try_new(IsConstant, EmptyOptions, dtype.clone())?;
        let mut varying = Accumulator::try_new(IsConstant, EmptyOptions, dtype)?;

        // An empty batch materializes the empty partial in place.
        empty.accumulate(
            &PrimitiveArray::new(Buffer::<i32>::empty(), Validity::NonNullable).into_array(),
            &mut ctx,
        )?;
        varying.accumulate(&buffer![1i32, 2].into_array(), &mut ctx)?;
        empty.merge_from(&mut varying)?;

        assert!(!empty.partial_scalar()?.is_null());
        assert_eq!(
            empty.finish()?,
            Scalar::bool(false, Nullability::NonNullable)
        );
        Ok(())
    }

    /// A non-constant verdict without an observed value is not the empty state.
    #[test]
    fn non_constant_partial_without_value_is_not_empty() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let owned = AggregateDTypes::try_new(&IsConstant, &EmptyOptions, dtype)?;
        let args = owned.args(&EmptyOptions);
        let partial = IsConstantPartial {
            is_constant: false,
            first_value: None,
        };

        let scalar = IsConstant.to_scalar(args, &partial)?;
        assert!(!scalar.is_null());
        let parsed = IsConstant.partial_from_scalar(args, &scalar)?;
        assert_eq!(
            IsConstant.finalize_scalar(args, &parsed)?,
            Scalar::bool(false, Nullability::NonNullable)
        );
        Ok(())
    }

    #[rstest]
    fn empty_batch_leaves_constant_partial_empty(
        #[values("primitive", "dict", "runend")] encoding: &str,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let empty = match encoding {
            "primitive" => Buffer::<i32>::empty().into_array(),
            "dict" => DictArray::try_new(
                Buffer::<u32>::empty().into_array(),
                buffer![1i32].into_array(),
            )?
            .into_array(),
            "runend" => RunEnd::encode(Buffer::<i32>::empty().into_array(), &mut ctx)?.into_array(),
            _ => unreachable!(),
        };
        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, empty.dtype().clone())?;
        acc.accumulate(&empty, &mut ctx)?;

        assert!(acc.partial_scalar()?.is_null());
        assert!(!is_constant(&empty, &mut ctx)?);

        acc.accumulate(&buffer![1i32, 1].into_array(), &mut ctx)?;
        acc.accumulate(&empty, &mut ctx)?;

        assert_eq!(acc.finish()?, Scalar::bool(true, Nullability::NonNullable));
        Ok(())
    }

    #[test]
    fn grouped_is_constant() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = PrimitiveArray::from_option_iter([Some(5i32), Some(5), Some(6), None, None])
            .into_array();
        let dtype = elements.dtype().clone();

        // The groups are `[5, 5]`, `[5, 6]`, `[]`, `[null, null]`, and a null group.
        let groups = ListViewArray::try_new(
            elements,
            buffer![0i32, 1, 0, 3, 0].into_array(),
            buffer![2i32, 2, 0, 2, 0].into_array(),
            Validity::from_iter([true, true, true, true, false]),
            &mut ctx,
        )?
        .into_array();

        let mut acc = GroupedAccumulator::try_new(IsConstant, EmptyOptions, dtype)?;
        acc.accumulate_list(&groups, &mut ctx)?;

        assert_arrays_eq!(
            acc.finish()?,
            BoolArray::from_iter([true, false, false, true, false]),
            &mut ctx
        );
        Ok(())
    }
}
