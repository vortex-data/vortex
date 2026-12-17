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
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Repeated;
use vortex_array::arrays::repeated::RepeatedArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_array::stats::StatsProviderExt;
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
use crate::min_max::has_nan_values;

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

/// Returns whether a non-empty array has the same value in every row, counting nulls as equal.
pub fn is_constant(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    // Short-circuit using cached array statistics.
    if let Precision::Exact(value) = array.statistics().get_as::<bool>(Stat::IsConstant) {
        return Ok(value);
    }

    // Empty arrays are not constant.
    if array.is_empty() {
        return Ok(false);
    }

    // The aggregate does not support null and variant dtypes. Such an array is constant if it has
    // one value, is constant-encoded or is all null. A null-dtype array is always all null.
    if IsConstant
        .return_dtype(&EmptyOptions, array.dtype())
        .is_none()
    {
        if array.len() == 1 || array.is::<Constant>() || array.all_invalid(ctx)? {
            array
                .statistics()
                .set(Stat::IsConstant, Precision::Exact(true.into()));
            return Ok(true);
        }

        // The values cannot be compared, so the array can be constant without being known to be.
        // Do not cache this answer as an exact statistic.
        return Ok(false);
    }

    Ok(constant_value(array, ctx)?.is_some())
}

/// Returns one row with the input dtype if all rows compare equal, including all-null inputs.
///
/// Empty, varying and unsupported inputs return `None`. A nested row can share the input's buffers
/// so that callers can keep the value without building a scalar for each of its children.
pub fn constant_row(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<ArrayRef>> {
    if array.is_empty() || !supports_is_constant(array.dtype()) {
        return Ok(None);
    }
    if array.dtype() == &DType::Null || array.is::<Constant>() {
        return array.slice(0..1).map(Some);
    }

    // A dictionary kernel can select a non-nullable value even when its codes are nullable.
    let row = match constant_value(array, ctx)? {
        Some(Representative::Row { array, .. }) => array,
        Some(Representative::Scalar(value)) => ConstantArray::new(value, 1).into_array(),
        None => return Ok(None),
    };

    row.cast(array.dtype().clone()).map(Some)
}

fn constant_value(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Representative>> {
    let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    let value = acc.take_partial().and_then(|partial| partial.first_value);

    array
        .statistics()
        .set(Stat::IsConstant, Precision::Exact(value.is_some().into()));

    Ok(value)
}

/// Decides whether a non-empty `batch` is constant from its statistics and validity alone, without
/// decoding its values. Returns `None` when the values must be inspected.
fn batch_is_constant(batch: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<bool>> {
    if let Precision::Exact(value) = batch.statistics().get_as::<bool>(Stat::IsConstant) {
        return Ok(Some(value));
    }
    if batch.len() == 1 || batch.all_invalid(ctx)? {
        return Ok(Some(true));
    }
    // Some values are null and some are not.
    if !batch.all_valid(ctx)? {
        return Ok(Some(false));
    }

    let stats = batch.statistics();
    if let Precision::Exact(min) = stats.get(Stat::Min)
        && let Precision::Exact(max) = stats.get(Stat::Max)
        && min == max
        // Extrema skip NaNs even for extensions whose storage is floating point.
        && (!has_nan_values(batch.dtype())
            || stats.get_as::<u64>(Stat::NaNCount) == Precision::exact(0u64))
    {
        return Ok(Some(true));
    }
    Ok(None)
}

/// Compute whether an array is constant.
///
/// Returns a `Bool(NonNullable)` scalar.
/// The partial state is a nullable struct `{is_constant: Bool(NN), value: input_dtype?}`.
/// A null struct means the accumulator has seen no data yet (empty).
#[derive(Clone, Debug)]
pub struct IsConstant;

impl IsConstant {
    /// Build a native partial from the batch and its `is_constant` result.
    pub fn make_partial(
        batch: &ArrayRef,
        is_constant: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<IsConstantPartial> {
        if batch.is_empty() {
            return Ok(IsConstantPartial::empty());
        }

        if !is_constant {
            return Ok(IsConstantPartial::non_constant());
        }
        if let Some(value) = batch.as_constant() {
            return Ok(IsConstantPartial::from_scalar(value.clone()));
        }
        if !batch.dtype().is_nested() {
            return Ok(IsConstantPartial::from_scalar(
                batch.execute_scalar(0, ctx)?,
            ));
        }

        // A nested scalar would require reading every child just to retain the first row.
        Ok(IsConstantPartial {
            is_constant: true,
            first_value: Some(Representative::Row {
                array: batch.slice(0..1)?,
                ctx: Box::new(ctx.clone()),
            }),
        })
    }
}

/// Partial accumulator state for is_constant.
pub struct IsConstantPartial {
    is_constant: bool,
    /// While constant, `None` means empty and `Some(null)` means all nulls.
    /// A non-constant batch need not retain a representative value.
    first_value: Option<Representative>,
}

enum Representative {
    Scalar(Scalar),
    Row {
        array: ArrayRef,
        // Keep the kernel snapshot for merge_partials and to_scalar, which have no context.
        ctx: Box<ExecutionCtx>,
    },
}

impl Representative {
    fn matches(&mut self, mut other: Self) -> VortexResult<bool> {
        let (lhs, ctx, rhs) = match (self, &mut other) {
            (Self::Scalar(a), Self::Scalar(b)) => return Ok(a == b),
            (Self::Row { array, ctx }, rhs) | (rhs, Self::Row { array, ctx }) => (array, ctx, rhs),
        };
        let rhs = match rhs {
            Self::Scalar(value) => ConstantArray::new(value.clone(), 1).into_array(),
            Self::Row { array, .. } => array.clone(),
        };
        // A nullable accumulator also accepts non-nullable batches.
        if lhs.dtype() != rhs.dtype() {
            let dtype = lhs.dtype().as_nullable();
            return all_non_distinct(&lhs.cast(dtype.clone())?, &rhs.cast(dtype)?, ctx);
        }
        all_non_distinct(lhs, &rhs, ctx)
    }

    fn to_scalar(&self) -> VortexResult<Scalar> {
        match self {
            Self::Scalar(value) => Ok(value.clone()),
            Self::Row { array, ctx } => array.execute_scalar(0, &mut ctx.as_ref().clone()),
        }
    }
}

impl IsConstantPartial {
    /// A constant batch whose value is already available as a scalar.
    pub fn from_scalar(value: Scalar) -> Self {
        Self {
            is_constant: true,
            first_value: Some(Representative::Scalar(value.into_nullable())),
        }
    }

    /// The state of a group with no accumulated values.
    fn empty() -> Self {
        Self {
            is_constant: true,
            first_value: None,
        }
    }

    pub(crate) fn non_constant() -> Self {
        Self {
            is_constant: false,
            first_value: None,
        }
    }

    fn merge(&mut self, other: Self) -> VortexResult<()> {
        if !self.is_constant {
            return Ok(());
        }
        if !other.is_constant || self.first_value.is_none() {
            *self = other;
        } else if let (Some(first), Some(value)) = (&mut self.first_value, other.first_value)
            && !first.matches(value)?
        {
            *self = Self::non_constant();
        }
        Ok(())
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

        if !is_constant {
            return Ok(IsConstantPartial::non_constant());
        }
        let Some(value) = scalar.as_struct().field_by_idx(1) else {
            vortex_bail!("Missing value in IsConstant partial")
        };
        Ok(IsConstantPartial::from_scalar(value))
    }

    fn merge_partials(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        mut acc: Self::Partial,
        partial: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        acc.merge(partial)?;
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
            Some(first_value) => first_value.to_scalar()?.cast(&element_dtype)?,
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

    fn try_accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        state: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if !state.is_constant || batch.is_empty() {
            return Ok(true);
        }

        if let Some(repeated) = batch.as_opt::<Repeated>()
            && repeated.child().len() == 1
        {
            state.merge(IsConstant::make_partial(repeated.child(), true, ctx)?)?;
            return Ok(true);
        }

        let Some(is_constant) = batch_is_constant(batch, ctx)? else {
            return Ok(false);
        };
        state.merge(IsConstant::make_partial(batch, is_constant, ctx)?)?;
        Ok(true)
    }

    fn accumulate(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if !partial.is_constant || batch.is_empty() {
            return Ok(());
        }

        match batch {
            Columnar::Constant(c) => {
                partial.merge(IsConstantPartial::from_scalar(c.scalar().clone()))
            }
            Columnar::Canonical(c) => {
                let array_ref = c.clone().into_array();

                if c.len() == 1 || array_ref.all_invalid(ctx)? {
                    return partial.merge(IsConstant::make_partial(&array_ref, true, ctx)?);
                }
                if !array_ref.all_valid(ctx)? {
                    return partial.merge(IsConstantPartial::non_constant());
                }

                let batch_is_constant = match c {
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
                        vortex_bail!("TODO(connor)[Union]: implement IsConstant for Union arrays")
                    }
                    Canonical::Variant(_) => {
                        vortex_bail!("Variant arrays don't support IsConstant")
                    }
                };

                partial.merge(IsConstant::make_partial(
                    &array_ref,
                    batch_is_constant,
                    ctx,
                )?)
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
    use vortex_array::IntoArray as _;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::DynGroupedAccumulator;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::GroupedAccumulator;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::NullArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::runend::RunEnd;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::MapBuilder;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::MapDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::stats::StatsProviderExt;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_constant::IsConstant;
    use crate::is_constant::IsConstantPartial;
    use crate::is_constant::constant_row;
    use crate::is_constant::is_constant;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    type MapEntryFixture<'a> = (i32, Option<&'a str>);
    type MapRowFixture<'a> = Option<Vec<MapEntryFixture<'a>>>;

    fn map_array_from_rows(rows: &[MapRowFixture<'_>]) -> VortexResult<vortex_array::ArrayRef> {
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

    #[test]
    fn nested_partial_round_trip_accepts_non_nullable_batches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lists = FixedSizeListArray::try_new(
            buffer![3u32, 4, 3, 4, 3, 5].into_array(),
            2,
            Validity::NonNullable,
            3,
        )?
        .into_array();
        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, lists.dtype().as_nullable())?;
        acc.accumulate(&lists.slice(0..2)?, &mut ctx)?;
        let exported = acc.flush()?;
        assert_eq!(
            exported.as_struct().field_by_idx(1),
            Some(lists.execute_scalar(0, &mut ctx)?.into_nullable())
        );

        acc.combine_partials(&exported)?;
        acc.accumulate(&lists.slice(1..2)?, &mut ctx)?;
        assert_eq!(acc.final_scalar()?, Scalar::from(true));
        acc.accumulate(&lists.slice(2..3)?, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::from(false));
        Ok(())
    }

    #[test]
    fn constant_row_uses_the_selected_dictionary_value() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = FixedSizeListArray::try_new(
            buffer![1i32, 2, 3, 4].into_array(),
            2,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        assert!(constant_row(&values, &mut ctx)?.is_none());
        assert!(constant_row(&values.slice(0..0)?, &mut ctx)?.is_none());

        let codes = ConstantArray::new(Scalar::from(Some(1u64)), 100).into_array();
        let dict = DictArray::try_new(codes, values.clone())?.into_array();
        let row = constant_row(&dict, &mut ctx)?.expect("the code is constant");
        assert_eq!(row.dtype(), dict.dtype());
        assert_eq!(row.len(), 1);
        assert_eq!(
            row.execute_scalar(0, &mut ctx)?,
            values.execute_scalar(1, &mut ctx)?.into_nullable()
        );

        let codes = ConstantArray::new(Scalar::null_native::<u64>(), 100).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();
        let row = constant_row(&dict, &mut ctx)?.expect("all codes are null");
        assert_eq!(row.dtype(), dict.dtype());
        assert_eq!(row.len(), 1);
        assert!(row.all_invalid(&mut ctx)?);

        Ok(())
    }

    #[test]
    fn wide_null_lists_are_constant_across_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lists = FixedSizeListArray::try_new(
            NullArray::new(200_000).into_array(),
            100_000,
            Validity::NonNullable,
            2,
        )?
        .into_array();
        let chunked =
            ChunkedArray::try_new(vec![lists.clone(), lists.clone()], lists.dtype().clone())?;
        assert!(is_constant(&chunked.into_array(), &mut ctx)?);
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
        let partial = IsConstantPartial::non_constant();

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

    /// A variant array with equal values cannot be shown to be constant, so it must not get an
    /// exact `IsConstant = false` statistic.
    #[test]
    fn unsupported_dtype_does_not_cache_false() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        let value = Scalar::variant(Scalar::primitive(7i32, Nullability::NonNullable));
        let array = ChunkedArray::try_new(
            vec![
                ConstantArray::new(value.clone(), 1).into_array(),
                ConstantArray::new(value.clone(), 1).into_array(),
            ],
            value.dtype().clone(),
        )?
        .into_array();

        assert!(!is_constant(&array, &mut ctx)?);
        assert_eq!(
            array.statistics().get_as::<bool>(Stat::IsConstant),
            Precision::Absent
        );
        Ok(())
    }
}
