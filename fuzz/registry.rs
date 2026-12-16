// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Registry for dtypes and expressions we may generate for these dtypes.

use std::iter;
use std::sync::Arc;
use std::sync::LazyLock;

use arbitrary::Error::IncorrectFormat;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use itertools::Itertools;
use itertools::iproduct;
use vortex::dtype::extension::ExtDTypeRef;
use vortex::expr as vx;
use vortex::expr::Expression;
use vortex::scalar::arbitrary::ExtScalarGen;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_expr::ScalarFnExprExt;

/// Frequency of a rule/dtype from 1 to 100
pub(crate) type Weight = usize;

pub(crate) const TYPE_DEPTH: usize = 2;
/// 1 / NULL_SCALAR_RATIO = probability of null scalar
const NULL_SCALAR_RATIO: usize = 8;
/// 1 / DATA_SCALAR_RATIO = probability of scalar taken from input as opposed
/// to generated randomly
const DATA_SCALAR_RATIO: usize = 2;
const MAX_ELEMENTS: usize = 3;

/// Given entropy and remaining nesting depth, generate a dtype
type NewDType = fn(&mut Unstructured<'_>, usize) -> AResult<DType>;

/// A rule proposes calls from the pool of dtypes available to the tree builder.
type Rule = fn(&[DType]) -> Vec<Call>;

/// A candidate call specifies a scalar function and the target dtype of each argument.
///
/// A column and a literal can have the same dtype. In `fill_null(x, fill)`, both arguments have
/// the same base dtype, but `fill` must be a scalar. Setting [`Self::literal_indices`] to `&[1]`
/// leaves only `x` available for the current expression.
#[derive(Clone)]
pub(crate) struct Call {
    pub(crate) function: ScalarFnRef,
    pub(crate) args: Vec<DType>,
    /// The tree builder **must** generate literals at these zero-based indices into [`Self::args`].
    /// At other positions, it can reuse an expression or generate a literal.
    pub(crate) literal_indices: &'static [usize],
}

impl Call {
    /// Returns the positions that can accept the current expression, ignoring dtype nullability.
    ///
    /// Each step grows the tree by wrapping the current expression. If every matching position
    /// requires a literal, the tree builder must skip this call.
    pub(crate) fn matching_arg_indices(&self, dtype: &DType) -> impl Iterator<Item = usize> {
        self.args
            .iter()
            .positions(move |arg| dtype.eq_ignore_nullability(arg))
            .filter(|index| !self.literal_indices.contains(index))
    }
}

#[derive(Default)]
pub(crate) struct Registry {
    pub(crate) types: Vec<(Weight, NewDType)>,
    /// Weighted generators for given argument dtypes
    pub(crate) rules: Vec<(Weight, Rule)>,
    /// Custom scalar value generators for extensions
    pub(crate) ext_generators: Vec<ExtScalarGen>,
}

impl Registry {
    /// Add a type generator from entropy. Value for this dtype is created via
    /// random_scalar
    fn add_type(&mut self, weight: Weight, dtype: NewDType) {
        self.types.push((checked(weight), dtype));
    }

    fn add_ext_scalar_generator(&mut self, generator: ExtScalarGen) {
        self.ext_generators.push(generator);
    }

    /// Add a generator which returns expressions valid for given argument
    /// dtypes
    fn add_rule(&mut self, weight: Weight, rule: Rule) {
        self.rules.push((checked(weight), rule));
    }

    pub(crate) fn dtype(&self, u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let total = self.types.iter().map(|(weight, ..)| weight).sum::<usize>();
        let mut point = u.int_in_range(0..=total.saturating_sub(1))?;
        for (weight, dtype) in &self.types {
            if point < *weight {
                return dtype(u, depth);
            }
            point -= weight;
        }
        Err(IncorrectFormat)
    }

    /// Given entropy, a target dtype, and a function that chooses a scalar
    /// from input data, generate a scalar
    pub(crate) fn value(
        &self,
        u: &mut Unstructured<'_>,
        dtype: &DType,
        data: &impl Fn(&mut Unstructured<'_>, &DType) -> Option<Scalar>,
    ) -> AResult<Scalar> {
        if dtype.is_nullable() && u.ratio(1, NULL_SCALAR_RATIO)? {
            return Ok(Scalar::null(dtype.clone()));
        }
        if u.ratio(1, DATA_SCALAR_RATIO)?
            && let Some(scalar) = data(u, dtype)
        {
            return Ok(scalar);
        }
        let values = |u: &mut Unstructured<'_>, dtype: &DType, count: usize| {
            let values = (0..count).map(|_| self.value(u, dtype, data));
            values.collect::<AResult<Vec<_>>>()
        };
        match dtype {
            DType::List(element, nullability) => {
                let count = u.int_in_range(0..=MAX_ELEMENTS)?;
                let children = values(u, element, count)?;
                Ok(Scalar::list(Arc::clone(element), children, *nullability))
            }
            DType::FixedSizeList(element, size, nullability) => {
                let children = values(u, element, *size as usize)?;
                let element = Arc::clone(element);
                Ok(Scalar::fixed_size_list(element, children, *nullability))
            }
            DType::Map(map, _) => {
                let count = u.int_in_range(0..=MAX_ELEMENTS)?;
                let keys = values(u, &map.key_dtype(), count)?;
                let items = values(u, &map.value_dtype(), count)?;
                Ok(Scalar::map(dtype.clone(), keys.into_iter().zip(items)))
            }
            DType::Struct(fields, _) => {
                let children = fields.fields().map(|field| self.value(u, &field, data));
                let children = children.collect::<AResult<Vec<_>>>()?;
                Ok(Scalar::struct_(dtype.clone(), children))
            }
            _ => random_scalar(u, dtype, &self.ext_generators),
        }
    }
}

fn checked(weight: Weight) -> Weight {
    if !(1..=100).contains(&weight) {
        vortex_panic!("{weight} outside of 1..=100");
    }
    weight
}

pub(crate) static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut registry = Registry::default();
    register(&mut registry);
    registry
});

fn register(registry: &mut Registry) {
    builtin::register(registry);
    temporal::register(registry);
    enum_::register(registry);
    json::register(registry);
}

pub(crate) fn hole() -> Expression {
    vx::root()
}

pub(crate) fn function(shape: Expression) -> ScalarFnRef {
    let function = shape.as_scalar();
    function.vortex_expect("is a scalar function").clone()
}

fn over(pool: &[DType], keep: fn(&DType) -> bool, shape: Expression) -> Vec<Call> {
    let arity = shape.children().len();
    let function = function(shape);
    let calls = pool.iter().filter(|dtype| keep(dtype)).map(|dtype| Call {
        function: function.clone(),
        args: vec![dtype.clone(); arity],
        literal_indices: &[],
    });
    calls.collect()
}

fn call(shape: Expression, args: Vec<DType>) -> Call {
    Call {
        function: function(shape),
        args,
        literal_indices: &[],
    }
}

mod builtin {
    use vortex::functions::between::BetweenOptions;
    use vortex::functions::between::StrictComparison;
    use vortex::functions::lower_bound::LowerBound;
    use vortex::functions::lower_bound::LowerBoundKind;
    use vortex::functions::merge::DuplicateHandling;
    use vortex::functions::variant_get::VariantPath;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::RESERVED_VALIDITY_FIELD_NAME;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar::NumericOperator;
    use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;

    use super::*;

    const BOOL: DType = DType::Bool(Nullability::Nullable);
    const MASK: DType = DType::Bool(Nullability::NonNullable);
    const UTF8: DType = DType::Utf8(Nullability::Nullable);
    const VARIANT: DType = DType::Variant(Nullability::Nullable);
    const NULLABILITIES: [Nullability; 2] = [Nullability::Nullable, Nullability::NonNullable];
    const FLOATS: [PType; 3] = [PType::F16, PType::F32, PType::F64];
    const STRICT: [StrictComparison; 2] = [StrictComparison::Strict, StrictComparison::NonStrict];
    const COMPARISONS: [CompareOperator; 6] = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Gt,
        CompareOperator::Gte,
        CompareOperator::Lt,
        CompareOperator::Lte,
    ];
    const ARITHMETIC: [NumericOperator; 4] = [
        NumericOperator::Add,
        NumericOperator::Sub,
        NumericOperator::Mul,
        NumericOperator::Div,
    ];

    pub(super) fn register(r: &mut Registry) {
        r.add_type(60, flat);
        r.add_type(8, new_struct);
        r.add_type(8, new_list);
        r.add_type(8, new_fixed_size_list);
        r.add_type(6, new_map);
        r.add_rule(30, not);
        r.add_rule(15, logic);
        r.add_rule(20, numeric);
        r.add_rule(60, lower);
        r.add_rule(30, pack);
        r.add_rule(10, select);
        r.add_rule(10, cast);
        r.add_rule(15, fill_null);
        r.add_rule(5, mask);
        r.add_rule(8, case_when_no_else);
        r.add_rule(20, zip);
        r.add_rule(8, case_when);
        r.add_rule(20, variant_get);
        r.add_rule(20, null_test);
        r.add_rule(35, compare);
        r.add_rule(20, between);
        r.add_rule(20, like);
        r.add_rule(5, is_nan);
        r.add_rule(10, list_contains);
        r.add_rule(10, in_list);
        r.add_rule(10, merge);
        r.add_rule(10, lower_bound);
        r.add_rule(5, dynamic);
        r.add_rule(30, list_sum);
        r.add_rule(20, list_length);
        r.add_rule(20, byte_length);
        r.add_rule(30, strpos);
    }

    fn flat(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        DType::arbitrary_flat(u)
    }

    fn new_struct(u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let Some(depth) = depth.checked_sub(1) else {
            return flat(u, 0);
        };
        let names = (0..u.choose_index(3)?).map(|_| u.arbitrary::<FieldName>());
        let names = names.collect::<AResult<Vec<_>>>()?.into_iter();
        let names = names
            .filter(|name| name.as_ref() != RESERVED_VALIDITY_FIELD_NAME)
            .unique()
            .collect_vec();
        let fields = names.iter().map(|_| REGISTRY.dtype(u, depth));
        let fields = fields.collect::<AResult<Vec<_>>>()?;
        let fields = StructFields::new(names.into(), fields);
        Ok(DType::Struct(fields, u.arbitrary()?))
    }

    fn new_list(u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let Some(depth) = depth.checked_sub(1) else {
            return flat(u, 0);
        };
        let element = Arc::new(REGISTRY.dtype(u, depth)?);
        Ok(DType::List(element, u.arbitrary()?))
    }

    fn new_fixed_size_list(u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let Some(depth) = depth.checked_sub(1) else {
            return flat(u, 0);
        };
        let element = Arc::new(REGISTRY.dtype(u, depth)?);
        let size = u.int_in_range(0..=2u32)?;
        Ok(DType::FixedSizeList(element, size, u.arbitrary()?))
    }

    fn new_map(u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let Some(depth) = depth.checked_sub(1) else {
            return flat(u, 0);
        };
        let key = REGISTRY.dtype(u, depth)?.try_as_nonnullable();
        let key = key.unwrap_or(MASK);
        let value = REGISTRY.dtype(u, depth)?;
        DType::map(key, value, false, u.arbitrary()?).map_err(|_| IncorrectFormat)
    }

    fn not(pool: &[DType]) -> Vec<Call> {
        over(pool, DType::is_boolean, vx::not(hole()))
    }

    fn logic(pool: &[DType]) -> Vec<Call> {
        let operators = [BooleanOperator::And, BooleanOperator::Or];
        let calls = operators.into_iter().flat_map(|operator| {
            let shape = vx::boolean(operator, hole(), hole());
            over(pool, DType::is_boolean, shape)
        });
        calls.collect()
    }

    fn numeric(pool: &[DType]) -> Vec<Call> {
        let number = |dtype: &DType| dtype.is_primitive() || dtype.is_decimal();
        let calls = ARITHMETIC.into_iter().flat_map(|operator| {
            let shape = vx::numeric(operator, hole(), hole());
            over(pool, number, shape)
        });
        calls.collect()
    }

    fn lower(pool: &[DType]) -> Vec<Call> {
        over(pool, DType::is_utf8, vx::lower(hole()))
    }

    fn pack(pool: &[DType]) -> Vec<Call> {
        let fields = pool.windows(1).chain(pool.windows(2));
        let calls = iproduct!(fields, NULLABILITIES).map(|(fields, nullability)| {
            let names = ["a", "b"].into_iter().take(fields.len());
            let holes = names.map(|name| (FieldName::from(name), hole()));
            call(vx::pack(holes, nullability), fields.to_vec())
        });
        calls.collect()
    }

    fn select(pool: &[DType]) -> Vec<Call> {
        let mut calls = Vec::new();
        for dtype in pool {
            let fields = dtype.as_struct_fields_opt();
            let Some(name) = fields.and_then(|fields| fields.names().iter().next()) else {
                continue;
            };
            if fields.is_some_and(|fields| fields.names().iter().all_unique()) {
                let shape = vx::select(vec![name.clone()], hole());
                calls.push(call(shape, vec![dtype.clone()]));
            }
            let shape = vx::select_exclude(vec![name.clone()], hole());
            calls.push(call(shape, vec![dtype.clone()]));
        }
        calls
    }

    fn cast(pool: &[DType]) -> Vec<Call> {
        // Skip dtypes which have no non-nullable form
        let flipped = pool
            .iter()
            .filter_map(|from| Some((from, from.try_as_nonnullable()?)))
            .flat_map(|(from, to)| [(from, to.as_nullable()), (from, to)]);
        let pairs = iproduct!(pool, pool).map(|(from, to)| (from, to.clone()));
        let calls = pairs
            .chain(flipped)
            .map(|(from, to)| call(vx::cast(hole(), to), vec![from.clone()]));
        calls.collect()
    }

    fn fill_null(pool: &[DType]) -> Vec<Call> {
        let mut calls = over(pool, |_| true, vx::fill_null(hole(), hole()));
        for call in &mut calls {
            call.literal_indices = &[1];
        }
        calls
    }

    fn mask(pool: &[DType]) -> Vec<Call> {
        let calls = pool
            .iter()
            .map(|any| call(vx::mask(hole(), hole()), vec![any.clone(), MASK]));
        calls.collect()
    }

    fn case_when_no_else(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().map(|any| {
            let shape = vx::case_when_no_else(hole(), hole());
            call(shape, vec![BOOL, any.clone()])
        });
        calls.collect()
    }

    fn zip(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().map(|any| {
            let shape = vx::zip_expr(hole(), hole(), hole());
            call(shape, vec![any.clone(), any.clone(), BOOL])
        });
        calls.collect()
    }

    fn case_when(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().map(|any| {
            let shape = vx::case_when(hole(), hole(), hole());
            call(shape, vec![BOOL, any.clone(), any.clone()])
        });
        calls.collect()
    }

    fn variant_get(pool: &[DType]) -> Vec<Call> {
        if !pool.iter().any(DType::is_variant) {
            return Vec::new();
        }
        let typed = pool.iter().filter(|dtype| !dtype.is_variant());
        let dtypes = iter::once(None).chain(typed.map(|dtype| Some(dtype.as_nullable())));
        let fields = ["a", "b", ""].into_iter().map(VariantPath::field);
        let indices = (0..=MAX_ELEMENTS as u64).map(|index| VariantPath::from_iter([index.into()]));
        let paths = iter::once(VariantPath::root()).chain(fields).chain(indices);
        let calls = iproduct!(paths, dtypes.collect_vec()).map(|(path, dtype)| {
            let shape = vx::variant_get(hole(), path, dtype);
            call(shape, vec![VARIANT])
        });
        calls.collect()
    }

    fn null_test(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().flat_map(|any| {
            [
                call(vx::is_null(hole()), vec![any.clone()]),
                call(vx::is_not_null(hole()), vec![any.clone()]),
            ]
        });
        calls.collect()
    }

    fn compare(pool: &[DType]) -> Vec<Call> {
        let calls = iproduct!(pool, COMPARISONS).map(|(any, operator)| {
            let shape = vx::compare(operator, hole(), hole());
            call(shape, vec![any.clone(); 2])
        });
        calls.collect()
    }

    fn between(pool: &[DType]) -> Vec<Call> {
        let calls = iproduct!(pool, STRICT, STRICT).map(|(any, lower_strict, upper_strict)| {
            let options = BetweenOptions {
                lower_strict,
                upper_strict,
            };
            let shape = vx::between(hole(), hole(), hole(), options);
            call(shape, vec![any.clone(); 3])
        });
        calls.collect()
    }

    fn like(_: &[DType]) -> Vec<Call> {
        vec![
            call(vx::like(hole(), hole()), vec![UTF8, UTF8]),
            call(vx::ilike(hole(), hole()), vec![UTF8, UTF8]),
            call(vx::not_like(hole(), hole()), vec![UTF8, UTF8]),
            call(vx::not_ilike(hole(), hole()), vec![UTF8, UTF8]),
        ]
    }

    fn is_nan(_: &[DType]) -> Vec<Call> {
        let calls = iproduct!(FLOATS, NULLABILITIES).map(|(float, nullability)| {
            let float = DType::Primitive(float, nullability);
            call(vx::is_nan(hole()), vec![float])
        });
        calls.collect()
    }

    fn list_contains(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().map(|any| {
            let list = DType::List(Arc::new(any.clone()), Nullability::Nullable);
            let shape = vx::list_contains(hole(), hole());
            call(shape, vec![list, any.clone()])
        });
        calls.collect()
    }

    fn in_list(pool: &[DType]) -> Vec<Call> {
        let calls = pool.iter().map(|any| {
            let list = DType::List(Arc::new(any.clone()), Nullability::Nullable);
            call(vx::in_list(hole(), hole()), vec![any.clone(), list])
        });
        calls.collect()
    }

    fn merge(pool: &[DType]) -> Vec<Call> {
        let structs = pool.iter().filter(|dtype| dtype.is_struct());
        let structs = structs.map(DType::as_nonnullable).collect_vec();
        let handling = [DuplicateHandling::RightMost, DuplicateHandling::Error];
        let calls = iproduct!(&structs, &structs, handling).map(|(left, right, handling)| {
            let shape = vx::merge_opts([hole(), hole()], handling);
            call(shape, vec![left.clone(), right.clone()])
        });
        calls.collect()
    }

    fn lower_bound(_: &[DType]) -> Vec<Call> {
        let kinds = [LowerBoundKind::Min, LowerBoundKind::Max];
        let calls = kinds.map(|kind| {
            let shape = LowerBound.new_expr(kind, [hole(), hole()]);
            call(shape, vec![UTF8, UTF8])
        });
        calls.to_vec()
    }

    // TODO(myrrc): this doesn't check dynamic value update
    fn dynamic(pool: &[DType]) -> Vec<Call> {
        let flat = |dtype: &&DType| dtype.is_primitive() || dtype.is_utf8() || dtype.is_boolean();
        let flat = pool.iter().filter(flat);
        let calls = iproduct!(flat, COMPARISONS, [false, true], [false, true]);
        let calls = calls.map(|(any, operator, default, known)| {
            let value = known
                .then(|| Scalar::zero_value(any).into_value())
                .flatten();
            let value = move || value.clone();
            let shape = vx::dynamic(operator, value, any.clone(), default, hole());
            call(shape, vec![any.clone()])
        });
        calls.collect()
    }

    fn list_sum(pool: &[DType]) -> Vec<Call> {
        let list = |dtype: &DType| match dtype {
            DType::List(element, _) | DType::FixedSizeList(element, ..) => element.is_primitive(),
            _ => false,
        };
        over(pool, list, vx::list_sum(hole()))
    }

    fn list_length(pool: &[DType]) -> Vec<Call> {
        let list = |dtype: &DType| matches!(dtype, DType::List(..) | DType::FixedSizeList(..));
        over(pool, list, vx::list_length(hole()))
    }

    fn byte_length(_: &[DType]) -> Vec<Call> {
        let binary = NULLABILITIES.into_iter().map(DType::Binary);
        let calls = iter::once(UTF8)
            .chain(binary)
            .map(|child| call(vx::byte_length(hole()), vec![child]));
        calls.collect()
    }

    fn strpos(_: &[DType]) -> Vec<Call> {
        vec![call(vx::strpos(hole(), hole()), vec![UTF8, UTF8])]
    }
}

mod temporal {
    use vortex_temporal::datetime::Date;
    use vortex_temporal::datetime::TemporalRounding;
    use vortex_temporal::datetime::Time;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;
    use vortex_temporal::expr::change_time_unit;
    use vortex_temporal::expr::convert_time_zone;
    use vortex_temporal::expr::date_at_time;
    use vortex_temporal::expr::replace_time_zone;
    use vortex_temporal::expr::timestamp_to_date;
    use vortex_temporal::expr::timestamp_to_time;
    use vortex_temporal::replace_time_zone::ReplaceTimeZoneOptions;

    use super::*;

    static ZONES: LazyLock<[Arc<str>; 3]> =
        LazyLock::new(|| ["UTC", "America/New_York", "Asia/Tokyo"].map(Arc::from));
    const UNITS: [TimeUnit; 4] = [
        TimeUnit::Seconds,
        TimeUnit::Milliseconds,
        TimeUnit::Microseconds,
        TimeUnit::Nanoseconds,
    ];
    static TARGETS: LazyLock<Vec<Option<Arc<str>>>> = LazyLock::new(|| {
        let zones = ZONES.iter().cloned().map(Some);
        zones.chain([None]).collect()
    });
    const ROUNDINGS: [TemporalRounding; 4] = [
        TemporalRounding::Exact,
        TemporalRounding::TowardZero,
        TemporalRounding::Floor,
        TemporalRounding::NearestTiesAwayFromZero,
    ];

    pub(super) fn register(r: &mut Registry) {
        r.add_type(10, timestamp);
        r.add_type(10, time);
        r.add_ext_scalar_generator((Time.id(), time_value));
        r.add_rule(20, to_date);
        r.add_rule(20, to_time);
        r.add_rule(20, convert);
        r.add_rule(20, change_unit);
        r.add_rule(20, at_time);
        r.add_rule(10, replace);
    }

    fn time(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        let time = Time::new(*u.choose(&UNITS)?, u.arbitrary()?);
        Ok(DType::Extension(time.erased()))
    }

    fn time_value(u: &mut Unstructured<'_>, ext_dtype: &ExtDTypeRef) -> AResult<Scalar> {
        let unit = *ext_dtype.metadata::<Time>();
        let count = u.int_in_range(0..=unit.units_per_day() - 1)?;
        let storage_dtype = ext_dtype.storage_dtype().clone();
        let value = if storage_dtype.as_ptype() == PType::I32 {
            i32::try_from(count).vortex_expect("time of day").into()
        } else {
            count.into()
        };
        let storage = Scalar::try_new(storage_dtype, Some(value)).vortex_expect("storage scalar");
        Ok(Scalar::extension_ref(ext_dtype.clone(), storage))
    }

    fn timestamp(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        let unit = *u.choose(&UNITS)?;
        let has_time_zone: bool = u.arbitrary()?;
        let time_zone = has_time_zone
            .then(|| u.choose(&*ZONES).cloned())
            .transpose()?;
        let timestamp = Timestamp::new_with_tz(unit, time_zone, u.arbitrary()?);
        Ok(DType::Extension(timestamp.erased()))
    }

    fn to_date(pool: &[DType]) -> Vec<Call> {
        over(pool, DType::is_extension, timestamp_to_date(hole()))
    }

    fn to_time(pool: &[DType]) -> Vec<Call> {
        over(pool, DType::is_extension, timestamp_to_time(hole()))
    }

    fn convert(pool: &[DType]) -> Vec<Call> {
        let calls = ZONES.iter().flat_map(|zone| {
            let shape = convert_time_zone(hole(), Arc::clone(zone));
            over(pool, DType::is_extension, shape)
        });
        calls.collect()
    }

    fn is<V: ExtVTable>(dtype: &&DType) -> bool {
        dtype.as_extension_opt().is_some_and(|e| e.is::<V>())
    }

    fn change_unit(pool: &[DType]) -> Vec<Call> {
        let calls = iproduct!(UNITS, ROUNDINGS).flat_map(|(unit, rounding)| {
            let shape = change_time_unit(hole(), unit, rounding);
            over(pool, DType::is_extension, shape)
        });
        calls.collect()
    }

    fn at_time(pool: &[DType]) -> Vec<Call> {
        let dates = pool.iter().filter(is::<Date>);
        let times = pool.iter().filter(is::<Time>);
        let calls = iproduct!(dates, times, UNITS).map(|(date, time, unit)| {
            let shape = date_at_time(hole(), hole(), unit);
            call(shape, vec![date.clone(), time.clone()])
        });
        calls.collect()
    }

    fn replace(pool: &[DType]) -> Vec<Call> {
        let timestamps = pool.iter().filter(is::<Timestamp>);
        let calls = iproduct!(timestamps, TARGETS.iter().cloned(), [false, true]);
        let calls = calls.map(|(timestamp, time_zone, null_on_non_existent)| {
            let options = ReplaceTimeZoneOptions {
                time_zone,
                null_on_non_existent,
            };
            let shape = replace_time_zone(hole(), hole(), options);
            let policy = DType::Utf8(Nullability::Nullable);
            call(shape, vec![timestamp.clone(), policy])
        });
        calls.collect()
    }
}

mod enum_ {
    use vortex_enum::Enum;
    use vortex_enum::EnumMetadata;

    use super::*;

    pub(super) fn register(r: &mut Registry) {
        r.add_type(10, new_enum);
        r.add_ext_scalar_generator((Enum.id(), enum_value));
        r.add_rule(10, enum_to_utf8);
        r.add_rule(10, utf8_to_enum);
    }

    fn new_enum(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        let count = u.int_in_range(0..=MAX_ELEMENTS)?;
        let values = (0..count).map(|i| format!("enum_{i}"));
        let metadata = EnumMetadata::try_new(values).vortex_expect("enum");
        let nullability = if count == 0 {
            Nullability::Nullable
        } else {
            u.arbitrary()?
        };
        let storage = DType::Primitive(PType::U32, nullability);
        let ext_dtype =
            ExtDType::<Enum>::try_from_storage(metadata, storage).vortex_expect("enum extension");
        Ok(DType::Extension(ext_dtype.erased()))
    }

    fn enum_value(u: &mut Unstructured<'_>, ext_dtype: &ExtDTypeRef) -> AResult<Scalar> {
        let metadata = ext_dtype.metadata::<Enum>();
        let len = metadata.len();
        if len == 0 {
            return Ok(Scalar::null(DType::Extension(ext_dtype.clone())));
        }
        let len: u32 = len.try_into().vortex_expect("overflow");
        let value = u.int_in_range(0..=len - 1)?.into();
        let storage_dtype = ext_dtype.storage_dtype().clone();
        let storage_scalar =
            Scalar::try_new(storage_dtype, Some(value)).vortex_expect("storage scalar");
        Ok(Scalar::extension_ref(ext_dtype.clone(), storage_scalar))
    }

    fn is_enum(dtype: &DType) -> bool {
        let dtype = dtype.as_extension_opt();
        dtype.is_some_and(|e| e.is::<Enum>())
    }

    fn enum_to_utf8(pool: &[DType]) -> Vec<Call> {
        let expr = vortex_enum::enum_to_utf8(hole());
        over(pool, is_enum, expr)
    }

    fn utf8_to_enum(pool: &[DType]) -> Vec<Call> {
        let dtype = pool.iter().find(|d| is_enum(d));
        let Some(dtype) = dtype else {
            return vec![];
        };
        let metadata = dtype.as_extension().metadata::<Enum>();
        let expr = vortex_enum::utf8_to_enum(hole(), metadata.clone());
        over(pool, DType::is_utf8, expr)
    }
}

mod json {
    use serde_json::Map;
    use serde_json::Number;
    use serde_json::Value;
    use vortex_array::EmptyMetadata;
    use vortex_json::Json;
    use vortex_json::ShreddingSpec;

    use super::*;

    pub(super) fn register(r: &mut Registry) {
        r.add_type(10, new_json);
        r.add_ext_scalar_generator((Json.id(), json_value));
        r.add_rule(10, utf8_to_json);
        r.add_rule(10, json_to_utf8);
        r.add_rule(10, json_to_variant);
    }

    fn new_json(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        let ext_dtype = ExtDType::try_with_vtable(Json, EmptyMetadata, u.arbitrary()?);
        Ok(DType::Extension(ext_dtype.vortex_expect("json").erased()))
    }

    fn json_value(u: &mut Unstructured<'_>, ext_dtype: &ExtDTypeRef) -> AResult<Scalar> {
        let text = json(u, TYPE_DEPTH)?.to_string();
        let storage = Scalar::utf8(text, ext_dtype.storage_dtype().nullability());
        Ok(Scalar::extension_ref(ext_dtype.clone(), storage))
    }

    fn json(u: &mut Unstructured<'_>, depth: usize) -> AResult<Value> {
        let kinds = if depth == 0 { 3 } else { 5 };
        Ok(match u.int_in_range(0..=kinds)? {
            0 => Value::Null,
            1 => Value::Bool(u.arbitrary()?),
            2 => number(u)?,
            3 => Value::String(u.arbitrary()?),
            4 => {
                let count = u.int_in_range(0..=MAX_ELEMENTS)?;
                let items = (0..count).map(|_| json(u, depth - 1));
                Value::Array(items.collect::<AResult<_>>()?)
            }
            _ => {
                let count = u.int_in_range(0..=MAX_ELEMENTS)?;
                let fields = (0..count).map(|_| Ok((u.arbitrary()?, json(u, depth - 1)?)));
                Value::Object(fields.collect::<AResult<Map<_, _>>>()?)
            }
        })
    }

    fn number(u: &mut Unstructured<'_>) -> AResult<Value> {
        let dtype = DType::Primitive(u.arbitrary()?, Nullability::NonNullable);
        let scalar = random_scalar(u, &dtype, &[])?;
        let value = scalar.as_primitive().pvalue().ok_or(IncorrectFormat)?;
        let integer = value.as_i128().and_then(Number::from_i128);
        let number = integer.or_else(|| Number::from_f64(value.cast().ok()?));
        Ok(number.map_or(Value::Null, Value::Number))
    }

    fn utf8_to_json(pool: &[DType]) -> Vec<Call> {
        over(pool, DType::is_utf8, vortex_json::utf8_to_json(hole()))
    }

    fn is_json(dtype: &DType) -> bool {
        let dtype = dtype.as_extension_opt();
        dtype.is_some_and(|e| e.is::<Json>())
    }

    fn json_to_utf8(pool: &[DType]) -> Vec<Call> {
        over(pool, is_json, vortex_json::json_to_utf8(hole()))
    }

    fn json_to_variant(pool: &[DType]) -> Vec<Call> {
        let spec = ShreddingSpec::empty();
        let shape = vortex_json::json_to_variant(hole(), spec);
        over(pool, is_json, shape)
    }
}
