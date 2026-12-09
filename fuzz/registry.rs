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
use vortex::expr as vx;
use vortex::expr::Expression;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex::functions::variant_get::VariantPath;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::RESERVED_VALIDITY_FIELD_NAME;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_temporal::expr::convert_time_zone;
use vortex_temporal::expr::timestamp_to_date;
use vortex_temporal::expr::timestamp_to_time;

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
/// Given entropy and a dtype, generate a non-null value of that dtype. None if
/// dtype does not belong to this generator. Register for dtypes whose random
/// values are mostly invalid.
type NewValue = fn(&mut Unstructured<'_>, &DType) -> AResult<Option<Scalar>>;
/// Given return dtype R and argument dtypes A..., return expressions valid for
/// R(A...)
type Check = fn(&DType, &[DType]) -> Vec<Call>;
/// Given argument dtypes A..., return expression valid for R(A...) for some R
type Synth = fn(&[DType]) -> Vec<Call>;

#[derive(Clone)]
pub(crate) struct Call {
    pub(crate) function: ScalarFnRef,
    pub(crate) args: Vec<DType>,
}

#[derive(Default)]
pub(crate) struct Registry {
    pub(crate) types: Vec<(Weight, NewDType, Option<NewValue>)>,
    /// Weighted generators for given argument and return dtypes
    pub(crate) checks: Vec<(Weight, Check)>,
    /// Weighted generators for given argument dtypes
    pub(crate) synths: Vec<(Weight, Synth)>,
}

impl Registry {
    /// Add a type generator from entropy. Value for this dtype is created via
    /// random_scalar
    fn add_type(&mut self, weight: Weight, dtype: NewDType) {
        self.types.push((checked(weight), dtype, None));
    }

    /// Add a type and an optional non-null value generator from entropy
    #[allow(dead_code)] // Will be used once we add fuzzing for Enum and UUID
    fn add_type_value(&mut self, weight: Weight, dtype: NewDType, value: NewValue) {
        self.types.push((checked(weight), dtype, Some(value)));
    }

    /// Add a generator which returns expressions valid for given argument
    /// dtypes and return dtype. Unlike Synth, Check knows return dtype
    fn add_check(&mut self, weight: Weight, rule: Check) {
        self.checks.push((checked(weight), rule));
    }

    /// Add a generator which returns expressions valid for given argument
    /// dtypes. Unlike Check, Synth doesn't know expression's return dtype
    fn add_synth(&mut self, weight: Weight, rule: Synth) {
        self.synths.push((checked(weight), rule));
    }

    pub(crate) fn dtype(&self, u: &mut Unstructured<'_>, depth: usize) -> AResult<DType> {
        let total = self.types.iter().map(|(weight, ..)| weight).sum::<usize>();
        let mut point = u.int_in_range(0..=total.saturating_sub(1))?;
        for (weight, dtype, _) in &self.types {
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
        for value in self.types.iter().filter_map(|(.., value)| *value) {
            if let Some(scalar) = value(u, dtype)? {
                return Ok(scalar);
            }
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
            _ => random_scalar(u, dtype),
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
}

pub(crate) fn hole() -> Expression {
    vx::root()
}

pub(crate) fn function(shape: Expression) -> ScalarFnRef {
    let function = shape.as_scalar();
    function.vortex_expect("is a scalar function").clone()
}

fn unary(function: ScalarFnRef, pool: &[DType]) -> Vec<Call> {
    let calls = pool.iter().map(|dtype| Call {
        function: function.clone(),
        args: vec![dtype.clone()],
    });
    calls.collect()
}

fn call(shape: Expression, args: Vec<DType>) -> Call {
    Call {
        function: function(shape),
        args,
    }
}

mod builtin {
    use super::*;

    const BOOL: DType = DType::Bool(Nullability::Nullable);
    const MASK: DType = DType::Bool(Nullability::NonNullable);
    const UTF8: DType = DType::Utf8(Nullability::Nullable);
    const VARIANT: DType = DType::Variant(Nullability::Nullable);
    const NULLABILITIES: [Nullability; 2] = [Nullability::Nullable, Nullability::NonNullable];
    const SIZES: [Option<u32>; 4] = [None, Some(0), Some(1), Some(2)];
    const FLOATS: [PType; 3] = [PType::F16, PType::F32, PType::F64];
    const PTYPES: [PType; 11] = [
        PType::U8,
        PType::U16,
        PType::U32,
        PType::U64,
        PType::I8,
        PType::I16,
        PType::I32,
        PType::I64,
        PType::F16,
        PType::F32,
        PType::F64,
    ];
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
        r.add_check(30, not);
        r.add_check(15, logic);
        r.add_check(20, numeric);
        r.add_check(20, decimal_add);
        r.add_check(60, lower);
        r.add_check(30, pack);
        r.add_check(10, select);
        r.add_check(10, cast);
        r.add_check(15, fill_null);
        r.add_check(5, mask);
        r.add_check(10, case_when_no_else);
        r.add_check(20, zip);
        r.add_check(10, case_when);
        r.add_check(20, variant_get);
        r.add_synth(20, null_test);
        r.add_synth(35, compare);
        r.add_synth(20, between);
        r.add_synth(20, like);
        r.add_synth(5, is_nan);
        r.add_synth(15, list_contains);
        r.add_synth(30, list_sum);
        r.add_synth(20, list_length);
        r.add_synth(20, byte_length);
        r.add_synth(30, strpos);
    }

    fn flat(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        Ok(match u.int_in_range(0..=6u8)? {
            0 => DType::Bool(u.arbitrary()?),
            1 => DType::Primitive(u.arbitrary()?, u.arbitrary()?),
            2 => DType::Decimal(u.arbitrary()?, u.arbitrary()?),
            3 => DType::Utf8(u.arbitrary()?),
            4 => DType::Binary(u.arbitrary()?),
            5 => DType::Null,
            _ => DType::FixedSizeBinary(u.int_in_range(1..=16)?, u.arbitrary()?),
        })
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

    fn list(element: &DType, size: Option<u32>) -> DType {
        let (element, nullable) = (Arc::new(element.clone()), Nullability::Nullable);
        size.map_or_else(
            || DType::List(Arc::clone(&element), nullable),
            |size| DType::FixedSizeList(Arc::clone(&element), size, nullable),
        )
    }

    fn narrow(goal: &DType) -> Option<DecimalDType> {
        let decimal = goal.as_decimal_opt()?;
        let precision = decimal.precision().checked_sub(1)?;
        DecimalDType::try_new(precision, decimal.scale()).ok()
    }

    fn not(goal: &DType, _: &[DType]) -> Vec<Call> {
        vec![call(vx::not(hole()), vec![goal.clone()])]
    }

    fn logic(goal: &DType, _: &[DType]) -> Vec<Call> {
        let operators = [BooleanOperator::And, BooleanOperator::Or];
        let calls = operators
            .into_iter()
            .map(|operator| call(vx::boolean(operator, hole(), hole()), vec![goal.clone(); 2]));
        calls.collect()
    }

    fn numeric(goal: &DType, _: &[DType]) -> Vec<Call> {
        let calls = ARITHMETIC
            .into_iter()
            .map(|operator| call(vx::numeric(operator, hole(), hole()), vec![goal.clone(); 2]));
        calls.collect()
    }

    fn decimal_add(goal: &DType, _: &[DType]) -> Vec<Call> {
        let Some(narrow) = narrow(goal) else {
            return Vec::new();
        };
        let operators = [NumericOperator::Add, NumericOperator::Sub];
        let calls = iproduct!(operators, NULLABILITIES).map(|(operator, nullability)| {
            let operand = DType::Decimal(narrow, nullability);
            call(vx::numeric(operator, hole(), hole()), vec![operand; 2])
        });
        calls.collect()
    }

    fn lower(goal: &DType, _: &[DType]) -> Vec<Call> {
        vec![call(vx::lower(hole()), vec![goal.clone()])]
    }

    fn pack(goal: &DType, _: &[DType]) -> Vec<Call> {
        let Some(fields) = goal.as_struct_fields_opt() else {
            return Vec::new();
        };
        let calls = NULLABILITIES.into_iter().map(|nullability| {
            let holes = fields.names().iter().cloned().map(|name| (name, hole()));
            call(vx::pack(holes, nullability), fields.fields().collect())
        });
        calls.collect()
    }

    fn select(goal: &DType, pool: &[DType]) -> Vec<Call> {
        let Some(fields) = goal.as_struct_fields_opt() else {
            return Vec::new();
        };
        let names = fields.names().iter().cloned().collect_vec();
        let extra = FieldName::from(format!("{}_", names.iter().join("")));
        let unique = names.iter().all_unique();
        let mut calls = Vec::new();
        for (added, nullability) in iproduct!(pool, NULLABILITIES) {
            let added = [(extra.clone(), added.clone())];
            let wide = names.iter().cloned().zip(fields.fields()).chain(added);
            let wide = DType::Struct(wide.collect(), nullability);
            if unique {
                let shape = vx::select(names.clone(), hole());
                calls.push(call(shape, vec![wide.clone()]));
            }
            let shape = vx::select_exclude(vec![extra.clone()], hole());
            calls.push(call(shape, vec![wide]));
        }
        calls
    }

    fn cast(goal: &DType, pool: &[DType]) -> Vec<Call> {
        if !goal.is_nested() {
            return unary(function(vx::cast(hole(), goal.clone())), pool);
        }
        let calls = NULLABILITIES.into_iter().map(|nullability| {
            let to = goal.with_nullability(nullability);
            call(vx::cast(hole(), to), vec![goal.clone()])
        });
        calls.collect()
    }

    fn fill_null(goal: &DType, _: &[DType]) -> Vec<Call> {
        vec![call(vx::fill_null(hole(), hole()), vec![goal.clone(); 2])]
    }

    fn mask(goal: &DType, _: &[DType]) -> Vec<Call> {
        vec![call(vx::mask(hole(), hole()), vec![goal.clone(), MASK])]
    }

    fn case_when_no_else(goal: &DType, _: &[DType]) -> Vec<Call> {
        let shape = vx::case_when_no_else(hole(), hole());
        vec![call(shape, vec![BOOL, goal.clone()])]
    }

    fn zip(goal: &DType, _: &[DType]) -> Vec<Call> {
        let shape = vx::zip_expr(hole(), hole(), hole());
        vec![call(shape, vec![goal.clone(), goal.clone(), BOOL])]
    }

    fn case_when(goal: &DType, _: &[DType]) -> Vec<Call> {
        let shape = vx::case_when(hole(), hole(), hole());
        vec![call(shape, vec![BOOL, goal.clone(), goal.clone()])]
    }

    fn variant_get(goal: &DType, pool: &[DType]) -> Vec<Call> {
        if !pool.iter().any(DType::is_variant) {
            return Vec::new();
        }
        let dtype = (!goal.is_variant()).then(|| goal.as_nullable());
        let fields = ["a", "b", ""].into_iter().map(VariantPath::field);
        let indices = (0..4u64).map(|index| VariantPath::from_iter([index.into()]));
        let paths = iter::once(VariantPath::root()).chain(fields).chain(indices);
        let calls = paths.map(|path| {
            let shape = vx::variant_get(hole(), path, dtype.clone());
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
            let shape = vx::list_contains(hole(), hole());
            call(shape, vec![list(any, None), any.clone()])
        });
        calls.collect()
    }

    fn list_sum(_: &[DType]) -> Vec<Call> {
        let calls = iproduct!(PTYPES, NULLABILITIES, SIZES).map(|(ptype, nullability, size)| {
            let element = DType::Primitive(ptype, nullability);
            call(vx::list_sum(hole()), vec![list(&element, size)])
        });
        calls.collect()
    }

    fn list_length(pool: &[DType]) -> Vec<Call> {
        let calls = iproduct!(pool, SIZES)
            .map(|(any, size)| call(vx::list_length(hole()), vec![list(any, size)]));
        calls.collect()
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
    use super::*;

    const ZONES: [&str; 3] = ["UTC", "America/New_York", "Asia/Tokyo"];

    pub(super) fn register(r: &mut Registry) {
        r.add_type(10, timestamp);
        r.add_synth(20, to_date);
        r.add_synth(20, to_time);
        r.add_synth(20, convert);
    }

    fn timestamp(u: &mut Unstructured<'_>, _: usize) -> AResult<DType> {
        let unit = *u.choose(&[
            TimeUnit::Seconds,
            TimeUnit::Milliseconds,
            TimeUnit::Microseconds,
            TimeUnit::Nanoseconds,
        ])?;
        let has_time_zone: bool = u.arbitrary()?;
        let time_zone = has_time_zone.then(|| Arc::from("UTC"));
        let timestamp = Timestamp::new_with_tz(unit, time_zone, u.arbitrary()?);
        Ok(DType::Extension(timestamp.erased()))
    }

    fn to_date(pool: &[DType]) -> Vec<Call> {
        unary(function(timestamp_to_date(hole())), pool)
    }

    fn to_time(pool: &[DType]) -> Vec<Call> {
        unary(function(timestamp_to_time(hole())), pool)
    }

    fn convert(pool: &[DType]) -> Vec<Call> {
        let calls = ZONES
            .into_iter()
            .flat_map(|zone| unary(function(convert_time_zone(hole(), zone)), pool));
        calls.collect()
    }
}
