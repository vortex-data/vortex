// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use num_traits::PrimInt;
use prost::Message;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Bool;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::compute::conformance::hegel::draw_validity_for;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::dtype::i256;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ArrayReduceNode;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::VecExecutionArgs;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_array::test_harness::ExpectedOutcome;
use vortex_array::test_harness::assert_execution_paths;
use vortex_array::test_harness::check_metadata;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::bound;
use vortex_expr::checked_add;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::lit;
use vortex_expr::proto::ExprSerializeProtoExt;
use vortex_expr::root;
use vortex_sequence::Sequence;
use vortex_session::VortexSession;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;

use super::InList;
use super::ListContains;
use super::MembershipOptions;
use super::PreparedSet;
use super::PreparedSetData;
use super::fold;
use super::process_matches;
use crate::expr::in_list;
use crate::expr::in_list_with_mode;
use crate::expr::list_contains;
use crate::expr::list_contains_with_mode;
use crate::tests::draw_len;
use crate::tests::draw_nullability;
use crate::tests::opaque_scalar;
use crate::tests::slice_with_padding;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    vortex_sequence::initialize(&session);
    crate::initialize(&session);
    session
});

const DEFAULT: MembershipOptions = MembershipOptions::list_contains(CompareMode::TOTAL_ORDER);
const SQL: MembershipOptions = MembershipOptions::in_list(CompareMode::TOTAL_ORDER);

fn singleton_list(element: Scalar) -> Scalar {
    Scalar::list(
        element.dtype().clone(),
        vec![element],
        Nullability::NonNullable,
    )
}

#[rstest]
#[case::list_contains(DEFAULT, "list_contains")]
#[case::in_list(SQL, "in_list")]
fn test_membership_requires_equality_at_binding(
    #[case] options: MembershipOptions,
    #[case] function: &str,
) -> VortexResult<()> {
    let needle = opaque_scalar(1000i64)?;
    let expected = format!(
        "{function} requires the Eq claim, but {} does not hold it",
        needle.dtype()
    );
    let list = ConstantArray::new(singleton_list(needle.clone()), 1).into_array();
    let needle = ConstantArray::new(needle, 1).into_array();

    let error = options
        .try_new_array(list, needle)
        .expect_err("membership requires Eq at binding");
    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

    Ok(())
}

#[test]
fn test_constant_needle_mismatch_precedes_missing_claim() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let needle = Scalar::from(1i64);
    let element = opaque_scalar(1i64)?;
    let expected = format!(
        "Element type {} of list does not match search value {}",
        element.dtype(),
        needle.dtype()
    );
    let list = ConstantArray::new(singleton_list(element), 1).into_array();
    let needle = ConstantArray::new(needle, 1).into_array();
    let args = VecExecutionArgs::new(vec![list, needle], 1);

    let error = ListContains
        .execute(&CompareMode::TOTAL_ORDER, &args, &mut ctx)
        .expect_err("the needle must match the list element dtype");
    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

    Ok(())
}

#[test]
fn test_list_contains_checks_equality_without_binding() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let needle = opaque_scalar(1i64)?;
    let dtype = needle.dtype();
    let expected = format!("list_contains requires the Eq claim, but {dtype} does not hold it");
    let list = singleton_list(needle.clone());
    let options = CompareMode::TOTAL_ORDER;
    let constant_list = ConstantArray::new(list.clone(), 1).into_array();
    let needle_array = ConstantArray::new(needle.clone(), 1).into_array();

    let list_view = constant_list.clone().execute::<ListViewArray>(&mut ctx)?;
    for input in [constant_list.clone(), list_view.into_array()] {
        let args = VecExecutionArgs::new(vec![input, needle_array.clone()], 1);
        let error = ListContains
            .execute(&options, &args, &mut ctx)
            .expect_err("list_contains requires Eq at execution");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
    }

    let operands = StructArray::from_fields(&[("list", constant_list), ("needle", needle_array)])?
        .into_array();
    let node = ArrayReduceNode::new(&operands);
    assert!(ListContains.reduce(&options, &node)?.is_none());

    let prepared = PreparedSetData::try_new(list)?;
    let error = prepared
        .elements(&mut ctx)
        .expect_err("accessing the elements builds the same haystack as a lookup");
    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

    let error = prepared
        .contains_scalar(&needle, &DEFAULT, &mut ctx)
        .expect_err("a prepared set requires Eq before materializing its haystack");
    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

    Ok(())
}

#[test]
fn test_list_contains_accepts_timestamps() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased();
    let elements = ExtensionArray::new(dtype.clone(), buffer![1000i64, 2000, 3000].into_array());
    let list = ListArray::try_new(
        elements.into_array(),
        buffer![0u32, 2, 3].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let needle = ExtensionArray::new(dtype, buffer![2000i64, 1000].into_array()).into_array();

    assert_execution_paths(
        &[list, needle],
        |inputs| {
            ListContains::try_new(inputs[0].clone(), inputs[1].clone()).map(IntoArray::into_array)
        },
        ExpectedOutcome::Array(BoolArray::from_iter([true, false]).into_array()),
        &mut ctx,
    );

    Ok(())
}

fn membership_expr(list: Expression, needle: Expression, options: MembershipOptions) -> Expression {
    if options.sql_null_semantics {
        in_list_with_mode(needle, list, options.compare_mode)
    } else {
        list_contains_with_mode(list, needle, options.compare_mode)
    }
}
const ZEROS_EQUAL: CompareMode = CompareMode::new(FloatOrder::ZerosEqual);
const CANONICAL: CompareMode = CompareMode::new(FloatOrder::Canonical);
const IEEE754: CompareMode = CompareMode::new(FloatOrder::Ieee754);

const ALL_COMPARE_MODES: [CompareMode; 4] =
    [CompareMode::TOTAL_ORDER, ZEROS_EQUAL, CANONICAL, IEEE754];

// Signaling NaN with payload bits distinct from `f64::NAN`.
const PAYLOAD_NAN_BITS: u64 = 0x7ff0_0000_0000_0001;

const STR_POOL: [&str; 8] = [
    "",
    "a",
    "ab",
    "abc",
    "twelve_bytes",
    "a long string with suffix A",
    "a long string with suffix B",
    "another long string > 12 bytes",
];

// ==================== Pure-Rust Reference Oracle ====================

#[derive(Clone, Debug)]
enum OracleVal {
    Bool(bool),
    I64(i64),
    F64(f64),
    Decimal(i256),
    Bytes(Vec<u8>),
    Nested(Vec<Option<OracleVal>>),
}

type OracleList = Option<Vec<Option<OracleVal>>>;

fn floats_equal(a: f64, b: f64, mode: CompareMode) -> bool {
    match mode.float_order() {
        FloatOrder::TotalOrder => a.to_bits() == b.to_bits(),
        FloatOrder::ZerosEqual => (a == 0.0 && b == 0.0) || a.to_bits() == b.to_bits(),
        FloatOrder::Canonical => {
            (a.is_nan() && b.is_nan()) || (a == 0.0 && b == 0.0) || a.to_bits() == b.to_bits()
        }
        FloatOrder::Ieee754 => a == b,
        other => unreachable!("unsupported float order {other}"),
    }
}

fn oracle_val_eq(lhs: &OracleVal, rhs: &OracleVal, mode: CompareMode) -> bool {
    match (lhs, rhs) {
        (OracleVal::Bool(x), OracleVal::Bool(y)) => x == y,
        (OracleVal::I64(x), OracleVal::I64(y)) => x == y,
        (OracleVal::F64(x), OracleVal::F64(y)) => floats_equal(*x, *y, mode),
        (OracleVal::Decimal(x), OracleVal::Decimal(y)) => x == y,
        (OracleVal::Bytes(x), OracleVal::Bytes(y)) => x == y,
        (OracleVal::Nested(xs), OracleVal::Nested(ys)) => {
            xs.len() == ys.len()
                && xs.iter().zip(ys.iter()).all(|(x, y)| match (x, y) {
                    (None, None) => true,
                    (Some(x), Some(y)) => oracle_val_eq(x, y, mode),
                    _ => false,
                })
        }
        _ => unreachable!("mismatched oracle value variants"),
    }
}

/// Independent nullability specification: a null list or needle can yield null, and under SQL null
/// semantics a nullable list element can also leave a non-match unknown.
fn expected_result_nullability(
    list_nullability: Nullability,
    elem_nullability: Nullability,
    needle_nullability: Nullability,
    sql_null_semantics: bool,
) -> Nullability {
    if list_nullability.is_nullable()
        || needle_nullability.is_nullable()
        || (sql_null_semantics && elem_nullability.is_nullable())
    {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    }
}

/// Exact row-by-row specification of `list_contains(list, needle, options)`.
fn eval_row_oracle(
    list: Option<&[Option<OracleVal>]>,
    needle: Option<&OracleVal>,
    options: MembershipOptions,
) -> Option<bool> {
    let elements = list?;
    let Some(needle) = needle else {
        return (elements.is_empty() && !options.sql_null_semantics).then_some(false);
    };
    let any_match = elements
        .iter()
        .flatten()
        .any(|elem| oracle_val_eq(elem, needle, options.compare_mode));
    if any_match {
        Some(true)
    } else if options.sql_null_semantics && elements.iter().any(Option::is_none) {
        None
    } else {
        Some(false)
    }
}

fn oracle_bool_array(expected: &[Option<bool>], result_nullability: Nullability) -> BoolArray {
    let bits: BitBuffer = expected.iter().map(|v| v.unwrap_or(false)).collect();
    let validity = match result_nullability {
        Nullability::NonNullable => {
            assert!(expected.iter().all(Option::is_some));
            Validity::NonNullable
        }
        Nullability::Nullable => Validity::from_iter(expected.iter().map(Option::is_some)),
    };
    BoolArray::new(bits, validity)
}

fn assert_result_and_probes(
    tc: &TestCase,
    actual: &ArrayRef,
    expected: &BoolArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.len(), expected.len());
    assert_arrays_eq!(actual.clone(), expected.clone(), ctx);

    let len = actual.len();
    if len > 0 {
        for idx in [0, len - 1] {
            assert_eq!(
                actual.execute_scalar(idx, ctx)?,
                expected.execute_scalar(idx, ctx)?,
                "scalar mismatch at boundary row {idx}"
            );
        }
        if len > 2 {
            let probe = tc.draw(gs::integers::<usize>().max_value(len - 1));
            assert_eq!(
                actual.execute_scalar(probe, ctx)?,
                expected.execute_scalar(probe, ctx)?,
                "scalar mismatch at sampled row {probe}"
            );
        }
    }
    Ok(())
}

// ==================== Generators & Encoding Wrappers ====================

fn draw_f64(tc: &TestCase) -> f64 {
    let pool = [
        -0.0,
        0.0,
        1.0,
        -1.0,
        2.5,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(PAYLOAD_NAN_BITS),
    ];
    tc.draw(gs::sampled_from(&pool))
}

#[derive(Clone, Copy, Debug)]
enum ElemSpec {
    Bool,
    I64,
    F64,
    Decimal18,
    Utf8,
    Binary,
    FixedSizeListF64,
    StructMixed,
    ListI64,
    MapI64Utf8,
}

impl ElemSpec {
    fn contains_float(self) -> bool {
        matches!(self, Self::F64 | Self::FixedSizeListF64 | Self::StructMixed)
    }

    fn dtype(self, nullability: Nullability) -> DType {
        match self {
            Self::Bool => DType::Bool(nullability),
            Self::I64 => DType::Primitive(PType::I64, nullability),
            Self::F64 => DType::Primitive(PType::F64, nullability),
            Self::Decimal18 => DType::Decimal(DecimalDType::new(18, 1), nullability),
            Self::Utf8 => DType::Utf8(nullability),
            Self::Binary => DType::Binary(nullability),
            Self::FixedSizeListF64 => DType::FixedSizeList(
                Arc::new(DType::Primitive(PType::F64, Nullability::Nullable)),
                2,
                nullability,
            ),
            Self::StructMixed => DType::Struct(
                StructFields::new(
                    ["a", "b"].into(),
                    vec![
                        DType::Primitive(PType::I64, Nullability::Nullable),
                        DType::Primitive(PType::F64, Nullability::Nullable),
                    ],
                ),
                nullability,
            ),
            Self::ListI64 => DType::List(
                Arc::new(DType::Primitive(PType::I64, Nullability::Nullable)),
                nullability,
            ),
            Self::MapI64Utf8 => DType::map(
                DType::Primitive(PType::I64, Nullability::NonNullable),
                DType::Utf8(Nullability::Nullable),
                false,
                nullability,
            )
            .vortex_expect("valid map dtype"),
        }
    }
}

fn draw_oracle_val(tc: &TestCase, spec: ElemSpec) -> OracleVal {
    match spec {
        ElemSpec::Bool => OracleVal::Bool(tc.draw(gs::booleans())),
        ElemSpec::I64 => {
            let v = match tc.draw(gs::integers::<u8>().max_value(5)) {
                0 => i64::MIN,
                1 => i64::MAX,
                2 => -(1i64 << 40),
                3 => 1i64 << 40,
                _ => tc.draw(gs::integers::<i64>().min_value(-8).max_value(12)),
            };
            OracleVal::I64(v)
        }
        ElemSpec::F64 => OracleVal::F64(draw_f64(tc)),
        ElemSpec::Decimal18 => OracleVal::Decimal(i256::from_i128(i128::from(
            tc.draw(gs::integers::<i8>().min_value(-6).max_value(6)),
        ))),
        ElemSpec::Utf8 | ElemSpec::Binary => {
            OracleVal::Bytes(tc.draw(gs::sampled_from(&STR_POOL)).as_bytes().to_vec())
        }
        ElemSpec::FixedSizeListF64 => OracleVal::Nested(
            (0..2)
                .map(|_| {
                    tc.draw(gs::booleans())
                        .then(|| OracleVal::F64(draw_f64(tc)))
                })
                .collect(),
        ),
        ElemSpec::StructMixed => OracleVal::Nested(vec![
            tc.draw(gs::booleans())
                .then(|| OracleVal::I64(tc.draw(gs::integers::<i64>().min_value(-3).max_value(3)))),
            tc.draw(gs::booleans())
                .then(|| OracleVal::F64(draw_f64(tc))),
        ]),
        ElemSpec::ListI64 => {
            let n = tc.draw(gs::integers::<usize>().max_value(3));
            OracleVal::Nested(
                (0..n)
                    .map(|_| {
                        tc.draw(gs::booleans()).then(|| {
                            OracleVal::I64(
                                tc.draw(gs::integers::<i64>().min_value(-3).max_value(3)),
                            )
                        })
                    })
                    .collect(),
            )
        }
        ElemSpec::MapI64Utf8 => {
            let key = tc.draw(gs::integers::<i64>().min_value(0).max_value(3));
            let val = tc.draw(gs::booleans()).then(|| {
                OracleVal::Bytes(tc.draw(gs::sampled_from(&STR_POOL)).as_bytes().to_vec())
            });
            OracleVal::Nested(vec![Some(OracleVal::I64(key)), val])
        }
    }
}

fn oracle_val_to_scalar(
    val: Option<&OracleVal>,
    spec: ElemSpec,
    nullability: Nullability,
) -> Scalar {
    let dtype = spec.dtype(nullability);
    let Some(val) = val else {
        return Scalar::null(dtype);
    };
    match (spec, val) {
        (ElemSpec::Bool, OracleVal::Bool(b)) => Scalar::bool(*b, nullability),
        (ElemSpec::I64, OracleVal::I64(v)) => Scalar::primitive(*v, nullability),
        (ElemSpec::F64, OracleVal::F64(v)) => Scalar::primitive(*v, nullability),
        (ElemSpec::Decimal18, OracleVal::Decimal(v)) => {
            Scalar::decimal((*v).into(), DecimalDType::new(18, 1), nullability)
        }
        (ElemSpec::Utf8, OracleVal::Bytes(b)) => {
            Scalar::utf8(str::from_utf8(b).expect("utf8"), nullability)
        }
        (ElemSpec::Binary, OracleVal::Bytes(b)) => Scalar::binary(b.clone(), nullability),
        (ElemSpec::FixedSizeListF64, OracleVal::Nested(items)) => {
            let elem_dtype = Arc::new(DType::Primitive(PType::F64, Nullability::Nullable));
            let scalars = items
                .iter()
                .map(|x| oracle_val_to_scalar(x.as_ref(), ElemSpec::F64, Nullability::Nullable))
                .collect();
            Scalar::fixed_size_list(elem_dtype, scalars, nullability)
        }
        (ElemSpec::StructMixed, OracleVal::Nested(fields)) => Scalar::struct_(
            dtype,
            vec![
                oracle_val_to_scalar(fields[0].as_ref(), ElemSpec::I64, Nullability::Nullable),
                oracle_val_to_scalar(fields[1].as_ref(), ElemSpec::F64, Nullability::Nullable),
            ],
        ),
        (ElemSpec::ListI64, OracleVal::Nested(items)) => {
            let elem_dtype = Arc::new(DType::Primitive(PType::I64, Nullability::Nullable));
            let scalars = items
                .iter()
                .map(|x| oracle_val_to_scalar(x.as_ref(), ElemSpec::I64, Nullability::Nullable))
                .collect();
            Scalar::list(elem_dtype, scalars, nullability)
        }
        (ElemSpec::MapI64Utf8, OracleVal::Nested(kv)) => {
            let key = oracle_val_to_scalar(kv[0].as_ref(), ElemSpec::I64, Nullability::NonNullable);
            let value = oracle_val_to_scalar(kv[1].as_ref(), ElemSpec::Utf8, Nullability::Nullable);
            Scalar::map(dtype, [(key, value)])
        }
        _ => unreachable!("mismatched spec and oracle value"),
    }
}

fn build_values_array(
    tc: &TestCase,
    vals: &[Option<OracleVal>],
    spec: ElemSpec,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let dtype = spec.dtype(nullability);
    // Inject dirty physical values under nulls to verify null-value bit masking.
    if matches!(spec, ElemSpec::I64) && nullability.is_nullable() && tc.draw(gs::booleans()) {
        let raw: Vec<i64> = vals
            .iter()
            .map(|v| match v {
                Some(OracleVal::I64(x)) => *x,
                None => tc.draw(gs::integers::<i64>().min_value(-8).max_value(12)),
                _ => unreachable!(),
            })
            .collect();
        let validity = Validity::from_iter(vals.iter().map(Option::is_some));
        return Ok(PrimitiveArray::new(Buffer::from(raw), validity).into_array());
    }
    if matches!(spec, ElemSpec::Utf8) && tc.draw(gs::booleans()) {
        let strs = vals.iter().map(|v| {
            v.as_ref().map(|x| match x {
                OracleVal::Bytes(b) => str::from_utf8(b).expect("utf8"),
                _ => unreachable!(),
            })
        });
        return Ok(VarBinArray::from_iter(strs, dtype).into_array());
    }

    let mut builder = builder_with_capacity_in(&dtype, vals.len(), ctx.allocator());
    for v in vals {
        builder.append_scalar(&oracle_val_to_scalar(v.as_ref(), spec, nullability))?;
    }
    Ok(builder.finish())
}

/// Wraps an array in a randomly chosen needle/element encoding (`Canonical`, `Constant`, `Dict`,
/// `RunEnd`, `Chunked`, or sliced) while returning its exact row-by-row oracle values.
fn wrap_encoded_array(
    tc: &TestCase,
    canonical: ArrayRef,
    vals: Vec<Option<OracleVal>>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Vec<Option<OracleVal>>)> {
    let len = vals.len();
    match tc.draw(gs::integers::<u8>().max_value(6)) {
        0 | 1 => Ok((canonical, vals)),
        2 if len > 0 => {
            let scalar = canonical.execute_scalar(0, ctx)?;
            Ok((
                ConstantArray::new(scalar, len).into_array(),
                vec![vals[0].clone(); len],
            ))
        }
        3 if len > 0 => {
            let dict_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(len.min(6)));
            let dict_values = canonical.slice(0..dict_len)?;
            let max_code = u16::try_from(dict_len - 1).vortex_expect("fits u16");
            let slice_dict = tc.draw(gs::booleans()) && len >= 2;
            let codes_len = if slice_dict { len + 2 } else { len };
            let codes: Vec<u16> = tc.draw(
                gs::vecs(gs::integers::<u16>().max_value(max_code))
                    .min_size(codes_len)
                    .max_size(codes_len),
            );
            let codes_validity = if canonical.dtype().is_nullable() {
                draw_validity_for(tc, Nullability::Nullable, codes_len)
            } else {
                Validity::NonNullable
            };
            let codes_mask = codes_validity.execute_mask(codes_len, ctx)?;
            let codes_arr =
                PrimitiveArray::new(Buffer::from(codes.clone()), codes_validity).into_array();
            let mut dict = DictArray::try_new(codes_arr, dict_values)?.into_array();
            let mut out_vals: Vec<Option<OracleVal>> = codes
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    codes_mask
                        .value(i)
                        .then(|| vals[usize::from(c)].clone())
                        .flatten()
                })
                .collect();
            if slice_dict {
                let slice_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(len));
                dict = dict.slice(1..1 + slice_len)?;
                out_vals = out_vals[1..1 + slice_len].to_vec();
            }
            Ok((dict, out_vals))
        }
        4 if len > 0 => {
            let mut ends = Vec::new();
            let mut run_indices = Vec::new();
            let mut run_oracle = Vec::new();
            let mut pos = 0usize;
            while pos < len {
                let run_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(len - pos));
                let pick = tc.draw(gs::integers::<usize>().max_value(len - 1));
                pos += run_len;
                ends.push(u32::try_from(pos).vortex_expect("fits u32"));
                run_indices.push(u32::try_from(pick).vortex_expect("fits u32"));
                run_oracle.extend(std::iter::repeat_n(vals[pick].clone(), run_len));
            }
            let run_values = canonical.take(Buffer::from(run_indices).into_array())?;
            let mut ree =
                RunEnd::try_new(Buffer::from(ends).into_array(), run_values, ctx)?.into_array();
            if len > 2 && tc.draw(gs::booleans()) {
                let start = tc.draw(gs::integers::<usize>().max_value(len - 1));
                let end = tc.draw(gs::integers::<usize>().min_value(start).max_value(len));
                ree = ree.slice(start..end)?;
                run_oracle = run_oracle[start..end].to_vec();
            }
            Ok((ree, run_oracle))
        }
        5 => {
            let dtype = canonical.dtype().clone();
            let mid = len / 2;
            let c0 = canonical.slice(0..mid)?;
            let c_empty = canonical.slice(0..0)?;
            let c1 = canonical.slice(mid..len)?;
            let chunks = if tc.draw(gs::booleans()) && !c1.is_empty() {
                let dict_c1 = DictArray::try_new(
                    Buffer::from_iter(0..u32::try_from(c1.len()).vortex_expect("fits u32"))
                        .into_array(),
                    c1,
                )?
                .into_array();
                vec![c0, c_empty, dict_c1]
            } else {
                vec![c0, c_empty, c1]
            };
            Ok((ChunkedArray::try_new(chunks, dtype)?.into_array(), vals))
        }
        _ => Ok((slice_with_padding(tc, &canonical, ctx)?, vals)),
    }
}

fn draw_values(
    tc: &TestCase,
    spec: ElemSpec,
    nullability: Nullability,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Vec<Option<OracleVal>>)> {
    let mask = draw_validity_for(tc, nullability, len).execute_mask(len, ctx)?;
    let vals: Vec<Option<OracleVal>> = (0..len)
        .map(|row| mask.value(row).then(|| draw_oracle_val(tc, spec)))
        .collect();
    let arr = build_values_array(tc, &vals, spec, nullability, ctx)?;
    Ok((arr, vals))
}

// ==================== Hegel Oracle 1: Variable Haystack ====================

const VAR_HAYSTACK_SPECS: [ElemSpec; 6] = [
    ElemSpec::Bool,
    ElemSpec::I64,
    ElemSpec::F64,
    ElemSpec::Decimal18,
    ElemSpec::Utf8,
    ElemSpec::FixedSizeListF64,
];

fn encode_index_buf(tc: &TestCase, vals: Vec<u64>) -> ArrayRef {
    match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => Buffer::from_iter(
            vals.iter()
                .map(|&x| u8::try_from(x).vortex_expect("fits u8")),
        )
        .into_array(),
        1 => Buffer::from_iter(
            vals.iter()
                .map(|&x| u32::try_from(x).vortex_expect("fits u32")),
        )
        .into_array(),
        _ => Buffer::from(vals).into_array(),
    }
}

fn build_variable_haystack(
    tc: &TestCase,
    spec: ElemSpec,
    elem_nullability: Nullability,
    list_nullability: Nullability,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Vec<OracleList>)> {
    let list_validity = draw_validity_for(tc, list_nullability, len);
    let list_mask = list_validity.execute_mask(len, ctx)?;

    match tc.draw(gs::integers::<u8>().max_value(4)) {
        // ConstantArray of a list scalar (valid or null).
        0 => {
            let elem_dtype = spec.dtype(elem_nullability);
            if list_nullability.is_nullable() && tc.draw(gs::booleans()) {
                let scalar = Scalar::null(DType::List(Arc::new(elem_dtype), Nullability::Nullable));
                return Ok((
                    ConstantArray::new(scalar, len).into_array(),
                    vec![None; len],
                ));
            }
            let n = tc.draw(gs::integers::<usize>().max_value(5));
            let (_, elem_vals) = draw_values(tc, spec, elem_nullability, n, ctx)?;
            let scalars = elem_vals
                .iter()
                .map(|v| oracle_val_to_scalar(v.as_ref(), spec, elem_nullability))
                .collect();
            let list_scalar = Scalar::list(Arc::new(elem_dtype), scalars, list_nullability);
            Ok((
                ConstantArray::new(list_scalar, len).into_array(),
                vec![Some(elem_vals); len],
            ))
        }
        // Out-of-order / overlapping ListViewArray with u8/u32/u64 offsets & sizes.
        1 | 2 => {
            let pool_len = tc.draw(gs::integers::<usize>().max_value(16));
            let (raw_elems, raw_pool_vals) =
                draw_values(tc, spec, elem_nullability, pool_len, ctx)?;
            let (elems, pool_vals) = if pool_len > 0 && tc.draw(gs::booleans()) {
                wrap_encoded_array(tc, raw_elems, raw_pool_vals, ctx)?
            } else {
                (raw_elems, raw_pool_vals)
            };
            let actual_pool_len = pool_vals.len();

            let mut offsets_u64 = Vec::with_capacity(len);
            let mut sizes_u64 = Vec::with_capacity(len);
            let mut oracle_lists = Vec::with_capacity(len);
            for row in 0..len {
                let off = if actual_pool_len == 0 {
                    0
                } else {
                    tc.draw(gs::integers::<usize>().max_value(actual_pool_len))
                };
                if !list_mask.value(row) {
                    let sz = tc.draw(gs::integers::<usize>().max_value(actual_pool_len - off));
                    offsets_u64.push(off as u64);
                    sizes_u64.push(sz as u64);
                    oracle_lists.push(None);
                } else {
                    let sz =
                        tc.draw(gs::integers::<usize>().max_value((actual_pool_len - off).min(5)));
                    offsets_u64.push(off as u64);
                    sizes_u64.push(sz as u64);
                    oracle_lists.push(Some(pool_vals[off..off + sz].to_vec()));
                }
            }

            let lv = ListViewArray::try_new(
                elems,
                encode_index_buf(tc, offsets_u64),
                encode_index_buf(tc, sizes_u64),
                list_validity,
                ctx,
            )?
            .into_array();
            Ok((lv, oracle_lists))
        }
        // Standard ListArray, optionally wrapped in Chunked or Dict.
        _ => {
            let mut offsets = Vec::with_capacity(len + 1);
            offsets.push(0u32);
            let mut flat_vals = Vec::new();
            let mut oracle_lists = Vec::with_capacity(len);
            for row in 0..len {
                let sz = tc.draw(gs::integers::<usize>().max_value(4));
                let mut row_vals = Vec::with_capacity(sz);
                for _ in 0..sz {
                    let is_valid = !elem_nullability.is_nullable() || tc.draw(gs::booleans());
                    row_vals.push(is_valid.then(|| draw_oracle_val(tc, spec)));
                }
                flat_vals.extend(row_vals.iter().cloned());
                offsets.push(u32::try_from(flat_vals.len()).vortex_expect("fits u32"));
                oracle_lists.push(list_mask.value(row).then_some(row_vals));
            }
            let elems = build_values_array(tc, &flat_vals, spec, elem_nullability, ctx)?;
            let list_arr = ListArray::try_new(
                elems,
                Buffer::from(offsets).into_array(),
                list_validity,
                ctx,
            )?
            .into_array();
            let wrapped = match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => list_arr,
                1 => {
                    let mid = len / 2;
                    let dtype = list_arr.dtype().clone();
                    ChunkedArray::try_new(
                        vec![list_arr.slice(0..mid)?, list_arr.slice(mid..len)?],
                        dtype,
                    )?
                    .into_array()
                }
                _ if len > 0 => DictArray::try_new(
                    Buffer::from_iter(0..u32::try_from(len).vortex_expect("fits u32")).into_array(),
                    list_arr,
                )?
                .into_array(),
                _ => list_arr,
            };
            Ok((wrapped, oracle_lists))
        }
    }
}

fn check_variable_haystack_oracle(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = draw_len(tc, 28);
    let spec = tc.draw(gs::sampled_from(&VAR_HAYSTACK_SPECS));
    let elem_nullability = draw_nullability(tc);
    let list_nullability = draw_nullability(tc);
    let needle_nullability = draw_nullability(tc);
    let options = MembershipOptions {
        sql_null_semantics: tc.draw(gs::booleans()),
        compare_mode: tc.draw(gs::sampled_from(&ALL_COMPARE_MODES)),
    };

    let (list_arr, oracle_lists) =
        build_variable_haystack(tc, spec, elem_nullability, list_nullability, len, &mut ctx)?;

    let (needle_arr, oracle_needles) = if tc.draw(gs::booleans()) {
        let val = (!needle_nullability.is_nullable() || tc.draw(gs::booleans()))
            .then(|| draw_oracle_val(tc, spec));
        let scalar = oracle_val_to_scalar(val.as_ref(), spec, needle_nullability);
        (ConstantArray::new(scalar, len).into_array(), vec![val; len])
    } else {
        let (raw, vals) = draw_values(tc, spec, needle_nullability, len, &mut ctx)?;
        wrap_encoded_array(tc, raw, vals, &mut ctx)?
    };

    let n = oracle_needles.len();
    let list_arr = if n != len {
        list_arr.slice(0..n)?
    } else {
        list_arr
    };
    let expected_nullability = expected_result_nullability(
        list_nullability,
        elem_nullability,
        needle_nullability,
        options.sql_null_semantics,
    );
    let expected_rows: Vec<Option<bool>> = oracle_lists[..n]
        .iter()
        .zip(oracle_needles.iter())
        .map(|(l, n)| eval_row_oracle(l.as_deref(), n.as_ref(), options))
        .collect();
    let expected = oracle_bool_array(&expected_rows, expected_nullability);

    let unopt = options
        .try_new_array(list_arr.clone(), needle_arr.clone())?
        .into_array();
    let opt = unopt.clone().optimize_ctx(&SESSION)?;

    assert_result_and_probes(tc, &unopt, &expected, &mut ctx)?;
    assert_result_and_probes(tc, &opt, &expected, &mut ctx)?;

    // Constant haystack + constant needle folds when float normalization is identity.
    let identity_float_norm =
        !spec.contains_float() || options.compare_mode.float_order() == FloatOrder::TotalOrder;
    if list_arr.as_constant().is_some() && needle_arr.as_constant().is_some() && identity_float_norm
    {
        assert!(
            opt.as_constant().is_some(),
            "const list + const needle with identity normalization must fold"
        );
    }
    Ok(())
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn hegel_list_contains_variable_haystack_oracle(tc: TestCase) {
    check_variable_haystack_oracle(&tc).vortex_expect("variable haystack oracle failed");
}

// ==================== Hegel Oracle 2: Constant Haystack / PreparedSet ====================

const PREPARED_SET_SPECS: [ElemSpec; 8] = [
    ElemSpec::Bool,
    ElemSpec::I64,
    ElemSpec::F64,
    ElemSpec::Decimal18,
    ElemSpec::Utf8,
    ElemSpec::Binary,
    ElemSpec::FixedSizeListF64,
    ElemSpec::StructMixed,
];

const NESTED_ROW_SPECS: [ElemSpec; 2] = [ElemSpec::ListI64, ElemSpec::MapI64Utf8];

fn check_prepared_set_oracle(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let spec = if tc.draw(gs::integers::<u8>().max_value(6)) == 0 {
        tc.draw(gs::sampled_from(&NESTED_ROW_SPECS))
    } else {
        tc.draw(gs::sampled_from(&PREPARED_SET_SPECS))
    };
    let elem_nullability = draw_nullability(tc);
    let list_nullability = draw_nullability(tc);
    let needle_nullability = draw_nullability(tc);
    let options = MembershipOptions {
        sql_null_semantics: tc.draw(gs::booleans()),
        compare_mode: tc.draw(gs::sampled_from(&ALL_COMPARE_MODES)),
    };

    let set_len = match tc.draw(gs::integers::<u8>().max_value(4)) {
        0 => 0,
        1 => tc.draw(gs::integers::<usize>().min_value(1).max_value(4)),
        2 => tc.draw(gs::integers::<usize>().min_value(5).max_value(20)),
        _ => tc.draw(gs::integers::<usize>().max_value(12)),
    };
    let elem_dtype = spec.dtype(elem_nullability);

    let set_vals: Vec<Option<OracleVal>> = if elem_nullability.is_nullable()
        && set_len > 0
        && tc.draw(gs::integers::<u8>().max_value(5)) == 0
    {
        vec![None; set_len]
    } else {
        (0..set_len)
            .map(|_| {
                let valid = !elem_nullability.is_nullable() || tc.draw(gs::booleans());
                valid.then(|| draw_oracle_val(tc, spec))
            })
            .collect()
    };
    let list_scalar = Scalar::list(
        Arc::new(elem_dtype),
        set_vals
            .iter()
            .map(|v| oracle_val_to_scalar(v.as_ref(), spec, elem_nullability))
            .collect(),
        list_nullability,
    );

    let len = draw_len(tc, 36);
    let (raw_needles, raw_vals) = draw_values(tc, spec, needle_nullability, len, &mut ctx)?;
    let (needles, needle_vals) = wrap_encoded_array(tc, raw_needles, raw_vals, &mut ctx)?;
    let actual_len = needle_vals.len();

    let result_nullability = expected_result_nullability(
        list_nullability,
        elem_nullability,
        needle_nullability,
        options.sql_null_semantics,
    );
    let expected_rows: Vec<Option<bool>> = needle_vals
        .iter()
        .map(|n| eval_row_oracle(Some(&set_vals), n.as_ref(), options))
        .collect();
    let expected = oracle_bool_array(&expected_rows, result_nullability);

    // 1. Expression path (unoptimized + optimized with PreparedSet fixed-point & batch reuse).
    let expr = membership_expr(lit(list_scalar.clone()), root(), options);
    assert_result_and_probes(tc, &needles.clone().apply(&expr)?, &expected, &mut ctx)?;

    let bound = expr.bind(needles.dtype())?.optimize()?;
    if set_vals.is_empty() && !options.sql_null_semantics {
        // An empty list answers `false` without a set, so the needle is never evaluated.
        assert_eq!(
            bound.as_opt::<Literal>(),
            Some(&Scalar::bool(false, result_nullability))
        );
    } else {
        let list_idx = usize::from(options.sql_null_semantics);
        assert_eq!(
            bound
                .child(list_idx)
                .as_opt::<PreparedSet>()
                .map(PreparedSetData::list),
            Some(&list_scalar)
        );
    }
    assert_eq!(bound.optimize()?, bound);
    assert_result_and_probes(
        tc,
        &needles.clone().apply_bound(&bound)?,
        &expected,
        &mut ctx,
    )?;

    if actual_len > 1 {
        let half = actual_len / 2;
        assert_arrays_eq!(
            needles.slice(half..actual_len)?.apply_bound(&bound)?,
            oracle_bool_array(&expected_rows[half..], result_nullability),
            &mut ctx
        );
    }

    // 2. Direct PreparedSetData::contains & contains_scalar.
    let prepared = PreparedSetData::try_new(list_scalar.clone())?;
    let direct = prepared.contains(&needles, &options, &mut ctx)?;
    if needles.as_constant().is_none() {
        assert!(
            direct.is::<Bool>(),
            "non-constant PreparedSet::contains must return BoolArray"
        );
    }
    assert_arrays_eq!(direct, expected.clone(), &mut ctx);
    if actual_len > 0 {
        let probe = tc.draw(gs::integers::<usize>().max_value(actual_len - 1));
        assert_eq!(
            prepared.contains_scalar(
                &needles.execute_scalar(probe, &mut ctx)?,
                &options,
                &mut ctx
            )?,
            expected.execute_scalar(probe, &mut ctx)?
        );
    }

    // 3. Array-level optimize_ctx path (Chunked / Dict / RunEnd reduce rules).
    let array_opt = options
        .try_new_array(
            ConstantArray::new(list_scalar, actual_len).into_array(),
            needles,
        )?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert_result_and_probes(tc, &array_opt, &expected, &mut ctx)?;
    Ok(())
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn hegel_list_contains_prepared_set_oracle(tc: TestCase) {
    check_prepared_set_oracle(&tc).vortex_expect("prepared set oracle failed");
}

// ==================== Deterministic Haystack Regime Tests ====================

fn assert_integer_membership<T: NativePType + PrimInt + Into<PValue>>(
    set: Vec<T>,
) -> VortexResult<()> {
    let mut needles = vec![T::min_value(), T::max_value()];
    for &element in &set {
        needles.push(element);
        needles.extend(element.checked_sub(&T::one()));
        needles.extend(element.checked_add(&T::one()));
    }
    let expected = BoolArray::from_iter(needles.iter().map(|n| set.contains(n)));
    let list = Scalar::list(
        Arc::new(DType::Primitive(T::PTYPE, Nullability::NonNullable)),
        set.into_iter()
            .map(|v| Scalar::primitive(v, Nullability::NonNullable))
            .collect(),
        Nullability::NonNullable,
    );
    let mut ctx = SESSION.create_execution_ctx();
    let result = PrimitiveArray::from_iter(needles)
        .into_array()
        .apply(&list_contains(lit(list), root()))?;
    assert_arrays_eq!(result, expected, &mut ctx);
    Ok(())
}

/// Deterministically covers every `IntegerSet` storage regime: L1 bitmap (straddling zero & whole
/// `i8` / `u64::MAX` bounds), L2 bitmap (`>= 16` distinct elements spanning `4096..1<<20`),
/// small/large sparse `Sorted` binary search, and `i64::MIN..i64::MAX` overflow bounds.
#[test]
fn test_integer_set_haystack_regimes() -> VortexResult<()> {
    assert_integer_membership(vec![-3i32, -1, 0, 2, 5])?;
    assert_integer_membership(vec![i8::MIN, -1, 0, 1, i8::MAX])?;
    assert_integer_membership(vec![
        u64::MAX,
        u64::MAX - 2,
        u64::MAX - 5,
        u64::MAX - 7,
        u64::MAX - 9,
    ])?;
    assert_integer_membership(vec![
        i64::MIN,
        i64::MIN + 1,
        i64::MIN + 2,
        i64::MIN + 4,
        i64::MIN + 5,
    ])?;
    // L2 bitmap regime: >= 16 distinct elements with 4096 <= span < 1<<20.
    assert_integer_membership((0..32i64).map(|i| i * 2000).collect())?;
    // Sparse Sorted binary search (small, large, unsigned across i64 sign bit, and full i64 span).
    assert_integer_membership(vec![-(1i64 << 40), 1, 1 << 40])?;
    assert_integer_membership(vec![
        u64::MAX,
        0,
        1u64 << 40,
        i64::MAX as u64,
        (i64::MAX as u64) + 1,
    ])?;
    assert_integer_membership((0..100u64).map(|v| v << 30).collect())?;
    assert_integer_membership(vec![i64::MIN, i64::MAX])
}

#[rstest]
fn test_decimal_haystack_all_storage_widths(
    #[values(2, 4, 9, 18, 38, 76)] precision: u8,
    #[values(false, true)] sql_null_semantics: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal = DecimalDType::new(precision, 1);
    let dtype = DType::Decimal(decimal, Nullability::Nullable);
    let mut elements: Vec<_> = [1i8, -2, 1]
        .map(|v| Scalar::decimal(v.into(), decimal, Nullability::Nullable))
        .into();
    elements.push(Scalar::null(dtype.clone()));
    let set = PreparedSetData::try_new(Scalar::list(dtype, elements, Nullability::NonNullable))?;
    let needles =
        DecimalArray::from_option_iter([Some(-2i8), Some(0), Some(1), None], decimal).into_array();
    let options = MembershipOptions {
        sql_null_semantics,
        compare_mode: CompareMode::TOTAL_ORDER,
    };
    let non_match = (!sql_null_semantics).then_some(false);
    assert_arrays_eq!(
        set.contains(&needles, &options, &mut ctx)?,
        BoolArray::from_iter([Some(true), non_match, Some(true), None]),
        &mut ctx
    );
    Ok(())
}

#[rstest]
#[case::dense_i128(38, i256::from_i128(1i128 << 100), true)]
#[case::sparse_i128(38, i256::from_i128(1i128 << 100), false)]
#[case::dense_i256(76, i256::from_parts(0, 1i128 << 72), true)]
#[case::sparse_i256(76, i256::from_parts(0, 1i128 << 72), false)]
fn test_decimal_wide_values_low_64_bit_collision(
    #[case] precision: u8,
    #[case] base: i256,
    #[case] dense: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal = DecimalDType::new(precision, 2);
    let second = if dense { base + i256::ONE } else { -base };
    let list = Scalar::list(
        DType::Decimal(decimal, Nullability::NonNullable),
        [second, base, second]
            .map(|v| Scalar::decimal(v.into(), decimal, Nullability::NonNullable))
            .into(),
        Nullability::NonNullable,
    );
    // `base + (1 << 64)` shares the low 64 bits of `base` and must not match.
    let needles = DecimalArray::from_option_iter::<i256, _>(
        [
            Some(base),
            Some(second),
            Some(base - i256::ONE),
            Some(i256::ZERO),
            Some(base + i256::from_i128(1i128 << 64)),
            None,
        ],
        decimal,
    )
    .into_array();
    let set = PreparedSetData::try_new(list)?;
    assert_arrays_eq!(
        set.contains(&needles, &DEFAULT, &mut ctx)?,
        BoolArray::from_iter([
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(false),
            None,
        ]),
        &mut ctx
    );
    Ok(())
}

// ==================== Focused Metadata, Guard & Edge-Case Tests ====================

fn i32_set(values: Vec<Option<i32>>) -> Scalar {
    let element = DType::Primitive(PType::I32, Nullability::Nullable);
    Scalar::list(
        Arc::new(element.clone()),
        values
            .into_iter()
            .map(|v| match v {
                Some(v) => Scalar::primitive(v, Nullability::Nullable),
                None => Scalar::null(element.clone()),
            })
            .collect(),
        Nullability::NonNullable,
    )
}

#[test]
fn test_display_and_strictness() {
    assert_eq!(
        list_contains(get_item("tags", root()), lit("urgent")).to_string(),
        "vortex.list.contains($.tags, \"urgent\")"
    );
    assert_eq!(
        list_contains(root(), lit(42)).to_string(),
        "vortex.list.contains($, 42i32)"
    );

    let empty = i32_set(vec![]);
    let default = list_contains(lit(empty.clone()), root());
    let sql = in_list(root(), lit(empty));
    assert!(default.is::<ListContains>());
    assert!(sql.is::<InList>());
    assert_eq!(
        in_list(lit(42), root()).to_string(),
        "vortex.in_list(42i32, $)"
    );
    assert!(
        !default
            .as_scalar()
            .is_some_and(|f| f.signature().is_strict())
    );
    assert!(sql.as_scalar().is_some_and(|f| f.signature().is_strict()));
}

#[test]
fn test_membership_supports_comparable_elements() {
    let element = DType::Primitive(PType::I32, Nullability::NonNullable);
    let list = DType::List(Arc::new(element.clone()), Nullability::NonNullable);
    let variant = DType::Variant(Nullability::NonNullable);
    let variant_list = DType::List(Arc::new(variant.clone()), Nullability::NonNullable);

    assert!(SESSION.kernels().supports(
        &ListContains.bind(CompareMode::TOTAL_ORDER),
        &[list.clone(), element.clone()],
    ));
    assert!(
        SESSION
            .kernels()
            .supports(&InList.bind(CompareMode::TOTAL_ORDER), &[element, list],)
    );
    assert!(!SESSION.kernels().supports(
        &ListContains.bind(CompareMode::TOTAL_ORDER),
        &[variant_list.clone(), variant.clone()],
    ));
    assert!(!SESSION.kernels().supports(
        &InList.bind(CompareMode::TOTAL_ORDER),
        &[variant, variant_list],
    ));
}

#[test]
fn test_options_serde_roundtrip() -> VortexResult<()> {
    let list = lit(vec![1.0f64]);
    let contains = list_contains(list.clone(), root());
    let sql_total_order = in_list(root(), list.clone());
    let sql_ieee = in_list_with_mode(root(), list, IEEE754);

    for expr in [&contains, &sql_total_order, &sql_ieee] {
        let proto = expr.serialize_proto()?;
        assert_eq!(&Expression::from_proto(&proto, &SESSION)?, expr);
    }

    Ok(())
}

#[cfg_attr(miri, ignore)]
#[test]
fn test_in_list_wire_metadata() -> VortexResult<()> {
    let expr = in_list_with_mode(root(), lit(vec![1.0f64]), IEEE754);
    let proto = expr.serialize_proto()?;
    assert_eq!(proto.id, "vortex.in_list");
    check_metadata("in_list.metadata", proto.metadata());
    Ok(())
}

#[rstest]
#[case::no_float_order(vec![], "compare mode has no float order")]
#[case::unknown_type(
    vec![pb::compare_mode::TypeOrder { order: None }],
    "compare mode has the order of an unknown type"
)]
fn test_deserialize_rejects_invalid_mode(
    #[case] orders: Vec<pb::compare_mode::TypeOrder>,
    #[case] message: &str,
) -> VortexResult<()> {
    let metadata = pb::CompareMode { orders }.encode_to_vec();
    for expr in [list_contains(root(), lit(42)), in_list(lit(42), root())] {
        let mut proto = expr.serialize_proto()?;
        proto.metadata = Some(metadata.clone());
        let error = Expression::from_proto(&proto, &SESSION).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    Ok(())
}

#[rstest]
#[case::non_list_arg0(
    DType::Primitive(PType::I32, Nullability::NonNullable),
    DType::Primitive(PType::I32, Nullability::NonNullable),
    "Expected a List for the membership check"
)]
#[case::fixed_size_list_arg0(
    DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
        2,
        Nullability::NonNullable
    ),
    DType::Primitive(PType::I32, Nullability::NonNullable),
    "Expected a List for the membership check"
)]
#[case::mismatched_needle(
    DType::List(
        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
        Nullability::NonNullable
    ),
    DType::Utf8(Nullability::NonNullable),
    "does not match search value"
)]
fn test_return_dtype_error_guards(
    #[case] list_dtype: DType,
    #[case] needle_dtype: DType,
    #[case] expected_msg: &str,
    #[values(DEFAULT, SQL)] options: MembershipOptions,
) {
    let err = if options.sql_null_semantics {
        InList
            .bind(options.compare_mode)
            .return_dtype(&[needle_dtype, list_dtype])
    } else {
        ListContains
            .bind(options.compare_mode)
            .return_dtype(&[list_dtype, needle_dtype])
    }
    .unwrap_err();
    assert!(err.to_string().contains(expected_msg), "{err}");
}

#[test]
fn test_return_dtype_sql_nullability_widening() -> VortexResult<()> {
    let scope = DType::Struct(
        StructFields::new(
            ["a"].into(),
            vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
        ),
        Nullability::NonNullable,
    );
    let set = lit(i32_set(vec![Some(1)]));
    assert_eq!(
        list_contains(set.clone(), col("a")).return_dtype(&scope)?,
        DType::Bool(Nullability::NonNullable)
    );
    assert_eq!(
        in_list(col("a"), set).return_dtype(&scope)?,
        DType::Bool(Nullability::Nullable)
    );
    Ok(())
}

#[test]
fn test_validity_reduction_and_null_list_optimization() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let bound = |expr: Expression| expr.bind(&dtype);
    let needle = bound(root())?;
    let with_null = lit(i32_set(vec![Some(2), None]));
    let without_null = lit(i32_set(vec![Some(2)]));

    let expr = bound(list_contains(with_null.clone(), root()))?;
    assert_eq!(expr.validity()?, bound::is_not_null(needle.clone()));
    let expr = bound(in_list(root(), without_null))?;
    assert_eq!(expr.validity()?, bound::is_not_null(needle));
    let expr = bound(in_list(root(), with_null))?;
    assert_eq!(expr.validity()?, bound::is_not_null(expr));

    let expr = bound(list_contains(lit(i32_set(vec![])), root()))?;
    assert_eq!(expr.validity()?, bound::lit(true));

    let null_list = Scalar::null(DType::List(Arc::new(dtype.clone()), Nullability::Nullable));
    let null_expr = bound(list_contains(lit(null_list), root()))?;
    assert_eq!(null_expr.validity()?, bound::lit(false));
    assert_eq!(
        null_expr.optimize()?.as_opt::<Literal>(),
        Some(&Scalar::null(DType::Bool(Nullability::Nullable)))
    );
    Ok(())
}

/// Regression test for <https://github.com/vortex-data/vortex/issues/12851>.
#[test]
fn test_constant_empty_list_does_not_evaluate_needle() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let needles = buffer![i32::MAX, 1].into_array();
    let overflowing = checked_add(root(), root());

    let non_empty = list_contains(lit(i32_set(vec![Some(2)])), overflowing.clone());
    let result = needles.clone().apply(&non_empty)?;
    assert!(result.execute::<Canonical>(&mut ctx).is_err());

    let empty = list_contains(lit(i32_set(vec![])), overflowing);
    assert_arrays_eq!(
        needles.apply(&empty)?,
        BoolArray::from_iter([false, false]),
        &mut ctx
    );
    Ok(())
}

/// A list of only null elements matches no needle, but still evaluates the needle, as a list of
/// any element type does.
#[test]
fn test_constant_null_element_list_evaluates_needle() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let needles = buffer![i32::MAX, 1].into_array();
    let overflowing = checked_add(root(), root());
    let fallible_bool = eq(overflowing.clone(), lit(0i32));
    let bool_element = DType::Bool(Nullability::Nullable);
    let bool_set = Scalar::list(
        Arc::new(bool_element.clone()),
        vec![Scalar::null(bool_element)],
        Nullability::NonNullable,
    );

    for expr in [
        list_contains(lit(i32_set(vec![None])), overflowing),
        list_contains(lit(bool_set.clone()), fallible_bool.clone()),
        in_list(fallible_bool, lit(bool_set)),
    ] {
        let result = needles.clone().apply(&expr)?;
        assert!(result.clone().execute::<Canonical>(&mut ctx).is_err());
        assert!(result.execute_scalar(0, &mut ctx).is_err());
    }
    Ok(())
}

#[test]
fn test_constant_null_list_does_not_probe_needle() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let needles = buffer![i32::MAX, 1].into_array();
    let overflowing = checked_add(root(), root());
    let null_list = Scalar::null(DType::List(
        Arc::new(needles.dtype().clone()),
        Nullability::Nullable,
    ));
    let expected = Scalar::null(DType::Bool(Nullability::Nullable));

    for expr in [
        list_contains(lit(null_list.clone()), overflowing.clone()),
        in_list(overflowing, lit(null_list)),
    ] {
        let result = needles.clone().apply(&expr)?;
        assert_arrays_eq!(result, ConstantArray::new(expected.clone(), 2), &mut ctx);
        assert_eq!(result.execute_scalar(0, &mut ctx)?, expected);
        assert_eq!(
            result.repeated_probe().execute_scalar(0, &mut ctx)?,
            expected
        );
    }
    Ok(())
}

#[rstest]
#[case::default(DEFAULT, Some(false))]
#[case::sql(SQL, None)]
fn test_constant_needle_in_constant_set_folds(
    #[case] options: MembershipOptions,
    #[case] expected: Option<bool>,
) -> VortexResult<()> {
    let set = i32_set(vec![Some(2), None]);
    let needle = Scalar::primitive(3i32, Nullability::Nullable);
    let expected = match expected {
        Some(value) => Scalar::bool(value, Nullability::Nullable),
        None => Scalar::null(DType::Bool(Nullability::Nullable)),
    };

    let expr = membership_expr(lit(set.clone()), lit(needle.clone()), options)
        .bind(&DType::Primitive(PType::I32, Nullability::Nullable))?
        .optimize()?;
    assert_eq!(expr.as_opt::<Literal>(), Some(&expected));

    let array = options
        .try_new_array(
            ConstantArray::new(set, 3).into_array(),
            ConstantArray::new(needle, 3).into_array(),
        )?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert_eq!(array.as_constant(), Some(&expected));
    Ok(())
}

#[test]
fn test_fold_sliced_match_bitmap() {
    let mut ctx = SESSION.create_execution_ctx();
    let bits = BitBuffer::from_iter([true, false, true, false]).slice(1..);
    let result = process_matches::<u32, u32>(
        BoolArray::new(bits, Validity::NonNullable),
        3,
        PrimitiveArray::from_iter([0u32, 1, 2]),
        PrimitiveArray::from_iter([1u32, 1, 1]),
        &mut ctx,
    );
    assert_eq!(result, BitBuffer::from_iter([false, true, false]));
}

#[test]
fn test_u8_offset_size_boundary_at_256() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let list_array = ListViewArray::new(
        Buffer::from_iter(0i32..256).into_array(),
        buffer![0u8, 100, 200, 254].into_array(),
        buffer![50u8, 50, 54, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .into_array();

    assert_arrays_eq!(
        list_array
            .clone()
            .apply(&list_contains(root(), lit(255i32)))?,
        BoolArray::from_iter([false, false, false, true]),
        &mut ctx
    );
    assert_arrays_eq!(
        list_array.apply(&list_contains(root(), lit(0i32)))?,
        BoolArray::from_iter([true, false, false, false]),
        &mut ctx
    );
    Ok(())
}

/// A constant float needle against a non-constant overlapping ListView takes the scalar fast path
/// instead of gathering every overlapping view element.
#[rstest]
#[case::total_order(CompareMode::TOTAL_ORDER, false)]
#[case::zeros_equal(ZEROS_EQUAL, true)]
#[case::canonical(CANONICAL, true)]
#[case::ieee754(IEEE754, true)]
fn test_constant_float_needle_overlapping_list_view(
    #[case] mode: CompareMode,
    #[case] expected: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let n = 1024u32;
    let mut elements = vec![1.0f64; n as usize];
    elements[0] = 0.0;
    let lists = ListViewArray::try_new(
        PrimitiveArray::from_iter(elements).into_array(),
        PrimitiveArray::from_iter(vec![0u32; n as usize]).into_array(),
        PrimitiveArray::from_iter(vec![n; n as usize]).into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let needle = ConstantArray::new(-0.0f64, n as usize).into_array();
    assert_arrays_eq!(
        InList::try_new_with_mode(needle, lists, mode)?.into_array(),
        BoolArray::from_iter(vec![expected; n as usize]),
        &mut ctx
    );
    Ok(())
}

#[rstest]
#[case::default(DEFAULT, Some(false))]
#[case::sql(SQL, None)]
fn test_constant_needle_ignores_null_value_bits(
    #[case] options: MembershipOptions,
    #[case] null_element_result: Option<bool>,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Both the null element and the valid match have the same physical value.
    let elements = PrimitiveArray::new(
        buffer![7i32, 7, 8],
        Validity::from(BitBuffer::from_iter([false, true, true])),
    );
    let lists = ListArray::try_new(
        elements.into_array(),
        buffer![0u32, 1, 2, 3, 3].into_array(),
        Validity::AllValid,
        &mut ctx,
    )?
    .into_array();
    assert_arrays_eq!(
        lists.apply(&membership_expr(root(), lit(7i32), options))?,
        BoolArray::from_iter([null_element_result, Some(true), Some(false), Some(false)]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_any_bit_set_and_swar_fold_word_boundaries() {
    // Exhaustively check every single bit position for SWAR helpers.
    for bit in 0..64 {
        let word = 1u64 << bit;
        assert_eq!(fold::fold_u64_stride_2(word), 1u32 << (bit / 2));
        assert_eq!(fold::fold_u64_stride_4(word), 1u16 << (bit / 4));
        assert_eq!(fold::fold_u64_stride_8(word), 1u8 << (bit / 8));
    }
    assert_eq!(fold::fold_u64_stride_2(0), 0);
    assert_eq!(fold::fold_u64_stride_4(0), 0);
    assert_eq!(fold::fold_u64_stride_8(0), 0);
    assert_eq!(fold::fold_u64_stride_2(u64::MAX), u32::MAX);
    assert_eq!(fold::fold_u64_stride_4(u64::MAX), u16::MAX);
    assert_eq!(fold::fold_u64_stride_8(u64::MAX), u8::MAX);
    // Check all 256 byte-nonempty patterns for stride 8.
    for pattern in 0u8..=u8::MAX {
        let mut word = 0u64;
        for byte_idx in 0..8 {
            if (pattern >> byte_idx) & 1 != 0 {
                word |= (1u64 << ((byte_idx * 3) % 8)) << (byte_idx * 8);
            }
        }
        assert_eq!(fold::fold_u64_stride_8(word), pattern);
    }

    // Check `any_bit_set` across bit offsets 0..8, short buffers (< 8 bytes), and long ranges (> 64 bits).
    let allocator = SESSION.create_execution_ctx().allocator().clone();
    let total_bits = 200;
    let raw = BitBuffer::collect_bool(total_bits, |idx| idx % 17 == 5 || idx == 199);
    for bit_offset in 0..8 {
        let sliced = raw.slice(bit_offset..total_bits);
        let view = sliced.as_view();
        assert_eq!(view.offset(), bit_offset);
        let len = view.len();
        for start in [0, 1, 5, 7, 8, 15, 63, 64, 120, len - 4, len] {
            for end in [
                start,
                (start + 1).min(len),
                (start + 7).min(len),
                (start + 64).min(len),
                (start + 130).min(len),
                len,
            ] {
                let expected = (start..end).any(|idx| view.value(idx));
                assert_eq!(
                    fold::any_bit_set(view.inner(), view.offset(), start, end),
                    expected,
                    "bit_offset={bit_offset}, range={start}..{end}"
                );
            }
        }

        // Check `fold_constant_stride` for all strides and non-zero bit offsets.
        for stride in [0usize, 1, 2, 3, 4, 5, 8, 9, 65] {
            let list_len = len.checked_div(stride).unwrap_or(19);
            let folded = fold::fold_constant_stride(&sliced, list_len, stride, allocator.clone());
            let expected = BitBuffer::collect_bool(list_len, |idx| {
                (idx * stride..(idx + 1) * stride).any(|pos| view.value(pos))
            });
            assert_eq!(folded, expected, "bit_offset={bit_offset}, stride={stride}");
        }
    }
}

#[rstest]
#[case::stride_0(0, 0, 10)]
#[case::stride_0_nonzero_base(3, 0, 10)]
#[case::stride_1(0, 1, 70)]
#[case::stride_2(0, 2, 65)]
#[case::stride_4(0, 4, 33)]
#[case::stride_8(0, 8, 17)]
#[case::stride_3_nonzero_base(5, 3, 25)]
#[case::stride_5_nonzero_base(2, 5, 19)]
fn test_list_array_sequence_offsets(
    #[case] base: u32,
    #[case] stride: u32,
    #[case] num_lists: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let base_usize = base as usize;
    let stride_usize = stride as usize;
    let total_elems = base_usize + num_lists * stride_usize + 3;
    let needle = 7i32;

    // Place matching values at varied positions within lists, plus trailing/leading unused elements.
    let raw_elems: Vec<Option<i32>> = (0..total_elems)
        .map(|idx| {
            if idx < base_usize || idx >= base_usize + num_lists * stride_usize {
                // Unused leading/trailing elements match needle to verify slicing ignores them.
                Some(needle)
            } else if (idx - base_usize).is_multiple_of(11) {
                None
            } else if (idx - base_usize) % 7 == 3 {
                Some(needle)
            } else {
                Some(i32::try_from(idx % 5).vortex_expect("mod 5 fits i32"))
            }
        })
        .collect();

    let elements = PrimitiveArray::from_option_iter(raw_elems.iter().copied()).into_array();
    let offsets = Sequence::try_new_typed(base, stride, Nullability::NonNullable, num_lists + 1)?
        .into_array();
    let validity = Validity::from_iter((0..num_lists).map(|idx| idx % 6 != 4));
    let list = ListArray::try_new(elements, offsets, validity, &mut ctx)?.into_array();

    for options in [DEFAULT, SQL] {
        // Test regular needle, all-missing needle, and null needle.
        for needle_scalar in [
            Scalar::primitive(needle, Nullability::NonNullable),
            Scalar::primitive(999i32, Nullability::NonNullable),
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
        ] {
            let expected: Vec<Option<bool>> = (0..num_lists)
                .map(|row| {
                    if row % 6 == 4 {
                        return None;
                    }
                    let slice = &raw_elems
                        [base_usize + row * stride_usize..base_usize + (row + 1) * stride_usize];
                    if needle_scalar.is_null() {
                        return (slice.is_empty() && !options.sql_null_semantics).then_some(false);
                    }
                    let target = needle_scalar
                        .as_primitive()
                        .as_::<i32>()
                        .vortex_expect("non-null i32 needle");
                    let has_match = slice.contains(&Some(target));
                    let has_null = slice.iter().any(Option::is_none);
                    if has_match {
                        Some(true)
                    } else if options.sql_null_semantics && has_null {
                        None
                    } else {
                        Some(false)
                    }
                })
                .collect();

            let expr = membership_expr(root(), lit(needle_scalar), options);
            let actual = list.clone().apply(&expr)?;
            assert_arrays_eq!(actual, BoolArray::from_iter(expected.clone()), &mut ctx);

            // Also verify slicing a ListArray whose offsets are a Sequence.
            let sliced = list.slice(1..num_lists - 1)?;
            let sliced_actual = sliced.apply(&expr)?;
            assert_arrays_eq!(
                sliced_actual,
                BoolArray::from_iter(expected[1..num_lists - 1].iter().copied()),
                &mut ctx
            );
        }
    }

    Ok(())
}

#[test]
fn test_list_array_sequence_constant_comparison_outcomes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let num_lists = 8usize;
    let validity = Validity::from_iter((0..num_lists).map(|idx| idx % 3 != 1));

    for stride in [0u32, 4] {
        let offsets =
            Sequence::try_new_typed(0u32, stride, Nullability::NonNullable, num_lists + 1)?
                .into_array();
        let total = num_lists * stride as usize;

        // All elements match (Constant(Some(true)))
        let all_match = ListArray::try_new(
            ConstantArray::new(42i32, total).into_array(),
            offsets.clone(),
            validity.clone(),
            &mut ctx,
        )?
        .into_array();
        let expected_match: Vec<Option<bool>> = (0..num_lists)
            .map(|idx| (idx % 3 != 1).then_some(stride > 0))
            .collect();
        assert_arrays_eq!(
            all_match.apply(&list_contains(root(), lit(42i32)))?,
            BoolArray::from_iter(expected_match),
            &mut ctx
        );

        // All elements null (Constant(None))
        let all_null = ListArray::try_new(
            ConstantArray::new(
                Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
                total,
            )
            .into_array(),
            offsets,
            validity.clone(),
            &mut ctx,
        )?
        .into_array();
        let expected_default: Vec<Option<bool>> = (0..num_lists)
            .map(|idx| (idx % 3 != 1).then_some(false))
            .collect();
        let expected_sql: Vec<Option<bool>> = (0..num_lists)
            .map(|idx| (idx % 3 != 1 && stride == 0).then_some(false))
            .collect();
        assert_arrays_eq!(
            all_null.clone().apply(&list_contains(root(), lit(42i32)))?,
            BoolArray::from_iter(expected_default),
            &mut ctx
        );
        assert_arrays_eq!(
            all_null.apply(&in_list(lit(42i32), root()))?,
            BoolArray::from_iter(expected_sql),
            &mut ctx
        );
    }

    Ok(())
}

#[test]
fn test_list_array_sliced_variable_and_bool_bit_offset() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Variable-length ListArray with empty lists, null lists, null elements, and slicing.
    let elements = PrimitiveArray::from_option_iter([
        Some(9i32), // unused after slice
        Some(1),
        None,
        Some(9), // list 1: [1, None, 9]
        Some(2),
        None, // list 2: [2, None]
        // list 3: []
        Some(9), // list 4 (null): [9]
        Some(3),
        Some(4), // list 5: [3, 4]
        Some(9), // unused after slice
    ])
    .into_array();
    let offsets = buffer![0u32, 1, 4, 6, 6, 7, 9, 10].into_array();
    let validity = Validity::from_iter([true, true, true, true, false, true, true]);
    let list = ListArray::try_new(elements, offsets, validity, &mut ctx)?.into_array();
    let sliced = list.slice(1..6)?;

    assert_arrays_eq!(
        sliced.clone().apply(&list_contains(root(), lit(9i32)))?,
        BoolArray::from_iter([Some(true), Some(false), Some(false), None, Some(false)]),
        &mut ctx
    );
    assert_arrays_eq!(
        sliced.clone().apply(&in_list(lit(9i32), root()))?,
        BoolArray::from_iter([Some(true), None, Some(false), None, Some(false)]),
        &mut ctx
    );
    // Null needle: empty list -> false for ListContains, null for InList.
    let null_i32 = Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable));
    assert_arrays_eq!(
        sliced
            .clone()
            .apply(&list_contains(root(), lit(null_i32.clone())))?,
        BoolArray::from_iter([None, None, Some(false), None, None]),
        &mut ctx
    );
    assert_arrays_eq!(
        sliced.apply(&in_list(lit(null_i32), root()))?,
        BoolArray::from_iter([None::<bool>, None, None, None, None]),
        &mut ctx
    );

    // Sliced BoolArray elements exercise non-zero BitBufferView offset in both ListArray and Sequence paths.
    let raw_bools = BoolArray::from_iter([
        true, true, true, // leading unused (offset 3!)
        false, false, false, true, // list 0 (stride 4): true
        false, false, false, false, // list 1: false
        true, false, false, false, // list 2: true
    ])
    .into_array();
    let seq_offsets =
        Sequence::try_new_typed(3u32, 4u32, Nullability::NonNullable, 4)?.into_array();
    let bool_list =
        ListArray::try_new(raw_bools, seq_offsets, Validity::NonNullable, &mut ctx)?.into_array();
    assert_arrays_eq!(
        bool_list.apply(&list_contains(root(), lit(true)))?,
        BoolArray::from_iter([true, false, true]),
        &mut ctx
    );

    // Out-of-order and overlapping ListViewArray must still produce exact results.
    let lv_elems =
        PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(30), Some(10)])
            .into_array();
    let lv = ListViewArray::try_new(
        lv_elems,
        buffer![2u32, 0, 1, 3, 0].into_array(),
        buffer![3u32, 2, 2, 0, 5].into_array(),
        Validity::from_iter([true, true, true, true, false]),
        &mut ctx,
    )?
    .into_array();
    // Row 0: [20, 30, 10] -> true
    // Row 1: [10, None] -> true
    // Row 2: [None, 20] -> false (default) / None (SQL)
    // Row 3: [] -> false
    // Row 4: null -> None
    assert_arrays_eq!(
        lv.clone().apply(&list_contains(root(), lit(10i32)))?,
        BoolArray::from_iter([Some(true), Some(true), Some(false), Some(false), None]),
        &mut ctx
    );
    assert_arrays_eq!(
        lv.apply(&in_list(lit(10i32), root()))?,
        BoolArray::from_iter([Some(true), Some(true), None, Some(false), None]),
        &mut ctx
    );

    Ok(())
}

#[test]
fn test_fold_constant_stride_exact_word_multiples() {
    let allocator = vortex_buffer::BufferAllocatorRef::static_ref();
    for (stride, list_lens) in [
        (2usize, &[32usize, 64, 128][..]),
        (4usize, &[16usize, 32, 64][..]),
        (8usize, &[8usize, 16, 64][..]),
    ] {
        for &list_len in list_lens {
            for bit_offset in [0usize, 3] {
                let total_bits = list_len * stride;
                let backing = BitBuffer::collect_bool(total_bits + bit_offset, |i| {
                    i >= bit_offset && ((i - bit_offset) % (stride * 3 + 1) == 0)
                });
                let matches = backing.slice(bit_offset..bit_offset + total_bits);
                let folded =
                    fold::fold_constant_stride(&matches, list_len, stride, allocator.clone());
                assert_eq!(folded.len(), list_len);
                assert_eq!(
                    folded.inner().len(),
                    list_len.div_ceil(8),
                    "stride={stride}, list_len={list_len}, bit_offset={bit_offset}"
                );
                for idx in 0..list_len {
                    let expected = (idx * stride..(idx + 1) * stride).any(|b| matches.value(b));
                    assert_eq!(folded.value(idx), expected);
                }
            }
        }
    }
}
