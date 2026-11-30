// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Property and corner-case tests for floating-point [`Widen`] arrays.

use hegel::TestCase;
use hegel::generators as gs;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use super::SESSION;
use super::canonical;
use super::stored_ptype;
use super::widen;
use crate::ArrayParts;
use crate::ArrayRef;
use crate::Canonical;
use crate::EmptyArrayData;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::AggregateFnVTableExt;
use crate::aggregate_fn::EmptyOptions;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::is_constant::IsConstant;
use crate::aggregate_fn::fns::is_sorted::IsSorted;
use crate::aggregate_fn::fns::is_sorted::IsSortedOptions;
use crate::aggregate_fn::fns::max::Max;
use crate::aggregate_fn::fns::min::Min;
use crate::aggregate_fn::fns::min_max::MinMax;
use crate::aggregate_fn::fns::sum::Sum;
use crate::aggregate_fn::fns::sum_v2::SumV2;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::Widen;
use crate::arrays::WidenArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::widen::WidenArraySlotsExt;
use crate::arrays::widen::WidenSlots;
use crate::arrays::widen::compute::aggregate::WidenArrayAggregate;
use crate::arrays::widen::encode::narrow_float_values;
use crate::assert_arrays_eq;
use crate::builtins::ArrayBuiltins;
#[cfg(feature = "_test-harness-hegel")]
use crate::compute::conformance::hegel::EncodingCheckOptions;
#[cfg(feature = "_test-harness-hegel")]
use crate::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::half::f16;
use crate::optimizer::ArrayOptimizer;
use crate::scalar::NumericOperator;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::scalar_fn::builtin::operators::FloatOrder;
use crate::validity::Validity;

const F64_CANONICAL_QNAN: u64 = 0x7ff8_0000_0000_0000;
const F32_CANONICAL_QNAN: u32 = 0x7fc0_0000;

const ALL_FLOAT_COMPARE_MODES: [CompareMode; 4] = [
    CompareMode::TOTAL_ORDER,
    CompareMode::new(FloatOrder::ZerosEqual),
    CompareMode::new(FloatOrder::Canonical),
    CompareMode::new(FloatOrder::Ieee754),
];

fn oracle_f64_fits_f32(v: f64) -> bool {
    #[expect(clippy::cast_possible_truncation)]
    let narrowed = v as f32;
    f64::from(narrowed).to_bits() == v.to_bits()
        && (!v.is_nan() || v.to_bits() == F64_CANONICAL_QNAN)
}

fn oracle_f64_fits_f16(v: f64) -> bool {
    let narrowed = f16::from_f64(v);
    narrowed.to_f64().to_bits() == v.to_bits() && (!v.is_nan() || v.to_bits() == F64_CANONICAL_QNAN)
}

fn oracle_f32_fits_f16(v: f32) -> bool {
    let narrowed = f16::from_f32(v);
    narrowed.to_f32().to_bits() == v.to_bits() && (!v.is_nan() || v.to_bits() == F32_CANONICAL_QNAN)
}

fn f16_edges() -> [f16; 11] {
    [
        f16::NEG_INFINITY,
        f16::MIN,
        f16::from_f32(-1.5),
        -f16::from_bits(1),
        f16::NEG_ZERO,
        f16::ZERO,
        f16::from_bits(1),
        f16::from_f32(1.5),
        f16::MAX,
        f16::INFINITY,
        f16::NAN,
    ]
}

fn f32_edges() -> [f32; 14] {
    [
        f32::NEG_INFINITY,
        -f32::MAX,
        -0.1_f32,
        -f32::from_bits(1),
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1),
        0.1_f32,
        1.0,
        16_777_216.0_f32,
        1e20_f32,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ]
}

fn draw_validity(tc: &TestCase, len: usize) -> Validity {
    match tc.draw(gs::integers::<u8>().min_value(0).max_value(3)) {
        0 => Validity::NonNullable,
        1 => Validity::AllValid,
        2 => Validity::AllInvalid,
        _ => Validity::from_iter((0..len).map(|_| tc.draw(gs::booleans()))),
    }
}

/// Draws a valid `(child_ptype, logical_ptype)` float widening pair.
fn draw_float_pair(tc: &TestCase) -> (PType, PType) {
    match tc.draw(gs::integers::<u8>().min_value(0).max_value(2)) {
        0 => (PType::F16, PType::F64),
        1 => (PType::F32, PType::F64),
        _ => (PType::F16, PType::F32),
    }
}

/// Draws a float `WidenArray` with the given `(child_ptype, logical_ptype)` and length.
fn draw_float_widen(
    tc: &TestCase,
    child_ptype: PType,
    logical_ptype: PType,
    len: usize,
) -> WidenArray {
    let validity = draw_validity(tc, len);
    let child = match child_ptype {
        PType::F16 => {
            let edges = f16_edges();
            let values: Vec<f16> = (0..len)
                .map(|_| {
                    let v = if tc.draw(gs::booleans()) {
                        tc.draw(gs::sampled_from(&edges))
                    } else {
                        f16::from_bits(tc.draw(gs::integers::<u16>()))
                    };
                    // `WidenArray` forbids signaling/negative/non-canonical NaNs in float children.
                    if v.is_nan() { f16::NAN } else { v }
                })
                .collect();
            PrimitiveArray::new(Buffer::from(values), validity)
        }
        PType::F32 => {
            let edges = f32_edges();
            let values: Vec<f32> = (0..len)
                .map(|_| {
                    let v = if tc.draw(gs::booleans()) {
                        tc.draw(gs::sampled_from(&edges))
                    } else {
                        f32::from_bits(tc.draw(gs::integers::<u32>()))
                    };
                    if v.is_nan() { f32::NAN } else { v }
                })
                .collect();
            PrimitiveArray::new(Buffer::from(values), validity)
        }
        other => unreachable!("unexpected float child ptype {other}"),
    };
    widen(child, logical_ptype)
}

/// Draws a non-null float scalar in `logical_ptype` mixing exact, non-exact, NaN, and arbitrary
/// values, returning `(scalar, fits_non_nan_in_child, fits_or_qnan_in_child)`.
fn draw_float_scalar(tc: &TestCase, child_ptype: PType, logical_ptype: PType) -> (Scalar, bool) {
    match logical_ptype {
        PType::F64 => {
            let v = match tc.draw(gs::integers::<u8>().min_value(0).max_value(5)) {
                0 => tc.draw(gs::sampled_from(&f16_edges())).to_f64(),
                1 => f64::from(tc.draw(gs::sampled_from(&f32_edges()))),
                2 => tc.draw(gs::sampled_from(&[
                    0.1_f64,
                    f64::from(0.1_f32),
                    f16::MAX.to_f64().next_up(),
                    f64::from(f32::MAX).next_up(),
                    1e-100_f64,
                ])),
                3 => tc.draw(gs::sampled_from(&[
                    f64::NAN,
                    -f64::NAN,
                    f64::from_bits(0x7ff0_0000_0000_0001),
                ])),
                _ => f64::from_bits(tc.draw(gs::integers::<u64>())),
            };
            let fits_non_nan = !v.is_nan()
                && match child_ptype {
                    PType::F16 => oracle_f64_fits_f16(v),
                    PType::F32 => oracle_f64_fits_f32(v),
                    _ => unreachable!(),
                };
            (Scalar::primitive(v, Nullability::NonNullable), fits_non_nan)
        }
        PType::F32 => {
            let v = match tc.draw(gs::integers::<u8>().min_value(0).max_value(4)) {
                0 => tc.draw(gs::sampled_from(&f16_edges())).to_f32(),
                1 => tc.draw(gs::sampled_from(&[
                    0.1_f32,
                    f16::MAX.to_f32().next_up(),
                    f32::MAX,
                ])),
                2 => tc.draw(gs::sampled_from(&[
                    f32::NAN,
                    -f32::NAN,
                    f32::from_bits(0x7f80_2000),
                ])),
                _ => f32::from_bits(tc.draw(gs::integers::<u32>())),
            };
            let fits_non_nan = !v.is_nan() && oracle_f32_fits_f16(v);
            (Scalar::primitive(v, Nullability::NonNullable), fits_non_nan)
        }
        other => unreachable!("unexpected float logical ptype {other}"),
    }
}

#[hegel::test(test_cases = 50, print_blob = true)]
fn test_encode_float_bit_exact_prop(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let f16_e = f16_edges();
    let f32_e = f32_edges();
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(32));
    let draw_f32 = tc.draw(gs::booleans());
    let validity = draw_validity(&tc, len);
    let valid_bits = validity
        .execute_mask(len, &mut ctx)
        .vortex_expect("valid mask")
        .to_bit_buffer();

    let (input, encoded) = if draw_f32 {
        let mode = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
        let values: Vec<f32> = (0..len)
            .map(|_| match mode {
                0 => tc.draw(gs::sampled_from(&f16_e)).to_f32(),
                1 if tc.draw(gs::booleans()) => tc.draw(gs::sampled_from(&f32_e)),
                _ => f32::from_bits(tc.draw(gs::integers::<u32>())),
            })
            .collect();

        let input = PrimitiveArray::new(Buffer::from(values.clone()), validity);
        let encoded =
            WidenArray::encode_float(input.clone(), &mut ctx).vortex_expect("encode_float");

        let mut all_fit_f16 = true;
        valid_bits.for_each_set_index(|i| all_fit_f16 &= oracle_f32_fits_f16(values[i]));
        let expected_ptype = if all_fit_f16 { PType::F16 } else { PType::F32 };
        assert_eq!(stored_ptype(&encoded), expected_ptype);
        assert_eq!(encoded.is::<Widen>(), expected_ptype != PType::F32);

        let decoded = encoded
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .vortex_expect("decode float widen");
        let actual = decoded.as_slice::<f32>();
        valid_bits.for_each_set_index(|i| assert_eq!(actual[i].to_bits(), values[i].to_bits()));
        (input, encoded)
    } else {
        let mode = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
        let values: Vec<f64> = (0..len)
            .map(|_| match mode {
                0 => tc.draw(gs::sampled_from(&f16_e)).to_f64(),
                1 => {
                    if tc.draw(gs::booleans()) {
                        f64::from(tc.draw(gs::sampled_from(&f32_e)))
                    } else {
                        f64::from(f32::from_bits(tc.draw(gs::integers::<u32>())))
                    }
                }
                2 if tc.draw(gs::booleans()) => f64::from(tc.draw(gs::sampled_from(&f32_e))),
                _ => f64::from_bits(tc.draw(gs::integers::<u64>())),
            })
            .collect();

        let input = PrimitiveArray::new(Buffer::from(values.clone()), validity);
        let encoded =
            WidenArray::encode_float(input.clone(), &mut ctx).vortex_expect("encode_float");

        let (mut all_fit_f16, mut all_fit_f32) = (true, true);
        valid_bits.for_each_set_index(|i| {
            all_fit_f16 &= oracle_f64_fits_f16(values[i]);
            all_fit_f32 &= oracle_f64_fits_f32(values[i]);
        });
        let expected_ptype = if all_fit_f16 {
            PType::F16
        } else if all_fit_f32 {
            PType::F32
        } else {
            PType::F64
        };
        assert_eq!(stored_ptype(&encoded), expected_ptype);
        assert_eq!(encoded.is::<Widen>(), expected_ptype != PType::F64);

        let decoded = encoded
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .vortex_expect("decode float widen");
        let actual = decoded.as_slice::<f64>();
        valid_bits.for_each_set_index(|i| assert_eq!(actual[i].to_bits(), values[i].to_bits()));
        (input, encoded)
    };

    #[cfg(feature = "_test-harness-hegel")]
    if len > 0 {
        check_encoding_roundtrip_and_ops(
            &tc,
            &encoded,
            &input.into_array(),
            &EncodingCheckOptions::default(),
            &mut ctx,
        )
        .vortex_expect("hegel encoding harness");
    }
    #[cfg(not(feature = "_test-harness-hegel"))]
    drop((input, encoded));
}

#[hegel::test(test_cases = 50, print_blob = true)]
fn test_float_compare_matches_canonical_prop(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let (child_ptype, logical_ptype) = draw_float_pair(&tc);
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(24));
    let lhs = draw_float_widen(&tc, child_ptype, logical_ptype, len);
    let lhs_arr = lhs.clone().into_array();
    let canonical_lhs = canonical(&lhs_arr, &mut ctx).vortex_expect("canonical lhs");

    let op = tc.draw(gs::sampled_from(&[
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ]));

    // Constant comparison: verify pushdown vs decline oracle and all 4 CompareModes in both orders.
    let (scalar, expected_pushdown) = draw_float_scalar(&tc, child_ptype, logical_ptype);
    let rhs_const = ConstantArray::new(scalar, len).into_array();
    let pushed = Widen::compare(lhs.as_view(), &rhs_const, op, &mut ctx).vortex_expect("compare");
    assert_eq!(pushed.is_some(), expected_pushdown);
    for mode in ALL_FLOAT_COMPARE_MODES {
        let expected = canonical_lhs
            .compare(rhs_const.clone(), op, mode)
            .vortex_expect("canonical compare");
        assert_arrays_eq!(
            lhs_arr
                .compare(rhs_const.clone(), op, mode)
                .vortex_expect("lhs compare"),
            expected,
            &mut ctx
        );
        let expected_rev = rhs_const
            .compare(canonical_lhs.clone(), op, mode)
            .vortex_expect("canonical rev compare");
        assert_arrays_eq!(
            rhs_const
                .compare(lhs_arr.clone(), op, mode)
                .vortex_expect("rhs compare"),
            expected_rev,
            &mut ctx
        );
    }

    // Widen-vs-Widen comparison (possibly mixed child widths for f64).
    let rhs_child = if logical_ptype == PType::F64 && tc.draw(gs::booleans()) {
        PType::F32
    } else {
        PType::F16
    };
    let rhs_arr = draw_float_widen(&tc, rhs_child, logical_ptype, len).into_array();
    let canonical_rhs = canonical(&rhs_arr, &mut ctx).vortex_expect("canonical rhs");
    for mode in ALL_FLOAT_COMPARE_MODES {
        let expected = canonical_lhs
            .compare(canonical_rhs.clone(), op, mode)
            .vortex_expect("canonical widen compare");
        assert_arrays_eq!(
            lhs_arr
                .compare(rhs_arr.clone(), op, mode)
                .vortex_expect("widen compare"),
            expected,
            &mut ctx
        );
    }
}

#[hegel::test(test_cases = 50, print_blob = true)]
fn test_float_cast_and_fill_null_prop(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let (child_ptype, logical_ptype) = draw_float_pair(&tc);
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(24));
    let array = draw_float_widen(&tc, child_ptype, logical_ptype, len).into_array();
    let canonical_array = canonical(&array, &mut ctx).vortex_expect("canonical");

    // Cast to any primitive float/int target with either nullability.
    let target_ptype = tc.draw(gs::sampled_from(&[
        PType::F16,
        PType::F32,
        PType::F64,
        PType::I32,
    ]));
    let target_null = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    let target = DType::Primitive(target_ptype, target_null);

    let actual_cast = array
        .cast(target.clone())
        .and_then(|a| a.optimize_ctx(&SESSION));
    let expected_cast = canonical_array
        .cast(target)
        .and_then(|a| a.execute::<Canonical>(&mut ctx));

    match (actual_cast, expected_cast) {
        (Ok(actual), Ok(expected)) => {
            if target_ptype.is_float() {
                if target_ptype.byte_width() > child_ptype.byte_width() {
                    assert_eq!(stored_ptype(&actual), child_ptype);
                } else {
                    assert!(!actual.is::<Widen>());
                }
            }
            assert_arrays_eq!(actual, expected.into_array(), &mut ctx);
        }
        (Ok(actual), Err(_)) => {
            assert!(actual.execute::<Canonical>(&mut ctx).is_err());
        }
        (Err(_), Err(_)) => {}
        (Err(err), Ok(_)) => panic!("widen cast failed where canonical succeeded: {err}"),
    }

    // FillNull with a non-null drawn scalar matches canonical and preserves narrow storage.
    let (fill_value, _) = draw_float_scalar(&tc, child_ptype, logical_ptype);
    let has_nulls = !array.all_valid(&mut ctx).vortex_expect("all_valid");
    let all_null = array.all_invalid(&mut ctx).vortex_expect("all_invalid");
    let filled = array
        .fill_null(fill_value.clone())
        .vortex_expect("fill_null")
        .optimize_ctx(&SESSION)
        .vortex_expect("optimize");
    if has_nulls && !all_null {
        let expected_stored = match (child_ptype, logical_ptype) {
            (PType::F16, PType::F64) => {
                let v = fill_value.as_primitive().as_::<f64>().vortex_expect("f64");
                if oracle_f64_fits_f16(v) {
                    PType::F16
                } else if oracle_f64_fits_f32(v) {
                    PType::F32
                } else {
                    PType::F64
                }
            }
            (PType::F32, PType::F64) => {
                let v = fill_value.as_primitive().as_::<f64>().vortex_expect("f64");
                if oracle_f64_fits_f32(v) {
                    PType::F32
                } else {
                    PType::F64
                }
            }
            (PType::F16, PType::F32) => {
                let v = fill_value.as_primitive().as_::<f32>().vortex_expect("f32");
                if oracle_f32_fits_f16(v) {
                    PType::F16
                } else {
                    PType::F32
                }
            }
            _ => unreachable!(),
        };
        assert_eq!(stored_ptype(&filled), expected_stored);
    }
    let expected = canonical_array
        .fill_null(fill_value)
        .vortex_expect("canonical fill_null");
    assert_arrays_eq!(filled, expected, &mut ctx);
}

#[hegel::test(test_cases = 50, print_blob = true)]
fn test_float_numeric_and_aggregates_prop(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let (child_ptype, logical_ptype) = draw_float_pair(&tc);
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(24));
    let lhs = draw_float_widen(&tc, child_ptype, logical_ptype, len).into_array();
    let rhs = draw_float_widen(&tc, child_ptype, logical_ptype, len).into_array();
    let canonical_lhs = canonical(&lhs, &mut ctx).vortex_expect("canonical lhs");
    let canonical_rhs = canonical(&rhs, &mut ctx).vortex_expect("canonical rhs");

    let op = tc.draw(gs::sampled_from(&[
        NumericOperator::Add,
        NumericOperator::Sub,
        NumericOperator::Mul,
        NumericOperator::Div,
    ]));
    assert_arrays_eq!(
        lhs.numeric(rhs.clone(), op).vortex_expect("numeric"),
        canonical_lhs
            .numeric(canonical_rhs.clone(), op)
            .vortex_expect("canonical numeric"),
        &mut ctx
    );

    let skip_nans = NumericalAggregateOpts::default();
    let include_nans = NumericalAggregateOpts { skip_nans: false };
    let aggregates = [
        (MinMax.bind(skip_nans), true),
        (MinMax.bind(include_nans), true),
        (Min.bind(skip_nans), true),
        (Max.bind(include_nans), true),
        (IsConstant.bind(EmptyOptions), true),
        (IsSorted.bind(IsSortedOptions { strict: false }), true),
        (IsSorted.bind(IsSortedOptions { strict: true }), true),
        (Sum.bind(skip_nans), false),
        (SumV2.bind(skip_nans), false),
    ];
    for (aggregate_fn, expected_served) in aggregates {
        let kernel = WidenArrayAggregate
            .aggregate(&aggregate_fn, &lhs, &mut ctx)
            .vortex_expect("widen aggregate");
        assert_eq!(kernel.is_some(), expected_served);

        let mut actual_acc = aggregate_fn.accumulator(lhs.dtype()).vortex_expect("acc");
        actual_acc.accumulate(&lhs, &mut ctx).vortex_expect("accum");
        let mut expected_acc = aggregate_fn
            .accumulator(canonical_lhs.dtype())
            .vortex_expect("expected acc");
        expected_acc
            .accumulate(&canonical_lhs, &mut ctx)
            .vortex_expect("expected accum");
        if rhs.dtype() == lhs.dtype() {
            actual_acc
                .accumulate(&rhs, &mut ctx)
                .vortex_expect("accum chunk 2");
            expected_acc
                .accumulate(&canonical_rhs, &mut ctx)
                .vortex_expect("expected accum chunk 2");
        }
        assert_eq!(
            actual_acc.finish().vortex_expect("finish"),
            expected_acc.finish().vortex_expect("expected finish")
        );
    }
}

#[test]
fn test_float_try_new_flatten_and_dict_child() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    for (values_dtype, logical, requirement) in [
        (PType::F64.into(), PType::F64.into(), "narrower"),
        (PType::F64.into(), PType::F32.into(), "narrower"),
        (
            PType::F32.into(),
            PType::I64.into(),
            "integer, float, or decimal dtypes",
        ),
        (
            PType::F32.into(),
            DType::Primitive(PType::F64, Nullability::Nullable),
            "nullability",
        ),
    ] {
        let child = Canonical::empty(&values_dtype).into_array();
        let parts = ArrayParts::new(
            Widen,
            logical.clone(),
            0,
            EmptyArrayData,
            WidenSlots {
                values: child.clone(),
            }
            .into_slots(),
        );
        assert!(
            WidenArray::try_new(child, logical)
                .expect_err("invalid float Widen must fail")
                .to_string()
                .contains(requirement)
        );
        assert!(
            WidenArray::try_from_parts(parts)
                .expect_err("invalid float Widen parts must fail")
                .to_string()
                .contains(requirement)
        );
    }

    // Nested float Widens flatten to the narrowest child.
    let leaf = PrimitiveArray::from_option_iter([Some(f16::NEG_ZERO), None, Some(f16::INFINITY)])
        .into_array();
    let inner = widen(leaf.clone(), PType::F32).into_array();
    let outer = WidenArray::try_new(
        inner.clone(),
        DType::Primitive(PType::F64, Nullability::Nullable),
    )?;
    assert!(outer.values().is::<Primitive>());
    let nested = WidenArray::try_from_parts(ArrayParts::new(
        Widen,
        DType::Primitive(PType::F64, Nullability::Nullable),
        inner.len(),
        EmptyArrayData,
        WidenSlots { values: inner }.into_slots(),
    ))?;
    let flattened = nested.into_array().optimize_ctx(&SESSION)?;
    assert!(ArrayRef::ptr_eq(flattened.as_::<Widen>().values(), &leaf));

    // Encoded Dict child keeps its codes on single-step execution.
    let codes = buffer![2u8, 0, 1, 2].into_array();
    let dict = DictArray::try_new(
        codes.clone(),
        buffer![-0.0_f32, 0.0_f32, 1.5_f32].into_array(),
    )?;
    let array = WidenArray::try_new(dict.into_array(), PType::F64.into())?;
    let step = array
        .clone()
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?
        .optimize_ctx(&SESSION)?;
    assert!(step.is::<Dict>());
    assert!(ArrayRef::ptr_eq(step.as_::<Dict>().codes(), &codes));
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_iter([1.5_f64, -0.0, 0.0, 1.5]),
        &mut ctx
    );

    Ok(())
}

#[test]
fn test_float_nan_and_snan_rejection() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    for (input, target) in [
        (PrimitiveArray::from_iter([1.0_f64, 0.1_f64]), PType::F32),
        (
            PrimitiveArray::from_iter([1.0_f64, f64::from_bits(0x7ff0_0000_0000_0001)]),
            PType::F32,
        ),
        (PrimitiveArray::from_iter([1.0_f32, 0.1_f32]), PType::F16),
        (PrimitiveArray::from_iter([1.0_f64, -f64::NAN]), PType::F16),
    ] {
        let mask = input.validity()?.execute_mask(input.len(), &mut ctx)?;
        assert!(narrow_float_values(&input, target, &mask).is_err());
    }

    for bad in [
        f64::from_bits(0x7ff8_0000_0000_0001),
        -f64::NAN,
        f64::from_bits(0x7ff0_0000_0000_0001),
    ] {
        assert!(
            !WidenArray::encode_float(PrimitiveArray::from_iter([1.0_f64, bad]), &mut ctx)?
                .is::<Widen>()
        );
    }
    for bad in [
        f32::from_bits(0x7fc0_0001),
        -f32::NAN,
        f32::from_bits(0x7f80_2000),
    ] {
        assert!(
            !WidenArray::encode_float(PrimitiveArray::from_iter([1.0_f32, bad]), &mut ctx)?
                .is::<Widen>()
        );
    }

    // Null-slot sNaNs are ignored during narrowing and zeroed in the child buffer.
    let with_null_snan = PrimitiveArray::new(
        buffer![0.1_f64, 1.5_f64, f64::from_bits(0x7ff0_0000_0000_0001)],
        Validity::from_iter([false, true, false]),
    );
    let encoded = WidenArray::encode_float(with_null_snan.clone(), &mut ctx)?;
    assert_eq!(stored_ptype(&encoded), PType::F16);
    let child = encoded.as_::<Widen>().values().as_::<Primitive>();
    assert_eq!(child.as_slice::<f16>()[0].to_bits(), 0);
    assert_eq!(child.as_slice::<f16>()[2].to_bits(), 0);
    assert_arrays_eq!(encoded, with_null_snan, &mut ctx);

    // Non-float primitive input is rejected; decimal cast errors match canonical.
    assert!(
        WidenArray::encode_float(PrimitiveArray::from_iter([1i32, 2, 3]), &mut ctx)
            .expect_err("encode_float must reject integers")
            .to_string()
            .contains("floating-point")
    );
    let dec = DType::Decimal(DecimalDType::new(18, 2), Nullability::NonNullable);
    assert!(
        widen(buffer![1.5_f32], PType::F64)
            .into_array()
            .cast(dec)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    Ok(())
}
