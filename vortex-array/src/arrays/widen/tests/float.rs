// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Construction, execution, compute, and aggregate tests for floating-point [`Widen`] arrays.

#[cfg(feature = "_test-harness-hegel")]
use hegel::TestCase;
#[cfg(feature = "_test-harness-hegel")]
use hegel::generators as gs;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
#[cfg(feature = "_test-harness-hegel")]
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
use crate::ExecutionCtx;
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
use crate::arrays::ChunkedArray;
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
use crate::arrays::widen::compute::ptype_holding_both_values;
use crate::arrays::widen::compute::ptype_holding_values_and_scalar;
use crate::arrays::widen::encode::narrow_float_values;
use crate::assert_arrays_eq;
use crate::builtins::ArrayBuiltins;
#[cfg(feature = "_test-harness-hegel")]
use crate::compute::conformance::hegel::EncodingCheckOptions;
#[cfg(feature = "_test-harness-hegel")]
use crate::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
#[cfg(feature = "_test-harness-hegel")]
use crate::compute::conformance::hegel::draw_validity;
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

const ALL_COMPARE_OPERATORS: [CompareOperator; 6] = [
    CompareOperator::Eq,
    CompareOperator::NotEq,
    CompareOperator::Lt,
    CompareOperator::Lte,
    CompareOperator::Gt,
    CompareOperator::Gte,
];

const ALL_FLOAT_COMPARE_MODES: [CompareMode; 4] = [
    CompareMode::TOTAL_ORDER,
    CompareMode::new(FloatOrder::ZerosEqual),
    CompareMode::new(FloatOrder::Canonical),
    CompareMode::new(FloatOrder::Ieee754),
];

/// Asserts that `lhs op rhs` and `rhs op lhs` match canonical execution across all float compare
/// modes (`TOTAL_ORDER`, `ZerosEqual`, `Canonical`, and `Ieee754`).
#[track_caller]
fn assert_float_compare_matches_canonical(
    lhs: &ArrayRef,
    rhs: &ArrayRef,
    operator: CompareOperator,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let canonical_lhs = canonical(lhs, ctx)?;
    let canonical_rhs = canonical(rhs, ctx)?;

    for mode in ALL_FLOAT_COMPARE_MODES {
        let expected = canonical_lhs.compare(canonical_rhs.clone(), operator, mode)?;
        assert_arrays_eq!(lhs.compare(rhs.clone(), operator, mode)?, expected, ctx);

        let expected = canonical_rhs.compare(canonical_lhs.clone(), operator, mode)?;
        assert_arrays_eq!(rhs.compare(lhs.clone(), operator, mode)?, expected, ctx);
    }

    Ok(())
}

/// Edge-case `f32` values covering infinities, finite bounds, subnormals, signed zeros, and
/// canonical quiet NaN, sorted in IEEE-754 total order.
fn f32_edge_values() -> Vec<f32> {
    vec![
        f32::NEG_INFINITY,
        -f32::MAX,
        -100.0,
        -0.1_f32,
        -f32::from_bits(1),
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1),
        0.1_f32,
        1.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ]
}

/// Edge-case `f16` values sorted in IEEE-754 total order.
fn f16_edge_values() -> Vec<f16> {
    vec![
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

#[test]
fn test_float_try_new_validation_and_flatten() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Accepts strictly narrower float child dtypes with matching nullability.
    for (child, logical, nullability) in [
        (PType::F16, PType::F32, Nullability::NonNullable),
        (PType::F16, PType::F64, Nullability::Nullable),
        (PType::F32, PType::F64, Nullability::NonNullable),
        (PType::F32, PType::F64, Nullability::Nullable),
    ] {
        let values = Canonical::empty(&DType::Primitive(child, nullability)).into_array();
        let widened = WidenArray::try_new(values, DType::Primitive(logical, nullability))?;
        assert_eq!(widened.dtype(), &DType::Primitive(logical, nullability));
        assert_eq!(
            widened.values().dtype(),
            &DType::Primitive(child, nullability)
        );
    }

    // Rejects equal/wider float dtypes, cross-kind dtypes, and mismatched nullability.
    let invalid_cases = [
        (PType::F16.into(), PType::F16.into(), "narrower"),
        (PType::F32.into(), PType::F32.into(), "narrower"),
        (PType::F64.into(), PType::F64.into(), "narrower"),
        (PType::F64.into(), PType::F32.into(), "narrower"),
        (PType::F32.into(), PType::F16.into(), "narrower"),
        (
            PType::I16.into(),
            PType::F64.into(),
            "integer, float, or decimal dtypes",
        ),
        (
            PType::F32.into(),
            PType::I64.into(),
            "integer, float, or decimal dtypes",
        ),
        (
            PType::F32.into(),
            DType::Decimal(DecimalDType::new(18, 2), Nullability::NonNullable),
            "integer, float, or decimal dtypes",
        ),
        (
            PType::F32.into(),
            DType::Primitive(PType::F64, Nullability::Nullable),
            "nullability",
        ),
    ];
    for (values_dtype, logical, requirement) in invalid_cases {
        let values = Canonical::empty(&values_dtype).into_array();
        let slots = WidenSlots {
            values: values.clone(),
        }
        .into_slots();
        let parts = ArrayParts::new(Widen, logical.clone(), 0, EmptyArrayData, slots);

        let try_new_error = WidenArray::try_new(values, logical)
            .expect_err("invalid float Widen dtypes must fail")
            .to_string();
        let validate_error = WidenArray::try_from_parts(parts)
            .expect_err("invalid float Widen dtypes must fail validation")
            .to_string();

        assert!(try_new_error.contains(requirement), "{try_new_error}");
        assert!(validate_error.contains(requirement), "{validate_error}");
    }

    // `try_new` and `optimize` flatten nested float Widens directly to the narrowest child.
    let values = PrimitiveArray::from_option_iter([
        Some(f16::NEG_ZERO),
        None,
        Some(f16::from_f32(1.5)),
        Some(f16::INFINITY),
    ])
    .into_array();

    let inner = widen(values.clone(), PType::F32).into_array();
    let outer = WidenArray::try_new(
        inner.clone(),
        DType::Primitive(PType::F64, Nullability::Nullable),
    )?;
    assert!(outer.values().is::<Primitive>());
    assert_eq!(
        outer.values().dtype(),
        &DType::Primitive(PType::F16, Nullability::Nullable)
    );

    let nested = WidenArray::try_from_parts(ArrayParts::new(
        Widen,
        DType::Primitive(PType::F64, Nullability::Nullable),
        inner.len(),
        EmptyArrayData,
        WidenSlots { values: inner }.into_slots(),
    ))?;
    assert!(nested.values().is::<Widen>());
    let flattened = nested.into_array().optimize_ctx(&SESSION)?;
    assert!(ArrayRef::ptr_eq(flattened.as_::<Widen>().values(), &values));

    let expected = PrimitiveArray::from_option_iter([
        Some(-0.0_f64),
        None,
        Some(1.5_f64),
        Some(f64::INFINITY),
    ]);
    assert_arrays_eq!(outer, expected, &mut ctx);
    assert_arrays_eq!(flattened, expected, &mut ctx);

    Ok(())
}

#[cfg(feature = "_test-harness-hegel")]
#[hegel::test(test_cases = 50, print_blob = true)]
fn test_encode_float_hegel_bit_exact_and_ops(tc: TestCase) {
    // Independent IEEE-754 bit-roundtrip + positive canonical quiet NaN oracle.
    const F64_CANONICAL_QNAN: u64 = 0x7ff8_0000_0000_0000;
    const F32_CANONICAL_QNAN: u32 = 0x7fc0_0000;
    let oracle_f64_fits_f32 = |v: f64| -> bool {
        #[expect(clippy::cast_possible_truncation)]
        let narrowed = v as f32;
        f64::from(narrowed).to_bits() == v.to_bits()
            && (!v.is_nan() || v.to_bits() == F64_CANONICAL_QNAN)
    };
    let oracle_f64_fits_f16 = |v: f64| -> bool {
        let narrowed = f16::from_f64(v);
        narrowed.to_f64().to_bits() == v.to_bits()
            && (!v.is_nan() || v.to_bits() == F64_CANONICAL_QNAN)
    };
    let oracle_f32_fits_f16 = |v: f32| -> bool {
        let narrowed = f16::from_f32(v);
        narrowed.to_f32().to_bits() == v.to_bits()
            && (!v.is_nan() || v.to_bits() == F32_CANONICAL_QNAN)
    };

    let mut ctx = SESSION.create_execution_ctx();
    let f16_edges = f16_edge_values();
    let f32_edges = f32_edge_values();
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(32));
    let draw_f32 = tc.draw(gs::booleans());
    let validity = if tc.draw(gs::booleans()) {
        Validity::NonNullable
    } else {
        draw_validity(&tc, len)
    };
    let mask = validity
        .execute_mask(len, &mut ctx)
        .vortex_expect("valid mask");
    let valid_bits = mask.to_bit_buffer();

    let (input, encoded) = if draw_f32 {
        let mode = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            let v = match mode {
                0 => tc.draw(gs::sampled_from(&f16_edges)).to_f32(),
                1 => {
                    if tc.draw(gs::booleans()) {
                        tc.draw(gs::sampled_from(&f32_edges))
                    } else {
                        f32::from_bits(tc.draw(gs::integers::<u32>()))
                    }
                }
                _ => f32::from_bits(tc.draw(gs::integers::<u32>())),
            };
            values.push(v);
        }

        let input = PrimitiveArray::new(Buffer::from(values.clone()), validity);
        let encoded =
            WidenArray::encode_float(input.clone(), &mut ctx).vortex_expect("encode_float");

        let mut all_fit_f16 = true;
        valid_bits.for_each_set_index(|i| {
            all_fit_f16 &= oracle_f32_fits_f16(values[i]);
        });
        let expected_ptype = if all_fit_f16 { PType::F16 } else { PType::F32 };
        assert_eq!(stored_ptype(&encoded), expected_ptype);
        assert_eq!(encoded.is::<Widen>(), expected_ptype != PType::F32);

        let decoded = encoded
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .vortex_expect("decode float widen");
        let actual = decoded.as_slice::<f32>();
        valid_bits.for_each_set_index(|i| {
            assert_eq!(
                actual[i].to_bits(),
                values[i].to_bits(),
                "f32 bit mismatch at row {i}"
            );
        });
        (input, encoded)
    } else {
        // Pick a whole-array mode so f16-only, f32-only, and mixed/arbitrary f64 arrays are all
        // exercised, while still allowing arbitrary f64 bits and edge values.
        let mode = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            let v = match mode {
                0 => tc.draw(gs::sampled_from(&f16_edges)).to_f64(),
                1 => {
                    if tc.draw(gs::booleans()) {
                        f64::from(tc.draw(gs::sampled_from(&f32_edges)))
                    } else {
                        f64::from(f32::from_bits(tc.draw(gs::integers::<u32>())))
                    }
                }
                2 => {
                    if tc.draw(gs::booleans()) {
                        f64::from(tc.draw(gs::sampled_from(&f32_edges)))
                    } else {
                        f64::from_bits(tc.draw(gs::integers::<u64>()))
                    }
                }
                _ => f64::from_bits(tc.draw(gs::integers::<u64>())),
            };
            values.push(v);
        }

        let input = PrimitiveArray::new(Buffer::from(values.clone()), validity);
        let encoded =
            WidenArray::encode_float(input.clone(), &mut ctx).vortex_expect("encode_float");

        let mut all_fit_f16 = true;
        let mut all_fit_f32 = true;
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
        valid_bits.for_each_set_index(|i| {
            assert_eq!(
                actual[i].to_bits(),
                values[i].to_bits(),
                "f64 bit mismatch at row {i}"
            );
        });
        (input, encoded)
    };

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
}

#[test]
fn test_encode_float_selection_and_rejection() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // `narrow_float_values` rejects lossy and non-canonical NaN inputs.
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

    // `encode_float` keeps f64 unchanged on lossy values, non-canonical qNaN, -NaN, and sNaN.
    for values in [
        vec![0.0_f64, 0.1_f64, 1.0_f64],
        vec![1.0_f64, 1e100_f64],
        vec![1.0_f64, 1e-100_f64],
        vec![f64::MAX],
        vec![1.0_f64, f64::from_bits(0x7ff8_0000_0000_0001)],
        vec![1.0_f64, -f64::NAN],
        vec![1.0_f64, f64::from_bits(0x7ff0_0000_0000_0001)],
        vec![1.0_f64, f64::from_bits(0x7ff0_0000_2000_0000)],
    ] {
        let input = PrimitiveArray::from_iter(values);
        let encoded = WidenArray::encode_float(input.clone(), &mut ctx)?;
        assert_eq!(stored_ptype(&encoded), PType::F64);
        assert!(!encoded.is::<Widen>());
        assert_arrays_eq!(encoded, input, &mut ctx);
    }

    // Target selection across f32, f16, empty, all-null, and null-payload zeroing.
    let selection_cases = [
        (
            PrimitiveArray::from_iter(
                f16_edge_values()
                    .into_iter()
                    .map(f16::to_f32)
                    .collect::<Vec<_>>(),
            ),
            PType::F16,
        ),
        (PrimitiveArray::from_iter([0.1_f32, 1.0_f32]), PType::F32),
        (
            PrimitiveArray::from_iter([1.0_f32, f32::from_bits(0x7fc0_0001)]),
            PType::F32,
        ),
        (PrimitiveArray::from_iter([1.0_f32, -f32::NAN]), PType::F32),
        (
            PrimitiveArray::from_iter([1.0_f32, f32::from_bits(0x7f80_2000)]),
            PType::F32,
        ),
        (
            PrimitiveArray::from_iter([f16::ONE, f16::NEG_ZERO]),
            PType::F16,
        ),
        (
            PrimitiveArray::empty::<f64>(Nullability::NonNullable),
            PType::F16,
        ),
        (
            PrimitiveArray::empty::<f32>(Nullability::Nullable),
            PType::F16,
        ),
        (
            PrimitiveArray::new(
                buffer![0.1_f64, f64::from_bits(0x7ff0_0000_0000_0001)],
                Validity::AllInvalid,
            ),
            PType::F16,
        ),
        (
            PrimitiveArray::new(
                buffer![0.1_f64, 1.5_f64, f64::from_bits(0x7ff0_0000_0000_0001)],
                Validity::from_iter([false, true, false]),
            ),
            PType::F16,
        ),
    ];
    for (input, expected_stored) in selection_cases {
        let encoded = WidenArray::encode_float(input.clone(), &mut ctx)?;
        assert_eq!(stored_ptype(&encoded), expected_stored);
        assert_eq!(encoded.dtype(), input.dtype());
        assert_arrays_eq!(encoded, input, &mut ctx);

        // Null slots in a narrowed child are zeroed so signaling NaNs cannot leak into the child.
        if let Some(w) = encoded.as_opt::<Widen>()
            && w.values().dtype().as_ptype() == PType::F16
            && input.len() == 3
        {
            let child = w.values().as_::<Primitive>();
            assert_eq!(child.as_slice::<f16>()[0].to_bits(), 0);
            assert_eq!(child.as_slice::<f16>()[2].to_bits(), 0);
        }
    }

    let error = WidenArray::encode_float(PrimitiveArray::from_iter([1i32, 2, 3]), &mut ctx)
        .expect_err("encode_float must reject integers");
    assert!(error.to_string().contains("floating-point"), "{error}");

    Ok(())
}

#[test]
fn test_float_execute_encoded_dict_child() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let codes = buffer![2u8, 0, 1, 2].into_array();
    let values = DictArray::try_new(
        codes.clone(),
        buffer![-0.0_f32, 0.0_f32, 1.5_f32].into_array(),
    )?;
    let array = WidenArray::try_new(values.into_array(), PType::F64.into())?;

    let step = array
        .clone()
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?
        .optimize_ctx(&SESSION)?;
    assert!(step.is::<Dict>());
    assert!(ArrayRef::ptr_eq(step.as_::<Dict>().codes(), &codes));
    assert_eq!(step.dtype(), &DType::from(PType::F64));
    assert_arrays_eq!(
        array,
        PrimitiveArray::from_iter([1.5_f64, -0.0, 0.0, 1.5]),
        &mut ctx
    );

    Ok(())
}

#[test]
fn test_float_compare_constants_and_widens() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // f32 -> f64 constant pushdown vs decline across exact, in-between, and NaN constants.
    let f32_widen = widen(
        PrimitiveArray::from_option_iter(
            f32_edge_values()
                .into_iter()
                .enumerate()
                .map(|(i, v)| (i % 4 != 1).then_some(v)),
        ),
        PType::F64,
    );
    let f32_widen_arr = f32_widen.clone().into_array();
    for (constant, pushes_down) in [
        (-0.0_f64, true),
        (0.0_f64, true),
        (f64::from(f32::from_bits(1)), true),
        (f64::INFINITY, true),
        (0.1_f64, false),
        (f64::from(f32::MAX).next_up(), false),
        (1e-100_f64, false),
        (f64::NAN, false),
        (-f64::NAN, false),
        (f64::from_bits(0x7ff0_0000_0000_0001), false),
    ] {
        let rhs = ConstantArray::new(constant, f32_widen.len()).into_array();
        let pushed = Widen::compare(f32_widen.as_view(), &rhs, CompareOperator::Lt, &mut ctx)?;
        assert_eq!(pushed.is_some(), pushes_down);
        for op in ALL_COMPARE_OPERATORS {
            assert_float_compare_matches_canonical(&f32_widen_arr, &rhs, op, &mut ctx)?;
        }
    }

    // f16 -> f64 and f16 -> f32 constants across all CompareModes.
    let f16_to_f64 = widen(Buffer::from(f16_edge_values()), PType::F64).into_array();
    for c in [
        f64::NEG_INFINITY,
        -1e10_f64,
        f16::MIN.to_f64().next_down(),
        f16::MIN.to_f64(),
        f16::MIN.to_f64().next_up(),
        -0.1_f64,
        -1e-10_f64,
        -0.0_f64,
        0.0_f64,
        1e-10_f64,
        0.1_f64,
        f16::MAX.to_f64().next_down(),
        f16::MAX.to_f64(),
        f16::MAX.to_f64().next_up(),
        1e10_f64,
        f64::INFINITY,
        f64::NAN,
        -f64::NAN,
    ] {
        let rhs = ConstantArray::new(c, f16_to_f64.len()).into_array();
        for op in ALL_COMPARE_OPERATORS {
            assert_float_compare_matches_canonical(&f16_to_f64, &rhs, op, &mut ctx)?;
        }
    }

    let f16_to_f32 = widen(Buffer::from(f16_edge_values()), PType::F32).into_array();
    for c in [
        f32::NEG_INFINITY,
        -1e10_f32,
        f16::MIN.to_f32(),
        -0.1_f32,
        -1e-10_f32,
        -0.0_f32,
        0.0_f32,
        1e-10_f32,
        0.1_f32,
        f16::MAX.to_f32(),
        1e10_f32,
        f32::INFINITY,
        f32::NAN,
        -f32::NAN,
    ] {
        let rhs = ConstantArray::new(c, f16_to_f32.len()).into_array();
        for op in ALL_COMPARE_OPERATORS {
            assert_float_compare_matches_canonical(&f16_to_f32, &rhs, op, &mut ctx)?;
        }
    }

    // Comparing two float Widens (f16 -> f64 vs f32 -> f64) across all CompareModes.
    let lhs = widen(
        PrimitiveArray::from_option_iter([
            Some(-f16::NAN),
            Some(f16::NEG_INFINITY),
            Some(f16::NEG_ZERO),
            Some(f16::ZERO),
            Some(f16::ONE),
            None,
            Some(f16::INFINITY),
            Some(f16::NAN),
        ]),
        PType::F64,
    )
    .into_array();
    let rhs = widen(
        PrimitiveArray::from_option_iter([
            Some(f32::NAN),
            Some(f32::NEG_INFINITY),
            Some(0.0_f32),
            Some(-0.0_f32),
            Some(1.0_f32),
            Some(2.0_f32),
            None,
            Some(f32::NAN),
        ]),
        PType::F64,
    )
    .into_array();
    assert_eq!(
        ptype_holding_both_values(lhs.as_::<Widen>(), rhs.as_::<Widen>()),
        Some(PType::F32)
    );
    for op in ALL_COMPARE_OPERATORS {
        assert_float_compare_matches_canonical(&lhs, &rhs, op, &mut ctx)?;
    }

    Ok(())
}

#[test]
fn test_float_cast_and_fill_null() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let f16_to_f64 = widen(
        PrimitiveArray::from_option_iter([
            Some(f16::from_f32(-2.0)),
            None,
            Some(f16::from_f32(3.0)),
        ]),
        PType::F64,
    )
    .into_array();

    // Strictly wider float keeps Widen.
    let to_f32 = f16_to_f64
        .cast(DType::Primitive(PType::F32, Nullability::Nullable))?
        .optimize_ctx(&SESSION)?;
    assert_eq!(stored_ptype(&to_f32), PType::F16);
    assert_arrays_eq!(
        to_f32,
        canonical(&f16_to_f64, &mut ctx)?
            .cast(DType::Primitive(PType::F32, Nullability::Nullable))?,
        &mut ctx
    );

    // Same width as child unwraps Widen.
    let to_f16 = f16_to_f64
        .cast(DType::Primitive(PType::F16, Nullability::Nullable))?
        .optimize_ctx(&SESSION)?;
    assert!(!to_f16.is::<Widen>());
    assert_arrays_eq!(
        to_f16,
        canonical(&f16_to_f64, &mut ctx)?
            .cast(DType::Primitive(PType::F16, Nullability::Nullable))?,
        &mut ctx
    );

    // Float-to-int cast delegates to child and matches canonical.
    let to_i32 = f16_to_f64
        .cast(DType::Primitive(PType::I32, Nullability::Nullable))?
        .optimize_ctx(&SESSION)?;
    assert_arrays_eq!(
        to_i32,
        canonical(&f16_to_f64, &mut ctx)?
            .cast(DType::Primitive(PType::I32, Nullability::Nullable))?,
        &mut ctx
    );

    // Float Widen (F32 -> F64) narrowed to F16 matches canonical f64 -> f16 rounding.
    let f32_to_f64 = widen(
        buffer![0.1_f32, -0.0_f32, 100_000.0_f32, f32::NAN],
        PType::F64,
    )
    .into_array();
    let to_f16 = f32_to_f64.cast(PType::F16.into())?;
    let expected = canonical(&f32_to_f64, &mut ctx)?.cast(PType::F16.into())?;
    assert_arrays_eq!(to_f16, expected, &mut ctx);

    // Out-of-range float-to-int and float-to-decimal fail just like canonical.
    let big = widen(buffer![1e20_f32], PType::F64).into_array();
    assert!(
        big.cast(PType::I32.into())?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );
    let dec = DType::Decimal(DecimalDType::new(18, 2), Nullability::NonNullable);
    assert!(
        f32_to_f64
            .cast(dec)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    // `fill_null` selects the narrowest float type holding both child values and fill scalar.
    let array = widen(
        PrimitiveArray::from_option_iter([Some(f16::from_f32(-1.5)), None, Some(f16::ONE)]),
        PType::F64,
    )
    .into_array();
    let null_scalar = Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable));
    assert_eq!(
        ptype_holding_values_and_scalar(array.as_::<Widen>(), &null_scalar),
        Some(PType::F16)
    );
    for (fill_value, expected_stored) in [
        (
            Scalar::primitive(0.5_f64, Nullability::NonNullable),
            PType::F16,
        ),
        (
            Scalar::primitive(-0.0_f64, Nullability::NonNullable),
            PType::F16,
        ),
        (
            Scalar::primitive(f64::INFINITY, Nullability::NonNullable),
            PType::F16,
        ),
        (
            Scalar::primitive(f64::NAN, Nullability::NonNullable),
            PType::F16,
        ),
        (
            Scalar::primitive(100_000.0_f64, Nullability::NonNullable),
            PType::F32,
        ),
        (
            Scalar::primitive(0.1_f64, Nullability::NonNullable),
            PType::F64,
        ),
        (
            Scalar::primitive(
                f64::from_bits(0x7ff0_0000_0000_0001),
                Nullability::NonNullable,
            ),
            PType::F64,
        ),
    ] {
        assert_eq!(
            ptype_holding_values_and_scalar(array.as_::<Widen>(), &fill_value),
            Some(expected_stored)
        );
        let filled = array
            .clone()
            .fill_null(fill_value.clone())?
            .optimize_ctx(&SESSION)?;
        assert_eq!(stored_ptype(&filled), expected_stored);
        let expected = canonical(&array, &mut ctx)?.fill_null(fill_value)?;
        assert_arrays_eq!(filled, expected, &mut ctx);
    }

    Ok(())
}

#[test]
fn test_float_numeric_declines_and_preserves_f64_precision() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // 16_777_216.0 + 1.0 loses precision in f32 (rounds to 16_777_216.0), and 1e20 * 1e20 overflows
    // f32 to +inf, while both are exact/finite in f64.
    let lhs = widen(buffer![16_777_216.0_f32, 1e20_f32], PType::F64).into_array();
    let rhs = widen(buffer![1.0_f32, 1e20_f32], PType::F64).into_array();

    for op in [
        NumericOperator::Add,
        NumericOperator::Sub,
        NumericOperator::Mul,
        NumericOperator::Div,
    ] {
        let actual = lhs.numeric(rhs.clone(), op)?;
        let expected = canonical(&lhs, &mut ctx)?.numeric(canonical(&rhs, &mut ctx)?, op)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    // Double-check the exact f64 result values didn't suffer f32 rounding/overflow.
    let sum = lhs
        .numeric(rhs.clone(), NumericOperator::Add)?
        .execute::<PrimitiveArray>(&mut ctx)?;
    assert_eq!(sum.as_slice::<f64>()[0], 16_777_217.0_f64);
    let prod = lhs
        .numeric(rhs, NumericOperator::Mul)?
        .execute::<PrimitiveArray>(&mut ctx)?;
    assert!(prod.as_slice::<f64>()[1].is_finite());

    Ok(())
}

#[test]
fn test_float_aggregates_match_canonical_and_sum_declines() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let skip_nans = NumericalAggregateOpts::default();
    let include_nans = NumericalAggregateOpts { skip_nans: false };

    let aggregates = [
        (MinMax.bind(skip_nans), true),
        (MinMax.bind(include_nans), true),
        (Min.bind(skip_nans), true),
        (Min.bind(include_nans), true),
        (Max.bind(skip_nans), true),
        (Max.bind(include_nans), true),
        (IsConstant.bind(EmptyOptions), true),
        (IsSorted.bind(IsSortedOptions { strict: false }), true),
        (IsSorted.bind(IsSortedOptions { strict: true }), true),
        (Sum.bind(skip_nans), false),
        (Sum.bind(include_nans), false),
        (SumV2.bind(skip_nans), false),
    ];

    let fixtures = [
        widen(Buffer::from(f32_edge_values()), PType::F64).into_array(),
        widen(buffer![-0.0_f32, 0.0_f32], PType::F64).into_array(),
        widen(buffer![-0.0_f32, -0.0_f32], PType::F64).into_array(),
        widen(buffer![0.0_f32, -0.0_f32], PType::F64).into_array(),
        widen(buffer![f32::NAN, f32::NAN], PType::F64).into_array(),
        widen(
            buffer![
                16_777_216.0_f32,
                1.0_f32,
                1.0_f32,
                1e38_f32,
                1e38_f32,
                1e38_f32,
                1e38_f32
            ],
            PType::F64,
        )
        .into_array(),
        widen(
            PrimitiveArray::from_option_iter([
                None,
                Some(f16::NEG_ZERO),
                Some(f16::ZERO),
                Some(f16::ONE),
            ]),
            PType::F64,
        )
        .into_array(),
        widen(
            PrimitiveArray::new(buffer![1.0_f32, 2.0_f32], Validity::AllInvalid),
            PType::F64,
        )
        .into_array(),
        widen(
            PrimitiveArray::empty::<f16>(Nullability::NonNullable),
            PType::F32,
        )
        .into_array(),
    ];

    for fixture in fixtures {
        let canonical_fixture = canonical(&fixture, &mut ctx)?;
        for (aggregate_fn, expected_served) in &aggregates {
            let kernel_result = WidenArrayAggregate.aggregate(aggregate_fn, &fixture, &mut ctx)?;
            assert_eq!(
                kernel_result.is_some(),
                *expected_served,
                "unexpected kernel coverage for {aggregate_fn} on {}",
                fixture.dtype()
            );

            let mut actual_acc = aggregate_fn.accumulator(fixture.dtype())?;
            actual_acc.accumulate(&fixture, &mut ctx)?;
            let actual = actual_acc.finish()?;

            let mut expected_acc = aggregate_fn.accumulator(canonical_fixture.dtype())?;
            expected_acc.accumulate(&canonical_fixture, &mut ctx)?;
            let expected = expected_acc.finish()?;

            assert_eq!(actual, expected, "mismatch for {aggregate_fn}");
        }
    }

    // Multi-chunk IsSorted merges partial structs across float Widen chunks cleanly.
    let chunk1 = widen(buffer![-0.0_f32, 0.0_f32], PType::F64).into_array();
    let chunk2 = widen(buffer![1.0_f32, 2.0_f32], PType::F64).into_array();
    let chunked = ChunkedArray::try_new(vec![chunk1, chunk2], PType::F64.into())?.into_array();
    let is_strict = IsSorted.bind(IsSortedOptions { strict: true });
    let mut acc = is_strict.accumulator(chunked.dtype())?;
    acc.accumulate(&chunked, &mut ctx)?;
    assert_eq!(acc.finish()?, Scalar::from(Some(true)));

    Ok(())
}
