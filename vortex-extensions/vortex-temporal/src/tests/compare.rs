// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::scalar_cmp;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::test_harness::ExpectedOutcome;
use vortex_array::test_harness::assert_execution_paths;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::TimestampOptions;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn execute_compare_test(lhs: ArrayRef, rhs: ArrayRef, op: CompareOperator) -> ArrayRef {
    lhs.compare(rhs, op, CompareMode::TOTAL_ORDER).unwrap()
}

#[test]
fn scalar_cmp_incompatible_extension_types_errors() {
    let ms_scalar = Scalar::extension::<Timestamp>(
        TimestampOptions {
            unit: TimeUnit::Milliseconds,
            tz: None,
        },
        Scalar::from(1_704_067_200_000i64),
    );
    let s_scalar = Scalar::extension::<Timestamp>(
        TimestampOptions {
            unit: TimeUnit::Seconds,
            tz: None,
        },
        Scalar::from(1_704_067_200i64),
    );

    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::Gt).is_err());
    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::Lt).is_err());
    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::Gte).is_err());
    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::Lte).is_err());
    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::Eq).is_err());
    assert!(scalar_cmp(&ms_scalar, &s_scalar, CompareOperator::NotEq).is_err());
}

#[test]
fn extension_timestamp_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased();
    let lhs = ExtensionArray::new(ext_dtype.clone(), buffer![1000i64, 2000, 3000].into_array())
        .into_array();
    let rhs =
        ExtensionArray::new(ext_dtype, buffer![1500i64, 2000, 2500].into_array()).into_array();

    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

    let result = execute_compare_test(lhs, rhs, CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true, false]), &mut ctx);
}

#[rstest]
#[case::storage(DType::Primitive(PType::I64, Nullability::Nullable))]
#[case::different_unit(DType::Extension(
    Timestamp::new(TimeUnit::Nanoseconds, Nullability::Nullable).erased()
))]
#[case::different_extension(DType::Extension(
    Time::new(TimeUnit::Microseconds, Nullability::Nullable).erased()
))]
#[case::different_time_zone(DType::Extension(
    Timestamp::new_with_tz(TimeUnit::Milliseconds, Some("UTC".into()), Nullability::Nullable).erased()
))]
fn test_extension_comparison_rejects_mismatched_dtypes_at_binding(
    #[case] rhs_dtype: DType,
    #[values(false, true)] swapped: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = ExtensionArray::new(
        Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
        buffer![1600i64, 1400].into_array(),
    )
    .into_array();
    let scalar = Scalar::try_new(rhs_dtype, Some(1500i64.into()))?;
    let rhs = ConstantArray::new(scalar, lhs.len()).into_array();
    let inputs = if swapped { [rhs, lhs] } else { [lhs, rhs] };

    assert_execution_paths(
        &inputs,
        |inputs| {
            let error = inputs[0]
                .compare(
                    inputs[1].clone(),
                    CompareOperator::Lt,
                    CompareMode::TOTAL_ORDER,
                )
                .expect_err("mismatched comparison dtypes must be rejected while binding");
            Err(error)
        },
        ExpectedOutcome::Error,
        &mut ctx,
    );

    Ok(())
}

#[rstest]
#[case::equal(CompareOperator::Eq, [Some(false), Some(true), Some(false), None])]
#[case::not_equal(CompareOperator::NotEq, [Some(true), Some(false), Some(true), None])]
#[case::less(CompareOperator::Lt, [Some(false), Some(false), Some(true), None])]
#[case::less_equal(CompareOperator::Lte, [Some(false), Some(true), Some(true), None])]
#[case::greater(CompareOperator::Gt, [Some(true), Some(false), Some(false), None])]
#[case::greater_equal(CompareOperator::Gte, [Some(true), Some(true), Some(false), None])]
fn test_extension_comparison_preserves_paths_and_nulls(
    #[case] operator: CompareOperator,
    #[case] expected: [Option<bool>; 4],
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
    let lhs = ExtensionArray::new(
        dtype,
        PrimitiveArray::from_option_iter([Some(1600i64), Some(1500), Some(1400), None])
            .into_array(),
    )
    .into_array();
    let rhs = ConstantArray::new(
        Scalar::extension::<Timestamp>(
            TimestampOptions {
                unit: TimeUnit::Milliseconds,
                tz: None,
            },
            Scalar::from(1500i64),
        ),
        lhs.len(),
    )
    .into_array();

    assert_execution_paths(
        &[lhs, rhs],
        |inputs| inputs[0].compare(inputs[1].clone(), operator, CompareMode::TOTAL_ORDER),
        ExpectedOutcome::Array(BoolArray::from_iter(expected).into_array()),
        &mut ctx,
    );

    Ok(())
}
