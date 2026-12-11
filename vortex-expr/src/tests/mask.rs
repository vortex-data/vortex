// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use rstest::rstest;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::bound;
use crate::cast;
use crate::lit;
use crate::mask;
use crate::root;

#[test]
fn test_simplify() {
    let input_expr = lit(42u32);
    let true_mask_expr = lit(true);
    let false_mask_expr = lit(false);

    let mask_true_expr = mask(input_expr.clone(), true_mask_expr);
    let simplified_true = mask_true_expr
        .bind(&DType::Null)
        .and_then(|expr| expr.optimize())
        .vortex_expect("Simplification");
    assert_eq!(
        &simplified_true,
        &bound::lit(Scalar::primitive(42u32, Nullable))
    );

    let mask_false_expr = mask(input_expr, false_mask_expr);
    let simplified_false = mask_false_expr
        .bind(&DType::Null)
        .and_then(|expr| expr.optimize())
        .vortex_expect("Simplification");
    let expected_null_expr = bound::lit(Scalar::null(DType::Primitive(PType::U32, Nullable)));
    assert_eq!(&simplified_false, &expected_null_expr);
}

/// `mask(x, true)` returns `x` as nullable, so simplifying it away must keep that dtype.
#[rstest]
#[case::non_nullable_primitive(DType::Primitive(PType::I64, NonNullable))]
#[case::non_nullable_list(DType::List(
    Arc::new(DType::Primitive(PType::I64, Nullable)),
    NonNullable
))]
#[case::nullable_list(DType::List(Arc::new(DType::Primitive(PType::I64, Nullable)), Nullable))]
fn true_mask_keeps_nullable_dtype(#[case] scope: DType) -> VortexResult<()> {
    let expr = mask(root(), lit(true)).bind(&scope)?;
    assert_eq!(expr.dtype(), &scope.as_nullable());

    let optimized = expr.optimize_recursive()?;
    assert_eq!(optimized.dtype(), &scope.as_nullable());

    let expected = if scope.is_nullable() {
        root()
    } else {
        cast(root(), scope.as_nullable())
    };
    assert_eq!(optimized, expected.bind(&scope)?, "got {optimized}");
    Ok(())
}
