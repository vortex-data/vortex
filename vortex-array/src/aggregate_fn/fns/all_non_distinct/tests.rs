// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::AllNonDistinct;
use super::AllNonDistinctPartial;
use super::all_non_distinct;
use super::variant_scalars_equal;
use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::aggregate_fn::Accumulator;
use crate::aggregate_fn::AggregateFnVTableExt;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::EmptyOptions;
use crate::arrays::BoolArray;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListViewArray;
use crate::arrays::NullArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::VariantArray;
use crate::arrays::WidenArray;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldNames;
use crate::dtype::MapDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::StructFields;
use crate::dtype::extension::ForeignExtDType;
use crate::scalar::Scalar;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Baseline oracle: compare two arrays element-wise using `execute_scalar`.
/// Returns true iff every position has the same scalar (null == null is true).
fn scalar_baseline(a: &ArrayRef, b: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        let sa = a.execute_scalar(i, ctx)?;
        let sb = b.execute_scalar(i, ctx)?;
        if sa != sb {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Assert that `all_non_distinct` agrees with the scalar baseline.
fn assert_matches_baseline(a: &ArrayRef, b: &ArrayRef) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let expected = scalar_baseline(a, b, &mut ctx)?;
    let actual = all_non_distinct(a, b, &mut ctx)?;
    assert_eq!(
        actual, expected,
        "all_non_distinct disagrees with scalar baseline for arrays:\n  a: {:?}\n  b: {:?}",
        a, b
    );
    Ok(())
}

// ─── Null arrays ─────────────────────────────────────────────────────────────

#[test]
fn null_arrays_identical() -> VortexResult<()> {
    let a = NullArray::new(3).into_array();
    let b = NullArray::new(3).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn null_arrays_empty() -> VortexResult<()> {
    let a = NullArray::new(0).into_array();
    let b = NullArray::new(0).into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Bool ────────────────────────────────────────────────────────────────────

#[rstest]
#[case::identical(&[true, false, true], &[true, false, true], true)]
#[case::different(&[true, false, true], &[true, true, true], false)]
#[case::empty(&[], &[], true)]
#[case::single_true(&[true], &[true], true)]
#[case::single_false(&[false], &[false], true)]
#[case::single_mismatch(&[true], &[false], false)]
#[case::all_true(&[true, true, true], &[true, true, true], true)]
#[case::all_false(&[false, false, false], &[false, false, false], true)]
fn bool_non_nullable(
    #[case] a: &[bool],
    #[case] b: &[bool],
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = BoolArray::from_iter(a.iter().copied()).into_array();
    let b = BoolArray::from_iter(b.iter().copied()).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

#[rstest]
#[case::same_nulls(
    &[Some(true), None, Some(false)],
    &[Some(true), None, Some(false)],
    true
)]
#[case::different_under_null(
    &[Some(true), None, Some(false)],
    &[Some(true), None, Some(true)],
    false
)]
#[case::null_vs_value(
    &[Some(true), None],
    &[Some(true), Some(false)],
    false
)]
#[case::all_null(
    &[None, None, None],
    &[None, None, None],
    true
)]
fn bool_nullable(
    #[case] a: &[Option<bool>],
    #[case] b: &[Option<bool>],
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = BoolArray::from_iter(a.iter().copied()).into_array();
    let b = BoolArray::from_iter(b.iter().copied()).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

// ─── Primitive (multiple ptypes) ─────────────────────────────────────────────

#[rstest]
#[case::i32_identical(vec![1i32, 2, 3], vec![1i32, 2, 3], true)]
#[case::i32_different(vec![1i32, 2, 3], vec![1i32, 2, 4], false)]
#[case::i32_empty(vec![], vec![], true)]
#[case::i32_single(vec![42i32], vec![42i32], true)]
fn primitive_i32(
    #[case] a: Vec<i32>,
    #[case] b: Vec<i32>,
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = PrimitiveArray::from_iter(a).into_array();
    let b = PrimitiveArray::from_iter(b).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

#[test]
fn primitive_f64() -> VortexResult<()> {
    let a = buffer![1.0f64, 2.5, 3.0].into_array();
    let b = buffer![1.0f64, 2.5, 3.0].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn primitive_f64_different() -> VortexResult<()> {
    let a = buffer![1.0f64, 2.5, 3.0].into_array();
    let b = buffer![1.0f64, 2.5, 3.1].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn primitive_u8() -> VortexResult<()> {
    let a = buffer![0u8, 128, 255].into_array();
    let b = buffer![0u8, 128, 255].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn primitive_i64() -> VortexResult<()> {
    let a = buffer![i64::MIN, 0i64, i64::MAX].into_array();
    let b = buffer![i64::MIN, 0i64, i64::MAX].into_array();
    assert_matches_baseline(&a, &b)
}

#[rstest]
#[case::same_nulls(
    &[Some(1i32), None, Some(3)],
    &[Some(1i32), None, Some(3)],
    true
)]
#[case::null_vs_value(
    &[Some(1i32), None, Some(3)],
    &[Some(1i32), Some(2), Some(3)],
    false
)]
#[case::different_values_under_valid(
    &[Some(1i32), None, Some(3)],
    &[Some(1i32), None, Some(99)],
    false
)]
#[case::all_null(
    &[None, None],
    &[None, None],
    true
)]
#[case::single_null(
    &[None],
    &[None],
    true
)]
fn primitive_nullable(
    #[case] a: &[Option<i32>],
    #[case] b: &[Option<i32>],
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = PrimitiveArray::from_option_iter(a.iter().copied()).into_array();
    let b = PrimitiveArray::from_option_iter(b.iter().copied()).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

// ─── VarBinView (strings / binary) ──────────────────────────────────────────

#[rstest]
#[case::identical(&["hello", "world"], &["hello", "world"], true)]
#[case::different(&["hello", "world"], &["hello", "earth"], false)]
#[case::empty_strings(&["", ""], &["", ""], true)]
#[case::single(&["abc"], &["abc"], true)]
#[case::long_strings(
    &["a]long string that exceeds inline"],
    &["a]long string that exceeds inline"],
    true
)]
#[case::long_strings_different(
    &["a long string that exceeds inline"],
    &["a long string that exceeds OOPS!"],
    false
)]
fn strings_non_nullable(
    #[case] a: &[&str],
    #[case] b: &[&str],
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = VarBinViewArray::from_iter_str(a.iter().copied()).into_array();
    let b = VarBinViewArray::from_iter_str(b.iter().copied()).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

#[rstest]
#[case::same_nulls(
    &[Some("hi"), None, Some("lo")],
    &[Some("hi"), None, Some("lo")],
    true
)]
#[case::null_vs_value(
    &[Some("hi"), None],
    &[Some("hi"), Some("lo")],
    false
)]
fn strings_nullable(
    #[case] a: &[Option<&str>],
    #[case] b: &[Option<&str>],
    #[case] expected: bool,
) -> VortexResult<()> {
    let a = VarBinViewArray::from_iter_nullable_str(a.iter().copied()).into_array();
    let b = VarBinViewArray::from_iter_nullable_str(b.iter().copied()).into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(all_non_distinct(&a, &b, &mut ctx)?, expected);
    assert_matches_baseline(&a, &b)
}

// ─── Decimal ─────────────────────────────────────────────────────────────────

#[test]
fn decimal_identical() -> VortexResult<()> {
    let dtype = DecimalDType::new(5, 2);
    let a = DecimalArray::from_iter([100i32, 200, 300], dtype).into_array();
    let b = DecimalArray::from_iter([100i32, 200, 300], dtype).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn decimal_different() -> VortexResult<()> {
    let dtype = DecimalDType::new(5, 2);
    let a = DecimalArray::from_iter([100i32, 200, 300], dtype).into_array();
    let b = DecimalArray::from_iter([100i32, 200, 999], dtype).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn decimal_widened_child() -> VortexResult<()> {
    let dtype = DecimalDType::new(3, 0);
    let canonical = DecimalArray::from_iter([1i16, 2, 3], dtype).into_array();
    let narrow = DecimalArray::from_iter([1i8, 2, 3], DecimalDType::new(2, 0));
    let widened = WidenArray::try_new(narrow.into_array(), canonical.dtype().clone())?.into_array();
    assert_matches_baseline(&canonical, &widened)
}

#[rstest]
fn decimal_canonical_widths(#[values(2, 4, 9, 18, 38, 76)] precision: u8) -> VortexResult<()> {
    let dtype = DecimalDType::new(precision, 0);
    let a = DecimalArray::from_iter([1i8, 2, 3], dtype).into_array();
    let equal = DecimalArray::from_iter([1i8, 2, 3], dtype).into_array();
    let b = DecimalArray::from_iter([1i8, 2, -3], dtype).into_array();

    assert_matches_baseline(&a, &equal)?;
    assert_matches_baseline(&a, &b)
}

#[test]
fn decimal_nullable() -> VortexResult<()> {
    let dtype = DecimalDType::new(5, 2);
    let validity = Validity::from_iter([true, false, true]);
    let mut ctx = SESSION.create_execution_ctx();
    let a = DecimalArray::new(buffer![100i32, 200, 300], dtype, validity.clone(), &mut ctx)
        .into_array();
    let b = DecimalArray::new(buffer![100i32, 999, 300], dtype, validity, &mut ctx).into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Struct ──────────────────────────────────────────────────────────────────

#[test]
fn struct_identical() -> VortexResult<()> {
    let a = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 2].into_array(),
            buffer![10i32, 20].into_array(),
        ],
        2,
        Validity::NonNullable,
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 2].into_array(),
            buffer![10i32, 20].into_array(),
        ],
        2,
        Validity::NonNullable,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn struct_different() -> VortexResult<()> {
    let a = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 2].into_array(),
            buffer![10i32, 20].into_array(),
        ],
        2,
        Validity::NonNullable,
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 2].into_array(),
            buffer![10i32, 99].into_array(),
        ],
        2,
        Validity::NonNullable,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn struct_nullable_ignores_garbage_under_nulls() -> VortexResult<()> {
    let validity = Validity::from_iter([true, false]);
    let a = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 2].into_array(),
            buffer![10i32, 20].into_array(),
        ],
        2,
        validity.clone(),
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["x", "y"]),
        vec![
            buffer![1i32, 99].into_array(),
            buffer![10i32, 999].into_array(),
        ],
        2,
        validity,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn struct_nested_nullable_fields() -> VortexResult<()> {
    let a = StructArray::try_new(
        FieldNames::from(["x"]),
        vec![PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array()],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["x"]),
        vec![PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array()],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

// ─── List ────────────────────────────────────────────────────────────────────

#[test]
fn single_view_compares_only_its_elements() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = buffer![9i32, 1, 2, 1, 2, 8].into_array();
    let mut view = |offset: u32, size: u32| {
        ListViewArray::try_new(
            elements.clone(),
            buffer![offset].into_array(),
            buffer![size].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )
        .map(IntoArray::into_array)
    };
    let lhs = view(1, 2)?;
    let equal = view(3, 2)?;
    let shorter = view(3, 1)?;
    let different = view(4, 2)?;
    assert!(all_non_distinct(&lhs, &equal, &mut ctx)?);
    assert!(!all_non_distinct(&lhs, &shorter, &mut ctx)?);
    assert!(!all_non_distinct(&lhs, &different, &mut ctx)?);
    Ok(())
}

#[test]
fn list_identical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = buffer![1i32, 2, 3, 4].into_array();
    let a = ListViewArray::try_new(
        elements.clone(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let b = ListViewArray::try_new(
        elements,
        buffer![0u32, 2].into_array(),
        buffer![2u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn list_different_elements() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let a = ListViewArray::try_new(
        buffer![1i32, 2, 3, 4].into_array(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let b = ListViewArray::try_new(
        buffer![1i32, 2, 3, 99].into_array(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn list_different_lengths() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let a = ListViewArray::try_new(
        buffer![1i32, 2, 3].into_array(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 1].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let b = ListViewArray::try_new(
        buffer![1i32, 2, 3].into_array(),
        buffer![0u32, 2].into_array(),
        buffer![2u32, 1].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)?;
    let mut ctx = SESSION.create_execution_ctx();
    assert!(all_non_distinct(&a, &b, &mut ctx)?);
    let different = ListViewArray::try_new(
        buffer![1i32, 2, 3].into_array(),
        buffer![0u32, 1].into_array(),
        buffer![1u32, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &different)?;
    assert!(!all_non_distinct(&a, &different, &mut ctx)?);
    Ok(())
}

#[test]
fn list_nullable_ignores_garbage() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validity = Validity::from_iter([true, false]);
    let a = ListViewArray::try_new(
        buffer![1i32, 2, 3, 4].into_array(),
        buffer![0u8, 2].into_array(),
        buffer![2u8, 2].into_array(),
        validity.clone(),
        &mut ctx,
    )?
    .into_array();
    let b = ListViewArray::try_new(
        buffer![1i32, 2, 9, 8].into_array(),
        buffer![0u8, 2].into_array(),
        buffer![2u8, 2].into_array(),
        validity,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn list_different_offset_dtypes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = buffer![1i32, 2, 3, 4].into_array();
    let a = ListViewArray::try_new(
        elements.clone(),
        buffer![0u8, 2].into_array(),
        buffer![2u8, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let b = ListViewArray::try_new(
        elements,
        buffer![0i16, 2].into_array(),
        buffer![2i16, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

// ─── FixedSizeList ───────────────────────────────────────────────────────────

#[test]
fn fixed_size_lists_of_nulls_require_matching_validity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lists = |validity| {
        FixedSizeListArray::try_new(NullArray::new(200_000).into_array(), 100_000, validity, 2)
            .map(IntoArray::into_array)
    };
    let lhs = lists(Validity::AllValid)?;
    assert!(all_non_distinct(
        &lhs,
        &lists(Validity::AllValid)?,
        &mut ctx
    )?);
    let rhs = lists(Validity::from_iter([true, false]))?;
    assert!(!all_non_distinct(&lhs, &rhs, &mut ctx)?);
    Ok(())
}

#[test]
fn fixed_size_list_identical() -> VortexResult<()> {
    let a = FixedSizeListArray::try_new(
        buffer![1i32, 2, 3, 4].into_array(),
        2,
        Validity::NonNullable,
        2,
    )?
    .into_array();
    let b = FixedSizeListArray::try_new(
        buffer![1i32, 2, 3, 4].into_array(),
        2,
        Validity::NonNullable,
        2,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn fixed_size_list_different() -> VortexResult<()> {
    let a = FixedSizeListArray::try_new(
        buffer![1i32, 2, 3, 4].into_array(),
        2,
        Validity::NonNullable,
        2,
    )?
    .into_array();
    let b = FixedSizeListArray::try_new(
        buffer![1i32, 2, 3, 99].into_array(),
        2,
        Validity::NonNullable,
        2,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn fixed_size_list_nullable_ignores_garbage() -> VortexResult<()> {
    let validity = Validity::from_iter([true, false]);
    let a =
        FixedSizeListArray::try_new(buffer![1i32, 2, 3, 4].into_array(), 2, validity.clone(), 2)?
            .into_array();
    let b = FixedSizeListArray::try_new(buffer![1i32, 2, 9, 8].into_array(), 2, validity, 2)?
        .into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Chunked ─────────────────────────────────────────────────────────────────

#[test]
fn chunked_identical() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(
        vec![buffer![1i32, 2].into_array(), buffer![3i32, 4].into_array()],
        dtype.clone(),
    )?
    .into_array();
    let b = ChunkedArray::try_new(
        vec![buffer![1i32, 2].into_array(), buffer![3i32, 4].into_array()],
        dtype,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn chunked_different() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(
        vec![buffer![1i32, 2].into_array(), buffer![3i32, 4].into_array()],
        dtype.clone(),
    )?
    .into_array();
    let b = ChunkedArray::try_new(
        vec![
            buffer![1i32, 2].into_array(),
            buffer![3i32, 99].into_array(),
        ],
        dtype,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn chunked_different_chunk_boundaries() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(
        vec![buffer![1i32, 2, 3].into_array(), buffer![4i32].into_array()],
        dtype.clone(),
    )?
    .into_array();
    let b = ChunkedArray::try_new(
        vec![buffer![1i32].into_array(), buffer![2i32, 3, 4].into_array()],
        dtype,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn chunked_empty() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(vec![], dtype.clone())?.into_array();
    let b = ChunkedArray::try_new(vec![], dtype)?.into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn chunked_with_nullable() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let a = ChunkedArray::try_new(
        vec![
            PrimitiveArray::from_option_iter([Some(1i32), None]).into_array(),
            PrimitiveArray::from_option_iter([Some(3i32)]).into_array(),
        ],
        dtype.clone(),
    )?
    .into_array();
    let b = ChunkedArray::try_new(
        vec![
            PrimitiveArray::from_option_iter([Some(1i32), None]).into_array(),
            PrimitiveArray::from_option_iter([Some(3i32)]).into_array(),
        ],
        dtype,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Edge cases ──────────────────────────────────────────────────────────────

#[test]
fn single_element_different() -> VortexResult<()> {
    let a = buffer![42i32].into_array();
    let b = buffer![43i32].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn first_element_different() -> VortexResult<()> {
    let a = buffer![99i32, 2, 3, 4, 5].into_array();
    let b = buffer![1i32, 2, 3, 4, 5].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn last_element_different() -> VortexResult<()> {
    let a = buffer![1i32, 2, 3, 4, 5].into_array();
    let b = buffer![1i32, 2, 3, 4, 99].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn middle_element_different() -> VortexResult<()> {
    let a = buffer![1i32, 2, 3, 4, 5].into_array();
    let b = buffer![1i32, 2, 99, 4, 5].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn alternating_nulls_identical() -> VortexResult<()> {
    let a =
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None, Some(5)]).into_array();
    let b =
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None, Some(5)]).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn alternating_nulls_different_value() -> VortexResult<()> {
    let a =
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), None, Some(5)]).into_array();
    let b =
        PrimitiveArray::from_option_iter([Some(1i32), None, Some(99), None, Some(5)]).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn leading_nulls() -> VortexResult<()> {
    let a = PrimitiveArray::from_option_iter([None, None, Some(3i32)]).into_array();
    let b = PrimitiveArray::from_option_iter([None, None, Some(3i32)]).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn trailing_nulls() -> VortexResult<()> {
    let a = PrimitiveArray::from_option_iter([Some(1i32), None, None]).into_array();
    let b = PrimitiveArray::from_option_iter([Some(1i32), None, None]).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn large_array_identical() -> VortexResult<()> {
    let values: Vec<i32> = (0..1000).collect();
    let a = PrimitiveArray::from_iter(values.clone()).into_array();
    let b = PrimitiveArray::from_iter(values).into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn large_array_last_differs() -> VortexResult<()> {
    let mut values_a: Vec<i32> = (0..1000).collect();
    let mut values_b = values_a.clone();
    values_a[999] = 0;
    values_b[999] = 1;
    let a = PrimitiveArray::from_iter(values_a).into_array();
    let b = PrimitiveArray::from_iter(values_b).into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Cross-encoding (mixed non-canonical arrays) ────────────────────────────

#[test]
fn chunked_vs_primitive() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(
        vec![buffer![1i32, 2].into_array(), buffer![3i32, 4].into_array()],
        dtype,
    )?
    .into_array();
    let b = buffer![1i32, 2, 3, 4].into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn chunked_vs_primitive_different() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let a = ChunkedArray::try_new(
        vec![buffer![1i32, 2].into_array(), buffer![3i32, 4].into_array()],
        dtype,
    )?
    .into_array();
    let b = buffer![1i32, 2, 3, 99].into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Nested structs with nullable inner fields ──────────────────────────────

#[test]
fn struct_with_nullable_string_field() -> VortexResult<()> {
    let a = StructArray::try_new(
        FieldNames::from(["name", "age"]),
        vec![
            VarBinViewArray::from_iter_nullable_str([Some("alice"), None, Some("charlie")])
                .into_array(),
            PrimitiveArray::from_option_iter([Some(30i32), Some(25), None]).into_array(),
        ],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["name", "age"]),
        vec![
            VarBinViewArray::from_iter_nullable_str([Some("alice"), None, Some("charlie")])
                .into_array(),
            PrimitiveArray::from_option_iter([Some(30i32), Some(25), None]).into_array(),
        ],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

#[test]
fn struct_with_nullable_string_field_different() -> VortexResult<()> {
    let a = StructArray::try_new(
        FieldNames::from(["name"]),
        vec![
            VarBinViewArray::from_iter_nullable_str([Some("alice"), None, Some("charlie")])
                .into_array(),
        ],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    let b = StructArray::try_new(
        FieldNames::from(["name"]),
        vec![
            VarBinViewArray::from_iter_nullable_str([Some("alice"), None, Some("david")])
                .into_array(),
        ],
        3,
        Validity::NonNullable,
    )?
    .into_array();
    assert_matches_baseline(&a, &b)
}

// ─── Constant struct batches via Accumulator ─────────────────────────────────

#[test]
fn test_erased_accumulator_active_state_bytes() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let batch = StructArray::try_new(
        FieldNames::from(["lhs", "rhs"]),
        vec![
            PrimitiveArray::from_iter([1i32, 2]).into_array(),
            PrimitiveArray::from_iter([1i32, 3]).into_array(),
        ],
        2,
        Validity::NonNullable,
    )?
    .into_array();
    let mut acc = AllNonDistinct
        .bind(EmptyOptions)
        .accumulator(batch.dtype())?;
    assert_eq!(acc.estimated_state_bytes(), Some(0));

    acc.accumulate(&batch, &mut ctx)?;
    let active = Some(size_of::<AllNonDistinctPartial>());
    assert_eq!(acc.estimated_state_bytes(), active);
    let partial = acc.flush()?;
    assert_eq!(partial.as_bool().value(), Some(false));
    assert_eq!(acc.estimated_state_bytes(), Some(0));

    acc.combine_partials(&partial)?;
    assert_eq!(acc.estimated_state_bytes(), active);
    acc.reset();
    assert_eq!(acc.estimated_state_bytes(), Some(0));
    Ok(())
}

fn accumulate_all_non_distinct(batches: &[ArrayRef]) -> VortexResult<bool> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = batches[0].dtype().clone();
    let mut acc = Accumulator::try_new(AllNonDistinct, EmptyOptions, dtype)?;
    for batch in batches {
        acc.accumulate(batch, &mut ctx)?;
    }
    let result = acc.finish()?;
    Ok(result.as_bool().value().unwrap_or(false))
}

#[rstest]
#[case::equal(1, 1, 4, true)]
#[case::distinct(1, 2, 4, false)]
#[case::empty_distinct(1, 2, 0, true)]
fn constant_struct_non_nullable(
    #[case] lhs: i32,
    #[case] rhs: i32,
    #[case] len: usize,
    #[case] expected: bool,
) -> VortexResult<()> {
    let field_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let struct_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![field_dtype.clone(), field_dtype],
        ),
        Nullability::NonNullable,
    );
    let scalar = Scalar::struct_(struct_dtype, [Scalar::from(lhs), Scalar::from(rhs)]);
    let batch = ConstantArray::new(scalar, len).into_array();

    assert_eq!(accumulate_all_non_distinct(&[batch])?, expected);
    Ok(())
}

#[rstest]
#[case::both_null(None, None, true)]
#[case::lhs_null(None, Some(1), false)]
#[case::rhs_null(Some(1), None, false)]
#[case::both_equal(Some(1), Some(1), true)]
#[case::both_distinct(Some(1), Some(2), false)]
fn constant_struct_nullable_fields(
    #[case] lhs: Option<i32>,
    #[case] rhs: Option<i32>,
    #[case] expected: bool,
) -> VortexResult<()> {
    let field_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let struct_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![field_dtype.clone(), field_dtype],
        ),
        Nullability::NonNullable,
    );
    let to_scalar = |value: Option<i32>| match value {
        Some(v) => Scalar::primitive(v, Nullability::Nullable),
        None => Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
    };
    let scalar = Scalar::struct_(struct_dtype, [to_scalar(lhs), to_scalar(rhs)]);
    let batch = ConstantArray::new(scalar, 4).into_array();

    assert_eq!(accumulate_all_non_distinct(&[batch])?, expected);
    Ok(())
}

#[test]
fn constant_struct_outer_null_is_true() -> VortexResult<()> {
    let field_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let struct_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![field_dtype.clone(), field_dtype],
        ),
        Nullability::Nullable,
    );
    let batch = ConstantArray::new(Scalar::null(struct_dtype), 4).into_array();

    assert!(accumulate_all_non_distinct(&[batch])?);
    Ok(())
}

#[rstest]
#[case::nan(f64::NAN, f64::NAN, true)]
#[case::signed_zeros(-0.0, 0.0, false)]
fn constant_struct_float_bit_equality(
    #[case] lhs: f64,
    #[case] rhs: f64,
    #[case] expected: bool,
) -> VortexResult<()> {
    let field_dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let struct_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![field_dtype.clone(), field_dtype],
        ),
        Nullability::NonNullable,
    );
    let scalar = Scalar::struct_(struct_dtype, [Scalar::from(lhs), Scalar::from(rhs)]);
    let batch = ConstantArray::new(scalar, 3).into_array();

    assert_eq!(accumulate_all_non_distinct(&[batch])?, expected);
    Ok(())
}

#[test]
fn constant_struct_null_nested_struct_distinct_from_null_fields() -> VortexResult<()> {
    let inner_field_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let inner_dtype = DType::Struct(
        StructFields::new(FieldNames::from(["x"]), vec![inner_field_dtype.clone()]),
        Nullability::Nullable,
    );
    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![inner_dtype.clone(), inner_dtype.clone()],
        ),
        Nullability::NonNullable,
    );

    let null_struct = Scalar::null(inner_dtype.clone());
    let struct_of_null = Scalar::struct_(inner_dtype, [Scalar::null(inner_field_dtype)]);

    let distinct = ConstantArray::new(
        Scalar::struct_(
            pair_dtype.clone(),
            [null_struct.clone(), struct_of_null.clone()],
        ),
        3,
    )
    .into_array();
    let equal_nulls = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [null_struct.clone(), null_struct]),
        3,
    )
    .into_array();
    let equal_inner = ConstantArray::new(
        Scalar::struct_(pair_dtype, [struct_of_null.clone(), struct_of_null]),
        3,
    )
    .into_array();

    assert!(!accumulate_all_non_distinct(&[distinct])?);
    assert!(accumulate_all_non_distinct(&[equal_nulls])?);
    assert!(accumulate_all_non_distinct(&[equal_inner])?);
    Ok(())
}

#[rstest]
#[case::equal_with_null(vec![Some(1i32), None], vec![Some(1i32), None], true)]
#[case::distinct_null_vs_val(vec![Some(1i32), None], vec![Some(1i32), Some(2i32)], false)]
fn constant_struct_list_with_null_elements(
    #[case] lhs_elems: Vec<Option<i32>>,
    #[case] rhs_elems: Vec<Option<i32>>,
    #[case] expected: bool,
) -> VortexResult<()> {
    let elem_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let list_dtype = DType::list(elem_dtype.clone(), Nullability::NonNullable);
    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![list_dtype.clone(), list_dtype],
        ),
        Nullability::NonNullable,
    );
    let to_list = |elems: Vec<Option<i32>>| {
        let scalars: Vec<Scalar> = elems
            .into_iter()
            .map(|v| match v {
                Some(n) => Scalar::primitive(n, Nullability::Nullable),
                None => Scalar::null(elem_dtype.clone()),
            })
            .collect();
        Scalar::list(elem_dtype.clone(), scalars, Nullability::NonNullable)
    };
    let batch = ConstantArray::new(
        Scalar::struct_(pair_dtype, [to_list(lhs_elems), to_list(rhs_elems)]),
        3,
    )
    .into_array();

    assert_eq!(accumulate_all_non_distinct(&[batch])?, expected);
    Ok(())
}

#[test]
fn constant_struct_union_fields() -> VortexResult<()> {
    let variants = crate::dtype::UnionVariants::try_new(
        FieldNames::from(["int", "text"]),
        vec![
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Utf8(Nullability::NonNullable),
        ],
        vec![5, 9],
    )?;
    let union_dtype = DType::Union(variants.clone(), Nullability::NonNullable);
    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![union_dtype.clone(), union_dtype],
        ),
        Nullability::NonNullable,
    );

    let int_10 = Scalar::union(
        variants.clone(),
        5,
        Scalar::from(10i32),
        Nullability::NonNullable,
    )?;
    let int_30 = Scalar::union(
        variants.clone(),
        5,
        Scalar::from(30i32),
        Nullability::NonNullable,
    )?;
    let text_a = Scalar::union(variants, 9, Scalar::from("a"), Nullability::NonNullable)?;

    let equal = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [int_10.clone(), int_10.clone()]),
        3,
    )
    .into_array();
    let distinct_payload = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [int_10.clone(), int_30]),
        3,
    )
    .into_array();
    let distinct_tag =
        ConstantArray::new(Scalar::struct_(pair_dtype, [int_10, text_a]), 3).into_array();

    assert!(accumulate_all_non_distinct(&[equal])?);
    assert!(!accumulate_all_non_distinct(&[distinct_payload])?);
    assert!(!accumulate_all_non_distinct(&[distinct_tag])?);
    Ok(())
}

#[test]
fn union_shared_null_ignores_inactive_payload() -> VortexResult<()> {
    let variants = crate::dtype::UnionVariants::try_new(
        FieldNames::from(["int"]),
        vec![DType::Primitive(PType::I32, Nullability::NonNullable)],
        vec![0],
    )?;
    let null_type_ids =
        PrimitiveArray::new(buffer![0u8], Validity::from_iter([false])).into_array();
    let lhs = crate::arrays::UnionArray::try_new(
        null_type_ids.clone(),
        variants.clone(),
        vec![buffer![10i32].into_array()],
    )?
    .into_array();
    let rhs = crate::arrays::UnionArray::try_new(
        null_type_ids,
        variants,
        vec![buffer![20i32].into_array()],
    )?
    .into_array();
    let batch = StructArray::try_new(
        FieldNames::from(["lhs", "rhs"]),
        vec![lhs, rhs],
        1,
        Validity::NonNullable,
    )?
    .into_array();

    assert!(accumulate_all_non_distinct(&[batch])?);
    Ok(())
}

#[test]
fn constant_struct_multiple_batches_saturates() -> VortexResult<()> {
    let field_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let struct_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![field_dtype.clone(), field_dtype],
        ),
        Nullability::NonNullable,
    );
    let equal = ConstantArray::new(
        Scalar::struct_(
            struct_dtype.clone(),
            [Scalar::from(1i32), Scalar::from(1i32)],
        ),
        2,
    )
    .into_array();
    let distinct = ConstantArray::new(
        Scalar::struct_(struct_dtype, [Scalar::from(1i32), Scalar::from(2i32)]),
        2,
    )
    .into_array();

    assert!(!accumulate_all_non_distinct(&[
        equal.clone(),
        distinct,
        equal
    ])?);
    Ok(())
}

#[test]
fn test_variant_reordered_object_fields_match_across_canonical_and_constant() -> VortexResult<()> {
    let lhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["a", "b"]),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let rhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["b", "a"]),
            vec![
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );

    let lhs_scalar = Scalar::variant(Scalar::struct_(
        lhs_obj_dtype,
        [Scalar::from(1i32), Scalar::from("x")],
    ));
    let rhs_scalar_equal = Scalar::variant(Scalar::struct_(
        rhs_obj_dtype.clone(),
        [Scalar::from("x"), Scalar::from(1i32)],
    ));
    let rhs_scalar_distinct = Scalar::variant(Scalar::struct_(
        rhs_obj_dtype,
        [Scalar::from("y"), Scalar::from(1i32)],
    ));
    assert!(variant_scalars_equal(&lhs_scalar, &rhs_scalar_equal));
    assert!(!variant_scalars_equal(&lhs_scalar, &rhs_scalar_distinct));

    let lhs_variant =
        VariantArray::try_new(ConstantArray::new(lhs_scalar.clone(), 2).into_array(), None)?
            .into_array();
    let rhs_variant_equal = VariantArray::try_new(
        ConstantArray::new(rhs_scalar_equal.clone(), 2).into_array(),
        None,
    )?
    .into_array();
    let rhs_variant_distinct = VariantArray::try_new(
        ConstantArray::new(rhs_scalar_distinct.clone(), 2).into_array(),
        None,
    )?
    .into_array();

    let mut ctx = SESSION.create_execution_ctx();
    assert!(all_non_distinct(
        &lhs_variant,
        &rhs_variant_equal,
        &mut ctx
    )?);
    assert!(!all_non_distinct(
        &lhs_variant,
        &rhs_variant_distinct,
        &mut ctx
    )?);

    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![
                DType::Variant(Nullability::NonNullable),
                DType::Variant(Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let const_equal = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [lhs_scalar.clone(), rhs_scalar_equal]),
        3,
    )
    .into_array();
    let const_distinct = ConstantArray::new(
        Scalar::struct_(pair_dtype, [lhs_scalar, rhs_scalar_distinct]),
        3,
    )
    .into_array();

    assert!(accumulate_all_non_distinct(&[const_equal])?);
    assert!(!accumulate_all_non_distinct(&[const_distinct])?);
    Ok(())
}

#[test]
fn test_variant_map_reordered_object_fields_match_across_canonical_and_constant() -> VortexResult<()>
{
    let lhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["a", "b"]),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let rhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["b", "a"]),
            vec![
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );

    let map_dtype = DType::Map(
        MapDType::try_new(
            DType::Utf8(Nullability::NonNullable),
            DType::Variant(Nullability::NonNullable),
            false,
        )?,
        Nullability::NonNullable,
    );

    let lhs_map = Scalar::map(
        map_dtype.clone(),
        [(
            Scalar::from("k"),
            Scalar::variant(Scalar::struct_(
                lhs_obj_dtype,
                [Scalar::from(1i32), Scalar::from("x")],
            )),
        )],
    );
    let rhs_map_equal = Scalar::map(
        map_dtype.clone(),
        [(
            Scalar::from("k"),
            Scalar::variant(Scalar::struct_(
                rhs_obj_dtype.clone(),
                [Scalar::from("x"), Scalar::from(1i32)],
            )),
        )],
    );
    let rhs_map_distinct = Scalar::map(
        map_dtype.clone(),
        [(
            Scalar::from("k"),
            Scalar::variant(Scalar::struct_(
                rhs_obj_dtype,
                [Scalar::from("y"), Scalar::from(1i32)],
            )),
        )],
    );

    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![map_dtype.clone(), map_dtype],
        ),
        Nullability::NonNullable,
    );
    let const_equal = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [lhs_map.clone(), rhs_map_equal]),
        2,
    )
    .into_array();
    let const_distinct =
        ConstantArray::new(Scalar::struct_(pair_dtype, [lhs_map, rhs_map_distinct]), 2)
            .into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let canon_equal = const_equal
        .clone()
        .execute::<Canonical>(&mut ctx)?
        .into_array();
    let canon_distinct = const_distinct
        .clone()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert!(accumulate_all_non_distinct(&[const_equal])?);
    assert!(accumulate_all_non_distinct(&[canon_equal])?);
    assert!(!accumulate_all_non_distinct(&[const_distinct])?);
    assert!(!accumulate_all_non_distinct(&[canon_distinct])?);
    Ok(())
}

#[test]
fn test_variant_repeated_field_names_and_extension_storage() -> VortexResult<()> {
    let dup_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["a", "a"]),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let dup_1_2 = Scalar::variant(Scalar::struct_(
        dup_dtype.clone(),
        [Scalar::from(1i32), Scalar::from(2i32)],
    ));
    let dup_2_1 = Scalar::variant(Scalar::struct_(
        dup_dtype.clone(),
        [Scalar::from(2i32), Scalar::from(1i32)],
    ));
    let dup_1_1 = Scalar::variant(Scalar::struct_(
        dup_dtype,
        [Scalar::from(1i32), Scalar::from(1i32)],
    ));

    assert!(variant_scalars_equal(&dup_1_2, &dup_1_2));
    assert!(!variant_scalars_equal(&dup_1_1, &dup_1_2));
    assert!(!variant_scalars_equal(&dup_1_2, &dup_2_1));

    static ID: CachedId = CachedId::new("test.variant_ext");
    let ext_dtype =
        ForeignExtDType::from_parts(*ID, Vec::new(), DType::Variant(Nullability::NonNullable))?;
    let lhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["a", "b"]),
            vec![
                DType::Primitive(PType::I32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );
    let rhs_obj_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["b", "a"]),
            vec![
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::I32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    );

    let lhs_ext = Scalar::extension_ref(
        ext_dtype.clone(),
        Scalar::variant(Scalar::struct_(
            lhs_obj_dtype,
            [Scalar::from(1i32), Scalar::from("x")],
        )),
    );
    let rhs_ext_equal = Scalar::extension_ref(
        ext_dtype.clone(),
        Scalar::variant(Scalar::struct_(
            rhs_obj_dtype.clone(),
            [Scalar::from("x"), Scalar::from(1i32)],
        )),
    );
    let rhs_ext_distinct = Scalar::extension_ref(
        ext_dtype.clone(),
        Scalar::variant(Scalar::struct_(
            rhs_obj_dtype,
            [Scalar::from("y"), Scalar::from(1i32)],
        )),
    );

    let pair_dtype = DType::Struct(
        StructFields::new(
            FieldNames::from(["lhs", "rhs"]),
            vec![
                DType::Extension(ext_dtype.clone()),
                DType::Extension(ext_dtype),
            ],
        ),
        Nullability::NonNullable,
    );
    let const_equal = ConstantArray::new(
        Scalar::struct_(pair_dtype.clone(), [lhs_ext.clone(), rhs_ext_equal]),
        2,
    )
    .into_array();
    let const_distinct =
        ConstantArray::new(Scalar::struct_(pair_dtype, [lhs_ext, rhs_ext_distinct]), 2)
            .into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let canon_equal = const_equal
        .clone()
        .execute::<Canonical>(&mut ctx)?
        .into_array();
    let canon_distinct = const_distinct
        .clone()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert!(accumulate_all_non_distinct(&[const_equal])?);
    assert!(accumulate_all_non_distinct(&[canon_equal])?);
    assert!(!accumulate_all_non_distinct(&[const_distinct])?);
    assert!(!accumulate_all_non_distinct(&[canon_distinct])?);
    Ok(())
}
