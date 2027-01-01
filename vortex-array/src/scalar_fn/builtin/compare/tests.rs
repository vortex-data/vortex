// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::Ordering;

use prost::Message;
use rstest::rstest;
use vortex_buffer::BitBuffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::EmptyMetadata;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::DictArray;
use crate::arrays::Extension;
use crate::arrays::ExtensionArray;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListArray;
use crate::arrays::ListViewArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::StructArray;
use crate::arrays::VarBinArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::WidenArray;
use crate::assert_arrays_eq;
use crate::builders::ArrayBuilder;
use crate::builders::MapBuilder;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::FieldName;
use crate::dtype::FieldNames;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::extension::tests::ClaimsEq;
use crate::extension::tests::DivisibleInt;
use crate::extension::tests::Divisor;
use crate::extension::tests::Opaque;
use crate::extension::tests::extension_dtype;
use crate::memory::MemorySessionExt;
use crate::memory::test_allocator::counting_allocator;
use crate::proto::expr as pb;
use crate::scalar::DecimalValue;
use crate::scalar::Scalar;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::compare::CompareKernel;
use crate::scalar_fn::builtin::compare::CompareOptions;
use crate::scalar_fn::builtin::compare::comparable;
use crate::scalar_fn::builtin::compare::scalar_cmp;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::operators::CompareMode;
use crate::scalar_fn::builtin::operators::CompareOperator;
use crate::scalar_fn::builtin::operators::FloatOrder;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn opaque_array(values: impl IntoIterator<Item = i64>) -> VortexResult<ExtensionArray> {
    let storage = PrimitiveArray::from_iter(values).into_array();
    ExtensionArray::try_from_storage::<Opaque>(EmptyMetadata, storage)
}

fn opaque_constant(storage: Scalar) -> ArrayRef {
    let value = Scalar::extension::<Opaque>(EmptyMetadata, storage);
    ConstantArray::new(value, 2).into_array()
}

fn equality_only_array(values: [i64; 2]) -> VortexResult<ExtensionArray> {
    let storage = PrimitiveArray::from_iter(values).into_array();
    ExtensionArray::try_from_storage::<ClaimsEq>(EmptyMetadata, storage)
}

#[rstest]
#[case::missing_eq(opaque_array([1, 2])?, CompareOperator::Eq)]
#[case::missing_ord(equality_only_array([1, 2])?, CompareOperator::Lt)]
fn test_extension_kernel_declines_missing_claim(
    #[case] lhs: ExtensionArray,
    #[case] operator: CompareOperator,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let rhs = lhs.clone().into_array();
    let dtypes = [lhs.dtype().clone(), rhs.dtype().clone()];

    assert!(!Compare.supports(&|_, _| false, &operator.into(), &dtypes));
    let result = <Extension as CompareKernel>::compare(lhs.as_view(), &rhs, operator, &mut ctx)?;
    assert!(result.is_none());

    Ok(())
}

#[rstest]
#[case::array(opaque_array([1, 2])?.into_array())]
#[case::constant(opaque_constant(1i64.into()))]
#[case::null_constant(opaque_constant(None::<i64>.into()))]
#[case::empty(opaque_array([])?.into_array())]
#[case::nested(
    StructArray::from_fields(&[("field", opaque_array([1, 2])?.into_array())])?.into_array()
)]
fn test_execute_compare_rejects_opaque_before_dispatch(
    #[case] array: ArrayRef,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let error = super::execute_compare(
        &array,
        &array,
        CompareOperator::Eq,
        CompareMode::TOTAL_ORDER,
        &mut ctx,
    )
    .expect_err("comparison requires Eq before checking the values");
    let expected = format!(
        "= requires the Eq claim, but {} does not hold it",
        array.dtype()
    );

    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

    Ok(())
}

#[test]
fn test_scalar_cmp_rejects_opaque() {
    let scalar = Scalar::extension::<Opaque>(EmptyMetadata, 1i64.into());
    let error = scalar_cmp(&scalar, &scalar, CompareOperator::Lt)
        .expect_err("scalar comparison requires Ord");
    let expected = format!(
        "< requires the Ord claim, but {} does not hold it",
        scalar.dtype()
    );
    assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
}

#[test]
fn test_extension_kernel_accepts_equality_without_ordering() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = equality_only_array([1, 2])?;
    let rhs = equality_only_array([1, 3])?.into_array();

    let result =
        <Extension as CompareKernel>::compare(lhs.as_view(), &rhs, CompareOperator::Eq, &mut ctx)?
            .expect("Eq is sufficient for equality");
    assert_arrays_eq!(result, BoolArray::from_iter([true, false]), &mut ctx);

    Ok(())
}

#[test]
fn test_execute_compare_accepts_ordered_extension() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = ExtensionArray::try_from_storage::<DivisibleInt>(
        Divisor(3),
        buffer![3u64, 9].into_array(),
    )?;
    let rhs = ExtensionArray::try_from_storage::<DivisibleInt>(
        Divisor(3),
        buffer![6u64, 9].into_array(),
    )?;

    let result = super::execute_compare(
        &lhs.into_array(),
        &rhs.into_array(),
        CompareOperator::Lt,
        CompareMode::TOTAL_ORDER,
        &mut ctx,
    )?;
    assert_arrays_eq!(result, BoolArray::from_iter([true, false]), &mut ctx);

    Ok(())
}

#[test]
fn test_bool_basic_comparisons() {
    let ctx = &mut SESSION.create_execution_ctx();
    let arr = BoolArray::new(
        BitBuffer::from_iter([true, true, false, true, false]),
        Validity::from_iter([false, true, true, true, true]),
    );

    let matches = arr
        .clone()
        .into_array()
        .compare(
            arr.clone().into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(true), Some(true), Some(true), Some(true)]),
        ctx
    );

    let matches = arr
        .clone()
        .into_array()
        .compare(
            arr.clone().into_array(),
            CompareOperator::NotEq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(false), Some(false), Some(false), Some(false)]),
        ctx
    );

    let other = BoolArray::new(
        BitBuffer::from_iter([false, false, false, true, true]),
        Validity::from_iter([false, true, true, true, true]),
    );

    let matches = arr
        .clone()
        .into_array()
        .compare(
            other.clone().into_array(),
            CompareOperator::Lte,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(false), Some(true), Some(true), Some(true)]),
        ctx
    );

    let matches = arr
        .clone()
        .into_array()
        .compare(
            other.clone().into_array(),
            CompareOperator::Lt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(false), Some(false), Some(false), Some(true)]),
        ctx
    );

    let matches = other
        .clone()
        .into_array()
        .compare(
            arr.clone().into_array(),
            CompareOperator::Gte,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(false), Some(true), Some(true), Some(true)]),
        ctx
    );

    let matches = other
        .into_array()
        .compare(
            arr.into_array(),
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_arrays_eq!(
        matches,
        BoolArray::from_iter([None, Some(false), Some(false), Some(false), Some(true)]),
        ctx
    );
}

#[test]
fn constant_compare() {
    let left = ConstantArray::new(Scalar::from(2u32), 10);
    let right = ConstantArray::new(Scalar::from(10u32), 10);

    let result = left
        .into_array()
        .compare(
            right.into_array(),
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert_eq!(result.len(), 10);
    let scalar = result
        .execute_scalar(0, &mut SESSION.create_execution_ctx())
        .unwrap();
    assert_eq!(scalar.as_bool().value(), Some(false));
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false; 10]),
        &mut SESSION.create_execution_ctx()
    );
}

#[rstest]
#[case(VarBinArray::from(vec!["a", "b"]).into_array(), VarBinViewArray::from_iter_str(["a", "b"]).into_array())]
#[case(VarBinViewArray::from_iter_str(["a", "b"]).into_array(), VarBinArray::from(vec!["a", "b"]).into_array())]
#[case(VarBinArray::from(vec!["a".as_bytes(), "b".as_bytes()]).into_array(), VarBinViewArray::from_iter_bin(["a".as_bytes(), "b".as_bytes()]).into_array())]
#[case(VarBinViewArray::from_iter_bin(["a".as_bytes(), "b".as_bytes()]).into_array(), VarBinArray::from(vec!["a".as_bytes(), "b".as_bytes()]).into_array())]
fn compare_different_encodings(#[case] left: ArrayRef, #[case] right: ArrayRef) {
    let mut ctx = SESSION.create_execution_ctx();
    let res = left
        .compare(right, CompareOperator::Eq, CompareMode::TOTAL_ORDER)
        .unwrap();
    let expected = BoolArray::from_iter([true, true]);
    assert_arrays_eq!(res, expected, &mut ctx);
}

#[test]
fn test_list_array_comparison() {
    let mut ctx = SESSION.create_execution_ctx();
    let values1 = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]);
    let offsets1 = PrimitiveArray::from_iter([0i32, 2, 4, 6]);
    let list1 = ListArray::try_new(
        values1.into_array(),
        offsets1.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();

    let values2 = PrimitiveArray::from_iter([1i32, 2, 3, 4, 7, 8]);
    let offsets2 = PrimitiveArray::from_iter([0i32, 2, 4, 6]);
    let list2 = ListArray::try_new(
        values2.into_array(),
        offsets2.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();

    let result = list1
        .clone()
        .into_array()
        .compare(
            list2.clone().into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([true, true, false]);
    assert_arrays_eq!(result, expected, &mut ctx);

    let result = list1
        .clone()
        .into_array()
        .compare(
            list2.clone().into_array(),
            CompareOperator::NotEq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([false, false, true]);
    assert_arrays_eq!(result, expected, &mut ctx);

    let result = list1
        .into_array()
        .compare(
            list2.into_array(),
            CompareOperator::Lt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([false, false, true]);
    assert_arrays_eq!(result, expected, &mut ctx);
}

#[test]
fn test_list_array_constant_comparison() {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]);
    let offsets = PrimitiveArray::from_iter([0i32, 2, 4, 6]);
    let list = ListArray::try_new(
        values.into_array(),
        offsets.into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap();

    let list_scalar = Scalar::list(
        Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
        vec![3i32.into(), 4i32.into()],
        Nullability::NonNullable,
    );
    let constant = ConstantArray::new(list_scalar, 3);

    let result = list
        .into_array()
        .compare(
            constant.into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([false, true, false]);
    assert_arrays_eq!(result, expected, &mut ctx);
}

#[test]
fn test_struct_array_comparison() {
    let mut ctx = SESSION.create_execution_ctx();
    let bool_field1 = BoolArray::from_iter([Some(true), Some(false), Some(true)]);
    let int_field1 = PrimitiveArray::from_iter([1i32, 2, 3]);

    let bool_field2 = BoolArray::from_iter([Some(true), Some(false), Some(false)]);
    let int_field2 = PrimitiveArray::from_iter([1i32, 2, 4]);

    let struct1 = StructArray::from_fields(&[
        ("bool_col", bool_field1.into_array()),
        ("int_col", int_field1.into_array()),
    ])
    .unwrap();

    let struct2 = StructArray::from_fields(&[
        ("bool_col", bool_field2.into_array()),
        ("int_col", int_field2.into_array()),
    ])
    .unwrap();

    let result = struct1
        .clone()
        .into_array()
        .compare(
            struct2.clone().into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([true, true, false]);
    assert_arrays_eq!(result, expected, &mut ctx);

    let result = struct1
        .into_array()
        .compare(
            struct2.into_array(),
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([false, false, true]);
    assert_arrays_eq!(result, expected, &mut ctx);
}

#[test]
fn test_empty_struct_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let empty1 = StructArray::try_new(
        FieldNames::from(Vec::<FieldName>::new()),
        Vec::new(),
        5,
        Validity::NonNullable,
    )
    .unwrap();

    let empty2 = StructArray::try_new(
        FieldNames::from(Vec::<FieldName>::new()),
        Vec::new(),
        5,
        Validity::NonNullable,
    )
    .unwrap();

    let result = empty1
        .into_array()
        .compare(
            empty2.into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([true, true, true, true, true]);
    assert_arrays_eq!(result, expected, &mut ctx);
}

/// Regression test: comparing struct arrays where the same logical field is backed by
/// different Vortex encodings (VarBinArray vs VarBinViewArray) must not panic.
#[test]
fn struct_compare_mixed_binary_encodings() {
    let mut ctx = SESSION.create_execution_ctx();
    // LHS: struct with a VarBinArray (offset-based) binary field
    let bin_field1 = VarBinArray::from(vec![
        "apple".as_bytes(),
        "banana".as_bytes(),
        "cherry".as_bytes(),
    ]);
    let struct1 = StructArray::from_fields(&[("data", bin_field1.into_array())]).unwrap();

    // RHS: struct with a VarBinViewArray (view-based) binary field — same logical DType
    let bin_field2 = VarBinViewArray::from_iter_bin([
        "apple".as_bytes(),
        "banana".as_bytes(),
        "durian".as_bytes(),
    ]);
    let struct2 = StructArray::from_fields(&[("data", bin_field2.into_array())]).unwrap();

    let result = struct1
        .into_array()
        .compare(
            struct2.into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    let expected = BoolArray::from_iter([true, true, false]);
    assert_arrays_eq!(result, expected, &mut ctx);
}

#[test]
fn test_empty_list() {
    let ctx = &mut SESSION.create_execution_ctx();
    let list = ListViewArray::new(
        BoolArray::from_iter(Vec::<bool>::new()).into_array(),
        buffer![0i32, 0i32, 0i32].into_array(),
        buffer![0i32, 0i32, 0i32].into_array(),
        Validity::AllValid,
        ctx,
    );

    let result = list
        .clone()
        .into_array()
        .compare(
            list.into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
        .unwrap();
    assert!(result.execute_scalar(0, ctx).unwrap().is_valid());
    assert!(result.execute_scalar(1, ctx).unwrap().is_valid());
    assert!(result.execute_scalar(2, ctx).unwrap().is_valid());
    assert_arrays_eq!(result, BoolArray::from_iter([Some(true); 3]), ctx);
}

fn execute_compare_test(lhs: ArrayRef, rhs: ArrayRef, op: CompareOperator) -> ArrayRef {
    lhs.compare(rhs, op, CompareMode::TOTAL_ORDER).unwrap()
}

#[test]
fn comparison_uses_execution_allocator() -> VortexResult<()> {
    let (allocator, allocations) = counting_allocator();
    let mut ctx = VortexSession::empty()
        .with_allocator(allocator)
        .create_execution_ctx();
    let result = buffer![1i32, 2, 3]
        .into_array()
        .compare(
            buffer![1i32, 0, 3].into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )?
        .execute::<BoolArray>(&mut ctx)?;
    drop(result);
    assert_ne!(allocations.load(Ordering::Relaxed), 0);
    Ok(())
}

#[rstest]
#[case(CompareOperator::Eq, [false, true, false, false])]
#[case(CompareOperator::NotEq, [true, false, true, true])]
#[case(CompareOperator::Lt, [true, false, false, true])]
#[case(CompareOperator::Lte, [true, true, false, true])]
#[case(CompareOperator::Gt, [false, false, true, false])]
#[case(CompareOperator::Gte, [false, true, true, false])]
fn int_all_operators(#[case] op: CompareOperator, #[case] expected: [bool; 4]) {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = buffer![1i32, 5, 9, 2].into_array();
    let rhs = buffer![3i32, 5, 7, 4].into_array();
    let result = execute_compare_test(lhs, rhs, op);
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);
}

#[rstest]
#[case(CompareOperator::Lt, [Some(true), None, Some(false), None])]
#[case(CompareOperator::Eq, [Some(false), None, Some(false), None])]
fn int_nullable(#[case] op: CompareOperator, #[case] expected: [Option<bool>; 4]) {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = PrimitiveArray::from_option_iter([Some(1i64), None, Some(9), Some(2)]).into_array();
    let rhs = PrimitiveArray::from_option_iter([Some(3i64), Some(5), Some(7), None]).into_array();
    let result = execute_compare_test(lhs, rhs, op);
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);
}

#[rstest]
#[case(CompareOperator::Gt, [false, false, true, false])]
#[case(CompareOperator::Lte, [true, true, false, true])]
fn int_constant_lhs_and_rhs(#[case] op: CompareOperator, #[case] expected: [bool; 4]) {
    let mut ctx = SESSION.create_execution_ctx();
    let array = buffer![1i32, 5, 9, 2].into_array();
    let constant = ConstantArray::new(5i32, 4).into_array();

    let result = execute_compare_test(array.clone(), constant.clone(), op);
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    // The swapped form must produce the swapped result.
    let swapped = execute_compare_test(constant, array, op);
    let expected_swapped: Vec<bool> = match op {
        CompareOperator::Gt => vec![true, false, false, true],
        CompareOperator::Lte => vec![false, true, true, false],
        _ => unreachable!(),
    };
    assert_arrays_eq!(swapped, BoolArray::from_iter(expected_swapped), &mut ctx);
}

/// Floats compare with Vortex's total ordering: NaN is the largest value, equality is bitwise,
/// and -0.0 < +0.0. This matches `Scalar` comparison semantics.
#[rstest]
fn float_total_order(#[values(4, 129)] len: usize) {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = PrimitiveArray::from_iter(
        [f64::NAN, f64::NAN, -0.0, 1.0]
            .into_iter()
            .cycle()
            .take(len),
    )
    .into_array();
    let rhs = PrimitiveArray::from_iter(
        [f64::NAN, f64::INFINITY, 0.0, f64::NAN]
            .into_iter()
            .cycle()
            .take(len),
    )
    .into_array();

    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Eq);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, false, false, false].into_iter().cycle().take(len)),
        &mut ctx
    );

    let result = execute_compare_test(lhs, rhs, CompareOperator::Lt);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false, false, true, true].into_iter().cycle().take(len)),
        &mut ctx
    );
}

#[rstest]
#[case(CompareOperator::Eq, [true, false, true, true])]
#[case(CompareOperator::Lt, [false, true, false, false])]
#[case(CompareOperator::Gte, [true, false, true, true])]
fn bool_constant(#[case] op: CompareOperator, #[case] expected: [bool; 4]) {
    let mut ctx = SESSION.create_execution_ctx();
    let array = BoolArray::from_iter([true, false, true, true]).into_array();
    let constant = ConstantArray::new(true, 4).into_array();
    let result = execute_compare_test(array, constant, op);
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);
}

#[rstest]
// Inlined vs inlined, decided by prefix.
#[case("bad", "bat", CompareOperator::Lt, true)]
// Inlined prefix tie decided by the tail bytes.
#[case("abcdefgh", "abcdefgi", CompareOperator::Lt, true)]
// Inlined prefix and tail tie decided by length.
#[case("abc", "abcd", CompareOperator::Lt, true)]
// Out-of-line values with equal prefixes.
#[case(
    "aaaaaaaaaaaaaaaaaaaab",
    "aaaaaaaaaaaaaaaaaaaac",
    CompareOperator::Lt,
    true
)]
// Inlined vs out-of-line where one is a prefix of the other.
#[case("aaaa", "aaaaaaaaaaaaaaaaaaaa", CompareOperator::Lt, true)]
// Equality across the inlined/out-of-line boundary.
#[case(
    "aaaaaaaaaaaaaaaaaaaa",
    "aaaaaaaaaaaaaaaaaaaa",
    CompareOperator::Eq,
    true
)]
#[case(
    "aaaaaaaaaaaaaaaaaaaa",
    "aaaaaaaaaaaaaaaaaaab",
    CompareOperator::Eq,
    false
)]
// Embedded NUL: "a\0" > "a" even though the padded prefixes tie.
#[case("a\0", "a", CompareOperator::Gt, true)]
fn string_compare_cases(
    #[case] lhs: &str,
    #[case] rhs: &str,
    #[case] op: CompareOperator,
    #[case] expected: bool,
) {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = VarBinViewArray::from_iter_str([lhs]).into_array();
    let rhs = VarBinViewArray::from_iter_str([rhs]).into_array();
    let result = execute_compare_test(lhs, rhs, op);
    assert_arrays_eq!(result, BoolArray::from_iter([expected]), &mut ctx);
}

#[test]
fn string_constant_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let array = VarBinViewArray::from_iter_str([
        "apple",
        "banana",
        "banan",
        "bananarama-bananarama",
        "cherry",
    ])
    .into_array();
    let constant = ConstantArray::new(Scalar::from("banana"), 5).into_array();

    let result = execute_compare_test(array.clone(), constant.clone(), CompareOperator::Eq);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false, true, false, false, false]),
        &mut ctx
    );

    let result = execute_compare_test(array.clone(), constant.clone(), CompareOperator::Lt);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, false, true, false, false]),
        &mut ctx
    );

    let result = execute_compare_test(constant, array, CompareOperator::Lt);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false, false, false, true, true]),
        &mut ctx
    );
}

#[test]
fn string_constant_longer_than_inline() {
    let mut ctx = SESSION.create_execution_ctx();
    let array = VarBinViewArray::from_iter_str(["short", "averyveryverylongstring", "averyvery"])
        .into_array();
    let constant = ConstantArray::new(Scalar::from("averyveryverylongstring"), 3).into_array();

    let result = execute_compare_test(array.clone(), constant.clone(), CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true, false]), &mut ctx);

    let result = execute_compare_test(array, constant, CompareOperator::Lte);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true, true]), &mut ctx);
}

#[test]
fn decimal_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DecimalDType::new(10, 2);
    let lhs = DecimalArray::from_iter::<i64, _>([100, 250, 300], dtype).into_array();
    let rhs = DecimalArray::from_iter::<i64, _>([200, 250, 100], dtype).into_array();

    let result = execute_compare_test(lhs, rhs, CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);
}

#[test]
fn nested_decimal_compare() -> VortexResult<()> {
    let dtype = DecimalDType::new(10, 2);
    let narrow = DecimalArray::from_option_iter(
        [None, Some(-3i16), Some(0), Some(1)],
        DecimalDType::new(3, 2),
    );
    let widened = WidenArray::try_new(
        narrow.into_array(),
        DType::Decimal(dtype, Nullability::Nullable),
    )?;
    let canonical = DecimalArray::from_option_iter([Some(-1i64), Some(-3), None, Some(0)], dtype);
    let lhs = StructArray::from_fields(&[("value", widened.into_array())])?;
    let rhs = StructArray::from_fields(&[("value", canonical.into_array())])?;

    let result = lhs.into_array().compare(
        rhs.into_array(),
        CompareOperator::Lte,
        CompareMode::TOTAL_ORDER,
    )?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, true, false, false]),
        &mut SESSION.create_execution_ctx()
    );

    Ok(())
}

#[test]
fn decimal_compare_wide_scalar() -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let dtype = DecimalDType::new(2, 0);
    let array =
        DecimalArray::from_option_iter([Some(-1i8), None, Some(0), Some(1)], dtype).into_array();
    let scalar = Scalar::decimal(DecimalValue::I128(0), dtype, Nullability::NonNullable);
    let constant = ConstantArray::new(scalar, array.len()).into_array();

    let result = array.compare(
        constant.clone(),
        CompareOperator::Lt,
        CompareMode::TOTAL_ORDER,
    )?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([Some(true), None, Some(false), Some(false)]),
        ctx
    );

    let result = constant.compare(array, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([Some(false), None, Some(false), Some(true)]),
        ctx
    );

    Ok(())
}

#[rstest]
#[case::empty(0)]
#[case::null(2)]
fn test_extension_comparison_checks_dtypes_before_fast_paths(
    #[case] len: usize,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = extension_dtype(vec![], DType::Primitive(PType::I64, Nullability::Nullable))?;
    let lhs = ExtensionArray::new(
        dtype,
        ConstantArray::new(Scalar::primitive(1000i64, Nullability::Nullable), len).into_array(),
    )
    .into_array();
    let rhs = ConstantArray::new(
        Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
        len,
    )
    .into_array();

    assert!(
        super::execute_compare(
            &lhs,
            &rhs,
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
            &mut ctx
        )
        .is_err()
    );

    Ok(())
}

/// An operand that is null once executed decides the comparison, so the other operand, which
/// fails here, is not executed. The expression optimizer folds the same comparison to null.
#[test]
fn compare_with_lazy_null_operand_is_null() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = BoolArray::from_iter([None::<bool>]).into_array();
    // A fill that is not a constant fails when it executes.
    let failing = FillNull::try_new(values.clone(), values)?.into_array();
    let null = ConstantArray::new(Scalar::null(DType::Bool(Nullability::Nullable)), 1);
    let lazy_null = Compare::try_new(
        ConstantArray::new(false, 1).into_array(),
        null.into_array(),
        CompareOperator::Lt,
        CompareMode::TOTAL_ORDER,
    )?;

    let result = Compare::try_new(
        failing,
        lazy_null.into_array(),
        CompareOperator::Gte,
        CompareMode::TOTAL_ORDER,
    )?;

    assert_arrays_eq!(result, BoolArray::from_iter([None::<bool>]), &mut ctx);
    Ok(())
}

#[test]
fn test_null_scalar_comparison_requires_matching_dtypes() -> VortexResult<()> {
    let dtype = extension_dtype(vec![], DType::Primitive(PType::I64, Nullability::Nullable))?;

    assert!(
        scalar_cmp(
            &Scalar::null(DType::Extension(dtype)),
            &Scalar::from(1000i64),
            CompareOperator::Eq
        )
        .is_err()
    );
    Ok(())
}

/// Struct fields containing nulls order null-first, matching `Scalar` comparison semantics;
/// only top-level nulls make the result null.
#[test]
fn struct_compare_null_fields_order_first() {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = StructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_option_iter([None, Some(5i32), None]).into_array(),
    )])
    .unwrap()
    .into_array();
    let rhs = StructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_option_iter([Some(1i32), Some(5), None]).into_array(),
    )])
    .unwrap()
    .into_array();

    // null field < non-null field; null == null.
    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

    let result = execute_compare_test(lhs, rhs, CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true, true]), &mut ctx);
}

#[test]
fn fixed_size_list_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = FixedSizeListArray::new(
        buffer![1i32, 2, 3, 4, 5, 6].into_array(),
        2,
        Validity::NonNullable,
        3,
    )
    .into_array();
    let rhs = FixedSizeListArray::new(
        buffer![1i32, 2, 3, 5, 4, 6].into_array(),
        2,
        Validity::NonNullable,
        3,
    )
    .into_array();

    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

    let result = execute_compare_test(lhs, rhs, CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true, false]), &mut ctx);
}

/// Binary (non-utf8) comparison over VarBinView arrays.
#[test]
fn binary_compare() {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = VarBinViewArray::from_iter_bin([b"bad".as_slice(), b"\xff\x00", b""]).into_array();
    let rhs = VarBinViewArray::from_iter_bin([b"bat".as_slice(), b"\xff", b""]).into_array();

    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

    let result = execute_compare_test(lhs, rhs, CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([false, false, true]), &mut ctx);
}

/// A `map(i32, utf8?)` dtype that makes no sortedness assertion.
fn map_dtype(nullability: Nullability) -> VortexResult<DType> {
    DType::map(
        DType::Primitive(PType::I32, Nullability::NonNullable),
        DType::Utf8(Nullability::Nullable),
        false,
        nullability,
    )
}

type MapRow = Vec<(i32, Option<&'static str>)>;

fn map_scalar(nullability: Nullability, entries: MapRow) -> VortexResult<Scalar> {
    Scalar::try_map(
        map_dtype(nullability)?,
        entries.into_iter().map(|(key, value)| {
            (
                Scalar::primitive(key, Nullability::NonNullable),
                match value {
                    Some(value) => Scalar::utf8(value, Nullability::Nullable),
                    None => Scalar::null(DType::Utf8(Nullability::Nullable)),
                },
            )
        }),
    )
}

fn map_array(
    nullability: Nullability,
    rows: impl IntoIterator<Item = Option<MapRow>>,
) -> VortexResult<ArrayRef> {
    let rows = rows.into_iter().collect::<Vec<_>>();
    let dtype = map_dtype(nullability)?;
    let map_dtype = dtype.as_map_opt().vortex_expect("map dtype").clone();
    let mut builder = MapBuilder::<u64, u64>::with_capacity_in(
        map_dtype,
        nullability,
        rows.len(),
        vortex_buffer::BufferAllocatorRef::static_ref(),
    );
    for row in rows {
        let scalar = match row {
            Some(entries) => map_scalar(nullability, entries)?,
            None => Scalar::null(dtype.clone()),
        };
        builder.append_scalar(&scalar)?;
    }
    Ok(builder.finish_into_map().into_array())
}

/// Maps compare as the ordered sequence of their `{key, value}` entries: entry-wise first, then
/// by entry count. A null map value orders before every non-null one.
#[rstest]
#[case(CompareOperator::Eq, [true, false, false, false, true])]
#[case(CompareOperator::NotEq, [false, true, true, true, false])]
#[case(CompareOperator::Lt, [false, true, false, false, false])]
#[case(CompareOperator::Lte, [true, true, false, false, true])]
#[case(CompareOperator::Gt, [false, false, true, true, false])]
#[case(CompareOperator::Gte, [true, false, true, true, true])]
fn map_compare_all_operators(
    #[case] op: CompareOperator,
    #[case] expected: [bool; 5],
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = map_array(
        Nullability::NonNullable,
        [
            // Identical entries.
            Some(vec![(1, Some("a")), (2, Some("b"))]),
            // A strict prefix of the right-hand row, so it orders first.
            Some(vec![(1, Some("a"))]),
            // Keys break the tie before values do.
            Some(vec![(2, Some("a"))]),
            // A null map value orders before a non-null one.
            Some(vec![(1, Some("a"))]),
            // Two empty maps.
            Some(vec![]),
        ],
    )?;
    let rhs = map_array(
        Nullability::NonNullable,
        [
            Some(vec![(1, Some("a")), (2, Some("b"))]),
            Some(vec![(1, Some("a")), (2, Some("b"))]),
            Some(vec![(1, Some("z"))]),
            Some(vec![(1, None)]),
            Some(vec![]),
        ],
    )?;

    let result = execute_compare_test(lhs, rhs, op);
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    Ok(())
}

/// Only top-level nulls make a map comparison null; an empty map is not a null map.
#[test]
fn map_compare_nulls() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = map_array(
        Nullability::Nullable,
        [None, None, Some(vec![]), Some(vec![(1, Some("a"))])],
    )?;
    let rhs = map_array(
        Nullability::Nullable,
        [None, Some(vec![]), Some(vec![]), Some(vec![(1, Some("a"))])],
    )?;

    let result = execute_compare_test(lhs, rhs, CompareOperator::Eq);
    let expected = BoolArray::from_iter([None, None, Some(true), Some(true)]);
    assert_arrays_eq!(result, expected, &mut ctx);

    Ok(())
}

/// A map array compared against a constant map, and two constant maps compared through
/// [`scalar_cmp`], agree with the row-wise kernel.
#[test]
fn map_constant_compare() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let array = map_array(
        Nullability::NonNullable,
        [
            Some(vec![(1, Some("a"))]),
            Some(vec![(1, Some("a")), (2, Some("b"))]),
            Some(vec![(9, Some("a"))]),
        ],
    )?;
    let needle = map_scalar(Nullability::NonNullable, vec![(1, Some("a"))])?;
    let constant = ConstantArray::new(needle.clone(), array.len()).into_array();

    let result = execute_compare_test(array.clone(), constant.clone(), CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

    let result = execute_compare_test(array, constant, CompareOperator::Lt);
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false, false, false]),
        &mut ctx
    );

    // Constant-vs-constant folds through `scalar_cmp`.
    let bigger = map_scalar(
        Nullability::NonNullable,
        vec![(1, Some("a")), (2, Some("b"))],
    )?;
    assert_eq!(
        scalar_cmp(&needle, &bigger, CompareOperator::Lt)?,
        Scalar::bool(true, Nullability::NonNullable)
    );
    assert_eq!(
        scalar_cmp(&needle, &needle, CompareOperator::Eq)?,
        Scalar::bool(true, Nullability::NonNullable)
    );

    Ok(())
}

/// Maps nested inside another nested type compare through the same row comparator tree.
#[test]
fn struct_of_map_compare() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = StructArray::from_fields(&[(
        "m",
        map_array(
            Nullability::NonNullable,
            [Some(vec![(1, Some("a"))]), Some(vec![(1, Some("a"))])],
        )?,
    )])?
    .into_array();
    let rhs = StructArray::from_fields(&[(
        "m",
        map_array(
            Nullability::NonNullable,
            [Some(vec![(1, Some("a"))]), Some(vec![(1, Some("b"))])],
        )?,
    )])?
    .into_array();

    let result = execute_compare_test(lhs.clone(), rhs.clone(), CompareOperator::Eq);
    assert_arrays_eq!(result, BoolArray::from_iter([true, false]), &mut ctx);

    let result = execute_compare_test(lhs, rhs, CompareOperator::Lt);
    assert_arrays_eq!(result, BoolArray::from_iter([false, true]), &mut ctx);

    Ok(())
}

#[rstest]
fn primitive_comparisons_across_bitmap_words(
    #[values(PType::I8, PType::U8, PType::I64, PType::U64, PType::F64)] ptype: PType,
    #[values(0, 1, 63, 64, 65, 129)] len: usize,
    #[values(
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte
    )]
    op: CompareOperator,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let value_for_type = |value: Option<i16>| {
        value.map(|value| {
            if ptype.is_unsigned_int() {
                value.abs()
            } else {
                value
            }
        })
    };
    let left: Vec<_> = [Some(-128i16), Some(-1), None, Some(127), Some(42), Some(2)]
        .into_iter()
        .cycle()
        .take(len)
        .map(value_for_type)
        .collect();
    let right: Vec<_> = [
        Some(-1i16),
        Some(-128),
        Some(127),
        None,
        Some(42),
        Some(3),
        Some(100),
    ]
    .into_iter()
    .cycle()
    .take(len)
    .map(value_for_type)
    .collect();
    let dtype = DType::Primitive(ptype, Nullability::Nullable);
    let lhs = PrimitiveArray::from_option_iter([None].into_iter().chain(left.iter().copied()))
        .into_array()
        .cast(dtype.clone())?
        .execute::<PrimitiveArray>(&mut ctx)?
        .into_array()
        .slice(1..len + 1)?;
    let rhs =
        PrimitiveArray::from_option_iter([None, None].into_iter().chain(right.iter().copied()))
            .into_array()
            .cast(dtype.clone())?
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array()
            .slice(2..len + 2)?;
    let predicate = |a: i16, b: i16| match op {
        CompareOperator::Eq => a == b,
        CompareOperator::NotEq => a != b,
        CompareOperator::Lt => a < b,
        CompareOperator::Lte => a <= b,
        CompareOperator::Gt => a > b,
        CompareOperator::Gte => a >= b,
    };
    let expected = BoolArray::from_iter(
        left.iter()
            .zip(&right)
            .map(|(a, b)| a.zip(*b).map(|(a, b)| predicate(a, b))),
    );
    assert_arrays_eq!(
        lhs.compare(rhs, op, CompareMode::TOTAL_ORDER)?,
        expected,
        &mut ctx
    );

    let constant = ConstantArray::new(
        Scalar::primitive(42u8, Nullability::Nullable).cast(&dtype)?,
        len,
    )
    .into_array();
    for swapped in [false, true] {
        let actual = if swapped {
            constant.compare(lhs.clone(), op, CompareMode::TOTAL_ORDER)?
        } else {
            lhs.compare(constant.clone(), op, CompareMode::TOTAL_ORDER)?
        };
        let expected = BoolArray::from_iter(left.iter().map(|value| {
            value.map(|value| {
                if swapped {
                    predicate(42, value)
                } else {
                    predicate(value, 42)
                }
            })
        }));
        assert_arrays_eq!(actual, expected, &mut ctx);
    }
    Ok(())
}

/// Floats that each compare mode orders differently: both NaN signs, both zeros, and both
/// infinities.
const MODE_VALUES: [f64; 8] = [
    -f64::NAN,
    f64::NEG_INFINITY,
    -1.0,
    -0.0,
    0.0,
    1.0,
    f64::INFINITY,
    f64::NAN,
];

const DATAFUSION: CompareMode = CompareMode::new(FloatOrder::ZerosEqual);
const SPARK: CompareMode = CompareMode::new(FloatOrder::Canonical);
const PYARROW: CompareMode = CompareMode::new(FloatOrder::Ieee754);

fn compare_with(
    lhs: ArrayRef,
    rhs: ArrayRef,
    op: CompareOperator,
    mode: CompareMode,
) -> VortexResult<ArrayRef> {
    Ok(
        ScalarFnArray::try_new(Compare.bind(CompareOptions::new(op, mode)), [lhs, rhs])?
            .into_array(),
    )
}

#[rstest]
#[case::total_eq_zero(CompareMode::TOTAL_ORDER, CompareOperator::Eq, 0.0, [false, false, false, false, true, false, false, false])]
#[case::total_lt_zero(CompareMode::TOTAL_ORDER, CompareOperator::Lt, 0.0, [true, true, true, true, false, false, false, false])]
#[case::datafusion_eq_zero(DATAFUSION, CompareOperator::Eq, 0.0, [false, false, false, true, true, false, false, false])]
#[case::datafusion_eq_neg_zero(DATAFUSION, CompareOperator::Eq, -0.0, [false, false, false, true, true, false, false, false])]
#[case::datafusion_lt_zero(DATAFUSION, CompareOperator::Lt, 0.0, [true, true, true, false, false, false, false, false])]
#[case::datafusion_gte_neg_zero(DATAFUSION, CompareOperator::Gte, -0.0, [false, false, false, true, true, true, true, true])]
#[case::datafusion_eq_nan(DATAFUSION, CompareOperator::Eq, f64::NAN, [false, false, false, false, false, false, false, true])]
#[case::spark_eq_nan(SPARK, CompareOperator::Eq, f64::NAN, [true, false, false, false, false, false, false, true])]
#[case::spark_eq_neg_nan(SPARK, CompareOperator::Eq, -f64::NAN, [true, false, false, false, false, false, false, true])]
#[case::spark_lt_one(SPARK, CompareOperator::Lt, 1.0, [false, true, true, true, true, false, false, false])]
#[case::spark_gt_inf(SPARK, CompareOperator::Gt, f64::INFINITY, [true, false, false, false, false, false, false, true])]
#[case::spark_lte_zero(SPARK, CompareOperator::Lte, 0.0, [false, true, true, true, true, false, false, false])]
#[case::pyarrow_eq_nan(PYARROW, CompareOperator::Eq, f64::NAN, [false; 8])]
#[case::pyarrow_not_eq_nan(PYARROW, CompareOperator::NotEq, f64::NAN, [true; 8])]
#[case::pyarrow_gte_neg_zero(PYARROW, CompareOperator::Gte, -0.0, [false, false, false, true, true, true, true, false])]
#[case::pyarrow_not_eq_one(PYARROW, CompareOperator::NotEq, 1.0, [true, true, true, true, true, false, true, true])]
fn float_compare_modes(
    #[case] mode: CompareMode,
    #[case] op: CompareOperator,
    #[case] constant: f64,
    #[case] expected: [bool; 8],
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter(MODE_VALUES).into_array();
    let expected = BoolArray::from_iter(expected);
    let len = MODE_VALUES.len();

    let with_constant = compare_with(
        values.clone(),
        ConstantArray::new(constant, len).into_array(),
        op,
        mode,
    )?;
    assert_arrays_eq!(with_constant, expected, ctx);

    let with_array = compare_with(
        values.clone(),
        PrimitiveArray::from_iter([constant; 8]).into_array(),
        op,
        mode,
    )?;
    assert_arrays_eq!(with_array, expected, ctx);

    let constant_on_left = compare_with(
        ConstantArray::new(constant, len).into_array(),
        values,
        op.swap(),
        mode,
    )?;
    assert_arrays_eq!(constant_on_left, expected, ctx);

    Ok(())
}

/// NaNs whose bits differ in more than the sign: a quiet NaN with a payload, a signaling NaN, and
/// a negative NaN with a payload. Spark makes all of them equal to each other and greater than
/// all other values.
const NAN_PAYLOADS: [f64; 4] = [
    f64::from_bits(0x7ff8_0000_0000_0001),
    f64::from_bits(0x7ff0_0000_0000_0001),
    f64::from_bits(0xfff8_0000_dead_beef),
    f64::INFINITY,
];

#[rstest]
#[case::spark_eq(SPARK, CompareOperator::Eq, [true, true, true, false])]
#[case::spark_not_eq(SPARK, CompareOperator::NotEq, [false, false, false, true])]
#[case::spark_lt(SPARK, CompareOperator::Lt, [false, false, false, true])]
#[case::spark_lte(SPARK, CompareOperator::Lte, [true, true, true, true])]
#[case::spark_gt(SPARK, CompareOperator::Gt, [false, false, false, false])]
#[case::spark_gte(SPARK, CompareOperator::Gte, [true, true, true, false])]
#[case::datafusion_eq(DATAFUSION, CompareOperator::Eq, [false, false, false, false])]
#[case::pyarrow_eq(PYARROW, CompareOperator::Eq, [false, false, false, false])]
#[case::pyarrow_not_eq(PYARROW, CompareOperator::NotEq, [true, true, true, true])]
fn float_compare_nan_payloads(
    #[case] mode: CompareMode,
    #[case] op: CompareOperator,
    #[case] expected: [bool; 4],
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter(NAN_PAYLOADS).into_array();
    let expected = BoolArray::from_iter(expected);
    let len = NAN_PAYLOADS.len();

    let with_constant = compare_with(
        values.clone(),
        ConstantArray::new(f64::NAN, len).into_array(),
        op,
        mode,
    )?;
    assert_arrays_eq!(with_constant, expected, ctx);

    let with_array = compare_with(
        values.clone(),
        PrimitiveArray::from_iter([f64::NAN; 4]).into_array(),
        op,
        mode,
    )?;
    assert_arrays_eq!(with_array, expected, ctx);

    let constant_on_left = compare_with(
        ConstantArray::new(f64::NAN, len).into_array(),
        values,
        op.swap(),
        mode,
    )?;
    assert_arrays_eq!(constant_on_left, expected, ctx);

    Ok(())
}

#[rstest]
#[case::f16(PrimitiveArray::from_iter([half::f16::NEG_ZERO, half::f16::ZERO, half::f16::NAN]).into_array(), Scalar::from(half::f16::ZERO))]
#[case::f32(PrimitiveArray::from_iter([-0.0f32, 0.0, f32::NAN]).into_array(), Scalar::from(0.0f32))]
fn signed_zeros_equal_for_each_float_width(
    #[case] values: ArrayRef,
    #[case] zero: Scalar,
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let zero = ConstantArray::new(zero, values.len()).into_array();

    let result = compare_with(values, zero, CompareOperator::Eq, DATAFUSION)?;

    assert_arrays_eq!(result, BoolArray::from_iter([true, true, false]), ctx);
    Ok(())
}

#[test]
fn compare_mode_ignores_integers() -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter([-1i32, 0, 1]).into_array();
    let zero = ConstantArray::new(0i32, 3).into_array();

    let result = compare_with(values, zero, CompareOperator::Lte, PYARROW)?;

    assert_arrays_eq!(result, BoolArray::from_iter([true, true, false]), ctx);
    Ok(())
}

/// A total-order encoding kernel must not answer a comparison that its mode orders differently.
#[test]
fn compare_mode_declines_encoding_kernel_for_zero() -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let values = DictArray::try_new(
        buffer![0u8, 1, 0, 1].into_array(),
        PrimitiveArray::from_iter([-0.0f64, 0.0]).into_array(),
    )?
    .into_array();
    let zero = ConstantArray::new(0.0f64, 4).into_array();

    let result = compare_with(values, zero, CompareOperator::Eq, DATAFUSION)?;

    assert_arrays_eq!(result, BoolArray::from_iter([true; 4]), ctx);
    Ok(())
}

/// Structs compare field by field, and each float field compares in the mode. The rows are
/// `(-0.0, 1) ? (0.0, 1)`, `(NaN, 1) ? (NaN, 2)`, `(-NaN, 1) ? (NaN, 1)`, `(NaN, 1) ? (inf, 1)`
/// and `(1.0, 1) ? (1.0, 2)`. An unordered float field makes the rows unordered.
#[rstest]
#[case::total_eq(CompareMode::TOTAL_ORDER, CompareOperator::Eq, [false, false, false, false, false])]
#[case::total_lt(CompareMode::TOTAL_ORDER, CompareOperator::Lt, [true, true, true, false, true])]
#[case::datafusion_eq(DATAFUSION, CompareOperator::Eq, [true, false, false, false, false])]
#[case::spark_eq(SPARK, CompareOperator::Eq, [true, false, true, false, false])]
#[case::spark_lt(SPARK, CompareOperator::Lt, [false, true, false, false, true])]
#[case::spark_gt(SPARK, CompareOperator::Gt, [false, false, false, true, false])]
#[case::pyarrow_eq(PYARROW, CompareOperator::Eq, [true, false, false, false, false])]
#[case::pyarrow_not_eq(PYARROW, CompareOperator::NotEq, [false, true, true, true, true])]
#[case::pyarrow_lt(PYARROW, CompareOperator::Lt, [false, false, false, false, true])]
#[case::pyarrow_gte(PYARROW, CompareOperator::Gte, [true, false, false, false, false])]
fn compare_mode_struct_floats(
    #[case] mode: CompareMode,
    #[case] op: CompareOperator,
    #[case] expected: [bool; 5],
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let lhs = StructArray::from_fields(&[
        (
            "a",
            PrimitiveArray::from_iter([-0.0f64, f64::NAN, -f64::NAN, f64::NAN, 1.0]).into_array(),
        ),
        (
            "b",
            PrimitiveArray::from_iter([1i32, 1, 1, 1, 1]).into_array(),
        ),
    ])?
    .into_array();
    let rhs = StructArray::from_fields(&[
        (
            "a",
            PrimitiveArray::from_iter([0.0f64, f64::NAN, f64::NAN, f64::INFINITY, 1.0])
                .into_array(),
        ),
        (
            "b",
            PrimitiveArray::from_iter([1i32, 2, 1, 1, 2]).into_array(),
        ),
    ])?
    .into_array();

    let result = compare_with(lhs, rhs, op, mode)?;

    assert_arrays_eq!(result, BoolArray::from_iter(expected), ctx);
    Ok(())
}

/// Lists compare element by element in the mode. The rows are `[-0.0, NaN] ? [0.0, NaN]` and
/// `[NaN] ? [NaN, 1.0]`.
#[rstest]
#[case::total_eq(CompareMode::TOTAL_ORDER, CompareOperator::Eq, [false, false])]
#[case::spark_eq(SPARK, CompareOperator::Eq, [true, false])]
#[case::spark_lt(SPARK, CompareOperator::Lt, [false, true])]
#[case::pyarrow_eq(PYARROW, CompareOperator::Eq, [false, false])]
#[case::pyarrow_lt(PYARROW, CompareOperator::Lt, [false, false])]
#[case::pyarrow_not_eq(PYARROW, CompareOperator::NotEq, [true, true])]
fn compare_mode_list_floats(
    #[case] mode: CompareMode,
    #[case] op: CompareOperator,
    #[case] expected: [bool; 2],
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let lhs = ListArray::try_new(
        PrimitiveArray::from_iter([-0.0f64, f64::NAN, f64::NAN]).into_array(),
        PrimitiveArray::from_iter([0i32, 2, 3]).into_array(),
        Validity::NonNullable,
        ctx,
    )?
    .into_array();
    let rhs = ListArray::try_new(
        PrimitiveArray::from_iter([0.0f64, f64::NAN, f64::NAN, 1.0]).into_array(),
        PrimitiveArray::from_iter([0i32, 2, 4]).into_array(),
        Validity::NonNullable,
        ctx,
    )?
    .into_array();

    let result = compare_with(lhs, rhs, op, mode)?;

    assert_arrays_eq!(result, BoolArray::from_iter(expected), ctx);
    Ok(())
}

#[rstest]
#[case::total_order(CompareMode::TOTAL_ORDER, CompareOperator::Lt, 0.0, true)]
#[case::zeros_equal_nonzero(DATAFUSION, CompareOperator::Lt, 1.0, true)]
#[case::zeros_equal_zero(DATAFUSION, CompareOperator::Eq, 0.0, false)]
#[case::zeros_equal_nan(DATAFUSION, CompareOperator::Gt, f64::NAN, true)]
#[case::canonical_eq(SPARK, CompareOperator::Eq, 1.0, true)]
#[case::canonical_order(SPARK, CompareOperator::Lt, 1.0, false)]
#[case::canonical_nan(SPARK, CompareOperator::Eq, f64::NAN, false)]
#[case::ieee_not_eq(PYARROW, CompareOperator::NotEq, 1.0, true)]
#[case::ieee_order(PYARROW, CompareOperator::Gte, 1.0, false)]
fn compare_mode_agrees_with_total_order(
    #[case] mode: CompareMode,
    #[case] op: CompareOperator,
    #[case] constant: f64,
    #[case] expected: bool,
) {
    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);

    assert_eq!(
        mode.agrees_with_total_order(op, &dtype, Some(&Scalar::from(constant))),
        expected
    );
    assert!(mode.agrees_with_total_order(
        op,
        &DType::Primitive(PType::I64, Nullability::NonNullable),
        None
    ));
}

#[rstest]
#[case::default(CompareOptions::from(CompareOperator::Eq))]
#[case::unspecified(CompareOptions::new(CompareOperator::Lt, CompareMode::UNSPECIFIED))]
#[case::total_order(CompareOptions::new(CompareOperator::Eq, CompareMode::TOTAL_ORDER))]
#[case::datafusion(CompareOptions::new(CompareOperator::Lt, DATAFUSION))]
#[case::pyarrow(CompareOptions::new(CompareOperator::NotEq, PYARROW))]
#[case::spark(CompareOptions::new(CompareOperator::Gt, SPARK))]
fn compare_options_round_trip(#[case] options: CompareOptions) -> VortexResult<()> {
    let bytes = Compare
        .serialize(&options)?
        .vortex_expect("compare options serialize");

    let decoded = Compare.deserialize(&bytes, &SESSION)?;
    assert_eq!(decoded, options);
    if decoded.compare_mode() == CompareMode::UNSPECIFIED {
        let int = DType::Primitive(PType::I64, Nullability::NonNullable);
        let float = DType::Primitive(PType::F64, Nullability::NonNullable);
        assert_eq!(
            Compare.return_dtype(&decoded, &[int.clone(), int])?,
            DType::Bool(Nullability::NonNullable)
        );
        assert!(
            Compare
                .return_dtype(&decoded, &[float.clone(), float])
                .is_err()
        );
    }
    Ok(())
}

/// Legacy options written before the `mode` field existed (`mode: None`) compare in total order,
/// including over floats.
#[test]
fn compare_options_without_mode_use_total_order() -> VortexResult<()> {
    let bytes = pb::CompareOpts {
        op: pb::compare_opts::CompareOp::Lt.into(),
        mode: None,
    }
    .encode_to_vec();

    let options = Compare.deserialize(&bytes, &SESSION)?;
    assert_eq!(
        options,
        CompareOptions::new(CompareOperator::Lt, CompareMode::TOTAL_ORDER)
    );
    let float = DType::Primitive(PType::F64, Nullability::NonNullable);
    assert_eq!(
        Compare.return_dtype(&options, &[float.clone(), float])?,
        DType::Bool(Nullability::NonNullable)
    );
    Ok(())
}

/// An explicit empty `CompareMode` deserializes as [`CompareMode::UNSPECIFIED`], allowing
/// non-float comparisons while rejecting float comparisons.
#[test]
fn compare_options_with_empty_mode_reject_float_comparisons() -> VortexResult<()> {
    let bytes = pb::CompareOpts {
        op: pb::compare_opts::CompareOp::Lt.into(),
        mode: Some(pb::CompareMode { orders: vec![] }),
    }
    .encode_to_vec();

    let options = Compare.deserialize(&bytes, &SESSION)?;
    assert_eq!(
        options,
        CompareOptions::new(CompareOperator::Lt, CompareMode::UNSPECIFIED)
    );

    let int = DType::Primitive(PType::I64, Nullability::NonNullable);
    assert_eq!(
        Compare.return_dtype(&options, &[int.clone(), int])?,
        DType::Bool(Nullability::NonNullable)
    );

    let float = DType::Primitive(PType::F64, Nullability::NonNullable);
    let error = Compare
        .return_dtype(&options, &[float.clone(), float])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires an explicit float order"),
        "{error}"
    );
    Ok(())
}

/// A later version can write an order that this version does not know: a new float order, or the
/// order of another type, which decodes as an entry without a value. The read must fail, because
/// a comparison in another order gives wrong rows. Duplicate orders are also invalid.
#[rstest]
#[case::unknown_float_order(vec![float_order(99)], "unknown float order code: 99")]
#[case::unknown_type(
    vec![float_order(0), pb::compare_mode::TypeOrder { order: None }],
    "compare mode has the order of an unknown type"
)]
#[case::two_float_orders(
    vec![float_order(0), float_order(2)],
    "compare mode has more than one float order"
)]
fn compare_options_reject_invalid_mode(
    #[case] orders: Vec<pb::compare_mode::TypeOrder>,
    #[case] message: &str,
) {
    let bytes = pb::CompareOpts {
        op: pb::compare_opts::CompareOp::Eq.into(),
        mode: Some(pb::CompareMode { orders }),
    }
    .encode_to_vec();

    let error = Compare.deserialize(&bytes, &SESSION).unwrap_err();

    assert!(error.to_string().contains(message), "{error}");
}

/// A later version writes the order of another type with a field of `TypeOrder` that this version
/// does not know. Prost decodes that entry as an entry without a value, so the read fails.
#[test]
fn compare_options_reject_unknown_type_order_field() {
    // `CompareOpts { op: Eq, mode: { orders: [{ float: ZerosEqual }, { <field 2>: 1 }] } }`.
    let bytes = [
        0x12, 0x08, // Field 2 `mode`, 8 bytes.
        0x0a, 0x02, 0x08, 0x00, // Field 1 `orders`: field 1 `float` = 0.
        0x0a, 0x02, 0x10, 0x01, // Field 1 `orders`: unknown field 2 = 1.
    ];

    let error = Compare.deserialize(&bytes, &SESSION).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("compare mode has the order of an unknown type"),
        "{error}"
    );
}

/// The entry of a compare mode that holds the float order with the proto code `code`.
fn float_order(code: i32) -> pb::compare_mode::TypeOrder {
    pb::compare_mode::TypeOrder {
        order: Some(pb::compare_mode::type_order::Order::Float(code)),
    }
}

#[rstest]
#[case::eq(CompareOperator::Eq,       [true,  false, false, false, false])]
#[case::ne(CompareOperator::NotEq,    [false, true,  true,  true,  true])]
#[case::lt(CompareOperator::Lt,       [false, true,  false, true,  false])]
#[case::lte(CompareOperator::Lte,     [true,  true,  false, true,  false])]
#[case::gt(CompareOperator::Gt,       [false, false, true,  false, true])]
#[case::gte(CompareOperator::Gte,     [true,  false, true,  false, true])]
fn fixed_size_binary_compare_all_operators(
    #[case] op: CompareOperator,
    #[case] expected: [bool; 5],
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = FixedSizeBinaryArray::from_iter(
        [
            b"\x01\x02", // Equal.
            b"\x01\x02", // Prefix tie broken by second byte.
            b"\x02\x00", // Greater in first byte.
            b"\x7f\xff", // Unsigned byte order: 0x7f < 0x80.
            b"\xff\x00", // Greater in first byte (0xff > 0x00).
        ],
        2,
    )
    .into_array();
    let rhs = FixedSizeBinaryArray::from_iter(
        [
            b"\x01\x02", //
            b"\x01\x03", //
            b"\x01\xff", //
            b"\x80\x00", //
            b"\x00\xff", //
        ],
        2,
    )
    .into_array();

    let result = lhs.compare(rhs, op, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(result, BoolArray::from_iter(expected), &mut ctx);

    // Array vs constant and constant vs array must match scalar ordering.
    let pivot = ConstantArray::new(
        Scalar::fixed_size_binary(b"\x02\x00".to_vec(), Nullability::NonNullable),
        5,
    )
    .into_array();
    let expected_vs_pivot: Vec<bool> = [
        b"\x01\x02",
        b"\x01\x02",
        b"\x02\x00",
        b"\x7f\xff",
        b"\xff\x00",
    ]
    .into_iter()
    .map(|row| match op {
        CompareOperator::Eq => row == b"\x02\x00",
        CompareOperator::NotEq => row != b"\x02\x00",
        CompareOperator::Lt => row < b"\x02\x00",
        CompareOperator::Lte => row <= b"\x02\x00",
        CompareOperator::Gt => row > b"\x02\x00",
        CompareOperator::Gte => row >= b"\x02\x00",
    })
    .collect();

    let lhs_vs_const = lhs.compare(pivot.clone(), op, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        lhs_vs_const,
        BoolArray::from_iter(expected_vs_pivot.clone()),
        &mut ctx
    );

    let const_vs_lhs = pivot.compare(lhs, op.swap(), CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        const_vs_lhs,
        BoolArray::from_iter(expected_vs_pivot),
        &mut ctx
    );

    Ok(())
}

#[test]
fn fixed_size_binary_compare_nulls_and_empty() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = FixedSizeBinaryArray::from_option_iter(
        [
            Some(b"aa"), // Both valid, less.
            None,        // Left null.
            Some(b"cc"), // Right null.
            None,        // Both null.
            Some(b"dd"), // Both valid, equal.
        ],
        2,
    )
    .into_array();
    let rhs = FixedSizeBinaryArray::from_option_iter(
        [
            Some(b"ab"), //
            Some(b"bb"), //
            None,        //
            None,        //
            Some(b"dd"), //
        ],
        2,
    )
    .into_array();

    let lt = lhs.compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        lt,
        BoolArray::from_iter([Some(true), None, None, None, Some(false)]),
        &mut ctx
    );

    let eq = lhs.compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        eq,
        BoolArray::from_iter([Some(false), None, None, None, Some(true)]),
        &mut ctx
    );

    let empty = FixedSizeBinaryArray::from_iter(Vec::<&[u8]>::new(), 3).into_array();
    let empty_eq = empty
        .clone()
        .compare(empty, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(empty_eq, BoolArray::from_iter(Vec::<bool>::new()), &mut ctx);

    Ok(())
}

#[test]
fn fixed_size_binary_compare_zero_width() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs = FixedSizeBinaryArray::from_option_iter([Some(&b""[..]), None, Some(&b""[..])], 0)
        .into_array();
    let rhs = FixedSizeBinaryArray::from_option_iter([Some(&b""[..]), Some(&b""[..]), None], 0)
        .into_array();

    let eq = lhs.compare(rhs.clone(), CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(eq, BoolArray::from_iter([Some(true), None, None]), &mut ctx);

    let lt = lhs.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        lt,
        BoolArray::from_iter([Some(false), None, None]),
        &mut ctx
    );

    let constant = ConstantArray::new(
        Scalar::fixed_size_binary(Vec::<u8>::new(), Nullability::NonNullable),
        3,
    )
    .into_array();
    let gte = lhs.compare(constant, CompareOperator::Gte, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        gte,
        BoolArray::from_iter([Some(true), None, Some(true)]),
        &mut ctx
    );

    Ok(())
}

#[test]
fn fixed_size_binary_compare_mismatched_width_errors() {
    let width_two = FixedSizeBinaryArray::from_iter([b"ab"], 2).into_array();
    let width_three = FixedSizeBinaryArray::from_iter([b"abc"], 3).into_array();
    let var_bin = VarBinViewArray::from_iter_bin([b"ab".as_slice()]).into_array();

    assert!(
        width_two
            .compare(width_three, CompareOperator::Eq, CompareMode::TOTAL_ORDER)
            .is_err()
    );
    assert!(
        width_two
            .compare(var_bin, CompareOperator::Eq, CompareMode::TOTAL_ORDER)
            .is_err()
    );
}

#[test]
fn fixed_size_binary_compare_nested() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let lhs_struct = StructArray::try_new(
        FieldNames::from(["bytes", "empty"]),
        vec![
            FixedSizeBinaryArray::from_option_iter(
                [
                    Some(b"\x01\x02"),
                    Some(b"\x7f\x00"),
                    None,
                    Some(b"\x01\x02"),
                ],
                2,
            )
            .into_array(),
            FixedSizeBinaryArray::from_iter([&b""[..]; 4], 0).into_array(),
        ],
        4,
        Validity::NonNullable,
    )?
    .into_array();
    let rhs_struct = StructArray::try_new(
        FieldNames::from(["bytes", "empty"]),
        vec![
            FixedSizeBinaryArray::from_option_iter(
                [
                    Some(b"\x01\x02"),
                    Some(b"\x80\x00"),
                    Some(b"\x00\x00"),
                    None,
                ],
                2,
            )
            .into_array(),
            FixedSizeBinaryArray::from_iter([&b""[..]; 4], 0).into_array(),
        ],
        4,
        Validity::NonNullable,
    )?
    .into_array();

    // Row 0: equal; row 1: 0x7f < 0x80; row 2: null < non-null; row 3: non-null > null.
    let lt = lhs_struct.compare(rhs_struct, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(
        lt,
        BoolArray::from_iter([false, true, true, false]),
        &mut ctx
    );

    Ok(())
}

#[test]
fn comparable_fixed_size_binary() -> VortexResult<()> {
    let fsb = DType::FixedSizeBinary(4, Nullability::NonNullable);
    let zero_width = DType::FixedSizeBinary(0, Nullability::Nullable);
    let list_fsb = DType::List(Arc::new(fsb.clone()), Nullability::NonNullable);
    let fsl_fsb = DType::FixedSizeList(Arc::new(fsb.clone()), 2, Nullability::NonNullable);
    let struct_fsb = DType::struct_([("a", fsb.clone())], Nullability::NonNullable);
    let map_fsb = DType::map(
        fsb.clone(),
        DType::FixedSizeBinary(2, Nullability::Nullable),
        false,
        Nullability::NonNullable,
    )?;

    assert!(comparable(&fsb));
    assert!(comparable(&zero_width));
    assert!(comparable(&list_fsb));
    assert!(comparable(&fsl_fsb));
    assert!(comparable(&struct_fsb));
    assert!(comparable(&map_fsb));

    let opts = CompareOptions::from(CompareOperator::Lt);
    assert!(Compare.supports(&|_, _| false, &opts, &[fsb.clone(), fsb.as_nullable()]));
    assert!(!Compare.supports(
        &|_, _| false,
        &opts,
        &[fsb, DType::FixedSizeBinary(8, Nullability::NonNullable)]
    ));
    assert!(!comparable(&DType::Variant(Nullability::NonNullable)));

    Ok(())
}

#[test]
fn unspecified_order_rejects_empty_and_null_float_arrays() {
    let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
    for len in [0, 1] {
        let array = ConstantArray::new(Scalar::null(dtype.clone()), len).into_array();
        let error = Compare::try_new(
            array.clone(),
            array,
            CompareOperator::Eq,
            CompareMode::default(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires an explicit float order"),
            "{error}"
        );
    }
}

#[test]
fn float_order_is_required_inside_nested_types() -> VortexResult<()> {
    let float = DType::Primitive(PType::F64, Nullability::NonNullable);
    let integer = DType::Primitive(PType::I64, Nullability::NonNullable);
    let compare = |dtype: DType, mode| {
        let array = ConstantArray::new(Scalar::null(dtype), 1).into_array();
        Compare::try_new(array.clone(), array, CompareOperator::Eq, mode)
    };
    for dtype in [
        DType::List(Arc::new(float.clone()), Nullability::Nullable),
        DType::struct_([("value", float)], Nullability::Nullable),
    ] {
        assert!(compare(dtype.clone(), CompareMode::default()).is_err());
        compare(dtype, CompareMode::TOTAL_ORDER)?;
    }
    let ints = DType::List(Arc::new(integer), Nullability::Nullable);
    compare(ints, CompareMode::default())?;
    Ok(())
}
