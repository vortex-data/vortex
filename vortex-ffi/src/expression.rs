// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ptr;
use std::slice;
use std::sync::Arc;

use vortex::dtype::DType;
use vortex::dtype::FieldName;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::expr::Expression;
use vortex::expr::and_collect;
use vortex::expr::binary;
use vortex::expr::get_item;
use vortex::expr::in_list;
use vortex::expr::is_not_null;
use vortex::expr::is_null;
use vortex::expr::like;
use vortex::expr::list_contains;
use vortex::expr::lit;
use vortex::expr::not;
use vortex::expr::or_collect;
use vortex::expr::root;
use vortex::expr::select;
use vortex::scalar::NumericOperator;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::operators::BinaryOperator;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareOperator;

use crate::box_wrapper;
use crate::dtype::vx_dtype;
use crate::error::ClassifiedError;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::vx_error;
use crate::error::vx_error_code;
use crate::scalar::vx_scalar;
use crate::string::vx_view;
use crate::to_field_names;

// Expressions are Arc'ed inside
box_wrapper!(
    /// A node in a Vortex expression tree.
    ///
    /// Expressions represent scalar computations that can be performed on
    /// data. Each expression consists of an encoding (vtable), heap-allocated
    /// metadata, and child expressions.
    ///
    /// Operations on expressions don't take ownership of input values, and so
    /// input values must be freed by the caller.
    Expression,
    vx_expression
);

/// Create a root expression. A root expression, applied to an array in
/// vx_array_apply, takes the array itself as opposed to functions like
/// vx_expression_column or vx_expression_select which take the array's parts.
///
/// Example:
///
/// const vx_array* array = ...;
/// vx_expression* root = vx_expression_root();
/// const vx_error* error = NULL;
/// vx_array* applied_array = vx_array_apply(array, root, &error);
/// // array and applied_array are identical
/// vx_array_free(applied_array);
/// vx_expression_free(root);
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_root() -> *mut vx_expression {
    vx_expression::new(root())
}

/// Increase reference count on vx_expression
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_clone(ptr: *const vx_expression) -> *mut vx_expression {
    let Ok(expr) = vx_expression::try_as_ref(ptr) else {
        return ptr::null_mut();
    };
    vx_expression::new(expr.clone())
}

/// Bind and optimize a filter against an input dtype without reading any rows.
///
/// Returns 0 on success, or 1 and writes `err` on failure. Binding and optimization
/// failures have the Compute category; a non-boolean result is InvalidArgument.
/// The expression and dtype remain borrowed. This validates the filter even for empty scans;
/// failures that depend on row values can still occur during execution.
///
/// # Safety
///
/// `expression` and `dtype` must be null or live borrowed handles. `err` must be null
/// or writable for one error pointer. Null input handles return InvalidArgument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_validate_filter(
    expression: *const vx_expression,
    dtype: *const vx_dtype,
    err: *mut *mut vx_error,
) -> i32 {
    try_or(err, 1, || {
        vortex_ensure!(!expression.is_null(), External: invalid_argument("null filter expression"));
        vortex_ensure!(!dtype.is_null(), External: invalid_argument("null filter input dtype"));
        let filter = vx_expression::as_ref(expression)
            .bind(vx_dtype::as_ref(dtype))
            .and_then(|filter| filter.optimize_recursive())
            .map_err(|error| vortex_err!(External: ClassifiedError(vx_error_code::VX_ERROR_CODE_COMPUTE, error)))?;
        vortex_ensure!(
            matches!(filter.dtype(), DType::Bool(_)),
            External: invalid_argument(format!("Vortex filter must return Bool, got {}", filter.dtype())));
        Ok(0)
    })
}

/// Create a literal expression from a scalar.
///
/// Literal expressions are useful for constants in expression trees, especially scan
/// predicates. For example, a caller can compare a column expression to a scalar
/// threshold and pass the resulting predicate to `vx_data_source_scan`.
///
/// Example:
///
/// vx_error* error = NULL;
/// const vx_data_source* data_source = ...;
///
/// vx_expression* root = vx_expression_root();
/// vx_expression* age = vx_expression_get_item("age", root);
///
/// vx_scalar* threshold_scalar = vx_scalar_new_u8(50, false);
/// vx_expression* threshold = vx_expression_literal(threshold_scalar, &error);
/// vx_scalar_free(threshold_scalar);
///
/// vx_expression* predicate = vx_expression_binary(VX_OPERATOR_GTE, age, threshold);
/// vx_scan_options options = {};
/// options.filter = predicate;
///
/// vx_scan* scan = vx_data_source_scan(data_source, &options, NULL, &error);
///
/// vx_scan_free(scan);
/// vx_expression_free(predicate);
/// vx_expression_free(threshold);
/// vx_expression_free(age);
/// vx_expression_free(root);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_literal(
    scalar: *const vx_scalar,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    try_or(err, ptr::null_mut(), || {
        Ok(vx_expression::new(lit(
            vx_scalar::try_as_ref(scalar)?.clone()
        )))
    })
}

/// Create an expression that selects (includes) specific fields from a child
/// expression. Child expression must have a DTYPE_STRUCT dtype. Errors in
/// vx_array_apply if the child expression doesn't have a specified field.
///
/// Returns a DTYPE_STRUCT array with selected fields.
/// Returns NULL if `child` is NULL, `names` is NULL with `len > 0`, or any field name is not
/// valid UTF-8. Use `vx_expression_select_checked` to receive an error.
///
/// Example:
///
/// vx_expression* root = vx_expression_root();
/// vx_view names[] = {{"name", 4}, {"age", 3}};
/// vx_expression* select = vx_expression_select(names, 2, root);
/// vx_expression_free(select);
/// vx_expression_free(root);
///
/// # Safety
///
/// `names` must be valid for `len` views (or NULL when `len == 0`), with each view
/// valid for its byte length. `child` must be NULL or a live expression.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_select(
    names: *const vx_view,
    len: usize,
    child: *const vx_expression,
) -> *mut vx_expression {
    // SAFETY: The caller supplies the same borrowed inputs required by the checked variant.
    unsafe { vx_expression_select_checked(names, len, child, ptr::null_mut()) }
}

/// Create a field-selection expression, reporting invalid names or a NULL child
/// as InvalidArgument through `err` and returning NULL. Missing fields are
/// reported when binding or applying the expression.
///
/// # Safety
///
/// `names` must be valid for `len` views (or NULL when `len == 0`), with each view
/// valid for its byte length. `child` must be NULL or a live expression. `err` must
/// be NULL or point to writable storage for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_select_checked(
    names: *const vx_view,
    len: usize,
    child: *const vx_expression,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    try_or(err, ptr::null_mut(), || {
        vortex_ensure!(!child.is_null(), External: invalid_argument("null child expression"));
        let names = unsafe { to_field_names(names, len) }
            .map_err(|error| vortex_err!(External: invalid_argument(format!("invalid select names: {error}"))))?;
        Ok(vx_expression::new(select(
            names,
            vx_expression::as_ref(child).clone(),
        )))
    })
}

/// Create an AND expression for multiple child expressions.
/// Returns NULL if `len == 0` or `expressions` is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_and(
    expressions: *const *const vx_expression,
    len: usize,
) -> *mut vx_expression {
    if len == 0 || expressions.is_null() {
        return ptr::null_mut();
    }
    let slice = unsafe { slice::from_raw_parts(expressions, len) };
    let Ok(children) = slice
        .iter()
        .map(|x| vx_expression::try_as_ref(*x).cloned())
        .collect::<Result<Vec<_>, _>>()
    else {
        return ptr::null_mut();
    };
    match and_collect(children) {
        Some(expr) => vx_expression::new(expr),
        None => ptr::null_mut(),
    }
}

/// Create an OR disjunction expression for multiple child expressions.
/// Returns NULL if `len == 0` or `expressions` is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_or(
    expressions: *const *const vx_expression,
    len: usize,
) -> *mut vx_expression {
    if len == 0 || expressions.is_null() {
        return ptr::null_mut();
    }
    let slice = unsafe { slice::from_raw_parts(expressions, len) };
    let Ok(children) = slice
        .iter()
        .map(|x| vx_expression::try_as_ref(*x).cloned())
        .collect::<Result<Vec<_>, _>>()
    else {
        return ptr::null_mut();
    };
    match or_collect(children) {
        Some(expr) => vx_expression::new(expr),
        None => ptr::null_mut(),
    }
}

/// Equalities, inequalities, and boolean operations over possibly null values.
/// For most operations, if either side is null, the result is null.
/// VX_OPERATOR_KLEENE_AND, VX_OPERATOR_KLEENE_OR obey Kleene (three-valued)
/// logic
#[repr(C)]
#[allow(dead_code, reason = "C callers construct the variants")]
pub enum vx_binary_operator {
    /// Expressions are equal.
    VX_OPERATOR_EQ = 0,
    /// Expressions are not equal.
    VX_OPERATOR_NOT_EQ = 1,
    /// Expression is greater than another
    VX_OPERATOR_GT = 2,
    /// Expression is greater or equal to another
    VX_OPERATOR_GTE = 3,
    /// Expression is less than another
    VX_OPERATOR_LT = 4,
    /// Expression is less or equal to another
    VX_OPERATOR_LTE = 5,
    /// Boolean AND /\.
    VX_OPERATOR_KLEENE_AND = 6,
    /// Boolean OR \/.
    VX_OPERATOR_KLEENE_OR = 7,
    /// The sum of the arguments.
    /// Errors at runtime if the sum would overflow or underflow.
    VX_OPERATOR_ADD = 8,
    /// The difference between the arguments.
    /// Errors at runtime if the sum would overflow or underflow.
    /// The result is null at any index where either input is null.
    VX_OPERATOR_SUB = 9,
    /// Multiply two numbers
    VX_OPERATOR_MUL = 10,
    /// Divide the left side by the right side
    VX_OPERATOR_DIV = 11,
}

impl From<vx_binary_operator> for BinaryOperator {
    fn from(operator: vx_binary_operator) -> Self {
        match operator {
            vx_binary_operator::VX_OPERATOR_EQ => Self::Compare(CompareOperator::Eq),
            vx_binary_operator::VX_OPERATOR_NOT_EQ => Self::Compare(CompareOperator::NotEq),
            vx_binary_operator::VX_OPERATOR_GT => Self::Compare(CompareOperator::Gt),
            vx_binary_operator::VX_OPERATOR_GTE => Self::Compare(CompareOperator::Gte),
            vx_binary_operator::VX_OPERATOR_LT => Self::Compare(CompareOperator::Lt),
            vx_binary_operator::VX_OPERATOR_LTE => Self::Compare(CompareOperator::Lte),
            vx_binary_operator::VX_OPERATOR_KLEENE_AND => Self::Boolean(BooleanOperator::And),
            vx_binary_operator::VX_OPERATOR_KLEENE_OR => Self::Boolean(BooleanOperator::Or),
            vx_binary_operator::VX_OPERATOR_ADD => Self::Numeric(NumericOperator::Add),
            vx_binary_operator::VX_OPERATOR_SUB => Self::Numeric(NumericOperator::Sub),
            vx_binary_operator::VX_OPERATOR_MUL => Self::Numeric(NumericOperator::Mul),
            vx_binary_operator::VX_OPERATOR_DIV => Self::Numeric(NumericOperator::Div),
        }
    }
}

/// Create a binary expression for two expressions of form lhs OP rhs.
///
/// Example for a binary sum:
///
/// vx_expression* age = vx_expression_column("age");
/// vx_expression* height = vx_expression_column("height");
/// vx_expression* sum = vx_expression_binary(VX_OPERATOR_ADD, age, height);
/// vx_expression_free(sum);
/// vx_expression_free(height);
/// vx_expression_free(age);
///
/// Example for a binary equality function:
///
/// vx_expression* vx_expression_eq(
///     const vx_expression* lhs,
///     const vx_expression* rhs
/// ) {
///     return vx_expression_binary(VX_OPERATOR_EQ, lhs, rhs);
/// }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_binary(
    operator: vx_binary_operator,
    lhs: *const vx_expression,
    rhs: *const vx_expression,
) -> *mut vx_expression {
    let (Ok(lhs), Ok(rhs)) = (
        vx_expression::try_as_ref(lhs),
        vx_expression::try_as_ref(rhs),
    ) else {
        return ptr::null_mut();
    };
    vx_expression::new(binary(
        BinaryOperator::from(operator),
        lhs.clone(),
        rhs.clone(),
    ))
}

/// Create a logical NOT of the child expression.
///
/// Returns the logical negation of the input boolean expression.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_not(child: *const vx_expression) -> *mut vx_expression {
    let Ok(child) = vx_expression::try_as_ref(child) else {
        return ptr::null_mut();
    };
    vx_expression::new(not(child.clone()))
}

/// Create an expression that checks for null values.
///
/// Returns a boolean array indicating which positions contain null values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_is_null(child: *const vx_expression) -> *mut vx_expression {
    let Ok(child) = vx_expression::try_as_ref(child) else {
        return ptr::null_mut();
    };
    vx_expression::new(is_null(child.clone()))
}

/// Create a non-nullable boolean expression that is true where the child is not null.
/// Borrows `child`; returns an owned expression or null with an optional error.
///
/// # Safety
///
/// `child` must be null or a live borrowed expression. Non-null `err` must be writable for one
/// error pointer. Free returned expressions with `vx_expression_free` and errors with
/// `vx_error_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_is_not_null(
    child: *const vx_expression,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    try_or(err, ptr::null_mut(), || {
        vortex_ensure!(!child.is_null(), "null child expression");
        Ok(vx_expression::new(is_not_null(
            vx_expression::as_ref(child).clone(),
        )))
    })
}

/// Create `needle IN (list)` with the following null semantics:
/// - A null needle or null list yields null, including a null needle with an empty list.
/// - Otherwise, a matching value yields true, even if the list also contains null.
/// - A non-match yields null if the list contains a null element, otherwise false.
///
/// Vortex defines an empty list as false for a non-null needle and null for a null needle.
/// Negation preserves that null. SQL consumers must fold empty IN/NOT IN before pushdown
/// when their empty-list semantics differ.
/// Floats match by bit pattern: -0.0 differs from +0.0, and NaN matches only the same payload.
/// Callers must decline float IN/NOT IN pushdown unless every list element is non-zero and non-NaN.
/// The list must be a literal with a List dtype; other expressions return an error at construction.
/// Callers must match its element dtype to the needle's dtype, ignoring nullability, before pushdown.
/// Mismatches surface in `vx_array_apply`, or at partition execution for scan filters (for example,
/// in a partition-scan entry point or `vx_partition_next`).
/// Borrows both inputs; returns an owned expression or null with an optional error.
///
/// # Safety
///
/// `needle` and `list` must be null or live borrowed expressions. Non-null `err` must be writable
/// for one error pointer. Free returned expressions with `vx_expression_free` and errors with
/// `vx_error_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_in_list(
    needle: *const vx_expression,
    list: *const vx_expression,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    try_or(err, ptr::null_mut(), || {
        vortex_ensure!(!needle.is_null(), "null needle expression");
        vortex_ensure!(!list.is_null(), "null list expression");
        let list = vx_expression::as_ref(list);
        let scalar = list
            .as_opt::<Literal>()
            .ok_or_else(|| vortex_err!("IN list argument must be a literal"))?;
        vortex_ensure!(
            matches!(scalar.dtype(), DType::List(..)),
            "IN list argument must have a List dtype"
        );
        Ok(vx_expression::new(in_list(
            vx_expression::as_ref(needle).clone(),
            list.clone(),
        )))
    })
}

/// Create a checked SQL IN expression. See `vx_expression_in_list` for
/// literal-list requirements and null and floating-point comparison semantics.
///
/// # Safety
///
/// Non-NULL inputs must be live expression handles. A non-NULL `err` must
/// point to writable storage for one error pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_in(
    needle: *const vx_expression,
    list: *const vx_expression,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    // SAFETY: Both entry points take the same borrowed handles and optional error output.
    unsafe { vx_expression_in_list(needle, list, err) }
}

/// Create a case-sensitive, non-negated LIKE expression.
///
/// `%` matches any sequence and `_` matches one character. Backslash escapes the next
/// pattern character. A null input or pattern yields null. Input and pattern must have
/// Utf8 dtypes; incompatible types fail filter validation or application.
/// Borrows and clones both inputs; they may be freed after this call. Returns an owned
/// expression, or null with an optional error.
///
/// # Safety
///
/// `child` and `pattern` must be null or live borrowed expressions. Non-null `err` must
/// be writable for one error pointer. Free returned expressions with `vx_expression_free`
/// and errors with `vx_error_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_like(
    child: *const vx_expression,
    pattern: *const vx_expression,
    err: *mut *mut vx_error,
) -> *mut vx_expression {
    try_or(err, ptr::null_mut(), || {
        vortex_ensure!(!child.is_null(), External: invalid_argument("null child expression"));
        vortex_ensure!(!pattern.is_null(), External: invalid_argument("null pattern expression"));
        Ok(vx_expression::new(like(
            vx_expression::as_ref(child).clone(),
            vx_expression::as_ref(pattern).clone(),
        )))
    })
}

/// Create an expression that extracts a named field from a struct expression.
/// Child expression must have a DTYPE_STRUCT dtype.
/// Errors in vx_array_apply if the root array doesn't have a specified field.
///
/// Accesses the specified field from the result of the child expression.
///
/// Example: if child is Struct { name=u8, age=u16 } and we do
/// vx_expression_get_item("name", child), output type will be DTYPE_U8
///
/// "item" is copied. Returns NULL if "item" is not valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_get_item(
    item: vx_view,
    child: *const vx_expression,
) -> *mut vx_expression {
    let Ok(child) = vx_expression::try_as_ref(child) else {
        return ptr::null_mut();
    };
    let Ok(item) = (unsafe { item.as_str() }) else {
        return ptr::null_mut();
    };
    let item: Arc<str> = Arc::from(item);
    let item: FieldName = item.into();
    vx_expression::new(get_item(item, child.clone()))
}

/// Create an expression that checks if a value is contained in a list.
///
/// Returns a boolean array indicating whether the value appears in each list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_list_contains(
    list: *const vx_expression,
    value: *const vx_expression,
) -> *mut vx_expression {
    let (Ok(list), Ok(value)) = (
        vx_expression::try_as_ref(list),
        vx_expression::try_as_ref(value),
    ) else {
        return ptr::null_mut();
    };
    vx_expression::new(list_contains(list.clone(), value.clone()))
}

#[cfg(test)]
mod tests {
    use std::ptr;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::ListArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::expr::ArrayExprExt;
    use vortex::expr::Expression;
    use vortex::expr::get_item;
    use vortex::expr::in_list;
    use vortex::expr::is_not_null;
    use vortex::expr::lit;
    use vortex::expr::root;
    use vortex::scalar::Scalar;
    use vortex::session::VortexSession;

    use crate::array::vx_array;
    use crate::array::vx_array_apply;
    use crate::array::vx_array_free;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::error::vx_error_code;
    use crate::error::vx_error_free;
    use crate::error::vx_error_get_code;
    use crate::error::vx_error_message;
    use crate::expression::vx_binary_operator;
    use crate::expression::vx_expression;
    use crate::expression::vx_expression_and;
    use crate::expression::vx_expression_binary;
    use crate::expression::vx_expression_clone;
    use crate::expression::vx_expression_free;
    use crate::expression::vx_expression_get_item;
    use crate::expression::vx_expression_in;
    use crate::expression::vx_expression_in_list;
    use crate::expression::vx_expression_is_not_null;
    use crate::expression::vx_expression_is_null;
    use crate::expression::vx_expression_like;
    use crate::expression::vx_expression_list_contains;
    use crate::expression::vx_expression_literal;
    use crate::expression::vx_expression_not;
    use crate::expression::vx_expression_or;
    use crate::expression::vx_expression_root;
    use crate::expression::vx_expression_select;
    use crate::expression::vx_expression_select_checked;
    use crate::expression::vx_expression_validate_filter;
    use crate::scalar::vx_scalar;
    use crate::scalar::vx_scalar_free;
    use crate::scalar::vx_scalar_new_i32;
    use crate::string::vx_view;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn struct_array() -> (StructArray, VarBinViewArray, PrimitiveArray) {
        let names_array = VarBinViewArray::from_iter_str(["Alice", "Bob", "Charlie"]);
        let ages_buffer = buffer![30u8, 25u8, 35u8];
        let ages_array = PrimitiveArray::new(ages_buffer, Validity::NonNullable);
        let fields = vec![
            names_array.clone().into_array(),
            ages_array.clone().into_array(),
        ];
        let names = ["name", "age"].into();
        let struct_array = StructArray::try_new(names, fields, 3, Validity::NonNullable);
        (struct_array.unwrap(), names_array, ages_array)
    }

    #[rstest]
    #[case::prefix(Scalar::from("a%"), vec![Some(true), Some(false), None, Some(true)])]
    #[case::escaped(Scalar::from(r"%\%%"), vec![Some(true), Some(false), None, Some(false)])]
    #[case::null_pattern(Scalar::null(DType::Utf8(Nullability::Nullable)), vec![None; 4])]
    #[cfg_attr(miri, ignore)]
    fn test_like_apply_and_lifetime(
        #[case] pattern: Scalar,
        #[case] expected: Vec<Option<bool>>,
    ) -> VortexResult<()> {
        let array =
            VarBinViewArray::from_iter_nullable_str([Some("a%"), Some("A"), None, Some("abc")]);
        let dtype = vx_dtype::new(array.dtype().clone());
        let array = vx_array::new(array.into_array());
        let mut error = ptr::null_mut();
        // SAFETY: All inputs are live borrowed handles and owned outputs are freed once.
        unsafe {
            let child = vx_expression_root();
            let scalar = vx_scalar::new(pattern);
            let pattern = vx_expression_literal(scalar, &raw mut error);
            vx_scalar_free(scalar);
            assert!(error.is_null());
            let expression = vx_expression_like(child, pattern, &raw mut error);
            assert!(!expression.is_null());
            assert!(error.is_null());
            vx_expression_free(child);
            vx_expression_free(pattern);
            let clone = vx_expression_clone(expression);
            vx_expression_free(expression);
            assert_eq!(
                vx_expression_validate_filter(clone, dtype, &raw mut error),
                0
            );
            assert!(error.is_null());
            let result = vx_array_apply(array, clone, &raw mut error);
            assert!(!result.is_null());
            assert!(error.is_null());
            assert_arrays_eq!(
                vx_array::as_ref(result),
                BoolArray::from_iter(expected),
                &mut SESSION.create_execution_ctx()
            );
            vx_array_free(result);
            vx_expression_free(clone);
            vx_array_free(array);
            vx_dtype_free(dtype);
        }
        Ok(())
    }

    #[rstest]
    #[case::child(true)]
    #[case::pattern(false)]
    #[cfg_attr(miri, ignore)]
    fn test_like_rejects_null_handle(#[case] null_child: bool) {
        let live = vx_expression::new(lit("a%"));
        let (child, pattern): (*const vx_expression, *const vx_expression) = if null_child {
            (ptr::null(), live)
        } else {
            (live, ptr::null())
        };
        let mut error = ptr::null_mut();
        // SAFETY: Null handles are supported; the remaining handle and error storage are live.
        unsafe {
            assert!(vx_expression_like(child, pattern, &raw mut error).is_null());
            assert!(!error.is_null());
            assert_eq!(
                vx_error_get_code(error),
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            );
            vx_error_free(error);
            assert!(vx_expression_like(child, pattern, ptr::null_mut()).is_null());
            vx_expression_free(live);
        }
    }

    #[rstest]
    #[case::input(
        DType::Primitive(PType::I32, Nullability::NonNullable),
        Scalar::from("a%")
    )]
    #[case::pattern(DType::Utf8(Nullability::NonNullable), Scalar::from(1i32))]
    #[cfg_attr(miri, ignore)]
    fn test_like_invalid_dtype(#[case] input: DType, #[case] pattern: Scalar) {
        let child = vx_expression::new(root());
        let pattern = vx_expression::new(lit(pattern));
        let dtype = vx_dtype::new(input.clone());
        let array =
            vx_array::new(ConstantArray::new(Scalar::null(input.as_nullable()), 2).into_array());
        let mut error = ptr::null_mut();
        // SAFETY: All inputs remain live through both validation and application.
        unsafe {
            let expression = vx_expression_like(child, pattern, &raw mut error);
            assert!(!expression.is_null());
            assert!(error.is_null());
            assert_eq!(
                vx_expression_validate_filter(expression, dtype, &raw mut error),
                1
            );
            assert!(!error.is_null());
            vx_error_free(error);
            assert!(vx_array_apply(array, expression, &raw mut error).is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            vx_expression_free(expression);
            vx_expression_free(child);
            vx_expression_free(pattern);
            vx_dtype_free(dtype);
            vx_array_free(array);
        }
    }

    #[rstest]
    #[cfg_attr(miri, ignore)]
    #[case::bool_filter(is_not_null(get_item("age", root())), None)]
    #[case::non_bool(lit(7i32), Some(vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT))]
    #[case::unknown_column(
        is_not_null(get_item("missing", root())),
        Some(vx_error_code::VX_ERROR_CODE_COMPUTE)
    )]
    #[case::in_dtype_mismatch(
        in_list(get_item("age", root()), lit(Scalar::list(
            DType::Primitive(PType::I64, Nullability::NonNullable),
            vec![Scalar::from(2i64)],
            Nullability::NonNullable,
        ))),
        Some(vx_error_code::VX_ERROR_CODE_COMPUTE)
    )]
    fn test_validate_filter(
        #[case] expression: Expression,
        #[case] expected_error: Option<vx_error_code>,
    ) {
        let expression = vx_expression::new(expression);
        let dtype = vx_dtype::new(struct_array().0.dtype().clone());
        let mut error = ptr::null_mut();
        let expected_status = i32::from(expected_error.is_some());
        // SAFETY: Both borrowed handles and the output remain live; owned handles are freed once.
        unsafe {
            assert_eq!(
                vx_expression_validate_filter(expression, dtype, &raw mut error),
                expected_status
            );
            if let Some(code) = expected_error {
                assert!(!error.is_null());
                assert_eq!(vx_error_get_code(error), code);
                vx_error_free(error);
            } else {
                assert!(error.is_null());
            }
            assert_eq!(
                vx_expression_validate_filter(expression, dtype, ptr::null_mut()),
                expected_status
            );
            vx_expression_free(expression);
            vx_dtype_free(dtype);
        }
    }

    #[rstest]
    #[cfg_attr(miri, ignore)]
    #[case::expression(true, false)]
    #[case::dtype(false, true)]
    #[case::both(true, true)]
    fn test_validate_filter_rejects_null(#[case] null_expression: bool, #[case] null_dtype: bool) {
        let expression = vx_expression::new(lit(true));
        let dtype = vx_dtype::new(DType::Bool(Nullability::NonNullable));
        let expression_arg = if null_expression {
            ptr::null()
        } else {
            expression
        };
        let dtype_arg = if null_dtype { ptr::null() } else { dtype };
        let mut error = ptr::null_mut();
        // SAFETY: Null input handles are supported; remaining handles and the output remain live.
        unsafe {
            assert_eq!(
                vx_expression_validate_filter(expression_arg, dtype_arg, &raw mut error),
                1
            );
            assert!(!error.is_null());
            assert_eq!(
                vx_error_get_code(error),
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            );
            vx_error_free(error);
            assert_eq!(
                vx_expression_validate_filter(expression_arg, dtype_arg, ptr::null_mut()),
                1
            );
            vx_expression_free(expression);
            vx_dtype_free(dtype);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_get_item() {
        let mut ctx = SESSION.create_execution_ctx();
        let (array, names_array, ages_array) = struct_array();
        unsafe {
            let root = vx_expression_root();
            let column = vx_expression_get_item(vx_view::from_str("age"), root);
            assert_ne!(column, ptr::null_mut());

            let array = vx_array::new(array.into_array());
            let mut error = ptr::null_mut();

            let applied_array = vx_array_apply(array, column, &raw mut error);
            assert!(!applied_array.is_null());
            assert!(error.is_null());
            {
                let applied_array = vx_array::as_ref(applied_array);
                assert_arrays_eq!(applied_array, ages_array, &mut ctx);
            }
            vx_array_free(applied_array);

            vx_expression_free(column);

            let column = vx_expression_get_item(vx_view::from_str("ololo"), root);
            assert_ne!(column, ptr::null_mut());

            let applied_array = vx_array_apply(array, column, &raw mut error);
            assert!(applied_array.is_null());
            assert!(!error.is_null());
            vx_error_free(error);

            let names_array_vx = vx_array::new(names_array.into_array());
            let applied_array = vx_array_apply(names_array_vx, column, &raw mut error);
            assert!(applied_array.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            vx_array_free(names_array_vx);

            vx_expression_free(column);

            vx_array_free(array);
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_literal() {
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::NonNullable).into_array();

        unsafe {
            let array = vx_array::new(array);

            let value = 2i32;
            let scalar = vx_scalar_new_i32(value, false);
            assert!(!scalar.is_null());

            let mut error = ptr::null_mut();
            let expr = vx_expression_literal(scalar, &raw mut error);
            assert!(error.is_null());
            assert!(!expr.is_null());
            vx_scalar_free(scalar);

            let applied = vx_array_apply(array, expr, &raw mut error);
            assert!(error.is_null());
            assert!(!applied.is_null());

            {
                let applied = vx_array::as_ref(applied);
                let expected = Scalar::primitive(value, Nullability::NonNullable);
                assert_eq!(applied.len(), 3);
                assert_eq!(applied.execute_scalar(0, &mut ctx).unwrap(), expected);
                assert_eq!(applied.execute_scalar(2, &mut ctx).unwrap(), expected);
            }

            vx_array_free(applied);
            vx_expression_free(expr);

            {
                let mut error = ptr::null_mut();
                assert!(vx_expression_literal(ptr::null(), &raw mut error).is_null());
                assert!(!error.is_null());
                vx_error_free(error);
            }

            vx_array_free(array);
        }
    }

    #[rstest]
    #[case::legacy(false)]
    #[case::checked(true)]
    #[cfg_attr(miri, ignore)]
    fn test_select(#[case] checked: bool) {
        let mut ctx = SESSION.create_execution_ctx();
        let (array, ..) = struct_array();
        unsafe {
            let root = vx_expression_root();

            let array = vx_array::new(array.into_array());

            let columns = [vx_view::from_str("name"), vx_view::from_str("age")];
            let mut error = ptr::null_mut();
            let column = if checked {
                vx_expression_select_checked(columns.as_ptr(), 2, root, &raw mut error)
            } else {
                vx_expression_select(columns.as_ptr(), 2, root)
            };
            assert_ne!(column, ptr::null_mut());
            assert!(error.is_null());

            let applied_array = vx_array_apply(array, column, &raw mut error);
            assert!(!applied_array.is_null());
            assert!(error.is_null());
            {
                let array = vx_array::as_ref(array);
                let applied_array = vx_array::as_ref(applied_array);
                assert_arrays_eq!(applied_array, array, &mut ctx);
            }
            vx_array_free(applied_array);
            vx_expression_free(column);

            let columns = [vx_view::from_str("age"), vx_view::from_str("ololo")];
            let column = if checked {
                vx_expression_select_checked(columns.as_ptr(), 2, root, &raw mut error)
            } else {
                vx_expression_select(columns.as_ptr(), 2, root)
            };
            let applied_array = vx_array_apply(array, column, &raw mut error);
            assert!(applied_array.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            vx_expression_free(column);

            vx_array_free(array);
            vx_expression_free(root);
        }
    }

    #[rstest]
    #[case::legacy(false)]
    #[case::checked(true)]
    #[cfg_attr(miri, ignore)]
    fn test_select_invalid_utf8(#[case] checked: bool) {
        // SAFETY: the root, name bytes, and error storage remain live through the call.
        unsafe {
            let root = vx_expression_root();
            let names = [vx_view::from_bytes(&[0xFF])];
            let mut error = ptr::null_mut();
            let selected = if checked {
                vx_expression_select_checked(names.as_ptr(), 1, root, &raw mut error)
            } else {
                vx_expression_select(names.as_ptr(), 1, root)
            };
            assert!(selected.is_null());
            if checked {
                assert!(!error.is_null());
                assert_eq!(
                    vx_error_get_code(error),
                    vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
                );
                vx_error_free(error);
            } else {
                assert!(error.is_null());
            }
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_and_or() {
        let mut ctx = SESSION.create_execution_ctx();
        let col1 = BoolArray::from_iter([true, false, true, true]);
        let col2 = BoolArray::from_iter([false, true, true, false]);
        let col3 = BoolArray::from_iter([false, true, true, true]);
        let fields = vec![col1.into_array(), col2.into_array(), col3.into_array()];
        let names = ["col1", "col2", "col3"].into();
        let array = StructArray::try_new(names, fields, 4, Validity::NonNullable);

        unsafe {
            let array = vx_array::new(array.unwrap().into_array());

            let root = vx_expression_root();
            let expression_col1 = vx_expression_get_item(vx_view::from_str("col1"), root);
            let expression_col2 = vx_expression_get_item(vx_view::from_str("col2"), root);
            let expression_col3 = vx_expression_get_item(vx_view::from_str("col3"), root);
            let expression_12 = vx_expression_binary(
                vx_binary_operator::VX_OPERATOR_EQ,
                expression_col1,
                expression_col2,
            );
            let expression_23 = vx_expression_binary(
                vx_binary_operator::VX_OPERATOR_EQ,
                expression_col2,
                expression_col3,
            );

            let expressions = [expression_12, expression_23];

            let mut error = ptr::null_mut();
            let expressions_ptr = expressions.as_ptr() as *const *const vx_expression;
            let expression_and123 = vx_expression_and(expressions_ptr, 2);
            assert!(!expression_and123.is_null());
            let applied_array = vx_array_apply(array, expression_and123, &raw mut error);
            assert!(error.is_null());
            assert!(!applied_array.is_null());
            {
                let expected = BoolArray::from_iter([false, false, true, false]);
                assert_arrays_eq!(vx_array::as_ref(applied_array), expected, &mut ctx);
            }
            vx_expression_free(expression_and123);
            vx_array_free(applied_array);

            let expression_or123 = vx_expression_or(expressions_ptr, 2);
            assert!(!expression_or123.is_null());
            let applied_array = vx_array_apply(array, expression_or123, &raw mut error);
            assert!(error.is_null());
            assert!(!applied_array.is_null());
            {
                let expected = BoolArray::from_iter([true, true, true, false]);
                assert_arrays_eq!(vx_array::as_ref(applied_array), expected, &mut ctx);
            }
            vx_array_free(applied_array);

            vx_expression_free(expression_or123);

            vx_expression_free(expression_23);
            vx_expression_free(expression_12);
            vx_expression_free(expression_col3);
            vx_expression_free(expression_col2);
            vx_expression_free(expression_col1);
            vx_expression_free(root);

            vx_array_free(array);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_list_contains() {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![1i32, 2, 3, 4, 5].into_array();
        let offsets = buffer![0u32, 2, 5, 5].into_array();
        let array = ListArray::try_new(elements, offsets, Validity::NonNullable, &mut ctx).unwrap();

        unsafe {
            let root = vx_expression_root();
            let array = vx_array::new(array.into_array());
            let value = vx_scalar_new_i32(1, false);
            let mut error = ptr::null_mut();
            let expression_value = vx_expression_literal(value, &raw mut error);
            assert!(error.is_null());
            vx_scalar_free(value);

            let expression = vx_expression_list_contains(root, expression_value);
            assert!(!expression.is_null());

            let mut error = ptr::null_mut();
            let applied = vx_array_apply(array, expression, &raw mut error);
            assert!(error.is_null());
            assert!(!applied.is_null());
            {
                let expected = BoolArray::from_iter([true, false, false]);
                assert_arrays_eq!(vx_array::as_ref(applied), expected, &mut ctx);
            }
            vx_array_free(applied);

            vx_expression_free(expression_value);
            vx_expression_free(expression);
            vx_array_free(array);

            vx_expression_free(root);
        }
    }

    #[test]
    fn test_and_or_null_pointer_with_nonzero_len() {
        unsafe {
            assert!(vx_expression_and(ptr::null(), 2).is_null());
            assert!(vx_expression_or(ptr::null(), 2).is_null());
        }
    }

    #[test]
    fn test_expression_null_and_invalid_inputs_return_null() {
        unsafe {
            let root = vx_expression_root();
            assert!(!root.is_null());

            assert!(vx_expression_clone(ptr::null()).is_null());
            assert!(vx_expression_not(ptr::null()).is_null());
            assert!(vx_expression_is_null(ptr::null()).is_null());
            assert!(vx_expression_get_item(vx_view::from_str("a"), ptr::null()).is_null());
            assert!(vx_expression_get_item(vx_view::from_bytes(&[0xff]), root).is_null());
            assert!(
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_EQ, ptr::null(), root)
                    .is_null()
            );
            assert!(
                vx_expression_binary(vx_binary_operator::VX_OPERATOR_EQ, root, ptr::null())
                    .is_null()
            );
            assert!(vx_expression_list_contains(ptr::null(), root).is_null());
            assert!(vx_expression_list_contains(root, ptr::null()).is_null());

            let name = vx_view::from_str("a");
            assert!(vx_expression_select(&raw const name, 1, ptr::null()).is_null());
            assert!(vx_expression_select(ptr::null(), 1, root).is_null());
            let bad_name = vx_view::from_bytes(&[0xff]);
            assert!(vx_expression_select(&raw const bad_name, 1, root).is_null());

            let with_null = [root.cast_const(), ptr::null()];
            assert!(vx_expression_and(with_null.as_ptr(), with_null.len()).is_null());
            assert!(vx_expression_or(with_null.as_ptr(), with_null.len()).is_null());

            vx_expression_free(root);
        }
    }

    #[test]
    fn test_is_not_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array();
        // SAFETY: All borrowed handles and error outputs are live; each owned result is freed once.
        unsafe {
            let child = vx_expression_root();
            let mut error = ptr::null_mut();
            let expr = vx_expression_is_not_null(child, &raw mut error);
            assert!(error.is_null());
            assert!(!expr.is_null());
            vx_expression_free(child);
            let actual = input.apply(vx_expression::as_ref(expr))?;
            assert_arrays_eq!(actual, BoolArray::from_iter([true, false, true]), &mut ctx);
            vx_expression_free(expr);
        }
        Ok(())
    }

    #[rstest]
    #[case::with_null(Some(vec![Some(2), None]), [None, Some(true), None], [None, Some(false), None])]
    #[case::without_null(Some(vec![Some(2)]), [Some(false), Some(true), None], [Some(true), Some(false), None])]
    // Unlike SQL ANY(empty), a null needle still yields null for an empty list.
    #[case::empty(Some(vec![]), [Some(false), Some(false), None], [Some(true), Some(true), None])]
    #[case::null_list(None, [None, None, None], [None, None, None])]
    fn test_in_list_null_semantics(
        #[case] values: Option<Vec<Option<i32>>>,
        #[case] expected: [Option<bool>; 3],
        #[case] expected_not: [Option<bool>; 3],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let element_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let set = match values {
            Some(values) => Scalar::list(
                element_dtype.clone(),
                values
                    .into_iter()
                    .map(|value| match value {
                        Some(value) => Scalar::primitive(value, Nullability::Nullable),
                        None => Scalar::null(element_dtype.clone()),
                    })
                    .collect(),
                Nullability::Nullable,
            ),
            None => Scalar::null(DType::List(element_dtype.into(), Nullability::Nullable)),
        };
        let input = PrimitiveArray::from_option_iter([Some(1i32), Some(2), None]).into_array();
        // SAFETY: All borrowed handles and outputs remain live; every owned result is freed once.
        unsafe {
            let needle = vx_expression_root();
            let scalar = vx_scalar::new(set);
            let mut error = ptr::null_mut();
            let list = vx_expression_literal(scalar, &raw mut error);
            assert!(error.is_null());
            let expr = vx_expression_in(needle, list, &raw mut error);
            assert!(error.is_null());
            assert!(!expr.is_null());
            vx_scalar_free(scalar);
            vx_expression_free(needle);
            vx_expression_free(list);
            let actual = input.clone().apply(vx_expression::as_ref(expr))?;
            assert_arrays_eq!(actual, BoolArray::from_iter(expected), &mut ctx);
            let negated = vx_expression_not(expr);
            let actual = input.apply(vx_expression::as_ref(negated))?;
            assert_arrays_eq!(actual, BoolArray::from_iter(expected_not), &mut ctx);
            vx_expression_free(negated);
            vx_expression_free(expr);
        }
        Ok(())
    }

    #[rstest]
    #[case::f32(
        PrimitiveArray::from_iter([
            -0.0f32, 0.0, f32::from_bits(0x7fc0_0001), f32::from_bits(0x7fc0_0002), 1.0, -1.0,
        ]),
        vec![Scalar::from(0.0f32), Scalar::from(f32::from_bits(0x7fc0_0001)), Scalar::from(1.0f32)]
    )]
    #[case::f64(
        PrimitiveArray::from_iter([
            -0.0f64, 0.0, f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0002), 1.0, -1.0,
        ]),
        vec![Scalar::from(0.0f64), Scalar::from(f64::from_bits(0x7ff8_0000_0000_0001)), Scalar::from(1.0f64)]
    )]
    fn test_in_list_float_bit_patterns(
        #[case] input: PrimitiveArray,
        #[case] elements: Vec<Scalar>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let set = Scalar::list(input.dtype().clone(), elements, Nullability::NonNullable);
        // SAFETY: All borrowed handles and outputs remain live; every owned handle is freed once.
        unsafe {
            let needle = vx_expression_root();
            let scalar = vx_scalar::new(set);
            let mut error = ptr::null_mut();
            let list = vx_expression_literal(scalar, &raw mut error);
            assert!(error.is_null());
            let expr = vx_expression_in_list(needle, list, &raw mut error);
            assert!(error.is_null());
            assert!(!expr.is_null());
            vx_scalar_free(scalar);
            vx_expression_free(needle);
            vx_expression_free(list);
            let actual = input.into_array().apply(vx_expression::as_ref(expr))?;
            assert_arrays_eq!(
                actual,
                BoolArray::from_iter([false, true, true, false, true, false]),
                &mut ctx
            );
            vx_expression_free(expr);
        }
        Ok(())
    }

    #[test]
    fn test_in_list_rejects_mismatched_dtype_at_apply() {
        let input = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let set = Scalar::list(
            DType::Primitive(PType::I64, Nullability::NonNullable),
            vec![Scalar::primitive(2i64, Nullability::NonNullable)],
            Nullability::NonNullable,
        );
        // SAFETY: All borrowed handles and outputs remain live; each owned handle is freed once.
        unsafe {
            let needle = vx_expression_root();
            let mut error = ptr::null_mut();
            let scalar = vx_scalar::new(set);
            let list = vx_expression_literal(scalar, &raw mut error);
            assert!(error.is_null());
            let expr = vx_expression_in_list(needle, list, &raw mut error);
            assert!(error.is_null());
            assert!(!expr.is_null());
            vx_scalar_free(scalar);
            vx_expression_free(needle);
            vx_expression_free(list);
            let result = input.apply(vx_expression::as_ref(expr));
            vx_expression_free(expr);
            let error = result.expect_err("mismatched IN dtypes must fail at apply");
            assert!(
                error
                    .to_string()
                    .contains("Element type i64 of list does not match search value i32"),
                "{error}"
            );
        }
    }

    #[rstest]
    #[case::column_list(None, "IN list argument must be a literal")]
    #[case::non_list_literal(Some(Scalar::from(2i32)), "IN list argument must have a List dtype")]
    #[case::null_non_list_literal(
        Some(Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable))),
        "IN list argument must have a List dtype"
    )]
    fn test_in_list_rejects_unsupported_lists_at_construction(
        #[case] scalar: Option<Scalar>,
        #[case] message: &str,
    ) {
        // SAFETY: All borrowed handles and outputs are live; each owned handle is freed once.
        unsafe {
            let needle = vx_expression_root();
            let mut error = ptr::null_mut();
            let list = match scalar {
                Some(scalar) => {
                    let scalar = vx_scalar::new(scalar);
                    let list = vx_expression_literal(scalar, &raw mut error);
                    vx_scalar_free(scalar);
                    list
                }
                None => vx_expression_get_item(vx_view::from_str("list"), needle),
            };
            assert!(error.is_null());
            let expr = vx_expression_in_list(needle, list, &raw mut error);
            assert!(expr.is_null());
            assert!(!error.is_null());
            assert!(
                vx_error_message(error)
                    .as_str()
                    .expect("UTF-8 error")
                    .contains(message)
            );
            vx_error_free(error);
            vx_expression_free(list);
            vx_expression_free(needle);
        }
    }

    enum NullExpressionArgument {
        Child,
        Needle,
        List,
    }

    #[rstest]
    #[case::is_not_null(NullExpressionArgument::Child)]
    #[case::null_needle(NullExpressionArgument::Needle)]
    #[case::null_list(NullExpressionArgument::List)]
    fn test_new_builders_reject_null(#[case] argument: NullExpressionArgument) {
        // SAFETY: Null inputs are accepted as errors, and the remaining handle is live.
        unsafe {
            let root = vx_expression_root();
            let mut error = ptr::null_mut();
            let expr = match argument {
                NullExpressionArgument::Child => {
                    vx_expression_is_not_null(ptr::null(), &raw mut error)
                }
                NullExpressionArgument::Needle => {
                    vx_expression_in_list(ptr::null(), root, &raw mut error)
                }
                NullExpressionArgument::List => {
                    vx_expression_in_list(root, ptr::null(), &raw mut error)
                }
            };
            assert!(expr.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            vx_expression_free(root);
        }
    }

    #[test]
    fn test_is_not_null_discards_error_with_null_output() {
        // SAFETY: Null child is an error and null error output discards the error.
        assert!(unsafe { vx_expression_is_not_null(ptr::null(), ptr::null_mut()) }.is_null());
    }
}
