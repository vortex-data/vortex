// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ptr;
use std::slice;
use std::sync::Arc;

use vortex::dtype::FieldName;
use vortex::expr::Expression;
use vortex::expr::and_collect;
use vortex::expr::binary_with_mode;
use vortex::expr::get_item;
use vortex::expr::ilike;
use vortex::expr::is_null;
use vortex::expr::like;
use vortex::expr::list_contains;
use vortex::expr::lit;
use vortex::expr::merge;
use vortex::expr::not;
use vortex::expr::not_ilike;
use vortex::expr::not_like;
use vortex::expr::or_collect;
use vortex::expr::pack;
use vortex::expr::root;
use vortex::expr::select;
use vortex::scalar::NumericOperator;
use vortex::scalar_fn::builtin::operators::BinaryOperator;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::scan::row_idx::row_idx;

use crate::box_wrapper;
use crate::error::try_or;
use crate::error::vx_error;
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

/// Return the original zero-based UInt64 row index within each partition, before row_range,
/// selection, and filtering.
/// This expression requires a scan and cannot be evaluated by vx_array_apply.
#[unsafe(no_mangle)]
pub extern "C" fn vx_expression_row_idx() -> *mut vx_expression {
    vx_expression::new(row_idx())
}

/// Increase reference count on vx_expression
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_clone(ptr: *const vx_expression) -> *mut vx_expression {
    let Ok(expr) = vx_expression::try_as_ref(ptr) else {
        return ptr::null_mut();
    };
    vx_expression::new(expr.clone())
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
/// valid UTF-8.
///
/// Example:
///
/// vx_expression* root = vx_expression_root();
/// const char* names[] = {"name", "age"};
/// vx_expression* select = vx_expression_select(names, 2, root);
/// vx_expression_free(select);
/// vx_expression_free(root);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_select(
    names: *const vx_view,
    len: usize,
    child: *const vx_expression,
) -> *mut vx_expression {
    let Ok(child) = vx_expression::try_as_ref(child) else {
        return ptr::null_mut();
    };
    let Ok(names) = (unsafe { to_field_names(names, len) }) else {
        return ptr::null_mut();
    };
    vx_expression::new(select(names, child.clone()))
}

/// # Safety
/// A non-NULL array must contain `len` readable pointers, each NULL or a live expression.
unsafe fn clone_expressions(
    expressions: *const *const vx_expression,
    len: usize,
) -> Option<Vec<Expression>> {
    if len == 0 {
        return Some(Vec::new());
    }
    if expressions.is_null() {
        return None;
    }
    // SAFETY: The caller supplies len pointers and we checked for NULL above.
    let children = unsafe { slice::from_raw_parts(expressions, len) };
    children
        .iter()
        .map(|&child| vx_expression::try_as_ref(child).ok().cloned())
        .collect()
}

/// Pack len expressions into a struct with the corresponding UTF-8 field names.
/// is_nullable applies to the struct itself. Field nullability comes from each expression.
/// Both arrays may be NULL for len == 0. Returns NULL for invalid names or missing inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_pack(
    names: *const vx_view,
    expressions: *const *const vx_expression,
    len: usize,
    is_nullable: bool,
) -> *mut vx_expression {
    let (Ok(names), Some(children)) = (
        // SAFETY: The caller keeps the len name views valid until copied.
        unsafe { to_field_names(names, len) },
        // SAFETY: The caller keeps the len expression handles valid until cloned.
        unsafe { clone_expressions(expressions, len) },
    ) else {
        return ptr::null_mut();
    };
    vx_expression::new(pack(names.into_iter().zip(children), is_nullable.into()))
}

/// Merge the fields of len struct expressions in input order.
/// Binding requires non-nullable structs with distinct field names across all inputs.
/// expressions may be NULL for len == 0. Returns NULL for missing inputs.
///
/// To append a named row index to a scan projection:
///
/// const vx_expression* root = vx_expression_root();
/// const vx_expression* row = vx_expression_row_idx();
/// vx_view name = vx_view_from_cstr("position");
/// const vx_expression* positions = vx_expression_pack(&name, &row, 1, false);
/// const vx_expression* parts[] = {root, positions};
/// vx_expression* projection = vx_expression_merge(parts, 2);
/// vx_expression_free(positions);
/// vx_expression_free(row);
/// vx_expression_free(root);
/// // Use projection in vx_scan_options, then call vx_expression_free(projection).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_merge(
    expressions: *const *const vx_expression,
    len: usize,
) -> *mut vx_expression {
    // SAFETY: The caller supplies len expression handles for this call.
    unsafe { clone_expressions(expressions, len) }
        .map(merge)
        .map_or(ptr::null_mut(), vx_expression::new)
}

/// Create an AND expression for multiple child expressions.
/// Returns NULL if `len == 0` or `expressions` is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_and(
    expressions: *const *const vx_expression,
    len: usize,
) -> *mut vx_expression {
    // SAFETY: The caller supplies len expression handles for this call.
    unsafe { clone_expressions(expressions, len) }
        .and_then(and_collect)
        .map_or(ptr::null_mut(), vx_expression::new)
}

/// Create an OR disjunction expression for multiple child expressions.
/// Returns NULL if `len == 0` or `expressions` is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_or(
    expressions: *const *const vx_expression,
    len: usize,
) -> *mut vx_expression {
    // SAFETY: The caller supplies len expression handles for this call.
    unsafe { clone_expressions(expressions, len) }
        .and_then(or_collect)
        .map_or(ptr::null_mut(), vx_expression::new)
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
    vx_expression::new(binary_with_mode(
        BinaryOperator::from(operator),
        CompareMode::TOTAL_ORDER,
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

/// Create a "child" LIKE "pattern" expression akin to SQL LIKE.
/// "negated" gives NOT LIKE.
/// "case_insensitive" gives ILIKE.
///
/// Returns a boolean array indicating which child matches pattern.
/// Returns NULL if "child" or "pattern" are NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_expression_like(
    child: *const vx_expression,
    pattern: *const vx_expression,
    negated: bool,
    case_insensitive: bool,
) -> *mut vx_expression {
    let (Ok(child), Ok(pattern)) = (
        vx_expression::try_as_ref(child),
        vx_expression::try_as_ref(pattern),
    ) else {
        return ptr::null_mut();
    };
    let (child, pattern) = (child.clone(), pattern.clone());
    vx_expression::new(match (negated, case_insensitive) {
        (false, false) => like(child, pattern),
        (false, true) => ilike(child, pattern),
        (true, false) => not_like(child, pattern),
        (true, true) => not_ilike(child, pattern),
    })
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
    use vortex::array::arrays::ListArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::buffer::buffer;
    use vortex::dtype::FieldNames;
    use vortex::dtype::Nullability;
    use vortex::error::VortexResult;
    use vortex::scalar::Scalar;
    use vortex::session::VortexSession;

    use crate::array::vx_array;
    use crate::array::vx_array_apply;
    use crate::array::vx_array_free;
    use crate::error::vx_error_free;
    use crate::expression::vx_binary_operator;
    use crate::expression::vx_expression;
    use crate::expression::vx_expression_and;
    use crate::expression::vx_expression_binary;
    use crate::expression::vx_expression_clone;
    use crate::expression::vx_expression_free;
    use crate::expression::vx_expression_get_item;
    use crate::expression::vx_expression_is_null;
    use crate::expression::vx_expression_like;
    use crate::expression::vx_expression_list_contains;
    use crate::expression::vx_expression_literal;
    use crate::expression::vx_expression_merge;
    use crate::expression::vx_expression_not;
    use crate::expression::vx_expression_or;
    use crate::expression::vx_expression_pack;
    use crate::expression::vx_expression_root;
    use crate::expression::vx_expression_select;
    use crate::scalar::vx_scalar_free;
    use crate::scalar::vx_scalar_new_i32;
    use crate::scalar::vx_scalar_new_utf8;
    use crate::string::vx_view;
    use crate::tests::assert_error;
    use crate::tests::assert_no_error;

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

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_select() {
        let mut ctx = SESSION.create_execution_ctx();
        let (array, ..) = struct_array();
        unsafe {
            let root = vx_expression_root();

            let array = vx_array::new(array.into_array());

            let columns = [vx_view::from_str("name"), vx_view::from_str("age")];
            let column = vx_expression_select(columns.as_ptr(), 2, root);
            assert_ne!(column, ptr::null_mut());

            let mut error = ptr::null_mut();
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
            let column = vx_expression_select(columns.as_ptr(), 2, root);
            let applied_array = vx_array_apply(array, column, &raw mut error);
            assert!(applied_array.is_null());
            assert!(!error.is_null());
            vx_error_free(error);
            vx_expression_free(column);

            vx_array_free(array);
            vx_expression_free(root);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_pack_named_fields() -> VortexResult<()> {
        let (source, names, ages) = struct_array();
        let expected = StructArray::try_new(
            ["years", "person"].into(),
            [ages.into_array(), names.into_array()],
            source.len(),
            Validity::AllValid,
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        // SAFETY: Both arrays contain two live entries. Pack clones its inputs before we free them.
        unsafe {
            let root = vx_expression_root();
            let fields = [
                vx_expression_get_item(vx_view::from_str("age"), root).cast_const(),
                vx_expression_get_item(vx_view::from_str("name"), root).cast_const(),
            ];
            let names = [vx_view::from_str("years"), vx_view::from_str("person")];
            let packed = vx_expression_pack(names.as_ptr(), fields.as_ptr(), fields.len(), true);
            assert!(!packed.is_null());
            for field in fields {
                vx_expression_free(field);
            }
            vx_expression_free(root);

            let array = vx_array::new(source.into_array());
            let mut error = ptr::null_mut();
            let result = vx_array_apply(array, packed, &raw mut error);
            assert_no_error(error);
            assert_arrays_eq!(vx_array::as_ref(result), expected, &mut ctx);
            vx_array_free(result);
            vx_array_free(array);
            vx_expression_free(packed);
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_empty_pack_and_merge_and_merge_errors() -> VortexResult<()> {
        let (source, ..) = struct_array();
        let expected_empty = StructArray::try_new(
            FieldNames::empty(),
            Vec::new(),
            source.len(),
            Validity::NonNullable,
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        // SAFETY: All non-null arrays have matching lengths and all handles are freed after use.
        unsafe {
            let array = vx_array::new(source.into_array());

            let empty_pack = vx_expression_pack(ptr::null(), ptr::null(), 0, false);
            assert!(!empty_pack.is_null());
            let mut error = ptr::null_mut();
            let packed = vx_array_apply(array, empty_pack, &raw mut error);
            assert_no_error(error);
            assert_arrays_eq!(vx_array::as_ref(packed), expected_empty, &mut ctx);
            vx_array_free(packed);
            vx_expression_free(empty_pack);

            let empty_merge = vx_expression_merge(ptr::null(), 0);
            assert!(!empty_merge.is_null());
            let merged = vx_array_apply(array, empty_merge, &raw mut error);
            assert_no_error(error);
            assert_arrays_eq!(vx_array::as_ref(merged), expected_empty, &mut ctx);
            vx_array_free(merged);
            vx_expression_free(empty_merge);

            let root = vx_expression_root().cast_const();
            let duplicate_parts = [root, root];
            let dup_merge = vx_expression_merge(duplicate_parts.as_ptr(), duplicate_parts.len());
            assert!(!dup_merge.is_null());
            assert!(vx_array_apply(array, dup_merge, &raw mut error).is_null());
            assert_error(error);
            vx_expression_free(dup_merge);

            let nullable_empty = vx_expression_pack(ptr::null(), ptr::null(), 0, true).cast_const();
            assert!(!nullable_empty.is_null());
            let nullable_parts = [root, nullable_empty];
            let nullable_merge = vx_expression_merge(nullable_parts.as_ptr(), nullable_parts.len());
            assert!(!nullable_merge.is_null());
            error = ptr::null_mut();
            assert!(vx_array_apply(array, nullable_merge, &raw mut error).is_null());
            assert_error(error);
            vx_expression_free(nullable_merge);
            vx_expression_free(nullable_empty);

            vx_expression_free(root);
            vx_array_free(array);
        }
        Ok(())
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
    #[cfg_attr(miri, ignore)]
    fn test_invalid_like() {
        unsafe {
            let root = vx_expression_root();
            assert!(vx_expression_like(ptr::null(), root, false, false).is_null());
            assert!(vx_expression_like(root, ptr::null(), true, true).is_null());
            vx_expression_free(root);
        }
    }

    #[rstest]
    #[case("%li%", false, false, [Some(true), Some(false), None, Some(true)])]
    #[case("%li%", true, false, [Some(false), Some(true), None, Some(false)])]
    #[case("%LI%", false, false, [Some(false), Some(false), None, Some(false)])]
    #[case("%LI%", false, true, [Some(true), Some(false), None, Some(true)])]
    #[case("%LI%", true, true, [Some(false), Some(true), None, Some(false)])]
    #[case("_ob", false, false, [Some(false), Some(true), None, Some(false)])]
    #[cfg_attr(miri, ignore)]
    fn test_like(
        #[case] pattern: &str,
        #[case] negated: bool,
        #[case] case_insensitive: bool,
        #[case] expected: [Option<bool>; 4],
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let values = VarBinViewArray::from_iter_nullable_str([
            Some("Alice"),
            Some("Bob"),
            None,
            Some("Charlie"),
        ]);

        unsafe {
            let root = vx_expression_root();
            let array = vx_array::new(values.into_array());
            let mut error = ptr::null_mut();
            let scalar = vx_scalar_new_utf8(vx_view::from_str(pattern), false, &raw mut error);
            assert!(error.is_null());
            let literal = vx_expression_literal(scalar, &raw mut error);
            assert!(error.is_null());
            vx_scalar_free(scalar);

            let expression = vx_expression_like(root, literal, negated, case_insensitive);
            assert!(!expression.is_null());
            let applied = vx_array_apply(array, expression, &raw mut error);
            assert!(error.is_null());
            assert!(!applied.is_null());
            assert_arrays_eq!(
                vx_array::as_ref(applied),
                BoolArray::from_iter(expected),
                &mut ctx
            );

            vx_array_free(applied);
            vx_expression_free(expression);
            vx_expression_free(literal);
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

            let child = root.cast_const();
            assert!(vx_expression_pack(ptr::null(), &raw const child, 1, false).is_null());
            assert!(vx_expression_pack(&raw const bad_name, &raw const child, 1, false).is_null());
            assert!(vx_expression_pack(&raw const name, ptr::null(), 1, false).is_null());
            let with_null = [child, ptr::null()];
            let names = [name, name];
            assert!(vx_expression_pack(names.as_ptr(), with_null.as_ptr(), 2, false).is_null());
            assert!(vx_expression_merge(ptr::null(), 1).is_null());
            assert!(vx_expression_merge(with_null.as_ptr(), with_null.len()).is_null());
            let empty_pack = vx_expression_pack(ptr::null(), ptr::null(), 0, false);
            assert!(!empty_pack.is_null());
            vx_expression_free(empty_pack);
            let empty_merge = vx_expression_merge(ptr::null(), 0);
            assert!(!empty_merge.is_null());
            vx_expression_free(empty_merge);
            assert!(vx_expression_and(with_null.as_ptr(), with_null.len()).is_null());
            assert!(vx_expression_or(with_null.as_ptr(), with_null.len()).is_null());

            vx_expression_free(root);
        }
    }
}
