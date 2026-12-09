// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::c_int;
use std::ptr;
use std::sync::Arc;

use arrow_array::ffi::FFI_ArrowSchema;
use arrow_schema::Schema;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_panic;
use vortex_arrow::ArrowSessionExt;

use crate::box_wrapper;
use crate::error::try_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::ptype::vx_ptype;
use crate::session::vx_session;
use crate::struct_fields::vx_struct_fields;

// DType has Arc fields inside for some enum items
box_wrapper!(
    /// A reference-counted Vortex data type.
    ///
    /// Dtypes in Vortex are purely logical meaning they tell you what the data
    /// is but but not the encoding in which it's stored physically.
    ///
    /// Copying a dtype with vx_dtype_clone is a cheap operation.
    DType,
    vx_dtype
);

/// The variant tag for a Vortex data type.
#[non_exhaustive]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum vx_dtype_variant {
    /// Null type.
    DTYPE_NULL = 0,
    /// Boolean type.
    DTYPE_BOOL = 1,
    /// Primitive types (e.g., u8, i16, f32, etc.).
    DTYPE_PRIMITIVE = 2,
    /// Variable-length UTF-8 string type.
    DTYPE_UTF8 = 3,
    /// Variable-length binary data type.
    DTYPE_BINARY = 4,
    /// Nested struct type.
    DTYPE_STRUCT = 5,
    /// Nested list type.
    DTYPE_LIST = 6,
    /// User-defined extension type.
    DTYPE_EXTENSION = 7,
    /// Decimal type with fixed precision and scale.
    DTYPE_DECIMAL = 8,
    /// Nested fixed-size list type.
    DTYPE_FIXED_SIZE_LIST = 9,
}

impl vx_dtype_variant {
    pub(crate) fn try_from_dtype(value: &DType) -> Option<Self> {
        match value {
            DType::Null => Some(vx_dtype_variant::DTYPE_NULL),
            DType::Bool(_) => Some(vx_dtype_variant::DTYPE_BOOL),
            DType::Primitive(..) => Some(vx_dtype_variant::DTYPE_PRIMITIVE),
            DType::Decimal(..) => Some(vx_dtype_variant::DTYPE_DECIMAL),
            DType::Utf8(_) => Some(vx_dtype_variant::DTYPE_UTF8),
            DType::Binary(_) => Some(vx_dtype_variant::DTYPE_BINARY),
            DType::List(..) => Some(vx_dtype_variant::DTYPE_LIST),
            DType::FixedSizeList(..) => Some(vx_dtype_variant::DTYPE_FIXED_SIZE_LIST),
            DType::Struct(..) => Some(vx_dtype_variant::DTYPE_STRUCT),
            DType::Extension(_) => Some(vx_dtype_variant::DTYPE_EXTENSION),
            DType::FixedSizeBinary(..) | DType::Map(..) | DType::Union(..) | DType::Variant(_) => {
                None
            }
        }
    }
}

impl From<&DType> for vx_dtype_variant {
    fn from(value: &DType) -> Self {
        Self::try_from_dtype(value)
            .unwrap_or_else(|| vortex_panic!("{value} is not supported in FFI yet"))
    }
}

/// Increase reference count on vx_dtype
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_clone(ptr: *const vx_dtype) -> *const vx_dtype {
    let Ok(dtype) = vx_dtype::try_as_ref(ptr) else {
        return ptr::null();
    };
    vx_dtype::new(dtype.clone())
}

/// Create a new null data type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_null() -> *const vx_dtype {
    vx_dtype::new(DType::Null)
}

/// Create a new boolean data type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_bool(is_nullable: bool) -> *const vx_dtype {
    vx_dtype::new(DType::Bool(is_nullable.into()))
}

/// Create a new primitive data type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_primitive(
    ptype: vx_ptype,
    is_nullable: bool,
) -> *const vx_dtype {
    vx_dtype::new(DType::Primitive(ptype.into(), is_nullable.into()))
}

/// Create a new variable length UTF-8 data type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_utf8(is_nullable: bool) -> *const vx_dtype {
    vx_dtype::new(DType::Utf8(is_nullable.into()))
}

/// Create a new variable length binary data type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_binary(is_nullable: bool) -> *const vx_dtype {
    vx_dtype::new(DType::Binary(is_nullable.into()))
}

/// Create a new list data type.
///
/// Takes ownership of "element".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_list(
    element: *const vx_dtype,
    is_nullable: bool,
) -> *const vx_dtype {
    let Ok(element) = vx_dtype::try_into_box(element.cast_mut()) else {
        return ptr::null();
    };
    vx_dtype::new(DType::List(Arc::new(*element), is_nullable.into()))
}

/// Create a new fixed-size list data type.
///
/// Takes ownership of the `element` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_fixed_size_list(
    element: *const vx_dtype,
    size: u32,
    is_nullable: bool,
) -> *const vx_dtype {
    let Ok(element) = vx_dtype::try_into_box(element.cast_mut()) else {
        return ptr::null();
    };
    vx_dtype::new(DType::FixedSizeList(
        Arc::new(*element),
        size,
        is_nullable.into(),
    ))
}

/// Create a new struct data type.
///
/// Takes ownership of the `struct_dtype` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_struct(
    struct_dtype: *mut vx_struct_fields,
    is_nullable: bool,
) -> *const vx_dtype {
    let Ok(struct_dtype) = vx_struct_fields::try_into_box(struct_dtype) else {
        return ptr::null();
    };
    vx_dtype::new(DType::Struct(*struct_dtype, is_nullable.into()))
}

/// Create a new decimal data type.
///
/// Returns NULL if `precision` or `scale` is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_new_decimal(
    precision: u8,
    scale: i8,
    is_nullable: bool,
) -> *const vx_dtype {
    let Ok(decimal) = DecimalDType::try_new(precision, scale) else {
        return ptr::null();
    };
    vx_dtype::new(DType::Decimal(decimal, is_nullable.into()))
}

/// Get the variant of a [`vx_dtype`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_get_variant(dtype: *const vx_dtype) -> vx_dtype_variant {
    vx_dtype::as_ref(dtype).into()
}

/// Return whether the given [`vx_dtype`] is nullable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_is_nullable(dtype: *const vx_dtype) -> bool {
    vx_dtype::try_as_ref(dtype)
        .map(DType::is_nullable)
        .unwrap_or(false)
}

/// Returns the [`vx_ptype`] of a primitive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_primitive_ptype(dtype: *const vx_dtype) -> vx_ptype {
    vx_dtype::as_ref(dtype).as_ptype().into()
}

/// Returns the precision of a decimal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_decimal_precision(dtype: *const vx_dtype) -> u8 {
    // TODO(joe): propagate this error up instead of expecting
    vx_dtype::as_ref(dtype)
        .as_decimal_opt()
        .vortex_expect("not a decimal dtype")
        .precision()
}

/// Returns the scale of a decimal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_decimal_scale(dtype: *const vx_dtype) -> i8 {
    // TODO(joe): propagate this error up instead of expecting
    vx_dtype::as_ref(dtype)
        .as_decimal_opt()
        .vortex_expect("not a decimal dtype")
        .scale()
}

/// If "dtype" is DTYPE_STRUCT, return owned vx_struct_fields for this struct,
/// return NULL otherwise. Returned vx_struct_fields must be released with
/// vx_struct_fields_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_struct_dtype(dtype: *const vx_dtype) -> *const vx_struct_fields {
    let Some(struct_dtype) = vx_dtype::try_as_ref(dtype)
        .ok()
        .and_then(DType::as_struct_fields_opt)
    else {
        return ptr::null();
    };
    vx_struct_fields::new(struct_dtype.clone())
}

/// If "dtype" is DTYPE_LIST, return its element dtype, return NULL otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_list_element(dtype: *const vx_dtype) -> *const vx_dtype {
    let Some(element_dtype) = vx_dtype::try_as_ref(dtype)
        .ok()
        .and_then(DType::as_list_element_opt)
    else {
        return ptr::null();
    };
    vx_dtype::new(element_dtype.as_ref().clone())
}

/// If "dtype" is DTYPE_FIXED_SIZE_LIST, return its element dtype, return NULL
/// otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_fixed_size_list_element(
    dtype: *const vx_dtype,
) -> *const vx_dtype {
    let Some(element_dtype) = vx_dtype::try_as_ref(dtype)
        .ok()
        .and_then(DType::as_fixed_size_list_element_opt)
    else {
        return ptr::null();
    };
    vx_dtype::new(element_dtype.as_ref().clone())
}

/// Returns the size of a fixed-size list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_fixed_size_list_size(dtype: *const vx_dtype) -> u32 {
    let dtype_ref = vx_dtype::as_ref(dtype);
    match dtype_ref {
        DType::FixedSizeList(_, size, _) => *size,
        _ => vortex_panic!("not a fixed-size list dtype"),
    }
}

/// Convert a dtype to ArrowSchema, resolving extension types through `session`'s Arrow
/// conversion registry.
/// You can use the dtype after conversion
/// On success, returns 0. On error, sets err and returns 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_to_arrow_schema(
    session: *const vx_session,
    dtype: *const vx_dtype,
    schema: *mut FFI_ArrowSchema,
    err: *mut *mut vx_error,
) -> c_int {
    try_or(err, 1, || {
        vortex_ensure!(!schema.is_null(), "null arrow schema");
        let session = vx_session::try_as_ref(session)?;
        let dtype = vx_dtype::try_as_ref(dtype)?;
        let arrow_schema = session.arrow().to_arrow_schema(dtype)?;
        let arrow_schema = FFI_ArrowSchema::try_from(&arrow_schema)?;
        unsafe { ptr::write(schema, arrow_schema) };
        Ok(0)
    })
}

/// Create a Vortex dtype from an Arrow C Data Interface schema, resolving extension types
/// through `session`'s Arrow conversion registry.
///
/// `schema` must point to a valid `ArrowSchema` describing a struct (record-batch) schema. It is
/// *consumed*: its `release` callback is invoked by this function and the caller must not use or
/// release it afterwards. The returned dtype is a non-nullable struct, mirroring how Arrow record
/// batches map to Vortex arrays.
///
/// Plain FixedSizeBinary fields are not supported, including inside nested fields.
///
/// On error, returns NULL and sets `err`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_dtype_from_arrow_schema(
    session: *const vx_session,
    schema: *mut FFI_ArrowSchema,
    err: *mut *mut vx_error,
) -> *const vx_dtype {
    try_or_default(err, || {
        vortex_ensure!(!schema.is_null(), "null arrow schema");
        let ffi_schema = unsafe { ptr::replace(schema, FFI_ArrowSchema::empty()) };
        let session = vx_session::try_as_ref(session)?;
        let arrow_schema = Schema::try_from(&ffi_schema)?;
        drop(ffi_schema);
        let dtype = session.arrow().from_arrow_schema(&arrow_schema)?;
        check_arrow_import_dtype(&dtype)?;

        Ok(vx_dtype::new(dtype))
    })
}

/// Reject logical dtypes that the C ABI cannot expose after Arrow import.
pub(crate) fn check_arrow_import_dtype(dtype: &DType) -> VortexResult<()> {
    vortex_ensure!(
        !contains_fixed_size_binary(dtype),
        "FixedSizeBinary Arrow imports are not supported in FFI yet"
    );

    Ok(())
}

/// Inspect logical children but leave extension storage opaque.
fn contains_fixed_size_binary(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            contains_fixed_size_binary(element)
        }
        DType::Struct(fields, _) => fields.field_dtypes().any(contains_fixed_size_binary),
        DType::Map(map, _) => {
            contains_fixed_size_binary(&map.key_dtype())
                || contains_fixed_size_binary(&map.value_dtype())
        }
        DType::Union(variants, _) => variants
            .variants()
            .any(|variant| contains_fixed_size_binary(&variant)),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::Variant(_)
        | DType::Extension(_) => false,
    }
}

#[cfg(test)]
#[expect(clippy::cast_possible_truncation)]
mod tests {

    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::StructArray;
    use vortex::buffer::Buffer;
    use vortex::dtype::DType;
    use vortex::dtype::DecimalDType;

    use super::*;
    use crate::array::vx_array;
    use crate::array::vx_array_dtype;
    use crate::array::vx_array_free;
    use crate::dtype::vx_dtype;
    use crate::dtype::vx_dtype_free;
    use crate::dtype::vx_dtype_get_variant;
    use crate::dtype::vx_dtype_new_bool;
    use crate::dtype::vx_dtype_new_primitive;
    use crate::dtype::vx_dtype_new_utf8;
    use crate::dtype::vx_dtype_variant;
    use crate::error::vx_error_code;
    use crate::error::vx_error_free;
    use crate::error::vx_error_get_code;
    use crate::ptype::vx_ptype;
    use crate::string::vx_view;
    use crate::struct_fields::vx_struct_fields_builder_add_field;
    use crate::struct_fields::vx_struct_fields_builder_finalize;
    use crate::struct_fields::vx_struct_fields_builder_new;
    use crate::struct_fields::vx_struct_fields_field_dtype;
    use crate::struct_fields::vx_struct_fields_field_name;
    use crate::struct_fields::vx_struct_fields_free;
    use crate::struct_fields::vx_struct_fields_nfields;
    use crate::vx_session_free;
    use crate::vx_session_new_with;

    #[test]
    fn test_simple() {
        unsafe {
            let ffi_dtype = vx_dtype_new_bool(true);

            // functions check
            assert_eq!(
                vx_dtype_get_variant(ffi_dtype),
                vx_dtype_variant::DTYPE_BOOL
            );

            // Field access checks.
            assert_eq!(vx_dtype::as_ref(ffi_dtype), &DType::Bool(true.into()));

            // Free the memory.
            vx_dtype_free(ffi_dtype);
        }
    }

    #[test]
    fn test_struct() {
        unsafe {
            let builder = vx_struct_fields_builder_new();
            let mut error = ptr::null_mut();
            vx_struct_fields_builder_add_field(
                builder,
                vx_view::from_str("name"),
                vx_dtype_new_utf8(false),
                &raw mut error,
            );
            assert!(error.is_null());
            vx_struct_fields_builder_add_field(
                builder,
                vx_view::from_str("age"),
                vx_dtype_new_primitive(vx_ptype::PTYPE_U8, true),
                &raw mut error,
            );
            assert!(error.is_null());
            let person = vx_struct_fields_builder_finalize(builder);
            assert_eq!(vx_struct_fields_nfields(person), 2);

            let name = vx_struct_fields_field_name(person, 0);
            assert_eq!(name.as_str().unwrap(), "name");
            let age = vx_struct_fields_field_name(person, 1);
            assert_eq!(age.as_str().unwrap(), "age");

            let dtype0 = vx_struct_fields_field_dtype(person, 0);
            let dtype1 = vx_struct_fields_field_dtype(person, 1);
            assert_eq!(vx_dtype_get_variant(dtype0), vx_dtype_variant::DTYPE_UTF8);
            assert_eq!(
                vx_dtype_get_variant(dtype1),
                vx_dtype_variant::DTYPE_PRIMITIVE
            );

            assert!(!vx_dtype_is_nullable(dtype0));
            assert!(vx_dtype_is_nullable(dtype1));
            assert_eq!(vx_dtype_primitive_ptype(dtype1), vx_ptype::PTYPE_U8);
            vx_dtype_free(dtype0);
            vx_dtype_free(dtype1);

            vx_struct_fields_free(person);
        }
    }

    #[test]
    fn test_dtype_null() {
        unsafe {
            let null_dtype = vx_dtype_new_null();
            assert_eq!(
                vx_dtype_get_variant(null_dtype),
                vx_dtype_variant::DTYPE_NULL
            );
            // Null dtype is always nullable
            assert!(vx_dtype_is_nullable(null_dtype));
            vx_dtype_free(null_dtype);
        }
    }

    #[test]
    fn test_dtype_binary() {
        unsafe {
            let binary_dtype = vx_dtype_new_binary(true);
            assert_eq!(
                vx_dtype_get_variant(binary_dtype),
                vx_dtype_variant::DTYPE_BINARY
            );
            assert!(vx_dtype_is_nullable(binary_dtype));
            vx_dtype_free(binary_dtype);

            let non_nullable = vx_dtype_new_binary(false);
            assert!(!vx_dtype_is_nullable(non_nullable));
            vx_dtype_free(non_nullable);
        }
    }

    #[test]
    fn test_dtype_list() {
        unsafe {
            let element_dtype = vx_dtype_new_primitive(vx_ptype::PTYPE_I32, false);
            let list_dtype = vx_dtype_new_list(element_dtype, true);

            assert_eq!(
                vx_dtype_get_variant(list_dtype),
                vx_dtype_variant::DTYPE_LIST
            );
            assert!(vx_dtype_is_nullable(list_dtype));

            let element = vx_dtype_list_element(list_dtype);
            assert_eq!(
                vx_dtype_get_variant(element),
                vx_dtype_variant::DTYPE_PRIMITIVE
            );
            assert_eq!(vx_dtype_primitive_ptype(element), vx_ptype::PTYPE_I32);
            assert!(!vx_dtype_is_nullable(element));
            vx_dtype_free(element);

            vx_dtype_free(list_dtype);
        }
    }

    #[test]
    fn test_dtype_fixed_size_list() {
        unsafe {
            let element_dtype = vx_dtype_new_primitive(vx_ptype::PTYPE_F64, false);
            let fsl_dtype = vx_dtype_new_fixed_size_list(element_dtype, 3, true);

            assert_eq!(
                vx_dtype_get_variant(fsl_dtype),
                vx_dtype_variant::DTYPE_FIXED_SIZE_LIST
            );
            assert!(vx_dtype_is_nullable(fsl_dtype));

            let element = vx_dtype_fixed_size_list_element(fsl_dtype);
            assert_eq!(
                vx_dtype_get_variant(element),
                vx_dtype_variant::DTYPE_PRIMITIVE
            );
            assert_eq!(vx_dtype_primitive_ptype(element), vx_ptype::PTYPE_F64);
            assert!(!vx_dtype_is_nullable(element));
            vx_dtype_free(element);

            let size = vx_dtype_fixed_size_list_size(fsl_dtype);
            assert_eq!(size, 3);

            vx_dtype_free(fsl_dtype);
        }
    }

    #[test]
    fn test_dtype_fixed_size_list_non_nullable() {
        unsafe {
            let element_dtype = vx_dtype_new_utf8(true);
            let fsl_dtype = vx_dtype_new_fixed_size_list(element_dtype, 10, false);

            assert_eq!(
                vx_dtype_get_variant(fsl_dtype),
                vx_dtype_variant::DTYPE_FIXED_SIZE_LIST
            );
            assert!(!vx_dtype_is_nullable(fsl_dtype));

            let element = vx_dtype_fixed_size_list_element(fsl_dtype);
            assert_eq!(vx_dtype_get_variant(element), vx_dtype_variant::DTYPE_UTF8);
            assert!(vx_dtype_is_nullable(element));
            vx_dtype_free(element);

            let size = vx_dtype_fixed_size_list_size(fsl_dtype);
            assert_eq!(size, 10);

            vx_dtype_free(fsl_dtype);
        }
    }

    #[test]
    fn test_nested_fixed_size_lists() {
        unsafe {
            // Create inner fixed-size list: FSL<i32>[5]
            let inner_element = vx_dtype_new_primitive(vx_ptype::PTYPE_I32, false);
            let inner_fsl = vx_dtype_new_fixed_size_list(inner_element, 5, false);

            // Create outer fixed-size list: FSL<FSL<i32>[5]>[3]
            let outer_fsl = vx_dtype_new_fixed_size_list(inner_fsl, 3, true);

            assert_eq!(
                vx_dtype_get_variant(outer_fsl),
                vx_dtype_variant::DTYPE_FIXED_SIZE_LIST
            );
            assert!(vx_dtype_is_nullable(outer_fsl));
            assert_eq!(vx_dtype_fixed_size_list_size(outer_fsl), 3);

            // Check inner FSL
            let inner = vx_dtype_fixed_size_list_element(outer_fsl);
            assert_eq!(
                vx_dtype_get_variant(inner),
                vx_dtype_variant::DTYPE_FIXED_SIZE_LIST
            );
            assert!(!vx_dtype_is_nullable(inner));
            assert_eq!(vx_dtype_fixed_size_list_size(inner), 5);

            // Check innermost element
            let innermost = vx_dtype_fixed_size_list_element(inner);
            assert_eq!(
                vx_dtype_get_variant(innermost),
                vx_dtype_variant::DTYPE_PRIMITIVE
            );
            assert_eq!(vx_dtype_primitive_ptype(innermost), vx_ptype::PTYPE_I32);
            assert!(!vx_dtype_is_nullable(innermost));

            vx_dtype_free(innermost);
            vx_dtype_free(inner);
            vx_dtype_free(outer_fsl);
        }
    }

    #[test]
    fn test_dtype_decimal() {
        unsafe {
            let decimal_dtype = vx_dtype_new_decimal(10, 2, true);
            assert_eq!(
                vx_dtype_get_variant(decimal_dtype),
                vx_dtype_variant::DTYPE_DECIMAL
            );
            assert!(vx_dtype_is_nullable(decimal_dtype));
            assert_eq!(vx_dtype_decimal_precision(decimal_dtype), 10);
            assert_eq!(vx_dtype_decimal_scale(decimal_dtype), 2);
            vx_dtype_free(decimal_dtype);

            let non_nullable = vx_dtype_new_decimal(18, -3, false);
            assert!(!vx_dtype_is_nullable(non_nullable));
            assert_eq!(vx_dtype_decimal_precision(non_nullable), 18);
            assert_eq!(vx_dtype_decimal_scale(non_nullable), -3);
            vx_dtype_free(non_nullable);
        }
    }

    #[test]
    fn test_dtype_primitive_ptype() {
        unsafe {
            let u8_dtype = vx_dtype_new_primitive(vx_ptype::PTYPE_U8, false);
            assert_eq!(vx_dtype_primitive_ptype(u8_dtype), vx_ptype::PTYPE_U8);
            assert!(!vx_dtype_is_nullable(u8_dtype));
            vx_dtype_free(u8_dtype);

            let f64_dtype = vx_dtype_new_primitive(vx_ptype::PTYPE_F64, true);
            assert_eq!(vx_dtype_primitive_ptype(f64_dtype), vx_ptype::PTYPE_F64);
            assert!(vx_dtype_is_nullable(f64_dtype));
            vx_dtype_free(f64_dtype);
        }
    }

    #[test]
    fn test_dtype_variant_conversion() {
        // Important: Verifies the From trait implementation for FFI variant enum
        // These mappings are part of the ABI contract

        let dtypes = vec![
            DType::Null,
            DType::Bool(true.into()),
            DType::Primitive(vortex::dtype::PType::I32, false.into()),
            DType::Decimal(DecimalDType::new(10, 2), true.into()),
            DType::Utf8(false.into()),
            DType::Binary(true.into()),
            DType::FixedSizeList(
                Arc::new(DType::Primitive(vortex::dtype::PType::U8, false.into())),
                4,
                true.into(),
            ),
        ];

        for dtype in dtypes {
            let variant: vx_dtype_variant = (&dtype).into();
            match dtype {
                DType::Null => assert_eq!(variant, vx_dtype_variant::DTYPE_NULL),
                DType::Bool(_) => assert_eq!(variant, vx_dtype_variant::DTYPE_BOOL),
                DType::Primitive(..) => assert_eq!(variant, vx_dtype_variant::DTYPE_PRIMITIVE),
                DType::Decimal(..) => assert_eq!(variant, vx_dtype_variant::DTYPE_DECIMAL),
                DType::Utf8(_) => assert_eq!(variant, vx_dtype_variant::DTYPE_UTF8),
                DType::Binary(_) => assert_eq!(variant, vx_dtype_variant::DTYPE_BINARY),
                DType::FixedSizeList(..) => {
                    assert_eq!(variant, vx_dtype_variant::DTYPE_FIXED_SIZE_LIST)
                }
                _ => {}
            }
        }
    }

    // Helper function for struct introspection tests
    fn create_test_struct_array() -> ArrayRef {
        let nums: Buffer<i32> = (0..1000).collect();
        let floats: Buffer<f32> = (0..1000).map(|x| x as f32).collect();

        StructArray::try_from_iter([("nums", nums.into_array()), ("floats", floats.into_array())])
            .unwrap()
            .into_array()
    }

    // TODO: re-enable under miri once parking_lot_core fixes strict-provenance violations
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_comprehensive_struct_introspection() {
        let array = create_test_struct_array();
        let vx_arr = vx_array::new(array);
        let dtype_ptr = unsafe { vx_array_dtype(vx_arr) };

        let struct_fields_ptr = unsafe { vx_dtype_struct_dtype(dtype_ptr) };
        let n_fields = unsafe { vx_struct_fields_nfields(struct_fields_ptr) };
        assert_eq!(n_fields, 2);

        // Test both field names
        for i in 0..n_fields {
            let field_name = unsafe { vx_struct_fields_field_name(struct_fields_ptr, i as usize) };
            assert!(!field_name.ptr.is_null());

            let expected_name = if i == 0 { "nums" } else { "floats" };
            assert_eq!(unsafe { field_name.as_str() }.unwrap(), expected_name);
        }

        unsafe {
            vx_struct_fields_free(struct_fields_ptr);
            vx_dtype_free(dtype_ptr);
            vx_array_free(vx_arr);
        }
    }

    // TODO: re-enable under miri once parking_lot_core fixes strict-provenance violations
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_dtype_from_arrow_schema() {
        use arrow_schema::DataType;
        use arrow_schema::Field;

        let arrow_schema = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let mut ffi_schema = FFI_ArrowSchema::try_from(&arrow_schema).unwrap();

        let session = vx_session_new_with(|s| s);
        let mut error = ptr::null_mut();
        let dtype =
            unsafe { vx_dtype_from_arrow_schema(session, &raw mut ffi_schema, &raw mut error) };
        assert!(error.is_null());
        assert!(!dtype.is_null());

        unsafe {
            assert_eq!(vx_dtype_get_variant(dtype), vx_dtype_variant::DTYPE_STRUCT);
            assert!(!vx_dtype_is_nullable(dtype));
            let fields = vx_dtype_struct_dtype(dtype);
            assert_eq!(vx_struct_fields_nfields(fields), 2);
            assert_eq!(
                vx_struct_fields_field_name(fields, 0).as_str().unwrap(),
                "a"
            );
            assert_eq!(
                vx_struct_fields_field_name(fields, 1).as_str().unwrap(),
                "b"
            );
            let f0 = vx_struct_fields_field_dtype(fields, 0);
            assert_eq!(vx_dtype_get_variant(f0), vx_dtype_variant::DTYPE_PRIMITIVE);
            assert_eq!(vx_dtype_primitive_ptype(f0), vx_ptype::PTYPE_I64);
            assert!(!vx_dtype_is_nullable(f0));
            vx_dtype_free(f0);
            let f1 = vx_struct_fields_field_dtype(fields, 1);
            assert_eq!(vx_dtype_get_variant(f1), vx_dtype_variant::DTYPE_UTF8);
            assert!(vx_dtype_is_nullable(f1));
            vx_struct_fields_free(fields);
            vx_dtype_free(f1);
            vx_dtype_free(dtype);
            vx_session_free(session);
        }

        // Verify schema is still consumed and released when session is null.
        let mut ffi_schema = FFI_ArrowSchema::try_from(&arrow_schema).unwrap();
        let mut error = ptr::null_mut();
        let dtype =
            unsafe { vx_dtype_from_arrow_schema(ptr::null(), &raw mut ffi_schema, &raw mut error) };
        assert!(dtype.is_null());
        assert!(!error.is_null());
        assert!(ffi_schema.release().is_none());
        unsafe { vx_error_free(error) };
    }

    #[test]
    fn test_dtype_and_struct_fields_null_and_invalid_inputs() {
        unsafe {
            assert!(vx_dtype_clone(ptr::null()).is_null());
            assert!(vx_dtype_new_list(ptr::null(), false).is_null());
            assert!(vx_dtype_new_fixed_size_list(ptr::null(), 4, false).is_null());
            assert!(vx_dtype_new_struct(ptr::null_mut(), false).is_null());
            assert!(vx_dtype_new_decimal(0, 0, false).is_null());
            assert!(vx_dtype_new_decimal(100, 0, false).is_null());
            assert!(!vx_dtype_is_nullable(ptr::null()));
            assert!(vx_dtype_struct_dtype(ptr::null()).is_null());
            assert!(vx_dtype_list_element(ptr::null()).is_null());
            assert!(vx_dtype_fixed_size_list_element(ptr::null()).is_null());
        }
    }

    #[test]
    fn test_dtype_arrow_and_struct_fields_null_guards() {
        unsafe {
            let bool_dtype = vx_dtype_new_bool(false);
            let mut error = ptr::null_mut();
            assert_eq!(
                vx_dtype_to_arrow_schema(ptr::null(), bool_dtype, ptr::null_mut(), &raw mut error),
                1
            );
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);
            vx_dtype_free(bool_dtype);

            assert_eq!(vx_struct_fields_nfields(ptr::null()), 0);
            assert!(vx_struct_fields_field_name(ptr::null(), 0).ptr.is_null());
            assert!(vx_struct_fields_field_dtype(ptr::null(), 0).is_null());
            assert!(vx_struct_fields_builder_finalize(ptr::null_mut()).is_null());

            let mut error = ptr::null_mut();
            vx_struct_fields_builder_add_field(
                ptr::null_mut(),
                vx_view::from_str("a"),
                vx_dtype_new_bool(false),
                &raw mut error,
            );
            assert!(!error.is_null());
            assert_eq!(vx_error_get_code(error), vx_error_code::VX_ERROR_CODE_OTHER);
            vx_error_free(error);
        }
    }
}
