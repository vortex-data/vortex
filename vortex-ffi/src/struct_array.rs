// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
use std::ptr;

use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::StructArray;
use vortex::array::validity::Validity;
use vortex::dtype::FieldName;
use vortex::error::vortex_bail;

use crate::array::vx_array;
use crate::array::vx_validity;
use crate::box_wrapper;
use crate::error::catch_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::string::vx_view;
use crate::to_field_name;

pub(crate) struct StructBuilder {
    names: Vec<FieldName>,
    fields: Vec<ArrayRef>,
    validity: Validity,
}

box_wrapper!(StructBuilder, vx_struct_column_builder);

/// Create a new column-wise struct array builder with given validity and a
/// capacity hint. validity can't be NULL.
/// Capacity hint is for the number of columns.
/// If you don't know capacity, pass 0.
/// if validity is NULL, returns NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_column_builder_new(
    validity: *const vx_validity,
    capacity: usize,
) -> *mut vx_struct_column_builder {
    catch_or(ptr::null_mut(), || {
        if validity.is_null() {
            return ptr::null_mut();
        }
        let Ok(validity) = Validity::try_from(unsafe { &*validity }) else {
            return ptr::null_mut();
        };
        let mut names = Vec::new();
        let mut fields = Vec::new();
        if names.try_reserve(capacity).is_err() || fields.try_reserve(capacity).is_err() {
            return ptr::null_mut();
        }
        let builder = StructBuilder {
            names,
            fields,
            validity,
        };
        vx_struct_column_builder::new(builder)
    })
}

/// Add a named field to a struct array builder.
/// All arguments must be non-NULL.
/// If field's length doesn't match lengths of previous fields, sets error.
/// If an error is returned, the builder is still valid, and caller must
/// deallocate it using vx_struct_column_builder_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_column_builder_add_field(
    builder: *mut vx_struct_column_builder,
    name: vx_view,
    field: *const vx_array,
    error: *mut *mut vx_error,
) {
    try_or_default(error, || {
        let builder = vx_struct_column_builder::try_as_mut(builder)?;
        let name = unsafe { to_field_name(name)? };
        let field = vx_array::try_as_ref(field)?.clone();

        if !builder.fields.is_empty() && field.len() != builder.fields[0].len() {
            vortex_bail!(
                "Field length mismatch: expected {}, got {}",
                builder.fields[0].len(),
                field.len()
            );
        }
        builder.names.push(name);
        builder.fields.push(field);
        Ok(())
    })
}

/// Finalize a struct array builder, returning a struct array.
/// Consumes the builder. Caller doesn't need to free the builder after calling
/// this function.
///
/// Example:
///
/// vx_error* error = NULL;
///
/// vx_validity validity = {};
/// validity.type = VX_VALIDITY_NON_NULLABLE;
///
/// const vx_array* field_array = vx_array_new_null(5);
/// const vx_struct_column_builder* builder =
///     vx_struct_column_builder_new(&validity, 1);
///
/// vx_struct_column_builder_add_field(builder, "age", field_array, &error);
///
/// vx_array* struct_array = vx_struct_column_builder_finalize(builder, &error);
///
/// vx_array_free(struct_array);
/// vx_array_free(field_array);
#[unsafe(no_mangle)]
pub extern "C" fn vx_struct_column_builder_finalize(
    builder: *mut vx_struct_column_builder,
    error: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error, || {
        let builder = *vx_struct_column_builder::try_into_box(builder)?;
        let rows = if builder.fields.is_empty() {
            0
        } else {
            builder.fields[0].len()
        };
        let array =
            StructArray::try_new(builder.names.into(), builder.fields, rows, builder.validity)?;
        Ok(vx_array::new(array.into_array()))
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::LazyLock;

    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::buffer::buffer;
    use vortex::session::VortexSession;

    use crate::array::vx_array;
    use crate::array::vx_array_free;
    use crate::array::vx_array_new_null;
    use crate::array::vx_array_new_primitive;
    use crate::array::vx_validity;
    use crate::array::vx_validity_type;
    use crate::error::vx_error_free;
    use crate::ptype::vx_ptype;
    use crate::string::vx_view;
    use crate::struct_array::vx_struct_column_builder_add_field;
    use crate::struct_array::vx_struct_column_builder_finalize;
    use crate::struct_array::vx_struct_column_builder_free;
    use crate::struct_array::vx_struct_column_builder_new;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_empty() {
        let validity = vx_validity {
            r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
            array: ptr::null(),
        };
        unsafe {
            let builder = vx_struct_column_builder_new(&raw const validity, 0);
            assert!(!builder.is_null());
            vx_struct_column_builder_free(builder);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_many() {
        let mut ctx = SESSION.create_execution_ctx();
        let names = ["age", "name"];
        let age_field = PrimitiveArray::new(buffer![30u8, 25u8, 35u8], Validity::NonNullable);
        let name_field = VarBinViewArray::from_iter_str(["Alice", "Bob", "Charlie"]);
        let struct_array = StructArray::try_new(
            names.into(),
            vec![age_field.into_array(), name_field.clone().into_array()],
            3,
            Validity::NonNullable,
        )
        .unwrap();

        let validity = vx_validity {
            r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
            array: ptr::null(),
        };

        unsafe {
            let mut error = ptr::null_mut();
            let builder = vx_struct_column_builder_new(&raw const validity, 2);
            assert!(!builder.is_null());

            let ffi_age = [30u8, 25u8, 35u8];
            let ffi_age_field = vx_array_new_primitive(
                vx_ptype::PTYPE_U8,
                &raw const ffi_age as *const c_void,
                3,
                &raw const validity,
                &raw mut error,
            );
            assert!(!ffi_age_field.is_null());
            assert!(error.is_null());

            vx_struct_column_builder_add_field(
                builder,
                vx_view::from_str("age"),
                ffi_age_field,
                &raw mut error,
            );
            assert!(error.is_null());

            // Check field mismatch
            let ffi_null_field = vx_array_new_null(5);
            vx_struct_column_builder_add_field(
                builder,
                vx_view::from_str("null"),
                ffi_null_field,
                &raw mut error,
            );
            assert!(!error.is_null());
            vx_error_free(error);
            vx_array_free(ffi_null_field);

            // Can't create a string array from C API yet.
            let ffi_name_field = vx_array::new(name_field.into_array());
            vx_struct_column_builder_add_field(
                builder,
                vx_view::from_str("name"),
                ffi_name_field,
                &raw mut error,
            );
            assert!(error.is_null());

            let array = vx_struct_column_builder_finalize(builder, &raw mut error);
            assert!(error.is_null());
            assert!(!array.is_null());

            {
                let array = vx_array::as_ref(array);
                assert_arrays_eq!(array, struct_array, &mut ctx);
            }

            vx_array_free(array);
            vx_array_free(ffi_name_field);
            vx_array_free(ffi_age_field);
        }
    }
}
