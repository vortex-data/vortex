// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ptr;
use std::sync::Arc;

use vortex::dtype::DType;
use vortex::dtype::StructFields;

use crate::box_wrapper;
use crate::dtype::vx_dtype;
use crate::error::catch_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::string::vx_view;

box_wrapper!(
    /// Represents a Vortex struct data type, without top-level nullability.
    StructFields,
    vx_struct_fields
);

/// Return the number of fields in the struct dtype.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_nfields(fields: *const vx_struct_fields) -> u64 {
    catch_or(0, || {
        vx_struct_fields::try_as_ref(fields)
            .map(|fields| fields.nfields() as u64)
            .unwrap_or(0)
    })
}

/// Return field name at a given index.
/// If index is out of bounds, returns {NULL, 0}.
///
/// Returned view is valid as long as "dtype" is valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_field_name(
    fields: *const vx_struct_fields,
    idx: usize,
) -> vx_view {
    catch_or(vx_view::null(), || {
        let Ok(struct_dtype) = vx_struct_fields::try_as_ref(fields) else {
            return vx_view::null();
        };
        if idx >= struct_dtype.nfields() {
            return vx_view::null();
        }
        vx_view::from_str(struct_dtype.names()[idx].inner())
    })
}

/// Return an owned dtype of the field at a given index.
/// Returns NULL if index is out of bounds or if dtype cannot be parsed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_field_dtype(
    fields: *const vx_struct_fields,
    idx: usize,
) -> *const vx_dtype {
    catch_or(ptr::null(), || {
        let Ok(struct_dtype) = vx_struct_fields::try_as_ref(fields) else {
            return ptr::null();
        };

        if idx >= struct_dtype.nfields() {
            return ptr::null();
        }

        match struct_dtype.field_by_index(idx) {
            Some(field_dtype) => vx_dtype::new(field_dtype),
            None => ptr::null(),
        }
    })
}

pub(crate) struct StructDTypeBuilder {
    names: Vec<Arc<str>>,
    fields: Vec<DType>,
}

box_wrapper!(
    /// Builder for creating a [`vx_struct_fields`].
    StructDTypeBuilder,
    vx_struct_fields_builder
);

/// Create a new struct dtype builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_builder_new() -> *mut vx_struct_fields_builder {
    catch_or(ptr::null_mut(), || {
        vx_struct_fields_builder::new(StructDTypeBuilder {
            names: Vec::new(),
            fields: Vec::new(),
        })
    })
}

/// Add a field to the struct dtype builder.
///
/// "name" is copied. Takes ownership of "dtype".
/// Caller must free or finalize the builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_builder_add_field(
    builder: *mut vx_struct_fields_builder,
    name: vx_view,
    dtype: *const vx_dtype,
    error_out: *mut *mut vx_error,
) {
    try_or_default(error_out, || {
        let field = *vx_dtype::try_into_box(dtype.cast_mut())?;
        let builder = vx_struct_fields_builder::try_as_mut(builder)?;
        let name = Arc::from(unsafe { name.as_str() }?);
        builder.fields.push(field);
        builder.names.push(name);
        Ok(())
    })
}

/// Finalize the struct dtype builder, returning vx_struct_fields.
///
/// Takes ownership of "builder".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_struct_fields_builder_finalize(
    builder: *mut vx_struct_fields_builder,
) -> *mut vx_struct_fields {
    catch_or(ptr::null_mut(), || {
        let Ok(builder) = vx_struct_fields_builder::try_into_box(builder) else {
            return ptr::null_mut();
        };
        let StructDTypeBuilder { names, fields } = *builder;
        let struct_dtype = StructFields::new(names.into(), fields);
        vx_struct_fields::new(struct_dtype)
    })
}
