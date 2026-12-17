// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FFI interface for working with Vortex Arrays.
use std::ffi::c_void;
use std::ptr;

use arrow_array::array::make_array;
use arrow_array::ffi::FFI_ArrowArray;
use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi::from_ffi;
use arrow_schema::Field;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Decimal;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Extension;
use vortex::array::arrays::Filter;
use vortex::array::arrays::FixedSizeBinary;
use vortex::array::arrays::FixedSizeBinaryArray;
use vortex::array::arrays::Masked;
use vortex::array::arrays::NullArray;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::Struct;
use vortex::array::arrays::VarBin;
use vortex::array::arrays::VarBinView;
use vortex::array::arrays::bool::BoolArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrays::varbin::VarBinArraySlotsExt;
use vortex::array::match_each_integer_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::BitBuffer;
use vortex::buffer::Buffer;
use vortex::dtype::DType;
use vortex::dtype::IntegerPType;
use vortex::dtype::PType;
use vortex::dtype::half::f16;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fastlanes::FoRReferences;
use vortex::encodings::fsst::FSST;
use vortex::encodings::fsst::FSSTArraySlotsExt;
use vortex::encodings::runend::RunEnd;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::error::vortex_panic;
use vortex::expr::ArrayExprExt;
use vortex_arrow::ArrowSessionExt;
use vortex_onpair::OnPair;
use vortex_onpair::OnPairArraySlotsExt;

use crate::box_wrapper;
use crate::dtype::vx_dtype;
use crate::dtype::vx_dtype_variant;
use crate::error::try_or;
use crate::error::try_or_default;
use crate::error::vx_error;
use crate::expression::vx_expression;
use crate::ptype::vx_ptype;
use crate::scalar::vx_scalar;
use crate::session::vx_session;
use crate::session::vx_session_ref;
use crate::vx_view;

box_wrapper!(
    /// Arrays are reference-counted handles to owned memory buffers that hold
    /// scalars. These buffers can be held in a number of physical encodings to
    /// perform lightweight compression that exploits the particular data
    /// distribution of the array's values.
    ///
    /// Every data type recognized by Vortex also has a canonical physical
    /// encoding format, which arrays can be canonicalized into for ease of
    /// access in compute functions.
    ///
    /// Cloning an array is a cheap operation.
    ///
    /// Unless stated explicitly, all operations with vx_array don't take
    /// ownership of it, and thus the array must be freed by the caller.
    ArrayRef,
    vx_array
);

/// Readonly view over bitpacked booleans.
///
/// "elements" is the number of bits/elements. Use vx_bool_view_words(view) to
/// get the number of uint8_t words.
/// Bits are laid out LSB-first.
///
/// "bit_offset" is in [0; 8) and lets a view start at a non-byte-aligned bit.
/// Use vx_bool_view_nth(view, index) macro to read a single element.
///
/// Example:
/// "view" holds 6 boolean elements, bit_offset=2, first 5 elements are "true",
/// last is "false".
///
/// uint8_t word = 0b01111100;
/// vx_bool_view view = {&word, 6, 2};
#[repr(C)]
pub struct vx_bool_view {
    /// Element 0 is bit "bit_offset" of "ptr".
    pub ptr: *const u8,
    /// Number of elements represented by "ptr".
    pub elements: usize,
    /// Bit offset of element 0 within the first byte of "ptr".
    pub bit_offset: usize,
}

impl vx_bool_view {
    /// {NULL, 0, 0}
    const fn null() -> vx_bool_view {
        vx_bool_view {
            ptr: ptr::null(),
            elements: 0,
            bit_offset: 0,
        }
    }

    fn len(&self) -> usize {
        (self.elements + self.bit_offset).div_ceil(8)
    }
}

/// Borrow the [`ArrayRef`] behind a [`vx_array`] handle, erroring on a null pointer.
///
/// A building block for FFI crates layered on top of the base Vortex C API.
///
/// # Safety
///
/// `array` must be null or a valid `vx_array` pointer created by this crate, and must stay valid
/// for the returned reference.
pub unsafe fn vx_array_ref<'a>(array: *const vx_array) -> VortexResult<&'a ArrayRef> {
    vortex_ensure!(!array.is_null(), "null vx_array");
    Ok(vx_array::as_ref(array))
}

/// Check if array's dtype is nullable.
/// As a particular example, a Null array is nullable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_is_nullable(array: *const vx_array) -> bool {
    vx_array::try_as_ref(array)
        .map(|array| array.dtype().is_nullable())
        .unwrap_or(false)
}

/// Check array's dtype against a variant.
/// Equivalent to vx_get_dtype_variant(vx_array_dtype(array)).
///
/// Example:
///
/// const vx_array* array = vx_array_new_null(1);
/// assert(vx_array_has_dtype(array, DTYPE_NULL));
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_has_dtype(
    array: *const vx_array,
    variant: vx_dtype_variant,
) -> bool {
    vx_array::try_as_ref(array)
        .ok()
        .and_then(|array| vx_dtype_variant::try_from_dtype(array.dtype()))
        .is_some_and(|other| other == variant)
}

/// Check whether array has a Primitive dtype with a specific ptype.
///
/// const vx_array* array = vx_array_new_null(1);
/// assert(!vx_array_is_primitive(array, PTYPE_U32));
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_is_primitive(array: *const vx_array, ptype: vx_ptype) -> bool {
    let Ok(array) = vx_array::try_as_ref(array) else {
        return false;
    };
    let ptype = ptype.into();
    match array.dtype() {
        DType::Primitive(other, _) => other == &ptype,
        _ => false,
    }
}

/// Validity representation for arrays constructed through the C FFI.
#[repr(C)]
pub enum vx_validity_type {
    /// Items can't be null
    VX_VALIDITY_NON_NULLABLE = 0,
    /// All items are valid
    VX_VALIDITY_ALL_VALID = 1,
    /// All items are invalid
    VX_VALIDITY_ALL_INVALID = 2,
    /// Items validity is determined by a boolean array. True values in boolean
    /// array are valid, false values are invalid (null)
    VX_VALIDITY_ARRAY = 3,
}

/// Array validity descriptor used by C FFI constructors.
#[repr(C)]
pub struct vx_validity {
    /// The kind of validity represented by this descriptor.
    pub r#type: vx_validity_type,
    /// If type is not VX_VALIDITY_ARRAY, this is NULL.
    /// If type is VX_VALIDITY_ARRAY, this is set to an owned boolean validity
    /// array which must be freed by the caller.
    pub array: *const vx_array,
}

impl TryFrom<&vx_validity> for Validity {
    type Error = vortex::error::VortexError;

    fn try_from(validity: &vx_validity) -> VortexResult<Self> {
        match validity.r#type {
            vx_validity_type::VX_VALIDITY_NON_NULLABLE => Ok(Validity::NonNullable),
            vx_validity_type::VX_VALIDITY_ALL_VALID => Ok(Validity::AllValid),
            vx_validity_type::VX_VALIDITY_ALL_INVALID => Ok(Validity::AllInvalid),
            vx_validity_type::VX_VALIDITY_ARRAY => Ok(Validity::Array(
                vx_array::try_as_ref(validity.array)?.clone(),
            )),
        }
    }
}

impl From<Validity> for vx_validity {
    fn from(validity: Validity) -> Self {
        match validity {
            Validity::NonNullable => vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            },
            Validity::AllValid => vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_ALL_VALID,
                array: ptr::null(),
            },
            Validity::AllInvalid => vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_ALL_INVALID,
                array: ptr::null(),
            },
            Validity::Array(array) => vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_ARRAY,
                array: vx_array::new(array),
            },
        }
    }
}

/// Return array's validity as a type and a boolean array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_get_validity(
    array: *const vx_array,
    validity: *mut vx_validity,
    error: *mut *mut vx_error,
) {
    try_or_default(error, || {
        vortex_ensure!(!validity.is_null(), "null validity");
        let array = vx_array::try_as_ref(array)?;
        *unsafe { &mut *validity } = array.validity()?.into();
        Ok(())
    });
}

/// Get the length of the array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_len(array: *const vx_array) -> usize {
    vx_array::try_as_ref(array)
        .map(|array| array.len())
        .unwrap_or(0)
}

/// Get array's dtype
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_dtype(array: *const vx_array) -> *const vx_dtype {
    let Ok(array) = vx_array::try_as_ref(array) else {
        return ptr::null();
    };
    vx_dtype::new(array.dtype().clone())
}

// Return a field for array at index.
// Returns NULL and sets error_out if index is out of bounds or array is not a
// canonical Struct array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_get_field(
    array: *const vx_array,
    index: usize,
    error_out: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error_out, || {
        let array = vx_array::try_as_ref(array)?;
        let struct_array = array.as_opt::<Struct>().ok_or_else(|| {
            vortex_err!(
                "vx_array_get_field requires a canonical Struct array, got {}",
                array.encoding_id()
            )
        })?;

        let field_array = struct_array
            .unmasked_field_opt(index)
            .ok_or_else(|| vortex_err!("Field index out of bounds"))?
            .clone();

        Ok(vx_array::new(field_array))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_slice(
    array: *const vx_array,
    start: usize,
    stop: usize,
    error_out: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error_out, || {
        let array = vx_array::try_as_ref(array)?;
        let sliced = array.slice(start..stop)?;
        Ok(vx_array::new(sliced))
    })
}

/// Check whether array's element at index is invalid (null) according to the
/// validity array. Sets error if index is out of bounds or underlying validity
/// array is corrupted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_element_is_invalid(
    session: *const vx_session,
    array: *const vx_array,
    index: usize,
    error: *mut *mut vx_error,
) -> bool {
    try_or_default(error, || {
        let session = unsafe { vx_session_ref(session) }?;
        vx_array::try_as_ref(array)?.is_invalid(index, &mut session.create_execution_ctx())
    })
}

/// Check how many items in the array are invalid (null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_invalid_count(
    session: *const vx_session,
    array: *const vx_array,
    error_out: *mut *mut vx_error,
) -> usize {
    try_or_default(error_out, || {
        let session = unsafe { vx_session_ref(session) }?;
        let array = vx_array::try_as_ref(array)?;
        array.invalid_count(&mut session.create_execution_ctx())
    })
}

/// Increase reference count on vx_array
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_clone(ptr: *const vx_array) -> *const vx_array {
    let Ok(array) = vx_array::try_as_ref(ptr) else {
        return ptr::null();
    };
    vx_array::new(array.clone())
}

/// Create a new array with DTYPE_NULL dtype.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_new_null(len: usize) -> *const vx_array {
    vx_array::new(NullArray::new(len).into_array())
}

/// SAFETY:
/// `ptr` must be valid for `len` reads of `T`, properly aligned,
/// and must not be null if `len > 0`.
unsafe fn primitive_from_raw<T: vortex::dtype::NativePType>(
    ptr: *const T,
    len: usize,
    validity: &vx_validity,
) -> VortexResult<*const vx_array> {
    let slice = if len == 0 {
        &[]
    } else {
        vortex_ensure!(!ptr.is_null(), "ptr is NULL with len > 0");
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    let buffer = Buffer::copy_from(slice);
    let array = PrimitiveArray::try_new(buffer, Validity::try_from(validity)?)?;
    Ok(vx_array::new(array.into_array()))
}

/// Create a new primitive array from an existing buffer.
/// It is caller's responsibility to ensure ptr points to a buffer of correct
/// type. ptr buffer contents are copied.
/// validity can't be NULL.
///
/// Example:
///
/// const vx_error* error = NULL;
/// vx_validity validity = {};
/// validity.type = VX_VALIDITY_NON_NULLABLE;
/// uint32_t buffer[] = {1, 2, 3};
/// const vx_array* array = vx_array_new_primitive(PTYPE_U32, buffer, 3,
///     &validity, &error);
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub extern "C" fn vx_array_new_primitive(
    ptype: vx_ptype,
    ptr: *const c_void,
    len: usize,
    validity: *const vx_validity,
    error: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error, || {
        vortex_ensure!(!validity.is_null(), "validity is NULL");
        let validity = unsafe { &*validity };

        match ptype {
            vx_ptype::PTYPE_U8 => unsafe { primitive_from_raw(ptr as *const u8, len, validity) },
            vx_ptype::PTYPE_U16 => unsafe { primitive_from_raw(ptr as *const u16, len, validity) },
            vx_ptype::PTYPE_U32 => unsafe { primitive_from_raw(ptr as *const u32, len, validity) },
            vx_ptype::PTYPE_U64 => unsafe { primitive_from_raw(ptr as *const u64, len, validity) },
            vx_ptype::PTYPE_I8 => unsafe { primitive_from_raw(ptr as *const i8, len, validity) },
            vx_ptype::PTYPE_I16 => unsafe { primitive_from_raw(ptr as *const i16, len, validity) },
            vx_ptype::PTYPE_I32 => unsafe { primitive_from_raw(ptr as *const i32, len, validity) },
            vx_ptype::PTYPE_I64 => unsafe { primitive_from_raw(ptr as *const i64, len, validity) },
            vx_ptype::PTYPE_F16 => unsafe { primitive_from_raw(ptr as *const f16, len, validity) },
            vx_ptype::PTYPE_F32 => unsafe { primitive_from_raw(ptr as *const f32, len, validity) },
            vx_ptype::PTYPE_F64 => unsafe { primitive_from_raw(ptr as *const f64, len, validity) },
        }
    })
}

/// Create a new Bool array from vx_bool_view.
///
/// Example:
///
/// a Bool array with 9 elements, first 8 are "true", last is "false".
///
/// const vx_error* error = NULL;
/// vx_validity validity = {};
/// validity.type = VX_VALIDITY_NON_NULLABLE;
///
/// uint8_t words\[2\] = {0xff, 0}; // 11111111 00000000
/// vx_bool_view view = {words, 9, 0};
///
/// const vx_array* array = vx_array_new_bool(&view, &validity, &error);
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub extern "C" fn vx_array_new_bool(
    view: *const vx_bool_view,
    validity: *const vx_validity,
    error: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error, || {
        vortex_ensure!(!view.is_null());
        vortex_ensure!(!validity.is_null());
        let bits = unsafe { &*view };
        let validity = unsafe { &*validity };
        vortex_ensure!(bits.bit_offset < 8, "bit_offset must be in [0; 8)");
        let byte_len = bits.len();

        let slice = if bits.ptr.is_null() {
            vortex_ensure_eq!(byte_len, 0, "nonzero length but null pointer for view");
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(bits.ptr, byte_len) }
        };
        let buffer = Buffer::copy_from(slice);
        let bits = BitBuffer::new_with_offset(buffer, bits.elements, bits.bit_offset);
        let array = BoolArray::try_new(bits, Validity::try_from(validity)?)?;
        Ok(vx_array::new(array.into_array()))
    })
}

/// Copy packed bytes into a fixed-size binary array.
///
/// Supply exactly `len * byte_width` bytes, including bytes for null rows. A zero-width array has
/// `len` rows even though its byte buffer is empty.
///
/// Returns NULL on error and writes the error to `error_out` if it is not NULL.
///
/// # Safety
///
/// A non-NULL `values.ptr` must point to `values.len` readable bytes. A non-NULL `validity`
/// must point to a live validity descriptor, including its array handle if present. A non-NULL
/// `error_out` must point to a writable error slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_new_fixed_size_binary(
    values: vx_view,
    byte_width: u32,
    len: usize,
    validity: *const vx_validity,
    error_out: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error_out, || {
        vortex_ensure!(
            !validity.is_null(),
            "expected a validity descriptor, got NULL"
        );
        vortex_ensure!(
            values.len <= isize::MAX as usize,
            "byte buffer length must fit in isize, got {}",
            values.len
        );

        let expected_len = len.checked_mul(byte_width as usize).ok_or_else(|| {
            vortex_err!(
                "fixed-size binary byte count must fit in usize, got {len} rows of {byte_width} bytes"
            )
        })?;
        vortex_ensure_eq!(
            values.len,
            expected_len,
            "expected {expected_len} bytes for fixed-size binary values, got {}",
            values.len
        );

        // SAFETY: The caller supplies a live validity descriptor.
        let validity = Validity::try_from(unsafe { &*validity })?;

        // SAFETY: The caller supplies a readable byte view whose length fits in isize.
        let bytes = unsafe { values.as_bytes() }?;
        let alignment = FixedSizeBinaryArray::required_alignment(byte_width);
        let values = Buffer::copy_from_aligned(bytes, alignment);
        let array = FixedSizeBinaryArray::try_new(values, byte_width, validity, len)?;

        Ok(vx_array::new(array.into_array()))
    })
}

/// Create a Vortex array by importing an Arrow array via the Arrow C Data Interface.
///
/// `array` and `schema` together describe a single Arrow array (the standard Arrow C Data
/// Interface pair, e.g. as produced by exporting a record batch). Both are *consumed*: their
/// `release` callbacks are invoked by this function and the caller must not use or release them
/// afterwards.
///
/// `nullable` controls the top-level nullability of the resulting array's dtype. For an Arrow
/// record batch (which has no top-level validity) pass `false`.
///
/// On error, returns NULL and sets `error_out`.
///
/// Example:
///
/// // export an Arrow record batch into (array, schema), then:
/// vx_error* error = NULL;
/// const vx_array* vx = vx_array_from_arrow(session, &array, &schema, false, &error);
/// // ... push it to a sink or write it ...
/// vx_array_free(vx);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_from_arrow(
    session: *const vx_session,
    array: *mut FFI_ArrowArray,
    schema: *mut FFI_ArrowSchema,
    nullable: bool,
    error_out: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error_out, || {
        let ffi_array =
            (!array.is_null()).then(|| unsafe { ptr::replace(array, FFI_ArrowArray::empty()) });
        let ffi_schema =
            (!schema.is_null()).then(|| unsafe { ptr::replace(schema, FFI_ArrowSchema::empty()) });
        let ffi_array = ffi_array.ok_or_else(|| vortex_err!("null arrow array"))?;
        let ffi_schema = ffi_schema.ok_or_else(|| vortex_err!("null arrow schema"))?;
        let session = vx_session::try_as_ref(session)?;
        let array_data = unsafe { from_ffi(ffi_array, &ffi_schema) }?;
        let field = Field::try_from(&ffi_schema)?.with_nullable(nullable);
        drop(ffi_schema);
        let arrow_array = make_array(array_data);
        let vortex_array = session.arrow().from_arrow_array(arrow_array, &field)?;

        Ok(vx_array::new(vortex_array))
    })
}

enum ByteViewKind {
    Utf8,
    Binary,
}

/// The returned view borrows the array and must not outlive it.
fn byte_view_at(array: &ArrayRef, index: usize, kind: ByteViewKind) -> VortexResult<vx_view> {
    vortex_ensure!(
        index < array.len(),
        "index out of bounds: expected an index less than {}, got {index}",
        array.len()
    );

    match (kind, array.dtype()) {
        (ByteViewKind::Binary, DType::FixedSizeBinary(..)) => {
            fixed_size_binary_view_at(array, index)
        }
        (ByteViewKind::Utf8, DType::Utf8(_)) | (ByteViewKind::Binary, DType::Binary(_)) => {
            let views = array.as_opt::<VarBinView>().ok_or_else(|| {
                vortex_err!("expected a canonical array, got {}", array.encoding_id())
            })?;

            Ok(vx_view::from_bytes(views.bytes_at(index).as_slice()))
        }
        (ByteViewKind::Utf8, dtype) => vortex_bail!("expected Utf8, got {dtype}"),
        (ByteViewKind::Binary, dtype) => {
            vortex_bail!("expected Binary or FixedSizeBinary, got {dtype}")
        }
    }
}

fn fixed_size_binary_view_at(array: &ArrayRef, index: usize) -> VortexResult<vx_view> {
    let array = array.as_opt::<FixedSizeBinary>().ok_or_else(|| {
        vortex_err!(
            "expected a canonical FixedSizeBinary array, got {}",
            array.encoding_id()
        )
    })?;
    vortex_ensure!(
        array.buffer_handle().as_host_opt().is_some(),
        "expected fixed-size binary values in host memory, got device memory"
    );

    Ok(vx_view::from_bytes(array.value(index)))
}

/// Return the UTF-8 string at `index` in a canonical Utf8 array.
///
/// Check validity with `vx_array_get_validity`; the bytes of null rows are unspecified.
/// Errors if the index is out of bounds or the array is not a canonical Utf8 array.
///
/// # Safety
///
/// The pointer and view lifetime requirements are the same as for `vx_array_binary_at`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_utf8_at(
    array: *const vx_array,
    index: usize,
    error_out: *mut *mut vx_error,
) -> vx_view {
    try_or(error_out, vx_view::null(), || {
        // SAFETY: The caller keeps any non-NULL array handle live through this call.
        let array = unsafe { vx_array_ref(array) }?;

        byte_view_at(array, index, ByteViewKind::Utf8)
    })
}

/// Return the bytes at `index` in a canonical Binary or FixedSizeBinary array.
///
/// Check validity with `vx_array_get_validity`; the bytes of null rows are unspecified.
/// The returned view borrows `array`.
///
/// Errors if the index is out of bounds, the array is not canonical, the type does not match,
/// or the fixed-size binary values are not on the host.
///
/// # Safety
///
/// A non-NULL `array` must be a live array handle. A non-NULL `error_out` must point to a
/// writable error slot. Do not read from the returned view after freeing the array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_binary_at(
    array: *const vx_array,
    index: usize,
    error_out: *mut *mut vx_error,
) -> vx_view {
    try_or(error_out, vx_view::null(), || {
        // SAFETY: The caller keeps any non-NULL array handle live through this call.
        let array = unsafe { vx_array_ref(array) }?;

        byte_view_at(array, index, ByteViewKind::Binary)
    })
}

/// For a canonical Bool array, return bool at "index".
/// For invalid elements returned value is unspecified, check validity via
/// vx_array_get_validity.
///
/// Panics if "array" is not canonical - call vx_array_canonicalize first.
/// Panics if "array" is not a Bool array.
/// Panics if "index" is out of bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_get_bool(array: *const vx_array, index: usize) -> bool {
    let array = vx_array::as_ref(array);
    let bool_array = array
        .as_opt::<Bool>()
        .vortex_expect("vx_array_get_bool requires a canonical Bool array");
    let bits = bool_array.to_bit_buffer();
    if index >= bits.len() {
        vortex_panic!(
            "index {index} out of bounds for array of length {}",
            bits.len()
        );
    }
    bits.value(index)
}

/// Get array's element at position "index".
///
/// If element at index is invalid, returns a Null vx_scalar.
///
/// This operation executes the array to extract a scalar and thus is
/// expensive. If you need bulk access, use
/// vx_array_data_ptr_primitive or vx_data_ptr_bool.
///
/// Errors if "index" is out of bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_get_scalar(
    session: *const vx_session,
    array: *const vx_array,
    index: usize,
    error_out: *mut *mut vx_error,
) -> *const vx_scalar {
    try_or_default(error_out, || {
        let session = vx_session::try_as_ref(session)?;
        let array = vx_array::try_as_ref(array)?;
        let scalar = array.execute_scalar(index, &mut session.create_execution_ctx())?;
        Ok(vx_scalar::new(scalar))
    })
}

/// Decode array into its canonical form.
///
/// On error returns NULL and "sets error_out".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_canonicalize(
    session: *const vx_session,
    array: *const vx_array,
    error_out: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error_out, || {
        let session = vx_session::try_as_ref(session)?;
        let array = vx_array::try_as_ref(array)?;
        let mut ctx = session.create_execution_ctx();
        let canonical = array.clone().execute::<Canonical>(&mut ctx)?;
        Ok(vx_array::new(canonical.into_array()))
    })
}

/// Return a pointer to the values buffer of a canonical Primitive array.
/// Pointer is valid as long as "array" is valid.
///
/// Errors if array is not a canonical Primitive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_data_ptr_primitive(
    array: *const vx_array,
    error_out: *mut *mut vx_error,
) -> *const c_void {
    try_or(error_out, ptr::null(), || {
        let array = vx_array::try_as_ref(array)?;
        let primitive = array.as_opt::<Primitive>().ok_or_else(|| {
            vortex_err!(
                "vx_array_data_ptr_primitive requires a canonical Primitive array, got {}",
                array.encoding_id()
            )
        })?;
        let bytes = primitive
            .buffer_handle()
            .as_host_opt()
            .ok_or_else(|| vortex_err!("array buffer is not in host memory"))?;
        Ok(bytes.as_ptr().cast())
    })
}

/// Return vx_bool_view for a canonical Bool array.
/// View is valid as long as "array" is valid.
///
/// Errors if array is not a canonical Bool.
///
/// Example:
///
/// vx_validity validity = {};
/// validity.type = VX_VALIDITY_NON_NULLABLE;
///
/// uint8_t words\[2\] = {0xff, 0}; // 11111111 00000000
/// vx_bool_view view = {words, 9, 0};
///
/// const vx_array* array = vx_array_new_bool(&view, &validity, &error);
/// vx_bool_view other = vx_array_data_ptr_bool(array, &error);
///
/// vx_array_free(array);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_data_ptr_bool(
    array: *const vx_array,
    error_out: *mut *mut vx_error,
) -> vx_bool_view {
    try_or(error_out, vx_bool_view::null(), || {
        let array = unsafe { vx_array_ref(array) }?;
        let array = array.as_opt::<Bool>().ok_or_else(|| {
            let id = array.encoding_id();
            vortex_err!("vx_array_data_ptr_bool requires a canonical Bool array, got {id}")
        })?;
        let bits = array.to_bit_buffer();
        let ptr = bits.inner().as_ptr().cast();
        let elements = bits.len();
        let bit_offset = bits.offset();
        Ok(vx_bool_view {
            ptr,
            elements,
            bit_offset,
        })
    })
}

/// Apply the expression to the array, wrapping it with a ScalarFnArray.
/// This operation takes constant time as it doesn't execute the underlying
/// array. Executing the underlying array still takes O(n) time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_apply(
    array: *const vx_array,
    expression: *const vx_expression,
    error: *mut *mut vx_error,
) -> *const vx_array {
    try_or_default(error, || {
        let array = vx_array::try_as_ref(array)?;
        let expression = vx_expression::try_as_ref(expression)?;
        Ok(vx_array::new(array.clone().apply(expression)?))
    })
}

/// Inspect host string lengths, decoding dictionary values only, never the row-length gather.
/// Unsupported non-dictionary encodings return no bound instead of decoding the column.
fn string_max_length(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<u64>> {
    if let Some(constant) = array.as_opt::<Constant>() {
        let length = match constant.scalar().dtype() {
            DType::Utf8(_) => constant
                .scalar()
                .as_utf8()
                .value()
                .map(|value| value.len())
                .unwrap_or(0),
            DType::Binary(_) => constant
                .scalar()
                .as_binary()
                .value()
                .map(|value| value.len())
                .unwrap_or(0),
            _ => unreachable!("validated string dtype"),
        };
        return Ok(Some(u64::try_from(length)?));
    }
    if (array.is::<Slice>() || array.is::<Masked>() || array.is::<Filter>())
        && let Some(Some(child)) = array.slots().first()
    {
        return string_max_length(child, ctx);
    }
    if array.is::<Chunked>() {
        let mut maximum = 0;
        for child in array
            .children_iter()
            .filter(|child| matches!(child.dtype(), DType::Utf8(_) | DType::Binary(_)))
        {
            let Some(length) = string_max_length(child, ctx)? else {
                return Ok(None);
            };
            maximum = maximum.max(length);
        }
        return Ok(Some(maximum));
    }
    if let Some(fsst) = array.as_opt::<FSST>() {
        return Ok(Some(length_metadata(fsst.uncompressed_lengths(), ctx)?.0));
    }
    if let Some(onpair) = array.as_opt::<OnPair>() {
        return Ok(Some(length_metadata(onpair.uncompressed_lengths(), ctx)?.0));
    }
    if let Some(varbin) = array.as_opt::<VarBin>() {
        return Ok(Some(offset_metadata(varbin.offsets(), ctx)?.0));
    }
    if let Some(dict) = array.as_opt::<Dict>() {
        let values = dict
            .values()
            .clone()
            .execute::<Canonical>(ctx)?
            .into_varbinview();
        return string_max_length(values.as_ref(), ctx);
    }
    if let Some(values) = array.as_opt::<VarBinView>() {
        let validity = values
            .as_ref()
            .validity()?
            .execute_mask(values.len(), ctx)?;
        return Ok(Some(
            values
                .views()
                .iter()
                .enumerate()
                .filter(|(index, _)| validity.value(*index))
                .map(|(_, view)| u64::from(view.len()))
                .max()
                .unwrap_or(0),
        ));
    }
    Ok(None)
}

/// Inspect string lengths without expanding dictionary codes. Returns 1 for a bound,
/// 0 for an unsupported encoding, or -1 on error.
///
/// # Safety
/// All handles must be live, `out` writable, and `error_out` writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_string_max_length(
    session: *const vx_session,
    array: *const vx_array,
    out: *mut u64,
    error_out: *mut *mut vx_error,
) -> i32 {
    try_or(error_out, -1, || {
        vortex_ensure!(!out.is_null(), "missing string length output");
        // SAFETY: The caller lends live handles for this call.
        let (session, array) = unsafe { (vx_session_ref(session)?, vx_array_ref(array)?) };
        vortex_ensure!(
            matches!(array.dtype(), DType::Utf8(_) | DType::Binary(_)),
            "expected strings"
        );
        match string_max_length(array, &mut session.create_execution_ctx())? {
            Some(length) => {
                // SAFETY: The caller supplies writable output storage.
                unsafe { *out = length };
                Ok(1)
            }
            None => Ok(0),
        }
    })
}

fn nonnegative_metadata(value: impl IntegerPType) -> VortexResult<u64> {
    value
        .to_u64()
        .ok_or_else(|| vortex_err!("negative string length or offset: {value}"))
}

// Length/offset children may be compressed integers. Reading them does not expand string rows.
fn length_metadata(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<(u64, u64)> {
    let lengths = array.clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(lengths.ptype(), |P| {
        let mut maximum = 0u64;
        let mut total = 0u64;
        for &value in lengths.as_slice::<P>() {
            let value = nonnegative_metadata(value)?;
            maximum = maximum.max(value);
            total = total.saturating_add(value);
        }
        Ok((maximum, total))
    })
}

fn offset_metadata(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<(u64, u64)> {
    let offsets = array.clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(offsets.ptype(), |P| {
        let mut maximum = 0u64;
        let mut total = 0u64;
        for pair in offsets.as_slice::<P>().windows(2) {
            let length = nonnegative_metadata(pair[1])?
                .checked_sub(nonnegative_metadata(pair[0])?)
                .ok_or_else(|| vortex_err!("nonmonotone string offsets"))?;
            maximum = maximum.max(length);
            total = total.saturating_add(length);
        }
        Ok((maximum, total))
    })
}

/// Pin-time bounds for one encoded column block. Counts include unreferenced dictionary keys.
#[repr(C)]
#[derive(Default)]
pub struct vx_array_decode_bounds {
    /// Maximum valid string length; zero for non-string fields.
    pub string_max_length: u64,
    /// Bound on physical chars capacity, including retained FSST bytes outside visible rows.
    pub string_bytes: u64,
    /// Number of dictionary keys, including keys not referenced by visible rows.
    pub dictionary_value_count: u64,
    /// Decoded dictionary key export bytes, including offsets and validity.
    pub dictionary_value_bytes: u64,
    /// Decode allocations other than the final Arrow output. Encoding children are recursive.
    pub scratch_bytes: u64,
    /// Codes, key export and predicate evaluation, excluding the final BOOL8 output.
    pub predicate_scratch_bytes: u64,
    /// Bound on canonical Arrow/cuDF output before a requested carrier override.
    pub decoded_bytes: u64,
    /// Width before decimal export, including i128 storage behind a dictionary.
    pub decimal_storage_width: u32,
    /// Signed Arrow index width; changes between blocks require decoded stream export.
    pub dictionary_code_width: u32,
    /// Whether stored length metadata or canonical/key inspection supplied a string bound.
    pub string_bound: bool,
    /// Whether this single-level string dictionary can safely answer a BOOL8 predicate.
    pub preserve_dictionary: bool,
    /// A string encoding anywhere in this block's decode tree required capacity fallback.
    pub used_string_fallback: bool,
    /// The outer producer can write a checked integer/DATE carrier directly.
    pub integer_decode_supported: bool,
    /// Scratch for that producer, including native-width recursive children and overflow flag.
    pub narrow_scratch_bytes: u64,
    /// Observed outer integer producers: bitpacked=1, FoR=2, RunEnd=4, Delta=8.
    pub integer_decode_kind: u32,
}

fn global_bitpacked(array: &ArrayRef) -> bool {
    array
        .as_opt::<BitPacked>()
        .is_some_and(|a| a.bit_widths().is_global())
}

// Keep this in step with vortex-cuda::kernel::narrow. Child decoders retain native widths.
fn integer_decode_supported(array: &ArrayRef) -> VortexResult<bool> {
    if let Some(extension) = array.as_opt::<Extension>() {
        return integer_decode_supported(extension.storage_array());
    }
    if !matches!(array.dtype(), DType::Primitive(ptype, _) if ptype.is_int()) {
        return Ok(false);
    }
    if let Some(slice) = array.as_opt::<Slice>() {
        return Ok(global_bitpacked(slice.child())
            || slice.child().is::<RunEnd>()
            || slice.child().is::<Delta>());
    }
    if let Some(for_array) = array.as_opt::<FoR>() {
        return Ok(matches!(for_array.references(), FoRReferences::Global(_)));
    }
    if let Some(dict) = array.as_opt::<Dict>() {
        return Ok(!matches!(
            (dict.codes().validity()?, dict.values().validity()?),
            (Validity::Array(_), Validity::Array(_))
        ));
    }
    if global_bitpacked(array) {
        return Ok(true);
    }
    Ok(matches!(
        array.encoding_id().as_str(),
        "vortex.primitive"
            | "vortex.constant"
            | "vortex.sequence"
            | "vortex.runend"
            | "fastlanes.delta"
    ))
}

fn fsst_chars_capacity(array: &ArrayRef) -> Option<u64> {
    if let Some(fsst) = array.as_opt::<FSST>() {
        let bytes = (fsst.codes_bytes_handle().len() as u64).saturating_mul(8);
        return (bytes <= i32::MAX as u64 && array.len() <= i32::MAX as usize).then_some(bytes);
    }
    array
        .as_opt::<Slice>()
        .and_then(|slice| fsst_chars_capacity(slice.child()))
}

fn pin_decode_bounds(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<vx_array_decode_bounds> {
    let rows = array.len() as u64;
    let mask = rows.div_ceil(8).saturating_add(63) / 64 * 64;
    let mut result = vx_array_decode_bounds::default();
    // Count every physical child's decode, including shared/unused dictionary values and
    // retained token streams. The GPU pin owns encoded bytes separately; these are temporaries.
    for child in array.children_iter() {
        let bounds = pin_decode_bounds(child, ctx)?;
        result.used_string_fallback |= bounds.used_string_fallback;
        result.scratch_bytes = result
            .scratch_bytes
            .saturating_add(bounds.decoded_bytes)
            .saturating_add(bounds.scratch_bytes)
            .saturating_add(256);
    }
    match array.dtype() {
        DType::Utf8(_) | DType::Binary(_) => {
            if let Some(maximum) = string_max_length(array, ctx)? {
                result.string_bound = true;
                result.string_max_length = maximum;
                result.string_bytes = if let Some(fsst) = array.as_opt::<FSST>() {
                    length_metadata(fsst.uncompressed_lengths(), ctx)?.1
                } else if let Some(onpair) = array.as_opt::<OnPair>() {
                    length_metadata(onpair.uncompressed_lengths(), ctx)?.1
                } else if let Some(varbin) = array.as_opt::<VarBin>() {
                    offset_metadata(varbin.offsets(), ctx)?.1
                } else {
                    rows.saturating_mul(maximum)
                };
            } else {
                // BinaryView stores a u32 length per value. An unknown encoding can
                // exceed one Arrow i32 batch and split during export, so one i32 capacity
                // is not a bound on all retained batches from this block.
                result.string_max_length = u64::from(u32::MAX);
                result.string_bytes = rows.saturating_mul(result.string_max_length);
                result.used_string_fallback = true;
            }
            if let Some(capacity) = fsst_chars_capacity(array) {
                // Match decode_fsst_varbin, including slices retaining compressed bytes.
                result.string_bytes = result.string_bytes.max(capacity);
                // Bounded lengths and the CUB prefix are i64; neither is the final output.
                result.scratch_bytes = result
                    .scratch_bytes
                    .saturating_add(rows.saturating_add(1).saturating_mul(16));
            }
            result.decoded_bytes = result
                .string_bytes
                .saturating_add(rows.saturating_add(1).saturating_mul(4));
            result.scratch_bytes = result
                .scratch_bytes
                .saturating_add(rows.saturating_mul(24))
                .saturating_add(result.string_bytes);
        }
        DType::Decimal(decimal, _) => {
            result.decimal_storage_width = if let Some(decimal) = array.as_opt::<Decimal>() {
                decimal.values_type().byte_width().try_into()?
            } else if let Some(parts) = array.as_opt::<DecimalByteParts>() {
                if parts.lower_parts().is_empty() {
                    parts.msp().dtype().as_ptype().byte_width().try_into()?
                } else {
                    32
                }
            } else if let Some(dict) = array.as_opt::<Dict>() {
                pin_decode_bounds(dict.values(), ctx)?.decimal_storage_width
            } else {
                32
            };
            let arrow_width = match decimal.precision() {
                1..=9 => 4,
                10..=18 => 8,
                19..=38 => 16,
                _ => 32,
            };
            result.decoded_bytes = rows.saturating_mul(arrow_width);
            result.scratch_bytes = result.scratch_bytes.saturating_add(
                rows.saturating_mul(u64::from(result.decimal_storage_width))
                    .saturating_mul(2),
            );
        }
        DType::Primitive(ptype, _) => {
            result.decoded_bytes = rows.saturating_mul(ptype.byte_width() as u64);
            result.scratch_bytes = result
                .scratch_bytes
                .saturating_add(result.decoded_bytes.saturating_mul(2));
        }
        DType::FixedSizeBinary(width, _) => {
            result.decoded_bytes = rows.saturating_mul(u64::from(*width));
            result.scratch_bytes = result.scratch_bytes.saturating_add(result.decoded_bytes);
        }
        DType::Bool(_) => {
            result.decoded_bytes = rows; // cuDF BOOL8 import, rather than Arrow packed bits.
            result.scratch_bytes = result.scratch_bytes.saturating_add(mask);
        }
        DType::Null => result.decoded_bytes = mask,
        DType::Struct(..) | DType::List(..) | DType::FixedSizeList(..) => {
            // Physical children contain the actual element cardinalities and offset storage.
            result.decoded_bytes = result.scratch_bytes.saturating_add(rows.saturating_mul(16));
        }
        DType::Extension(_) => {
            // Temporal extension storage is a primitive; other extensions are rejected by CUDA.
            result.decoded_bytes = rows.saturating_mul(8);
        }
        _ => vortex_bail!("pin decode bounds unsupported for {}", array.dtype()),
    }
    if let Some(onpair) = array.as_opt::<OnPair>() {
        result.scratch_bytes = result
            .scratch_bytes
            .saturating_add((onpair.dict_offsets().len() as u64).saturating_mul(32));
    }
    result.decoded_bytes = result.decoded_bytes.saturating_add(mask);
    result.scratch_bytes = result
        .scratch_bytes
        .saturating_add(mask)
        .saturating_add(1024);
    if let Some(dict) = array.as_opt::<Dict>() {
        let values = pin_decode_bounds(dict.values(), ctx)?;
        result.dictionary_code_width = match dict.codes().dtype().as_ptype() {
            PType::U8 => 2,
            PType::U16 => 4,
            PType::U32 | PType::U64 => 8,
            ptype => ptype.byte_width().try_into()?,
        };
        result.dictionary_value_count = dict.values().len() as u64;
        result.dictionary_value_bytes = values.decoded_bytes;
        result.preserve_dictionary = matches!(dict.values().dtype(), DType::Utf8(_))
            && dict.values().as_opt::<Dict>().is_none()
            && !matches!(
                (dict.codes().validity()?, dict.values().validity()?),
                (Validity::Array(_), Validity::Array(_))
            );
        // Original and signed exported codes, parent masks, imported keys and their decoder,
        // plus the EQUAL/OR lookup buffers. No row-length expanded strings in this bound.
        result.predicate_scratch_bytes = rows
            .saturating_mul(16)
            .saturating_add(mask.saturating_mul(4))
            .saturating_add(values.decoded_bytes.saturating_mul(2))
            .saturating_add(values.scratch_bytes)
            .saturating_add(result.dictionary_value_count.saturating_mul(4))
            .saturating_add(4096);
        let codes = pin_decode_bounds(dict.codes(), ctx)?;
        result.predicate_scratch_bytes = result
            .predicate_scratch_bytes
            .saturating_add(codes.scratch_bytes);
    }
    integer_decode_bounds(array, rows, ctx, &mut result)?;
    Ok(result)
}

fn integer_decode_bounds(
    array: &ArrayRef,
    rows: u64,
    ctx: &mut ExecutionCtx,
    result: &mut vx_array_decode_bounds,
) -> VortexResult<()> {
    result.integer_decode_kind = match array.encoding_id().as_str() {
        _ if global_bitpacked(array) => 1,
        "vortex.runend" => 4,
        "fastlanes.delta" => 8,
        _ => 0,
    };
    if let Some(slice) = array.as_opt::<Slice>()
        && slice.child().is::<RunEnd>()
    {
        result.integer_decode_kind = 4;
    }
    if let Some(for_array) = array.as_opt::<FoR>() {
        result.integer_decode_kind |= 2;
        if global_bitpacked(for_array.encoded()) {
            result.integer_decode_kind |= 1;
        }
    }
    result.integer_decode_supported = integer_decode_supported(array)?;
    result.narrow_scratch_bytes = result.scratch_bytes;
    if result.integer_decode_supported {
        if let Some(extension) = array.as_opt::<Extension>() {
            // The extension is metadata only: its storage producer writes the carrier itself.
            result.narrow_scratch_bytes =
                pin_decode_bounds(extension.storage_array(), ctx)?.narrow_scratch_bytes;
        } else if let DType::Primitive(ptype, _) = array.dtype() {
            if result.scratch_bytes != u64::MAX {
                result.narrow_scratch_bytes = result.scratch_bytes.saturating_sub(
                    rows.saturating_mul(ptype.byte_width() as u64)
                        .saturating_mul(2),
                );
            }
            // A plain primitive still needs its native input resident during the checked copy.
            if array.as_opt::<Primitive>().is_some() {
                result.narrow_scratch_bytes = result
                    .narrow_scratch_bytes
                    .saturating_add(rows.saturating_mul(ptype.byte_width() as u64));
            }
        }
    }
    if let Some(for_array) = array.as_opt::<FoR>()
        && matches!(for_array.references(), FoRReferences::Global(_))
        && global_bitpacked(for_array.encoded())
    {
        let child = pin_decode_bounds(for_array.encoded(), ctx)?;
        // The fused producer reads packed bytes/patches directly. Keep those child
        // temporaries, but remove its native decoded output, native scratch and tail.
        // Never subtract from a saturated estimate: it no longer records an exact sum.
        if result.narrow_scratch_bytes != u64::MAX
            && let Some(native) = child.decoded_bytes.checked_add(child.scratch_bytes)
        {
            result.narrow_scratch_bytes = result
                .narrow_scratch_bytes
                .saturating_sub(native)
                .saturating_add(child.narrow_scratch_bytes);
        }
    }
    if let Some(bp) = array.as_opt::<BitPacked>() {
        // Native bit-unpack writes whole chunks. In particular, Delta's small bases child
        // may still need 1024 native values of scratch. Direct carrier output has no such buffer.
        let padded = rows
            .saturating_add(u64::from(bp.offset()))
            .saturating_add(1023)
            / 1024
            * 1024;
        result.scratch_bytes = result.scratch_bytes.saturating_add(
            padded
                .saturating_sub(rows)
                .saturating_mul(bp.ptype(bp.dtype()).byte_width() as u64),
        );
    }
    if let Some(delta) = array.as_opt::<Delta>() {
        // Ordinary Delta output is allocated over whole padded chunks, even for a tiny slice.
        // Narrow output is logical-length. Its estimate conservatively retains the native
        // deltas and lane bases above, even when fused BitPacked Delta needs no wide deltas.
        result.scratch_bytes = result.scratch_bytes.saturating_add(
            (delta.deltas().len() as u64)
                .saturating_sub(rows)
                .saturating_mul(array.dtype().as_ptype().byte_width() as u64),
        );
    }
    Ok(())
}

/// Inspect decode storage and length metadata without decoding row-length string/decimal data.
/// Unrecognized string encodings have string_bound=false and a conservative capacity fallback.
///
/// # Safety
/// Handles must be live; out must be writable; error_out must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_array_inspect_decode_bounds(
    session: *const vx_session,
    array: *const vx_array,
    out: *mut vx_array_decode_bounds,
    error_out: *mut *mut vx_error,
) -> i32 {
    try_or(error_out, -1, || {
        vortex_ensure!(!out.is_null(), "missing decode bounds output");
        // SAFETY: The caller lends live handles for the duration of this call.
        let (session, array) = unsafe { (vx_session_ref(session)?, vx_array_ref(array)?) };
        let bounds = pin_decode_bounds(array, &mut session.create_execution_ctx())?;
        // SAFETY: The caller supplies writable output storage, checked non-null above.
        unsafe { *out = bounds };
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use std::ptr;
    use std::slice::from_raw_parts;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array as ArrowArray;
    use arrow_array::FixedSizeBinaryArray as ArrowFixedSizeBinaryArray;
    use arrow_array::StructArray as ArrowStructArray;
    use arrow_array::ffi::to_ffi;
    use arrow_schema::DataType;
    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::validity::Validity;
    use vortex::buffer::buffer;
    use vortex::expr::eq;
    use vortex::expr::lit;
    use vortex::expr::root;
    use vortex::session::VortexSession;

    use crate::array::*;
    use crate::dtype::vx_dtype_fixed_size_binary_width;
    use crate::dtype::vx_dtype_free;
    use crate::dtype::vx_dtype_from_arrow_schema;
    use crate::dtype::vx_dtype_get_variant;
    use crate::dtype::vx_dtype_to_arrow_schema;
    use crate::dtype::vx_dtype_variant;
    use crate::error::vx_error_free;
    use crate::error::vx_error_message;
    use crate::expression::vx_expression_free;
    use crate::scalar::*;
    use crate::session::vx_session_free;
    use crate::session::vx_session_new;
    use crate::session::vx_session_new_with;
    use crate::tests::assert_error;
    use crate::tests::assert_no_error;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::wrong_length(1, "expected 2 bytes for fixed-size binary values, got 1")]
    #[case::overflow(usize::MAX, "fixed-size binary byte count must fit in usize")]
    fn test_fixed_size_binary_checks_byte_count_before_view(
        #[case] len: usize,
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let values = vx_view {
            ptr: ptr::null(),
            len: 1,
        };
        let validity = vx_validity::from(Validity::NonNullable);
        let mut error = ptr::null_mut();

        // SAFETY: The byte pointer is null, the validity is live, and the error slot is writable.
        let array = unsafe {
            vx_array_new_fixed_size_binary(values, 2, len, &raw const validity, &raw mut error)
        };
        assert!(array.is_null());
        assert!(!error.is_null());

        // SAFETY: The error is live while its message is copied.
        let message = unsafe { vx_error_message(error).as_str().map(str::to_owned) };
        // SAFETY: The constructor returned ownership of the error.
        unsafe { vx_error_free(error) };
        let message = message?;
        assert!(message.starts_with(expected_error), "{message}");
        Ok(())
    }

    #[rstest]
    #[case::zero_width(b"")]
    #[case::non_zero_width(b"abc")]
    #[case::sixteen_bytes_is_not_uuid(b"0123456789abcdef")]
    #[cfg_attr(miri, ignore)]
    fn test_arrow_import_nested_fixed_size_binary(#[case] bytes: &[u8]) -> VortexResult<()> {
        let width = i32::try_from(bytes.len())?;
        let prefix = vec![0; bytes.len()];
        let values = ArrowFixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [Some(prefix.as_slice()), Some(bytes), None].into_iter(),
            width,
        )?
        .slice(1, 2);
        let array = ArrowStructArray::try_new(
            vec![Field::new("bytes", DataType::FixedSizeBinary(width), true)].into(),
            vec![Arc::new(values)],
            None,
        )?;
        let (mut ffi_array, mut ffi_schema) = to_ffi(&array.to_data())?;
        let mut schema = FFI_ArrowSchema::try_from(array.data_type())?;
        let session = vx_session_new_with(|s| s);
        let mut error = ptr::null_mut();

        // SAFETY: The Arrow array and schema match. Each owned handle is freed after its last use.
        unsafe {
            let imported = vx_array_from_arrow(
                session,
                &raw mut ffi_array,
                &raw mut ffi_schema,
                false,
                &raw mut error,
            );
            assert_no_error(error);
            assert!(ffi_array.is_released());
            assert!(ffi_schema.release().is_none());

            let field = vx_array_get_field(imported, 0, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_array_len(field), 2);
            let dtype = vx_array_dtype(field);
            assert_eq!(
                vx_dtype_get_variant(dtype),
                vx_dtype_variant::DTYPE_FIXED_SIZE_BINARY
            );
            assert_eq!(
                vx_dtype_fixed_size_binary_width(dtype) as usize,
                bytes.len()
            );
            let view = vx_array_binary_at(field, 0, &raw mut error);
            assert_no_error(error);
            assert_eq!(view.as_bytes()?, bytes);
            let value = vx_array_get_scalar(session, field, 0, &raw mut error);
            assert_no_error(error);
            assert!(!vx_scalar_is_null(value));
            assert_eq!(vx_scalar_get_binary(value).as_bytes()?, bytes);
            let null = vx_array_get_scalar(session, field, 1, &raw mut error);
            assert_no_error(error);
            assert!(vx_scalar_is_null(null));
            vx_scalar_free(null);
            vx_scalar_free(value);
            vx_dtype_free(dtype);
            vx_array_free(field);
            vx_array_free(imported);

            let dtype = vx_dtype_from_arrow_schema(session, &raw mut schema, &raw mut error);
            assert_no_error(error);
            assert!(schema.release().is_none());
            let mut exported = FFI_ArrowSchema::empty();
            assert_eq!(
                vx_dtype_to_arrow_schema(session, dtype, &raw mut exported, &raw mut error),
                0
            );
            assert_no_error(error);
            assert_eq!(&DataType::try_from(&exported)?, array.data_type());
            vx_dtype_free(dtype);
            vx_session_free(session);
        }

        Ok(())
    }

    unsafe fn get_i32(session: *const vx_session, array: *const vx_array, index: usize) -> i32 {
        let mut error = ptr::null_mut();
        let scalar = unsafe { vx_array_get_scalar(session, array, index, &raw mut error) };
        assert_no_error(error);
        let value = unsafe { vx_scalar_get_i32(scalar) };
        unsafe { vx_scalar_free(scalar.cast_mut()) };
        value
    }

    unsafe fn get_u8(session: *const vx_session, array: *const vx_array, index: usize) -> u8 {
        let mut error = ptr::null_mut();
        let scalar = unsafe { vx_array_get_scalar(session, array, index, &raw mut error) };
        assert_no_error(error);
        let value = unsafe { vx_scalar_get_u8(scalar) };
        unsafe { vx_scalar_free(scalar.cast_mut()) };
        value
    }

    #[test]
    // TODO(joe): enable once this is fixed https://github.com/Amanieu/parking_lot/issues/477
    #[cfg_attr(miri, ignore)]
    fn test_simple() {
        unsafe {
            let session = vx_session_new();
            let primitive = PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::NonNullable);
            let ffi_array = vx_array::new(primitive.into_array());

            assert_eq!(vx_array_len(ffi_array), 3);

            let array_dtype = vx_array_dtype(ffi_array);
            assert_eq!(
                vx_dtype_get_variant(array_dtype),
                vx_dtype_variant::DTYPE_PRIMITIVE
            );

            let mut error = ptr::null_mut();

            let scalar = vx_array_get_scalar(session, ffi_array, 0, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_scalar_get_i32(scalar), 1);
            vx_scalar_free(scalar);

            let scalar = vx_array_get_scalar(session, ffi_array, 1, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_scalar_get_i32(scalar), 2);
            vx_scalar_free(scalar);

            let scalar = vx_array_get_scalar(session, ffi_array, 2, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_scalar_get_i32(scalar), 3);
            vx_scalar_free(scalar);

            vx_dtype_free(array_dtype);
            vx_array_free(ffi_array);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_simple_is() {
        unsafe {
            let primitive =
                PrimitiveArray::new(buffer![1i32, 2i32, 3i32, 4i32, 5i32], Validity::NonNullable);
            let array = vx_array::new(primitive.into_array());
            assert!(!vx_array_is_nullable(array));
            assert!(vx_array_is_primitive(array, vx_ptype::PTYPE_I32));
            vx_array_free(array);
        }
    }

    #[test]
    // TODO(joe): enable once this is fixed https://github.com/Amanieu/parking_lot/issues/477
    #[cfg_attr(miri, ignore)]
    fn test_slice() {
        unsafe {
            let session = vx_session_new();
            let primitive =
                PrimitiveArray::new(buffer![1i32, 2i32, 3i32, 4i32, 5i32], Validity::NonNullable);
            let ffi_array = vx_array::new(primitive.into_array());

            let mut error = ptr::null_mut();
            let sliced = vx_array_slice(ffi_array, 1, 4, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_array_len(sliced), 3);
            assert_eq!(get_i32(session, sliced, 0), 2);
            assert_eq!(get_i32(session, sliced, 1), 3);
            assert_eq!(get_i32(session, sliced, 2), 4);

            vx_array_free(sliced);
            vx_array_free(ffi_array);
            vx_session_free(session);
        }
    }

    #[test]
    // TODO(joe): enable once this is fixed https://github.com/Amanieu/parking_lot/issues/477
    #[cfg_attr(miri, ignore)]
    fn test_null_operations() {
        unsafe {
            let session = vx_session_new();
            let primitive = PrimitiveArray::new(
                buffer![1i32, 2i32, 3i32],
                Validity::from_iter([true, false, true]),
            );
            let ffi_array = vx_array::new(primitive.into_array());

            let mut error = ptr::null_mut();
            assert!(!vx_array_element_is_invalid(
                session,
                ffi_array,
                0,
                &raw mut error
            ));
            assert_no_error(error);
            assert!(vx_array_element_is_invalid(
                session,
                ffi_array,
                1,
                &raw mut error
            ));
            assert_no_error(error);
            assert!(!vx_array_element_is_invalid(
                session,
                ffi_array,
                2,
                &raw mut error
            ));
            assert_no_error(error);

            let null_count = vx_array_invalid_count(session, ffi_array, &raw mut error);
            assert_no_error(error);
            assert_eq!(null_count, 1);

            vx_array_free(ffi_array);
            vx_session_free(session);
        }
    }

    #[test]
    // TODO(joe): enable once this is fixed https://github.com/Amanieu/parking_lot/issues/477
    #[cfg_attr(miri, ignore)]
    fn test_get_field() {
        unsafe {
            let session = vx_session_new();
            let names = VarBinViewArray::from_iter_str(["Alice", "Bob", "Charlie"]);
            let ages = PrimitiveArray::new(buffer![30u8, 25u8, 35u8], Validity::NonNullable);
            let struct_array = StructArray::try_new(
                ["name", "age"].into(),
                vec![names.into_array(), ages.into_array()],
                3,
                Validity::NonNullable,
            )
            .unwrap();
            let ffi_array = vx_array::new(struct_array.into_array());

            let mut error = ptr::null_mut();
            let field0 = vx_array_get_field(ffi_array, 0, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_array_len(field0), 3);
            for (index, expected) in ["Alice", "Bob", "Charlie"].into_iter().enumerate() {
                let actual = vx_array_utf8_at(field0, index, &raw mut error);
                assert_no_error(error);
                assert_eq!(actual.as_str().unwrap(), expected);
            }

            let field1 = vx_array_get_field(ffi_array, 1, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_array_len(field1), 3);
            assert_eq!(get_u8(session, field1, 0), 30);
            assert_eq!(get_u8(session, field1, 1), 25);
            assert_eq!(get_u8(session, field1, 2), 35);

            // Test out of bounds
            let field_oob = vx_array_get_field(ffi_array, 2, &raw mut error);
            assert!(!error.is_null());
            assert!(field_oob.is_null());
            vx_error_free(error);

            // A non-Struct array is not executed into a Struct
            let mut error = ptr::null_mut();
            let not_struct = vx_array_get_field(field1, 0, &raw mut error);
            assert!(!error.is_null());
            assert!(not_struct.is_null());
            vx_error_free(error);

            vx_array_free(field0);
            vx_array_free(field1);
            vx_array_free(ffi_array);
            vx_session_free(session);
        }
    }
    #[test]
    // TODO(joe): enable once this is fixed https://github.com/Amanieu/parking_lot/issues/477
    #[cfg_attr(miri, ignore)]
    fn test_utf8_binary_at() {
        unsafe {
            let long = "a string that is longer than twelve bytes";
            let utf8_array =
                VarBinViewArray::from_iter_nullable_str([Some("hello"), None, Some(long)]);
            let ffi_array = vx_array::new(utf8_array.into_array());

            let mut error = ptr::null_mut();
            let inlined = vx_array_utf8_at(ffi_array, 0, &raw mut error);
            assert!(error.is_null());
            assert_eq!(inlined.as_str().unwrap(), "hello");

            vx_array_utf8_at(ffi_array, 1, &raw mut error);
            assert!(error.is_null());

            let buffered = vx_array_utf8_at(ffi_array, 2, &raw mut error);
            assert!(error.is_null());
            assert_eq!(buffered.as_str().unwrap(), long);

            vx_array_utf8_at(ffi_array, 3, &raw mut error);
            assert_error(error);

            vx_array_free(ffi_array);

            let numbers =
                PrimitiveArray::new(buffer![1i32, 2i32], Validity::NonNullable).into_array();
            let ffi_array = vx_array::new(numbers);
            let value = vx_array_utf8_at(ffi_array, 0, &raw mut error);
            assert!(value.ptr.is_null());
            assert_error(error);
            vx_array_free(ffi_array);

            let binary_array = VarBinViewArray::from_iter_bin(vec![vec![0x01, 0x02, 0x03]]);
            let ffi_array = vx_array::new(binary_array.into_array());
            let bin = vx_array_binary_at(ffi_array, 0, &raw mut error);
            assert!(error.is_null());
            assert_eq!(bin.as_bytes().unwrap(), &[0x01, 0x02, 0x03]);
            vx_array_free(ffi_array);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_apply() {
        let primitive = PrimitiveArray::new(
            buffer![1i32, 2i32, 3i32, 3i32],
            Validity::from_iter([true, false, true, true]),
        );

        unsafe {
            let mut error = ptr::null_mut();

            let res = vx_array_apply(ptr::null(), ptr::null(), &raw mut error);
            assert!(res.is_null());
            assert!(!error.is_null());
            vx_error_free(error);

            let array = vx_array::new(primitive.into_array());

            let res = vx_array_apply(array, ptr::null(), &raw mut error);
            assert!(res.is_null());
            assert!(!error.is_null());
            vx_error_free(error);

            // Test with Vortex Rust-side expressions here, test C API for
            // expressions in src/expressions.rs
            let expression = eq(root(), lit(3i32));
            let expression = vx_expression::new(expression);

            let res = vx_array_apply(ptr::null(), expression, &raw mut error);
            assert!(res.is_null());
            assert!(!error.is_null());
            vx_error_free(error);

            let res = vx_array_apply(array, expression, &raw mut error);
            assert_no_error(error);
            assert!(!res.is_null());
            {
                let res = vx_array::as_ref(res);
                let mut ctx = SESSION.create_execution_ctx();
                let expected = BoolArray::from_iter([Some(false), None, Some(true), Some(true)]);
                assert_arrays_eq!(res, expected, &mut ctx);
            }
            vx_array_free(res);

            vx_expression_free(expression);
            vx_array_free(array);
        }
    }

    // TODO: re-enable under miri once parking_lot_core fixes strict-provenance violations
    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_array_dtype_lifetime_pattern() {
        let array = {
            let nums: Buffer<i32> = (0..1000).collect();
            let floats: Buffer<f32> = (0..1000).map(|x| x as f32).collect();

            StructArray::try_from_iter([
                ("nums", nums.into_array()),
                ("floats", floats.into_array()),
            ])
            .unwrap()
            .into_array()
        };
        let vx_arr = vx_array::new(array);
        assert!(unsafe { vx_array_has_dtype(vx_arr, vx_dtype_variant::DTYPE_STRUCT) });

        let dtype_ptr = unsafe { vx_array_dtype(vx_arr) };
        let variant = unsafe { vx_dtype_get_variant(dtype_ptr) };
        assert_eq!(variant, vx_dtype_variant::DTYPE_STRUCT);

        unsafe { vx_array_free(vx_arr) };
        unsafe {
            assert_eq!(
                vx_dtype_get_variant(dtype_ptr),
                vx_dtype_variant::DTYPE_STRUCT
            );
            vx_dtype_free(dtype_ptr);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_from_arrow_roundtrip() {
        use arrow_array::Array as ArrowArrayTrait;
        use arrow_array::Int32Array;
        use arrow_array::RecordBatch;
        use arrow_array::StringArray;
        use arrow_array::ffi::to_ffi;
        use arrow_schema::DataType;
        use arrow_schema::Field;
        use arrow_schema::Schema as ArrowSchema;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("x"), None, Some("z")])),
            ],
        )
        .unwrap();

        let data = ArrowArrayTrait::into_data(arrow_array::StructArray::from(batch));
        let (mut ffi_array, mut ffi_schema) = to_ffi(&data).unwrap();

        let session = vx_session_new_with(|s| s);
        let mut error = ptr::null_mut();
        let vx = unsafe {
            vx_array_from_arrow(
                session,
                &raw mut ffi_array,
                &raw mut ffi_schema,
                false,
                &raw mut error,
            )
        };
        assert_no_error(error);
        assert!(!vx.is_null());
        assert!(ffi_array.is_released());
        let mut ctx = SESSION.create_execution_ctx();
        let expected = StructArray::try_from_iter([
            ("a", buffer![1i32, 2, 3].into_array()),
            (
                "b",
                VarBinViewArray::from_iter_nullable_str([Some("x"), None, Some("z")]).into_array(),
            ),
        ])
        .unwrap();
        assert_arrays_eq!(vx_array::as_ref(vx), expected, &mut ctx);

        unsafe {
            assert!(vx_array_has_dtype(vx, vx_dtype_variant::DTYPE_STRUCT));
            assert_eq!(vx_array_len(vx), 3);
            assert!(!vx_array_is_nullable(vx));

            let a = vx_array_get_field(vx, 0, &raw mut error);
            assert_no_error(error);
            assert!(vx_array_is_primitive(a, vx_ptype::PTYPE_I32));
            assert_eq!(get_i32(session, a, 0), 1);
            assert_eq!(get_i32(session, a, 2), 3);
            vx_array_free(a);

            let b = vx_array_get_field(vx, 1, &raw mut error);
            assert_no_error(error);
            assert!(vx_array_has_dtype(b, vx_dtype_variant::DTYPE_UTF8));
            assert!(vx_array_element_is_invalid(session, b, 1, &raw mut error));
            assert_no_error(error);
            vx_array_free(b);

            vx_array_free(vx);
            vx_session_free(session);
        }

        // Verify array and schema are consumed and released on null session or mixed-null errors.
        let (mut ffi_array, mut ffi_schema) = to_ffi(&data).unwrap();
        let mut error = ptr::null_mut();
        let vx = unsafe {
            vx_array_from_arrow(
                ptr::null(),
                &raw mut ffi_array,
                &raw mut ffi_schema,
                false,
                &raw mut error,
            )
        };
        assert!(vx.is_null());
        assert!(!error.is_null());
        assert!(ffi_array.is_released());
        assert!(ffi_schema.release().is_none());
        unsafe { vx_error_free(error) };

        let (mut ffi_array, mut ffi_schema) = to_ffi(&data).unwrap();
        let mut error = ptr::null_mut();
        let vx = unsafe {
            vx_array_from_arrow(
                ptr::null(),
                &raw mut ffi_array,
                ptr::null_mut(),
                false,
                &raw mut error,
            )
        };
        assert!(vx.is_null());
        assert!(!error.is_null());
        assert!(ffi_array.is_released());
        unsafe { vx_error_free(error) };

        let mut error = ptr::null_mut();
        let vx = unsafe {
            vx_array_from_arrow(
                ptr::null(),
                ptr::null_mut(),
                &raw mut ffi_schema,
                false,
                &raw mut error,
            )
        };
        assert!(vx.is_null());
        assert!(!error.is_null());
        assert!(ffi_schema.release().is_none());
        unsafe { vx_error_free(error) };
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_canonicalize_nullable() {
        let primitive = PrimitiveArray::new(
            buffer![10i32, 20i32, 30i32],
            Validity::from_iter([true, false, true]),
        );

        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();

            let array = vx_array::new(primitive.into_array());
            let canonical = vx_array_canonicalize(session, array, &raw mut error);
            assert_no_error(error);
            let data = vx_array_data_ptr_primitive(canonical, &raw mut error);
            assert_no_error(error);

            let values = from_raw_parts(data.cast::<i32>(), 3);
            assert_eq!(values[0], 10);
            assert_eq!(values[2], 30);
            let mut validity = vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            };

            vx_array_get_validity(canonical, &raw mut validity, &raw mut error);
            assert_no_error(error);
            assert!(matches!(
                validity.r#type,
                vx_validity_type::VX_VALIDITY_ARRAY
            ));
            let validity_bools = vx_array_canonicalize(session, validity.array, &raw mut error);
            assert_no_error(error);
            let view = vx_array_data_ptr_bool(validity_bools, &raw mut error);
            assert_no_error(error);
            let byte = *view.ptr.add(view.bit_offset / 8);
            assert_eq!((byte >> (view.bit_offset % 8)) & 0b111, 0b101);

            vx_array_free(validity_bools);
            vx_array_free(validity.array);
            vx_array_free(canonical);
            vx_array_free(array);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_nonnullable_validity() {
        let primitive = PrimitiveArray::new(buffer![1u8, 2u8], Validity::NonNullable);

        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();
            let mut validity = vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            };

            let array = vx_array::new(primitive.into_array());
            vx_array_get_validity(array, &raw mut validity, &raw mut error);
            assert_no_error(error);
            assert!(matches!(
                validity.r#type,
                vx_validity_type::VX_VALIDITY_NON_NULLABLE
            ));
            assert!(validity.array.is_null());
            vx_array_free(array);

            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_bool() {
        unsafe {
            let words: [u8; 2] = [u8::MAX, 0];
            let validity = vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            };

            let view = vx_bool_view {
                ptr: words.as_ptr(),
                elements: 9,
                bit_offset: 0,
            };

            let mut error = ptr::null_mut();
            let array = vx_array_new_bool(&raw const view, &raw const validity, &raw mut error);
            assert_no_error(error);
            assert!(!array.is_null());
            assert!(vx_array_has_dtype(array, vx_dtype_variant::DTYPE_BOOL));
            assert_eq!(vx_array_len(array), 9);

            for i in 0..8 {
                assert!(vx_array_get_bool(array, i));
            }
            assert!(!vx_array_get_bool(array, 8));

            let other_view = vx_array_data_ptr_bool(array, &raw mut error);
            assert_no_error(error);
            assert_eq!(other_view.elements, 9);
            assert_eq!(other_view.bit_offset, 0);
            assert_eq!(*other_view.ptr, words[0]);

            vx_array_free(array);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_bool_offset() {
        // 6 elements starting at bit 2, first 5 true, last false.
        let word: u8 = 0b01111100;

        unsafe {
            let validity = vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            };
            let view = vx_bool_view {
                ptr: &raw const word,
                elements: 6,
                bit_offset: 2,
            };

            let mut error = ptr::null_mut();
            let array = vx_array_new_bool(&raw const view, &raw const validity, &raw mut error);
            assert_no_error(error);
            assert_eq!(vx_array_len(array), 6);

            for i in 0..5 {
                assert!(vx_array_get_bool(array, i), "index {i}");
            }
            assert!(!vx_array_get_bool(array, 5));

            vx_array_free(array);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_bool_roundtrip() {
        let expected = [
            true, true, false, true, false, true, true, false, true, true,
        ];

        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();
            let validity = vx_validity {
                r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
                array: ptr::null(),
            };

            let mut words = vec![0u8; expected.len().div_ceil(8)];
            for (i, value) in expected.iter().enumerate() {
                if *value {
                    words[i / 8] |= 1 << (i % 8);
                }
            }

            let view = vx_bool_view {
                ptr: words.as_ptr(),
                elements: expected.len(),
                bit_offset: 0,
            };
            let array = vx_array_new_bool(&raw const view, &raw const validity, &raw mut error);
            assert_no_error(error);

            let canonical = vx_array_canonicalize(session, array, &raw mut error);
            assert_no_error(error);

            for (i, value) in expected.iter().enumerate() {
                assert_eq!(vx_array_get_bool(canonical, i), *value, "index {i}");
            }

            let bits = vx_array_data_ptr_bool(canonical, &raw mut error);
            assert_no_error(error);
            for (i, value) in expected.iter().enumerate() {
                let bit = bits.bit_offset + i;
                let actual = (*bits.ptr.add(bit / 8) >> (bit % 8)) & 1 == 1;
                assert_eq!(actual, *value, "index {i}");
            }

            vx_array_free(canonical);
            vx_array_free(array);
            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_data_ptr_bool() {
        let bools = BoolArray::from_iter([
            true, true, false, true, false, true, true, false, true, true,
        ]);

        unsafe {
            let session = vx_session_new();
            let mut error = ptr::null_mut();

            let array = vx_array::new(bools.into_array());
            let sliced = vx_array_slice(array, 3, 10, &raw mut error);
            assert_no_error(error);

            let canonical = vx_array_canonicalize(session, sliced, &raw mut error);
            assert_no_error(error);

            let bits = vx_array_data_ptr_bool(canonical, &raw mut error);
            assert_no_error(error);
            assert!(bits.bit_offset < 8);
            assert_eq!(bits.elements, 7);
            for (i, expected) in [true, false, true, true, false, true, true]
                .into_iter()
                .enumerate()
            {
                let bit = bits.bit_offset + i;
                let actual = (*bits.ptr.add(bit / 8) >> (bit % 8)) & 1 == 1;
                assert_eq!(actual, expected, "bit {i}");
            }
            vx_array_free(canonical);
            vx_array_free(sliced);
            vx_array_free(array);

            vx_session_free(session);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_data_ptr_error() {
        let strings = VarBinViewArray::from_iter_str(["a", "b"]);

        unsafe {
            let mut error = ptr::null_mut();

            let array = vx_array::new(strings.into_array());
            let data = vx_array_data_ptr_primitive(array, &raw mut error);
            assert!(data.is_null());
            assert_error(error);

            let bits = vx_array_data_ptr_bool(array, &raw mut error);
            assert!(bits.ptr.is_null());
            assert_error(error);

            vx_array_free(array);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_get_bool() {
        let bools = BoolArray::from_iter([true, false, true]);
        unsafe {
            let array = vx_array::new(bools.into_array());
            assert!(vx_array_get_bool(array, 0));
            assert!(!vx_array_get_bool(array, 1));
            assert!(vx_array_get_bool(array, 2));
            vx_array_free(array);
        }
    }

    #[test]
    fn test_new_primitive_null_pointer_with_nonzero_len_errors() {
        let mut error = ptr::null_mut();
        let validity = vx_validity {
            r#type: vx_validity_type::VX_VALIDITY_NON_NULLABLE,
            array: ptr::null(),
        };
        let array = vx_array_new_primitive(
            vx_ptype::PTYPE_U32,
            ptr::null(),
            3,
            &raw const validity,
            &raw mut error,
        );
        assert!(array.is_null());
        assert_error(error);
    }

    mod decode_bounds {
        use vortex::array::arrays::ConstantArray;
        use vortex::array::arrays::DecimalArray;
        use vortex::array::arrays::DictArray;
        use vortex::array::arrays::SliceArray;
        use vortex::array::arrays::VarBinArray;
        use vortex::array::arrays::VarBinViewArray;
        use vortex::array::optimizer::ArrayOptimizer;
        use vortex::buffer::ByteBuffer;
        use vortex::dtype::DecimalDType;
        use vortex::dtype::Nullability;
        use vortex::encodings::fastlanes;
        use vortex::encodings::fsst::fsst_compress;
        use vortex::encodings::fsst::fsst_train_compressor;

        use super::*;

        #[test]
        fn fixed_size_binary_bounds_include_every_row() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            for width in [0u32, 3] {
                let bytes = vec![0u8; 2 * width as usize];
                let array = FixedSizeBinaryArray::try_new(
                    ByteBuffer::copy_from(bytes.as_slice()),
                    width,
                    Validity::AllInvalid,
                    2,
                )?
                .into_array();
                let bounds = pin_decode_bounds(&array, &mut ctx)?;
                assert_eq!(bounds.decoded_bytes, 2 * u64::from(width) + 64);
            }
            Ok(())
        }

        #[test]
        fn pin_bounds_sliced_runend_integer_carrier() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let runend = RunEnd::try_new(
                PrimitiveArray::from_iter([4u32, 7, 2051]).into_array(),
                PrimitiveArray::from_option_iter([Some(i64::from(i32::MIN)), None, Some(i64::MAX)])
                    .into_array(),
                &mut ctx,
            )?
            .into_array();
            let full = pin_decode_bounds(&runend, &mut ctx)?;
            for range in [1..7, 5..2050, 3..3] {
                let sliced = SliceArray::try_new(runend.clone(), range)?.into_array();
                let bounds = pin_decode_bounds(&sliced, &mut ctx)?;
                assert!(bounds.integer_decode_supported);
                assert_eq!(bounds.integer_decode_kind, 4);
                // The producer still decodes the original native ends and run values.
                assert!(bounds.narrow_scratch_bytes >= full.narrow_scratch_bytes);
            }
            Ok(())
        }

        #[test]
        fn string_length_bound_inspects_dictionary_values_only() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let dictionary = DictArray::try_new(
                ConstantArray::new(0u8, 1_000_000).into_array(),
                VarBinViewArray::from_iter_nullable_str([Some("x"), None, Some("longer")])
                    .into_array(),
            )?
            .into_array();
            assert_eq!(string_max_length(&dictionary, &mut ctx)?, Some(6));
            assert_eq!(
                string_max_length(
                    &ConstantArray::new("hello", 1_000_000).into_array(),
                    &mut ctx
                )?,
                Some(5)
            );
            Ok(())
        }
        #[test]
        fn pin_bounds_count_unused_dictionary_values_and_i128_storage() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let strings =
                VarBinViewArray::from_iter_str(std::iter::repeat_n("long unused key", 10000))
                    .into_array();
            let dictionary =
                DictArray::try_new(PrimitiveArray::from_iter([0u16]).into_array(), strings)?
                    .into_array();
            let bounds = pin_decode_bounds(&dictionary, &mut ctx)?;
            assert_eq!(bounds.dictionary_value_count, 10000);
            assert!(bounds.dictionary_value_bytes >= 150000);
            assert!(bounds.predicate_scratch_bytes >= bounds.dictionary_value_bytes);
            assert!(bounds.preserve_dictionary);
            let decimal = DictArray::try_new(
                PrimitiveArray::from_iter([0u8, 0, 0]).into_array(),
                DecimalArray::from_iter([100i128, 200, 300, 400], DecimalDType::new(21, 2))
                    .into_array(),
            )?
            .into_array();
            let bounds = pin_decode_bounds(&decimal, &mut ctx)?;
            assert_eq!(bounds.decimal_storage_width, 16);
            assert_eq!(bounds.dictionary_value_count, 4);
            assert!(bounds.scratch_bytes >= 4 * 16 + 3 * 16);
            Ok(())
        }

        #[test]
        fn pin_bounds_decline_both_nullable_children_and_nested_values() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let nullable = DictArray::try_new(
                PrimitiveArray::new(
                    Buffer::from(vec![0u8, 1, 0]),
                    Validity::from_iter([true, false, true]),
                )
                .into_array(),
                VarBinViewArray::from_iter_nullable_str([Some("x"), None]).into_array(),
            )?
            .into_array();
            assert!(!pin_decode_bounds(&nullable, &mut ctx)?.preserve_dictionary);
            let nested =
                DictArray::try_new(PrimitiveArray::from_iter([0u8, 0]).into_array(), nullable)?
                    .into_array();
            assert!(!pin_decode_bounds(&nested, &mut ctx)?.preserve_dictionary);
            Ok(())
        }

        #[test]
        fn pin_bounds_fused_for_bitpacked_witness_and_scratch() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let rows = 16387i32;
            let values = PrimitiveArray::from_option_iter(
                (0..rows)
                    .map(|i| (i % 7 != 0).then_some(if i == rows - 1 { 100000 } else { i % 31 })),
            )
            .into_array();
            let packed = BitPacked::encode(&values, 5, &mut ctx)?.into_array();
            let input = FoR::try_new(packed.clone(), (-100i32).into())?.into_array();
            let bounds = pin_decode_bounds(&input, &mut ctx)?;
            let child = pin_decode_bounds(&packed, &mut ctx)?;
            assert_eq!(bounds.integer_decode_kind & 3, 3);
            assert!(bounds.integer_decode_supported);
            // Keep patch/validity/small-allocation scratch, but no row-length native
            // child output or its two native working buffers in the fused path.
            assert!(bounds.narrow_scratch_bytes >= child.narrow_scratch_bytes);
            assert!(bounds.narrow_scratch_bytes < rows as u64 * 4);
            assert!(bounds.scratch_bytes - bounds.narrow_scratch_bytes >= rows as u64 * 4 * 5);
            Ok(())
        }

        #[test]
        fn pin_bounds_delta_and_narrowed_column() -> VortexResult<()> {
            let session = VortexSession::empty();
            fastlanes::initialize(&session);
            let mut ctx = session.create_execution_ctx();
            let input = PrimitiveArray::from_option_iter(
                (0..3000i64).map(|i| (i % 7 != 0).then_some(i - 1500)),
            );
            let delta = Delta::try_from_primitive_array(&input, &mut ctx)?.into_array();
            let sliced = delta.slice(1000..1050)?.optimize_ctx(ctx.session())?;
            for array in [delta, sliced] {
                let bounds = pin_decode_bounds(&array, &mut ctx)?;
                assert!(bounds.integer_decode_supported);
                let delta = array.as_::<Delta>();
                let children = pin_decode_bounds(delta.deltas(), &mut ctx)?.decoded_bytes
                    + pin_decode_bounds(delta.bases(), &mut ctx)?.decoded_bytes;
                assert!(bounds.narrow_scratch_bytes >= children);
                assert!(bounds.scratch_bytes >= bounds.narrow_scratch_bytes);
            }
            let plain = input.into_array();
            let bounds = pin_decode_bounds(&plain, &mut ctx)?;
            assert!(bounds.integer_decode_supported);
            assert!(bounds.narrow_scratch_bytes >= 3000 * 8);
            assert!(bounds.narrow_scratch_bytes < bounds.scratch_bytes);
            Ok(())
        }

        #[test]
        fn pin_bounds_fsst_weak_compression_and_retained_slice_capacity() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            // Escaped literal bytes have weak compression. The table itself is immaterial.
            let input = VarBinViewArray::from_iter_str(["a"]).into_array();
            let seed = fsst_compress(&input, &fsst_train_compressor(&input, &mut ctx)?, &mut ctx)?;
            let codes = VarBinArray::from_iter(
                [Some([255u8, b'a'].repeat(8192)), Some(vec![255u8, b'a'])],
                DType::Binary(Nullability::NonNullable),
            );
            let fsst = FSST::try_new_with_symbol_table(
                DType::Utf8(Nullability::NonNullable),
                seed.symbol_table(),
                codes,
                PrimitiveArray::from_iter([8192i32, 1]).into_array(),
                &mut ctx,
            )?
            .into_array();
            let capacity = 8 * (16384 + 2);
            for array in [
                fsst.clone(),
                fsst.slice(1..2)?,
                SliceArray::new(fsst, 1..2).into_array(),
            ] {
                let bounds = pin_decode_bounds(&array, &mut ctx)?;
                assert!(bounds.string_bound && !bounds.used_string_fallback);
                assert!(bounds.string_bytes >= capacity);
                assert!(bounds.decoded_bytes >= capacity);
                assert!(bounds.scratch_bytes >= capacity + 16 * (array.len() as u64 + 1));
            }
            Ok(())
        }

        #[test]
        fn pin_bounds_use_fsst_length_metadata() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let strings =
                VarBinViewArray::from_iter_str(std::iter::repeat_n("shipping comment", 1000))
                    .into_array();
            let compressor = fsst_train_compressor(&strings, &mut ctx)?;
            let fsst = fsst_compress(&strings, &compressor, &mut ctx)?.into_array();
            let sliced = SliceArray::new(fsst.clone(), 100..200).into_array();
            let sliced_bounds = pin_decode_bounds(&sliced, &mut ctx)?;
            assert!(sliced_bounds.string_bound);
            assert!(!sliced_bounds.used_string_fallback);
            assert_eq!(
                sliced_bounds.string_bytes,
                1600.max(fsst_chars_capacity(&sliced).unwrap_or(0))
            );
            let bounds = pin_decode_bounds(&fsst, &mut ctx)?;
            assert!(bounds.string_bound);
            assert!(!bounds.used_string_fallback);
            assert_eq!(bounds.string_max_length, 16);
            assert_eq!(
                bounds.string_bytes,
                16000.max(fsst_chars_capacity(&fsst).unwrap_or(0))
            );
            assert!(bounds.decoded_bytes >= bounds.string_bytes + 4004);
            Ok(())
        }

        #[test]
        fn pin_bounds_use_onpair_length_metadata() -> VortexResult<()> {
            let mut ctx = SESSION.create_execution_ctx();
            let strings =
                VarBinViewArray::from_iter_str(std::iter::repeat_n("shipping comment", 1000))
                    .into_array();
            let onpair =
                vortex_onpair::onpair_compress(&strings, vortex_onpair::DEFAULT_CONFIG, &mut ctx)?;
            assert!(onpair.is::<OnPair>());
            let sliced = SliceArray::new(onpair.clone(), 100..200).into_array();
            let sliced_bounds = pin_decode_bounds(&sliced, &mut ctx)?;
            assert!(sliced_bounds.string_bound);
            assert!(!sliced_bounds.used_string_fallback);
            assert_eq!(sliced_bounds.string_max_length, 16);
            assert_eq!(sliced_bounds.string_bytes, 1600);
            let bounds = pin_decode_bounds(&onpair, &mut ctx)?;
            assert!(bounds.string_bound);
            assert!(!bounds.used_string_fallback);
            assert_eq!(bounds.string_max_length, 16);
            assert_eq!(bounds.string_bytes, 16000);
            assert!(bounds.decoded_bytes >= bounds.string_bytes + 4004);
            Ok(())
        }
    }
}
