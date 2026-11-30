// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Which dtypes [`is_constant`] can examine without an error.
//!
//! Writers that look for constant columns, such as the constant layout and the compressor, ask
//! this first, so that a column whose dtype has no constant check is written as it is instead of
//! failing the write.
//!
//! [`is_constant`]: super::is_constant

use crate::dtype::DType;

/// Whether [`is_constant`](super::is_constant) can examine arrays of `dtype` without an error.
///
/// Struct and extension checks call `is_constant` on their children. List, fixed-size list, and
/// map checks instead compare their elements with the compare function, which supports fewer
/// dtypes. Union and variant arrays have no constant check.
pub fn supports_is_constant(dtype: &DType) -> bool {
    match dtype {
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            supports_value_comparison(element)
        }
        DType::Map(map, _) => {
            supports_value_comparison(&map.key_dtype())
                && supports_value_comparison(&map.value_dtype())
        }
        DType::Struct(fields, _) => fields.fields().all(|f| supports_is_constant(&f)),
        DType::Extension(ext) => supports_is_constant(ext.storage_dtype()),
        DType::Union(..) | DType::Variant(_) => false,
    }
}

/// Whether the compare function can compare list elements or map entries of `dtype`.
///
/// The compare function has no fixed-size binary kernel yet, so a fixed-size binary value
/// anywhere inside an element blocks the comparison.
fn supports_value_comparison(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) => false,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            supports_value_comparison(element)
        }
        DType::Map(map, _) => {
            supports_value_comparison(&map.key_dtype())
                && supports_value_comparison(&map.value_dtype())
        }
        DType::Struct(fields, _) => fields.fields().all(|f| supports_value_comparison(&f)),
        DType::Extension(ext) => supports_value_comparison(ext.storage_dtype()),
        _ => supports_is_constant(dtype),
    }
}
