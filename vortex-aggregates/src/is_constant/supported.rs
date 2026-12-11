// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Which dtypes [`is_constant`] can examine without an error.
//!
//! Writers that look for constant columns, such as the constant layout and the compressor, ask
//! this first, so that a column whose dtype has no constant check is written as it is instead of
//! failing the write.
//!
//! [`is_constant`]: super::is_constant

use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::compare::comparable;

/// Whether [`is_constant`] can examine arrays of `dtype` without an error.
///
/// Struct and extension checks call `is_constant` on their children. List, fixed-size list, and
/// map checks instead compare their elements with [`Compare`], so they require [`comparable`]
/// elements, keys, and values. Union and variant arrays have no constant check.
///
/// [`Compare`]: vortex_array::scalar_fn::builtin::compare::Compare
/// [`is_constant`]: super::is_constant
pub fn supports_is_constant(dtype: &DType) -> bool {
    if !dtype.holds(Claim::Eq) {
        return false;
    }
    match dtype {
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => comparable(element),
        DType::Map(map, _) => comparable(&map.key_dtype()) && comparable(&map.value_dtype()),
        DType::Struct(fields, _) => fields.fields().all(|f| supports_is_constant(&f)),
        DType::Extension(ext) => supports_is_constant(ext.storage_dtype()),
        DType::Union(..) | DType::Variant(_) => false,
    }
}
