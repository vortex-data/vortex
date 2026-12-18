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

/// Whether [`is_constant`] can examine arrays of `dtype` without an error.
///
/// [`DType::holds`] checks every child of a nested dtype. An extension can claim equality only
/// when its storage also holds [`Claim::Eq`], so the writer can use the same check for both.
///
/// [`is_constant`]: super::is_constant
pub fn supports_is_constant(dtype: &DType) -> bool {
    dtype.holds(Claim::Eq)
}
