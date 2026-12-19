// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Test extension types for exercising the [`ExtVTable`](crate::dtype::extension::ExtVTable) contract.

mod claims_eq;
pub(crate) use claims_eq::ClaimsEq;

mod divisible_int;
pub(crate) use divisible_int::DivisibleInt;
pub(crate) use divisible_int::Divisor;

mod opaque;
pub(crate) use opaque::Opaque;
use vortex_error::VortexResult;

use crate::dtype::DType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ForeignExtDType;

pub(crate) fn extension_dtype(
    metadata: Vec<u8>,
    storage_dtype: DType,
) -> VortexResult<ExtDTypeRef> {
    extension_dtype_with_id("test.generic", metadata, storage_dtype)
}

#[expect(clippy::disallowed_methods, reason = "test-only ID")]
pub(crate) fn extension_dtype_with_id(
    id: &str,
    metadata: Vec<u8>,
    storage_dtype: DType,
) -> VortexResult<ExtDTypeRef> {
    ForeignExtDType::from_parts(ExtId::new(id), metadata, storage_dtype)
}
