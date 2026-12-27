// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::registry::CachedId;

use crate::DeserializeMetadata;
use crate::EmptyMetadata;
use crate::dtype::Claim;
use crate::dtype::Claims;
use crate::dtype::DType;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;
use crate::scalar::ScalarValue;

/// Wrap a storage dtype in a test extension that preserves its order.
///
/// # Panics
///
/// Panics if the storage dtype does not support ordering.
pub fn ordered_extension_dtype(storage: DType) -> ExtDTypeRef {
    // Reconstructing from storage keeps outer nullability out of the extension metadata.
    ExtDType::<OrderedExtension>::try_from_storage(EmptyMetadata, storage)
        .vortex_expect("ordered extension fixtures require ordered storage")
        .erased()
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct OrderedExtension;

impl ExtVTable for OrderedExtension {
    type Metadata = DType;
    type StoredMetadata = EmptyMetadata;
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("test.ordered");
        *ID
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(Vec::new())
    }

    fn deserialize_metadata(&self, bytes: &[u8]) -> VortexResult<Self::StoredMetadata> {
        EmptyMetadata::deserialize(bytes)
    }

    fn metadata_from_storage(
        &self,
        _stored_metadata: Self::StoredMetadata,
        storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(storage_dtype.clone())
    }

    fn storage_dtype(metadata: &Self::Metadata) -> DType {
        metadata.clone()
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Ord)
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok(storage_value)
    }
}
