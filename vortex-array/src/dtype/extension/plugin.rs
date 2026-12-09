// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;

use vortex_error::VortexResult;

use crate::dtype::DType;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;

/// Reference-counted pointer to an extension dtype plugin.
pub type ExtDTypePluginRef = Arc<dyn ExtDTypePlugin>;

/// Registry trait for ID-based deserialization of extension dtypes.
///
/// Plugins are registered in the session by their [`ExtId`]. When a serialized extension dtype
/// is encountered, the session resolves the ID to the plugin and calls [`deserialize`] to
/// reconstruct the value as an [`ExtDTypeRef`].
///
/// [`deserialize`]: ExtDTypePlugin::deserialize
pub trait ExtDTypePlugin: 'static + Send + Sync + Debug {
    /// Returns the ID for this extension type.
    fn id(&self) -> ExtId;

    /// Reconstructs an extension dtype from serialized metadata and its stored storage dtype.
    ///
    /// The blanket implementation for [`ExtVTable`] reconstructs and validates the metadata, then
    /// checks that `storage_dtype` matches the declaration or a supported historical dtype,
    /// including nested nullability. The result always uses the current storage dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata reconstruction or validation fails, if the stored
    /// nullability is disallowed, or if `storage_dtype` matches neither the declaration nor a
    /// supported historical representation.
    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef>;
}

impl<V: ExtVTable> ExtDTypePlugin for V {
    fn id(&self) -> ExtId {
        ExtVTable::id(self)
    }

    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef> {
        let stored_metadata = ExtVTable::deserialize_metadata(self, data)?;

        if let Some(legacy) = V::legacy_storage(storage_dtype.nullability())
            && legacy.dtype == storage_dtype
        {
            let metadata =
                self.metadata_from_storage(stored_metadata, &storage_dtype.as_nullable())?;
            let dtype =
                ExtDType::try_with_vtable(self.clone(), metadata, storage_dtype.nullability())?;
            return Ok(dtype.erased());
        }

        Ok(
            ExtDType::try_from_storage_with_vtable(self.clone(), stored_metadata, storage_dtype)?
                .erased(),
        )
    }
}
