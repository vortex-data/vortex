// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::mem::size_of;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::dtype::DType;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ExtDTypeRef;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;
use crate::proto::scalar as pb;
use crate::scalar::ScalarValue;
use crate::serde::ArrayChildren;

/// Reference-counted pointer to an extension dtype plugin.
pub type ExtPluginRef = Arc<dyn ExtPlugin>;

/// Registry trait for ID-based deserialization of extension dtypes, their storage arrays, and
/// their protobuf scalars.
///
/// Plugins are registered in the session by their [`ExtId`]. When a serialized extension dtype,
/// `vortex.ext` array, or extension scalar is encountered, the session resolves the ID to the
/// plugin and delegates wire deserialization to it.
pub trait ExtPlugin: 'static + Send + Sync + Debug {
    /// Returns the ID for this extension type.
    fn id(&self) -> ExtId;

    /// Returns the inline size of the concrete extension dtype payload, if known.
    ///
    /// This excludes heap allocations owned by metadata. `None` omits the payload from lazy
    /// projections. The blanket [`ExtVTable`] implementation always reports its wrapper size.
    fn projected_payload_size(&self) -> Option<usize> {
        None
    }

    /// Reconstructs an extension dtype from serialized metadata and its stored storage dtype.
    ///
    /// The blanket implementation for [`ExtVTable`] reconstructs and validates the metadata, then
    /// checks the declared storage against `storage_dtype`. The returned dtype has exactly that
    /// storage dtype, including top-level and nested nullability.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata reconstruction or validation fails, or if the supplied dtype
    /// differs from the storage declaration or has disallowed nullability.
    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef>;

    /// Deserializes the storage child of a `vortex.ext` array for `ext_dtype`.
    ///
    /// The default implementation reads child `0` with `ext_dtype.storage_dtype()`. Custom plugins
    /// may override this to decode a legacy storage layout and upgrade it to
    /// `ext_dtype.storage_dtype()`, preserving logical values, length, and validity.
    ///
    /// # Errors
    ///
    /// Returns an error if the child cannot be decoded or upgraded to `ext_dtype.storage_dtype()`.
    fn deserialize_storage(
        &self,
        ext_dtype: &ExtDTypeRef,
        children: &dyn ArrayChildren,
        len: usize,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        children.get(0, ext_dtype.storage_dtype(), len)
    }

    /// Deserializes a protobuf scalar value (for constants or statistics) for `ext_dtype`.
    ///
    /// The default implementation decodes `value` directly with `ext_dtype.storage_dtype()`.
    /// Custom plugins may override this to decode a legacy scalar layout and upgrade it to
    /// `ext_dtype.storage_dtype()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` cannot be decoded or upgraded to `ext_dtype.storage_dtype()`.
    fn deserialize_scalar(
        &self,
        ext_dtype: &ExtDTypeRef,
        value: &pb::ScalarValue,
        session: &VortexSession,
    ) -> VortexResult<Option<ScalarValue>> {
        ScalarValue::from_proto(value, ext_dtype.storage_dtype(), session)
    }
}

impl<V: ExtVTable> ExtPlugin for V {
    fn id(&self) -> ExtId {
        ExtVTable::id(self)
    }

    fn projected_payload_size(&self) -> Option<usize> {
        Some(size_of::<ExtDType<V>>())
    }

    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef> {
        let stored_metadata = ExtVTable::deserialize_metadata(self, data)?;

        Ok(
            ExtDType::try_from_storage_with_vtable(self.clone(), stored_metadata, storage_dtype)?
                .erased(),
        )
    }
}
