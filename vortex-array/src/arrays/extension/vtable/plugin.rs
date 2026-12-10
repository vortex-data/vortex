// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Extension`].

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use crate::Array;
use crate::ArrayContext;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::array::EmptyArrayData;
use crate::arrays::Extension;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::extension::array::ExtensionSlots;
use crate::dtype::DType;
use crate::dtype::session::DTypeSessionExt;

impl ArrayPlugin for Extension {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        self.serialize_with_context(array, &ArrayContext::empty(), session)
    }

    fn serialize_with_context(
        &self,
        array: &ArrayRef,
        ctx: &ArrayContext,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "Extension plugin cannot serialize an array of another encoding",
        );

        let ext_array = array.as_::<Extension>();
        let ext_dtype = ext_array.ext_dtype();
        let storage = match session.dtypes().registry().get(&ext_dtype.id()) {
            Some(plugin) => {
                plugin.serialize_storage(ext_dtype, ext_array.storage_array(), ctx, session)?
            }
            None => ext_array.storage_array().clone(),
        };

        Ok(Some(ArraySerialization::new(
            ArrayPlugin::id(self),
            vec![],
            vec![],
            vec![storage],
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "Extension plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            children,
            ..
        } = parts;
        if !metadata.is_empty() {
            vortex_bail!(
                "ExtensionArray expects empty metadata, got {} bytes",
                metadata.len()
            );
        }
        let DType::Extension(ext_dtype) = dtype else {
            vortex_bail!("Not an extension DType");
        };
        if children.len() != 1 {
            vortex_bail!("Expected 1 child, got {}", children.len());
        }
        let storage = match session.dtypes().registry().get(&ext_dtype.id()) {
            Some(plugin) => plugin.deserialize_storage(ext_dtype, children, len, session)?,
            None => children.get(0, ext_dtype.storage_dtype(), len)?,
        };
        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            EmptyArrayData,
            ExtensionSlots { storage }.into_slots(),
        ))?
        .into_array())
    }
}
