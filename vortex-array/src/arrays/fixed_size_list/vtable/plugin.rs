// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`FixedSizeList`].

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::Array;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::arrays::FixedSizeList;
use crate::arrays::fixed_size_list::FixedSizeListData;
use crate::dtype::DType;
use crate::validity::Validity;

impl ArrayPlugin for FixedSizeList {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "FixedSizeList plugin cannot serialize an array of another encoding",
        );
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array,
            vec![],
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "FixedSizeList plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        if !metadata.is_empty() {
            vortex_bail!(
                "FixedSizeListArray expects empty metadata, got {} bytes",
                metadata.len()
            );
        }
        vortex_ensure!(
            buffers.is_empty(),
            "`FixedSizeList::build` expects no buffers"
        );

        let DType::FixedSizeList(element_dtype, list_size, _) = &dtype else {
            vortex_bail!("Expected `DType::FixedSizeList`, got {:?}", dtype);
        };

        let validity = if children.len() == 1 {
            Validity::from(dtype.nullability())
        } else if children.len() == 2 {
            let validity = children.get(1, &Validity::DTYPE, len)?;
            Validity::Array(validity)
        } else {
            vortex_bail!(
                "`FixedSizeList::deserialize` expected 1 or 2 children, got {}",
                children.len()
            );
        };

        let num_elements = len.checked_mul(*list_size as usize).ok_or_else(|| {
            vortex_err!(
                "FixedSizeListArray element count overflows usize for length {len} and list_size {list_size}"
            )
        })?;
        let elements = children.get(0, element_dtype.as_ref(), num_elements)?;

        let data =
            FixedSizeListData::try_build(elements.clone(), *list_size, validity.clone(), len)?;
        let slots = FixedSizeListData::make_slots(&elements, &validity, len);
        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            data,
            slots,
        ))?
        .into_array())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_session::VortexSession;

    use crate::ArrayDeserialization;
    use crate::ArrayPlugin;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VTable;
    use crate::arrays::BoolArray;
    use crate::arrays::FixedSizeList;
    use crate::arrays::PrimitiveArray;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_deserialize_rejects_empty_children() {
        let dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            2,
            Nullability::NonNullable,
        );
        let children: Vec<ArrayRef> = Vec::new();
        let err = ArrayPlugin::deserialize(
            &FixedSizeList,
            ArrayDeserialization::new(VTable::id(&FixedSizeList), &dtype, 0, &[], &[], &children),
            &SESSION,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("expected 1 or 2 children, got 0"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_deserialize_rejects_too_many_children() {
        let dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            2,
            Nullability::Nullable,
        );
        let elements = PrimitiveArray::from_iter([1i32, 2]).into_array();
        let validity = BoolArray::from_iter([true]).into_array();
        let extra = BoolArray::from_iter([true]).into_array();
        let children = vec![elements, validity, extra];
        let err = ArrayPlugin::deserialize(
            &FixedSizeList,
            ArrayDeserialization::new(VTable::id(&FixedSizeList), &dtype, 1, &[], &[], &children),
            &SESSION,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("expected 1 or 2 children, got 3"),
            "unexpected error: {err}"
        );
    }
}
