// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`List`]: the wire format of the layout.

use std::any::Any;

use vortex_array::DeserializeMetadata;
use vortex_array::ProstMetadata;
use vortex_array::SerializeMetadata;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::ELEMENTS_CHILD_INDEX;
use super::List;
use super::ListData;
use super::ListLayout;
use super::ListLayoutMetadata;
use super::OFFSETS_CHILD_INDEX;
use super::VALIDITY_CHILD_INDEX;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

impl LayoutPlugin for List {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        let metadata: ProstMetadata<ListLayoutMetadata> =
            { ProstMetadata(ListLayoutMetadata::new(layout.offsets_ptype)) };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = &<ProstMetadata<ListLayoutMetadata> as DeserializeMetadata>::deserialize(
            parts.metadata,
        )?;
        let layout = parts.build(self, ctx, |args| {
            let offsets_ptype = metadata.get_offsets_ptype()?;
            let elements_dtype = args.dtype.as_list_element_opt().ok_or_else(|| {
                vortex_err!("ListLayout requires a List dtype, got {}", args.dtype)
            })?;
            // Trailing children are reserved for ones that readers may ignore; see `ListLayoutMetadata`.
            let required_children = ListLayout::required_children(args.dtype);
            vortex_ensure!(
                args.children.nchildren() >= required_children,
                "ListLayout of dtype {} expects at least {required_children} children, got {}",
                args.dtype,
                args.children.nchildren()
            );
            args.children.child(ELEMENTS_CHILD_INDEX, elements_dtype)?;
            let offsets_dtype = DType::Primitive(offsets_ptype, Nullability::NonNullable);
            let offsets = args.children.child(OFFSETS_CHILD_INDEX, &offsets_dtype)?;
            let offsets_row_count = args.row_count.checked_add(1).ok_or_else(|| {
                vortex_err!(
                    "ListLayout row count {} overflows its offsets row count",
                    args.row_count
                )
            })?;
            vortex_ensure_eq!(
                offsets.row_count(),
                offsets_row_count,
                "List offsets must have one more row than the list"
            );
            if args.dtype.is_nullable() {
                let validity = args
                    .children
                    .child(VALIDITY_CHILD_INDEX, &DType::Bool(Nullability::NonNullable))?;
                vortex_ensure_eq!(
                    validity.row_count(),
                    args.row_count,
                    "List validity row count does not match parent"
                );
            }
            Ok(ListData { offsets_ptype })
        })?;
        Ok(layout.into_layout())
    }
}
