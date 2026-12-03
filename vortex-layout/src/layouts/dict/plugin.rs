// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Dict`]: the wire format of the layout.

use std::any::Any;

use prost::Message;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Dict;
use super::DictData;
use super::DictLayoutMetadata;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

impl LayoutPlugin for Dict {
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
        let mut metadata = DictLayoutMetadata::new(
            PType::try_from(&layout.codes_dtype).vortex_expect("codes ptype"),
        );
        metadata.is_nullable_codes = Some(layout.codes_dtype.is_nullable());
        metadata.all_values_referenced = Some(layout.all_values_referenced);
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.encode_to_vec(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = DictLayoutMetadata::decode(parts.metadata)?;
        let codes_ptype = metadata.get_codes_ptype()?;
        vortex_ensure!(
            codes_ptype.is_int(),
            "DictLayout codes must be integers, got {codes_ptype}"
        );
        vortex_ensure_eq!(
            parts.children.nchildren(),
            2,
            "DictLayout expects exactly 2 children"
        );
        let codes_nullable = metadata
            .is_nullable_codes
            .map(Nullability::from)
            .unwrap_or_else(|| parts.dtype.nullability());
        vortex_ensure!(
            !codes_nullable.is_nullable() || parts.dtype.is_nullable(),
            "DictLayout cannot have nullable codes when dtype is non-nullable"
        );
        let codes_dtype = DType::Primitive(codes_ptype, codes_nullable);
        parts.children.child(0, parts.dtype)?;
        let values_row_count = parts.children.child_row_count(0);
        vortex_ensure!(
            values_row_count <= codes_ptype.max_value_as_u64().saturating_add(1),
            "DictLayout has {values_row_count} values, more than {codes_ptype} codes can address"
        );
        let codes = parts.children.child(1, &codes_dtype)?;
        vortex_ensure_eq!(
            codes.row_count(),
            parts.row_count,
            "Dictionary codes row count does not match parent"
        );
        let data = DictData {
            codes_dtype,
            all_values_referenced: metadata.all_values_referenced.unwrap_or(false),
        };
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}
