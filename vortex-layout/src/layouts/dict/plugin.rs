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
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::Dict;
use super::DictData;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

/// Serialized metadata for the `vortex.dict` layout.
#[derive(prost::Message)]
pub struct DictLayoutMetadata {
    #[prost(int32, tag = "1")]
    codes_ptype: i32,
    #[prost(optional, bool, tag = "2")]
    is_nullable_codes: Option<bool>,
    #[prost(optional, bool, tag = "3")]
    pub(crate) all_values_referenced: Option<bool>,
}

impl DictLayoutMetadata {
    pub fn new(codes_ptype: PType) -> Self {
        Self {
            codes_ptype: codes_ptype as i32,
            ..Default::default()
        }
    }

    fn get_codes_ptype(&self) -> VortexResult<PType> {
        PType::try_from(self.codes_ptype).map_err(|_| {
            vortex_err!(
                "DictLayoutMetadata codes_ptype must be a known PType, got {}",
                self.codes_ptype
            )
        })
    }
}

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

    fn child_dtypes_from_serialized(
        &self,
        serialized_id: LayoutId,
        dtype: &DType,
        metadata: &[u8],
        child_count: usize,
        _session: &VortexSession,
    ) -> Option<Vec<DType>> {
        if serialized_id != LayoutPlugin::id(self) || child_count != 2 {
            return None;
        }
        let metadata = DictLayoutMetadata::decode(metadata).ok()?;
        let codes_ptype = metadata.get_codes_ptype().ok()?;
        if !codes_ptype.is_int() {
            return None;
        }
        let codes_nullability = metadata
            .is_nullable_codes
            .map(Nullability::from)
            .unwrap_or_else(|| dtype.nullability());
        if codes_nullability.is_nullable() && !dtype.is_nullable() {
            return None;
        }
        Some(vec![
            dtype.clone(),
            DType::Primitive(codes_ptype, codes_nullability),
        ])
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use rstest::rstest;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_error::VortexResult;
    use vortex_session::registry::ReadContext;

    use super::Dict;
    use super::DictLayoutMetadata;
    use crate::LayoutBuildContext;
    use crate::LayoutDeserialization;
    use crate::LayoutPlugin;
    use crate::LayoutRef;
    use crate::layout_children;
    use crate::layouts::flat::FlatLayout;
    use crate::segments::SegmentId;
    use crate::test::SESSION;

    fn dummy_child(dtype: DType) -> LayoutRef {
        FlatLayout::new(0, dtype, SegmentId::from(0), ReadContext::new([])).into_layout()
    }

    #[rstest]
    #[case::unknown_codes_ptype(
        DictLayoutMetadata {
            codes_ptype: 11,
            ..Default::default()
        },
        vec![],
        "DictLayoutMetadata codes_ptype must be a known PType, got 11",
    )]
    #[case::non_integer_codes_ptype(
        DictLayoutMetadata::new(PType::F32),
        vec![],
        "DictLayout codes must be integers, got f32",
    )]
    #[case::nullable_codes_with_non_nullable_dtype(
        DictLayoutMetadata {
            codes_ptype: PType::U32 as i32,
            is_nullable_codes: Some(true),
            all_values_referenced: None,
        },
        vec![
            dummy_child(DType::Primitive(PType::I32, Nullability::NonNullable)),
            dummy_child(DType::Primitive(PType::U32, Nullability::Nullable)),
        ],
        "DictLayout cannot have nullable codes when dtype is non-nullable",
    )]
    #[case::more_values_than_codes_can_address(
        DictLayoutMetadata::new(PType::U8),
        vec![
            FlatLayout::new(
                257,
                DType::Primitive(PType::I32, Nullability::NonNullable),
                SegmentId::from(0),
                ReadContext::new([]),
            )
            .into_layout(),
            dummy_child(DType::Primitive(PType::U8, Nullability::NonNullable)),
        ],
        "DictLayout has 257 values, more than u8 codes can address",
    )]
    fn test_build_rejects_invalid_metadata(
        #[case] metadata: DictLayoutMetadata,
        #[case] child_layouts: Vec<LayoutRef>,
        #[case] expected_err: &str,
    ) -> VortexResult<()> {
        let encoded = metadata.encode_to_vec();
        let children = layout_children(child_layouts);
        let read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &read_ctx,
        };
        let result = LayoutPlugin::deserialize(
            &Dict,
            LayoutDeserialization {
                serialized_id: LayoutPlugin::id(&Dict),
                dtype: &DType::Primitive(PType::I32, Nullability::NonNullable),
                row_count: 0,
                metadata: &encoded,
                segment_ids: vec![],
                children: children.as_ref(),
            },
            &build_ctx,
        );
        let err = result.expect_err("invalid dict metadata must be rejected");
        assert!(
            err.to_string().contains(expected_err),
            "expected error containing {expected_err:?}, got: {err}"
        );

        assert_eq!(
            DictLayoutMetadata::new(PType::U32).get_codes_ptype()?,
            PType::U32
        );

        Ok(())
    }
}
