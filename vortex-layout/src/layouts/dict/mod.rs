// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod reader;
pub mod writer;

use std::sync::Arc;

use reader::DictReader;
use vortex_array::ProstMetadata;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutDeserializeArgs;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::plan::physical::LazyPlanRef;
use crate::plan::physical::PlanRef;
use crate::plan::physical::PlanSlots;
use crate::plan::physical::SharePlan;
use crate::plan::physical::TakePlan;
use crate::segments::SegmentSource;

/// Dictionary layout vtable.
#[derive(Clone, Debug)]
pub struct Dict;

/// Backwards-compatible name for the dictionary layout plugin.
pub use Dict as DictLayoutEncoding;

/// Dictionary-layout-specific data.
#[derive(Clone, Debug)]
pub struct DictData {
    codes_dtype: DType,
    all_values_referenced: bool,
}

/// A dictionary values child paired with a codes child.
pub type DictLayout = Layout<Dict>;

impl VTable for Dict {
    type LayoutData = DictData;
    type Metadata = ProstMetadata<DictLayoutMetadata>;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.dict");
        *ID
    }

    fn metadata(layout: &Layout<Self>) -> Self::Metadata {
        let mut metadata = DictLayoutMetadata::new(
            PType::try_from(&layout.codes_dtype).vortex_expect("codes ptype"),
        );
        metadata.is_nullable_codes = Some(layout.codes_dtype.is_nullable());
        metadata.all_values_referenced = Some(layout.all_values_referenced);
        ProstMetadata(metadata)
    }

    fn deserialize(
        &self,
        args: &LayoutDeserializeArgs<'_>,
        metadata: &DictLayoutMetadata,
    ) -> VortexResult<Self::LayoutData> {
        let codes_ptype = metadata.get_codes_ptype()?;
        vortex_ensure!(
            codes_ptype.is_int(),
            "DictLayout codes must be integers, got {codes_ptype}"
        );
        vortex_ensure_eq!(
            args.children.nchildren(),
            2,
            "DictLayout expects exactly 2 children"
        );
        let codes_nullable = metadata
            .is_nullable_codes
            .map(Nullability::from)
            .unwrap_or_else(|| args.dtype.nullability());
        vortex_ensure!(
            !codes_nullable.is_nullable() || args.dtype.is_nullable(),
            "DictLayout cannot have nullable codes when dtype is non-nullable"
        );
        let codes_dtype = DType::Primitive(codes_ptype, codes_nullable);
        args.children.child(0, args.dtype)?;
        let values_row_count = args.children.child_row_count(0);
        vortex_ensure!(
            values_row_count <= codes_ptype.max_value_as_u64().saturating_add(1),
            "DictLayout has {values_row_count} values, more than {codes_ptype} codes can address"
        );
        let codes = args.children.child(1, &codes_dtype)?;
        vortex_ensure_eq!(
            codes.row_count(),
            args.row_count,
            "Dictionary codes row count does not match parent"
        );
        Ok(DictData {
            codes_dtype,
            all_values_referenced: metadata.all_values_referenced.unwrap_or(false),
        })
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            1 => Ok(layout.codes_dtype.clone()),
            _ => vortex_bail!("Dict child index out of bounds: {idx}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Auxiliary("values".into()),
            1 => LayoutChildType::Transparent("codes".into()),
            _ => vortex_panic!("Dict child index out of bounds: {idx}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(DictReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )?))
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        // Dict serialization stores values before codes; the plan order is deliberately codes,
        // values because that is the optimizer-facing logical shape.
        let raw = layout.to_layout();
        let codes = {
            let layout = Arc::clone(&raw);
            LazyPlanRef::lazy(move || {
                layout
                    .slot(1)?
                    .ok_or_else(|| vortex_err!("Dict layout codes slot is absent"))?
                    .new_plan()
            })
        };
        let values = {
            let layout = Arc::clone(&raw);
            LazyPlanRef::lazy(move || {
                let child = layout
                    .slot(0)?
                    .ok_or_else(|| vortex_err!("Dict layout values slot is absent"))?
                    .new_plan()?;
                // The values sit under a share, so the filter evaluating a predicate over them and
                // the projection taking from them decode them once between them. Struct values stay
                // bare: field selections must push through their pack to avoid reading unused
                // fields.
                Ok(if !child.dtype().is_struct() {
                    SharePlan::new(child).into_plan()
                } else {
                    child
                })
            })
        };
        // SAFETY: Dict layout construction validates its values and codes slots. The plan reorders
        // those slots to [codes, values], with non-struct values under a share that keeps their
        // dtype and row count, preserving the derived output dtype and row domain.
        let plan = unsafe {
            TakePlan::from_slots_unchecked(
                layout.dtype().clone(),
                layout.row_count(),
                PlanSlots::from_iter([Some(codes), Some(values)]),
            )
        };
        Ok(plan.into_plan())
    }
}

impl Layout<Dict> {
    pub(crate) fn new(values: LayoutRef, codes: LayoutRef) -> Self {
        Self::new_with_all_values_referenced(values, codes, false)
    }

    fn new_with_all_values_referenced(
        values: LayoutRef,
        codes: LayoutRef,
        all_values_referenced: bool,
    ) -> Self {
        let dtype = values.dtype().clone();
        let row_count = codes.row_count();
        let codes_dtype = codes.dtype().clone();
        LayoutParts::new(
            Dict,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![values, codes]),
            DictData {
                codes_dtype,
                all_values_referenced,
            },
        )
        .into_typed()
    }

    /// Returns whether every dictionary value is known to be referenced.
    pub fn has_all_values_referenced(&self) -> bool {
        self.all_values_referenced
    }
}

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
