// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A Variant layout stores two row-aligned children: core Variant storage and shredded values.
//!
//! The struct writer splits a shredded struct into a column per field. When a chunk's shredded
//! values are complete, a typed extraction can read the selected column directly. The writer
//! carries the Variant's SQL nulls on a complete shredded child so the extraction preserves them.
//!
//! **Note**: this is an unstable and experimental format that is expected to change. Using it may
//! lead to unreadable files in the future.

mod sample;
pub mod stats;
#[cfg(test)]
mod tests;
pub mod writer;

use std::any::Any;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use prost::Message;
pub use stats::VariantShreddedStats;
use stats::VariantShreddedStatsMetadata;
pub use stats::layout_has_variant_shredded_stats;
pub use stats::resolve_variant_field_stats;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::proto::dtype as pb;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::get_item;
use vortex_expr::root;
use vortex_functions::variant_pack::VariantPack;
use vortex_functions::variant_pack::VariantPackOptions;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
pub use writer::VariantStrategy;

use crate::DynLayout;
use crate::Layout;
use crate::LayoutBuildContext;
use crate::LayoutChildType;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutPlugin;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layouts::columnar::ColumnarReader;
use crate::layouts::columnar::Columns;
use crate::layouts::columnar::validate_child_rows;
use crate::layouts::struct_::Struct;
use crate::plan::physical::EvalPlan;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentSource;

/// Name of the field of the stored struct that holds the core storage.
pub(crate) const CORE: &str = "core";

/// Name of the field of the stored struct that holds the shredded child.
pub(crate) const SHREDDED: &str = "shredded";

fn storage_dtype(dtype: &DType, shredded: DType) -> DType {
    DType::struct_(
        [(CORE, dtype.clone()), (SHREDDED, shredded)],
        Nullability::NonNullable,
    )
}

/// Column schema and completeness for a shredded Variant chunk.
#[derive(Clone, Debug)]
pub struct VariantData {
    /// The dtype of the stored struct.
    storage_dtype: DType,
    metadata: VariantLayoutMetadata,
    shredded_stats: Option<VariantShreddedStats>,
}

impl Display for VariantData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "complete={}, storage={}",
            self.metadata.complete, self.storage_dtype
        )
    }
}

impl VariantData {
    /// Stores a Variant of `dtype`, shredded as `shredded`, with optional column statistics over
    /// `shredded` (only permitted when `complete == true`).
    ///
    /// # Errors
    ///
    /// Returns an error if `dtype` is not a Variant or if `shredded_stats` is set while
    /// `!complete`.
    fn try_new(
        dtype: &DType,
        shredded: DType,
        complete: bool,
        shredded_stats: Option<VariantShreddedStats>,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            dtype.is_variant(),
            "Variant layout requires a Variant dtype, found {dtype}"
        );
        vortex_ensure!(
            shredded_stats.is_none() || complete,
            "shredded_stats requires a complete Variant layout"
        );
        let stats_meta = shredded_stats
            .as_ref()
            .map(VariantShreddedStats::to_metadata)
            .transpose()?;
        let metadata = VariantLayoutMetadata {
            shredded_dtype: pb::DType::try_from(&shredded)?.encode_to_vec(),
            complete,
            shredded_is_masked: complete && dtype.is_nullable() && shredded.is_nullable(),
            shredded_stats: stats_meta,
        };
        Ok(Self {
            storage_dtype: storage_dtype(dtype, shredded),
            metadata,
            shredded_stats,
        })
    }

    fn deserialize(
        dtype: &DType,
        metadata: &VariantLayoutMetadata,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let shredded = pb::DType::decode(metadata.shredded_dtype.as_slice())
            .map_err(|e| vortex_err!("invalid shredded dtype in Variant layout: {e}"))?;
        let shredded = DType::from_proto(&shredded, session)?;
        vortex_ensure!(
            !metadata.shredded_is_masked
                || (metadata.complete && dtype.is_nullable() && shredded.is_nullable()),
            "shredded_is_masked requires a complete nullable Variant layout with a nullable shredded child"
        );
        vortex_ensure!(
            metadata.shredded_stats.is_none() || metadata.complete,
            "shredded_stats requires a complete Variant layout"
        );
        let shredded_stats = metadata
            .shredded_stats
            .as_ref()
            .map(|meta| VariantShreddedStats::from_metadata(meta, &shredded, session))
            .transpose()?;
        Ok(Self {
            storage_dtype: storage_dtype(dtype, shredded),
            metadata: metadata.clone(),
            shredded_stats,
        })
    }

    /// The Variant, as an expression over the stored struct.
    fn projection(&self) -> VortexResult<BoundExpression> {
        let mut options = VariantPackOptions::new(self.metadata.complete);
        if self.metadata.shredded_is_masked {
            options = options.with_masked_shredded();
        }
        VariantPack
            .new_expr(
                options,
                [get_item(CORE, root()), get_item(SHREDDED, root())],
            )
            .bind(&self.storage_dtype)
    }
}

/// Serialized metadata of `vortex.variant`. Its two required children are core, then shredded.
#[derive(Clone, prost::Message)]
pub struct VariantLayoutMetadata {
    /// The dtype of the shredded child, as a serialized `vortex.dtype.DType`.
    #[prost(bytes, tag = "1")]
    shredded_dtype: Vec<u8>,
    /// Whether the shredded child holds every value it could hold.
    #[prost(bool, tag = "2")]
    complete: bool,
    /// Whether every SQL-null core row is also null in the shredded child.
    #[prost(bool, tag = "3")]
    shredded_is_masked: bool,
    /// Optional logical column statistics over `shredded_dtype` (only present when `complete`).
    #[prost(message, optional, tag = "4")]
    shredded_stats: Option<VariantShreddedStatsMetadata>,
}

/// Layout vtable for a shredded Variant.
#[derive(Clone, Debug)]
pub struct Variant;

/// A Variant reconstructed from its core and shredded columns.
pub type VariantLayout = Layout<Variant>;

impl VTable for Variant {
    type LayoutData = VariantData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.variant");
        *ID
    }

    fn nslots(layout: &VariantLayout) -> usize {
        layout.columns().nslots()
    }

    fn slot_to_child(layout: &VariantLayout, slot: usize) -> Option<usize> {
        layout.columns().slot_to_child(slot)
    }

    fn child_dtype(layout: &VariantLayout, slot: usize) -> VortexResult<DType> {
        layout.columns().child_dtype(slot)
    }

    fn child_type(layout: &VariantLayout, slot: usize) -> LayoutChildType {
        layout.columns().child_type(slot)
    }

    fn new_reader(
        layout: &VariantLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(ColumnarReader::try_new(
            layout,
            &layout.data().storage_dtype,
            Some(layout.data().projection()?),
            name,
            segment_source,
            session,
            ctx,
        )?))
    }

    fn new_plan(layout: &VariantLayout) -> VortexResult<PlanRef> {
        let columns = layout.columns().pack_plan(&layout.to_layout());
        Ok(EvalPlan::try_new(layout.data().projection()?, columns)?.into_plan())
    }
}

impl VariantLayout {
    /// Reuse the two child layouts produced by the ordinary struct writer.
    #[cfg(test)]
    fn from_storage(
        dtype: DType,
        shredded: DType,
        storage: &LayoutRef,
        complete: bool,
    ) -> VortexResult<Self> {
        Self::from_storage_with_stats(dtype, shredded, storage, complete, None)
    }

    /// Reuse the two child layouts produced by the ordinary struct writer, attaching optional
    /// logical column statistics over `shredded`.
    fn from_storage_with_stats(
        dtype: DType,
        shredded: DType,
        storage: &LayoutRef,
        complete: bool,
        shredded_stats: Option<VariantShreddedStats>,
    ) -> VortexResult<Self> {
        let data = VariantData::try_new(&dtype, shredded, complete, shredded_stats)?;
        let storage = storage
            .as_opt::<Struct>()
            .ok_or_else(|| vortex_err!("Variant storage writer must produce a struct layout"))?;
        vortex_ensure_eq!(
            storage.dtype(),
            &data.storage_dtype,
            "Variant storage columns have unexpected names or dtypes"
        );
        Ok(LayoutParts::new(
            Variant,
            dtype,
            storage.row_count(),
            Vec::new(),
            Arc::clone(storage.children()),
            data,
        )
        .into_typed())
    }

    /// Whether the shredded child holds every value without any residuals in `core`.
    pub fn is_complete(&self) -> bool {
        self.data().metadata.complete
    }

    /// The dtype of the shredded child column.
    pub fn shredded_dtype(&self) -> DType {
        self.data()
            .storage_dtype
            .as_struct_fields()
            .field_by_index(1)
            .vortex_expect("Variant storage dtype has shredded field at index 1")
    }

    /// Logical column statistics for the shredded fields, when present (only for complete runs).
    pub fn shredded_stats(&self) -> Option<&VariantShreddedStats> {
        self.data().shredded_stats.as_ref()
    }

    fn columns(&self) -> Columns<'_> {
        Columns::of(&self.data().storage_dtype)
    }
}

impl LayoutPlugin for Variant {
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
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: layout.data().metadata.encode_to_vec(),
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
        vortex_ensure!(
            parts.dtype.is_variant(),
            "Variant layout requires a Variant dtype, found {}",
            parts.dtype
        );
        vortex_ensure!(
            parts.children.nchildren() >= 2,
            "Variant layout needs core and shredded children"
        );
        validate_child_rows(&parts, 2)?;
        let metadata = VariantLayoutMetadata::decode(parts.metadata)
            .map_err(|e| vortex_err!("invalid Variant layout metadata: {e}"))?;
        let data = VariantData::deserialize(parts.dtype, &metadata, ctx.session)?;
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        false
    }
}
