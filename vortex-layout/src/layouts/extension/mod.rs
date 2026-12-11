// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A layout that wraps a storage layout in an extension [`DType`].
//!
//! [`ExtensionLayout`] preserves the logical extension dtype around a single storage child. This
//! lets [`ext_storage`](vortex_functions::expr::ext_storage) use the child layout's projection
//! and pruning while whole-value reads reconstruct the extension from the storage.
//!
//! The default file writer uses this experimental format for opted-in struct-backed types in the
//! unstable edition. The wire format can change under the same layout ID.

mod reader;
#[cfg(test)]
mod tests;
pub mod writer;

use std::any::Any;
use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_functions::expr::bound_ext_pack;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
pub use writer::ExtensionStrategy;

use crate::DynLayout;
use crate::EmptyLayoutData;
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
use crate::children::OwnedLayoutChildren;
use crate::plan::physical::EvalPlan;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentSource;

const STORAGE_SLOT: usize = 0;

/// Vtable for the experimental `vortex.extension` layout.
#[derive(Clone, Debug)]
pub struct Extension;

/// An extension-typed layout with one child of its declared storage dtype.
pub type ExtensionLayout = Layout<Extension>;

impl ExtensionLayout {
    /// Wraps a storage layout, retaining its row count and exposing the extension dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the child does not have the extension's declared storage dtype and
    /// nullability.
    pub fn try_new(ext_dtype: ExtDTypeRef, storage: LayoutRef) -> VortexResult<Self> {
        vortex_ensure_eq!(
            storage.dtype(),
            ext_dtype.storage_dtype(),
            "extension layout storage dtype must match extension storage dtype"
        );

        Ok(LayoutParts::new(
            Extension,
            DType::Extension(ext_dtype),
            storage.row_count(),
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![storage]),
            EmptyLayoutData,
        )
        .into_typed())
    }

    /// Returns the extension dtype retained by the layout.
    pub fn ext_dtype(&self) -> &ExtDTypeRef {
        self.dtype()
            .as_extension_opt()
            .vortex_expect("extension dtype is validated when building the extension layout")
    }

    /// Returns the storage child, which has the same row range as this layout.
    ///
    /// # Errors
    ///
    /// Returns an error if the storage child cannot be loaded.
    pub fn storage(&self) -> VortexResult<LayoutRef> {
        self.slot(STORAGE_SLOT)?
            .ok_or_else(|| vortex_err!("extension layout requires a storage child"))
    }
}

impl VTable for Extension {
    type LayoutData = EmptyLayoutData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.extension");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, slot: usize) -> VortexResult<DType> {
        vortex_ensure_eq!(
            slot,
            STORAGE_SLOT,
            "extension layout has only slot {STORAGE_SLOT}"
        );

        Ok(layout.ext_dtype().storage_dtype().clone())
    }

    fn child_type(_layout: &Layout<Self>, slot: usize) -> LayoutChildType {
        match slot {
            STORAGE_SLOT => LayoutChildType::Transparent("storage".into()),
            _ => vortex_panic!("extension layout has only slot {STORAGE_SLOT}, got {slot}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(reader::ExtensionReader::try_new(
            layout.clone(),
            name,
            segment_source,
            session,
            ctx,
        )?))
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        let storage = layout.storage()?.new_plan()?;
        let ext_dtype = layout.ext_dtype().clone();
        let storage_root = BoundExpression::new_root(ext_dtype.storage_dtype().clone());
        let pack = bound_ext_pack(ext_dtype, storage_root);

        Ok(EvalPlan::try_new(pack, storage)?.into_plan())
    }
}

impl LayoutPlugin for Extension {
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
        let Some(_layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };

        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: Vec::new(),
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
        vortex_ensure!(
            parts.metadata.is_empty(),
            "{} layout has no metadata, got {} bytes",
            LayoutPlugin::id(self),
            parts.metadata.len()
        );
        vortex_ensure!(
            parts.dtype.is_extension(),
            "extension layout requires an extension dtype, got {}",
            parts.dtype
        );
        vortex_ensure_eq!(
            parts.segment_ids.len(),
            0,
            "extension layout must have no direct segments"
        );
        vortex_ensure_eq!(
            parts.children.nchildren(),
            1,
            "extension layout must have exactly one storage child"
        );
        vortex_ensure_eq!(
            parts.children.child_row_count(STORAGE_SLOT),
            parts.row_count,
            "extension layout storage row count must match the parent"
        );

        Ok(parts.into_layout(self, EmptyLayoutData))
    }

    fn is_indivisible(&self) -> bool {
        false
    }
}
