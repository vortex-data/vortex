// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;

use vortex_array::dtype::extension::ExtId;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_session::ArcSwapMap;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_session::registry::Id;

use crate::DynLayout;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutPluginRef;
use crate::LayoutSerialization;
use crate::layouts::chunked::Chunked;
use crate::layouts::dict::Dict;
use crate::layouts::extension::Extension;
use crate::layouts::flat::Flat;
use crate::layouts::foreign::foreign_serialization;
use crate::layouts::indexed::Indexed;
use crate::layouts::list::List;
use crate::layouts::struct_::Struct;
use crate::layouts::variant::Variant;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::Zoned;

/// Registry of layout encodings.
pub type LayoutRegistry = ArcSwapMap<Id, LayoutPluginRef>;

/// Session state for layout encodings and extension layout write policy.
#[derive(Clone, Debug)]
pub struct LayoutSession {
    /// Deserializers keyed by the layout ID found on the wire.
    registry: LayoutRegistry,
    /// Serializers keyed by the in-memory layout ID.
    serializers: LayoutRegistry,
    /// Extension IDs opted into struct storage decomposition for new files.
    decomposed_extensions: ArcSwapMap<ExtId, ()>,
}

impl LayoutSession {
    /// Register a layout plugin as the writer of its in-memory layout and the reader of its
    /// serialized IDs.
    ///
    /// This replaces any serializer with the same in-memory ID and any deserializer registered
    /// under one of [`LayoutPlugin::serialized_ids`].
    pub fn register(&self, layout_ref: impl Into<LayoutPluginRef>) {
        let layout = layout_ref.into();
        self.serializers.insert(layout.id(), layout.clone());
        for serialized_id in layout.serialized_ids() {
            self.registry.insert(serialized_id, layout.clone());
        }
    }

    /// Register layout encodings in the session, replacing any existing encodings with the same IDs.
    pub fn register_many(&self, layouts: impl IntoIterator<Item = LayoutPluginRef>) {
        for layout in layouts {
            self.register(layout);
        }
    }

    /// Returns the layout encoding registry, keyed by the layout ID found on the wire.
    pub fn registry(&self) -> &LayoutRegistry {
        &self.registry
    }

    /// Opts an extension type with struct storage into the experimental extension layout.
    ///
    /// The default file writer uses this policy when the enabled editions include the layout.
    /// Opt in when queries use storage fields, since each storage field is then written like a
    /// field of a plain struct column, with the same zone maps for pruning predicates on it. The
    /// decomposed column has no whole-value zone map, so predicates on the whole extension value
    /// cannot prune zones.
    pub fn decompose_extension(&self, id: ExtId) {
        self.decomposed_extensions.insert(id, ());
    }

    /// Returns the extension IDs selected by [`Self::decompose_extension`].
    pub fn decomposed_extensions(&self) -> Vec<ExtId> {
        self.decomposed_extensions
            .read(|extensions| extensions.keys().copied().collect())
    }

    fn serializer(&self, id: &LayoutId) -> Option<LayoutPluginRef> {
        self.serializers.get(id)
    }
}

impl Default for LayoutSession {
    fn default() -> Self {
        let this = Self {
            registry: LayoutRegistry::default(),
            serializers: LayoutRegistry::default(),
            decomposed_extensions: ArcSwapMap::default(),
        };

        // Register the built-in layout encodings.
        this.register(&Chunked as &dyn LayoutPlugin);
        this.register(&Flat as &dyn LayoutPlugin);
        this.register(&Struct as &dyn LayoutPlugin);
        this.register(&Variant as &dyn LayoutPlugin);
        this.register(&Zoned as &dyn LayoutPlugin);
        this.register(&LegacyStats as &dyn LayoutPlugin);
        this.register(&Dict as &dyn LayoutPlugin);
        this.register(&Extension as &dyn LayoutPlugin);
        this.register(&List as &dyn LayoutPlugin);
        this.register(&Indexed as &dyn LayoutPlugin);
        this
    }
}

impl SessionVar for LayoutSession {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing layout session data.
pub trait LayoutSessionExt: SessionExt {
    /// Returns the layout encoding registry.
    fn layouts(&self) -> SessionGuard<'_, LayoutSession> {
        self.get::<LayoutSession>()
    }

    /// Serialize `layout` with the encoding registered for its in-memory ID.
    ///
    /// A foreign layout is written back as the node it was read from, even if an encoding is now
    /// registered for its ID. Any other layout without a registered encoding is an error.
    fn layout_serialize(&self, layout: &dyn DynLayout) -> VortexResult<LayoutSerialization> {
        if let Some(serialization) = foreign_serialization(layout) {
            return Ok(serialization);
        }
        let Some(encoding) = self.layouts().serializer(&layout.encoding_id()) else {
            vortex_bail!(
                "no layout plugin is registered to serialize {}",
                layout.encoding_id()
            );
        };
        let serialization = encoding.serialize(layout, &self.session())?;
        vortex_ensure!(
            encoding
                .serialized_ids()
                .contains(&serialization.serialized_id),
            "layout serializer {} produced undeclared serialized ID {}",
            layout.encoding_id(),
            serialization.serialized_id,
        );
        Ok(serialization)
    }
}
impl<S: SessionExt> LayoutSessionExt for S {}
