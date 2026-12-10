// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session registries for array readers and writers.
//!
//! Writers are keyed by in-memory encoding IDs, while readers are keyed by wire IDs. Keeping the
//! registries separate lets a writer reuse another encoding's wire form without replacing its
//! reader.

use std::any::Any;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_session::ArcSwapMap;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_session::VortexSession;
use vortex_session::registry::Id;

use crate::ArrayRef;
use crate::array::ArrayId;
use crate::array::ArrayPlugin;
use crate::array::ArrayPluginRef;
use crate::array::ArraySerialization;
use crate::array::VTable;
use crate::arrays::Bool;
use crate::arrays::Chunked;
use crate::arrays::Constant;
use crate::arrays::Decimal;
use crate::arrays::Dict;
use crate::arrays::Extension;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeList;
use crate::arrays::List;
use crate::arrays::ListView;
use crate::arrays::Map;
use crate::arrays::Masked;
use crate::arrays::Null;
use crate::arrays::Primitive;
use crate::arrays::RunEnd;
use crate::arrays::Struct;
use crate::arrays::Union;
use crate::arrays::VarBin;
use crate::arrays::VarBinView;
use crate::arrays::Variant;
use crate::arrays::widen::WidenPlugin;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::session::ScalarFnSessionExt;

/// Registry of array encodings.
pub type ArrayRegistry = ArcSwapMap<Id, ArrayPluginRef>;

#[derive(Clone, Debug)]
pub struct ArraySession {
    /// Deserializers keyed by the array ID found on the wire.
    registry: ArrayRegistry,
    /// Serializers keyed by the in-memory array encoding ID.
    serializers: ArrayRegistry,
}

impl ArraySession {
    pub fn empty() -> ArraySession {
        Self {
            registry: ArrayRegistry::default(),
            serializers: ArrayRegistry::default(),
        }
    }

    pub fn registry(&self) -> &ArrayRegistry {
        &self.registry
    }

    /// Register an in-memory array writer and its declared wire readers.
    ///
    /// This replaces any serializer with the same in-memory ID and any deserializer registered
    /// under one of [`ArrayPlugin::read_ids`].
    pub fn register<P: ArrayPlugin>(&self, plugin: P) {
        let plugin = Arc::new(plugin) as ArrayPluginRef;
        self.serializers.insert(plugin.id(), Arc::clone(&plugin));
        for serialized_id in plugin.read_ids() {
            self.registry.insert(serialized_id, Arc::clone(&plugin));
        }
    }

    /// Probe `array`'s wire ID if a serializer is registered, returning `Ok(None)` when no
    /// serializer is registered or when the plugin cannot serialize `array`.
    pub(crate) fn serialized_id_if_registered(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        let Some(plugin) = self.serializer(&array.encoding_id()) else {
            return Ok(None);
        };

        probe_plugin_serialized_id(&plugin, array, session)
    }

    fn serializer(&self, id: &ArrayId) -> Option<ArrayPluginRef> {
        self.serializers.get(id)
    }
}

impl Default for ArraySession {
    fn default() -> Self {
        let this = ArraySession {
            registry: ArrayRegistry::default(),
            serializers: ArrayRegistry::default(),
        };

        // Register the canonical encodings.
        this.register(Null);
        this.register(Bool);
        this.register(Primitive);
        this.register(Decimal);
        this.register(VarBinView);
        this.register(FixedSizeBinary);
        this.register(ListView);
        this.register(Map);
        this.register(FixedSizeList);
        this.register(Struct);
        this.register(Union);
        this.register(Variant);
        this.register(Extension);

        // Register the utility encodings.
        this.register(Chunked);
        this.register(Constant);
        this.register(Dict);
        this.register(List);
        this.register(Masked);
        this.register(RunEnd);
        this.register(VarBin);
        this.register(WidenPlugin);

        this
    }
}

impl SessionVar for ArraySession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Session data for Vortex arrays.
pub trait ArraySessionExt: SessionExt {
    /// Returns the array encoding registry.
    fn arrays(&self) -> SessionGuard<'_, ArraySession> {
        self.get::<ArraySession>()
    }

    /// Resolve the wire ID that [`Self::array_serialize`] would choose for `array`.
    ///
    /// Returns `Ok(None)` when the registered plugin cannot serialize `array`, and returns an
    /// error when no serializer is registered for `array.encoding_id()`.
    fn array_serialized_id(&self, array: &ArrayRef) -> VortexResult<Option<ArrayId>> {
        let Some(plugin) = self.arrays().serializer(&array.encoding_id()) else {
            vortex_bail!(
                "Array {} is not registered for serialization",
                array.encoding_id()
            );
        };

        probe_plugin_serialized_id(&plugin, array, &self.session())
    }

    /// Serialize an array using a plugin from the registry.
    fn array_serialize(&self, array: &ArrayRef) -> VortexResult<Option<ArraySerialization>> {
        self.array_serialize_with_context(array, &crate::ArrayContext::empty())
    }

    /// Serialize an array using a plugin from the registry with access to `ctx`.
    fn array_serialize_with_context(
        &self,
        array: &ArrayRef,
        ctx: &crate::ArrayContext,
    ) -> VortexResult<Option<ArraySerialization>> {
        let Some(plugin) = self.arrays().serializer(&array.encoding_id()) else {
            vortex_bail!(
                "Array {} is not registered for serialization",
                array.encoding_id()
            );
        };

        let Some(serialization) = plugin.serialize_with_context(array, ctx, &self.session())?
        else {
            return Ok(None);
        };
        vortex_ensure!(
            plugin.write_ids().contains(&serialization.serialized_id),
            "array serializer {} produced undeclared serialized ID {}",
            array.encoding_id(),
            serialization.serialized_id,
        );
        Ok(Some(serialization))
    }
}

impl<S: SessionExt> ArraySessionExt for S {}

fn probe_plugin_serialized_id(
    plugin: &ArrayPluginRef,
    array: &ArrayRef,
    session: &VortexSession,
) -> VortexResult<Option<ArrayId>> {
    let Some(serialized_id) = plugin.serialized_id(array, session)? else {
        return Ok(None);
    };

    vortex_ensure!(
        plugin.write_ids().contains(&serialized_id),
        "array serializer {} produced undeclared serialized ID {}",
        array.encoding_id(),
        serialized_id,
    );

    Ok(Some(serialized_id))
}

/// Registers an array encoding or scalar function with every session registry it needs, so a
/// session can both deserialize it and execute it.
pub trait SessionRegisterExt: SessionExt {
    /// Register an array encoding: `plugin` reads and writes its arrays, in
    /// [`arrays`](ArraySessionExt::arrays), and `vtable`'s `execute` runs them, in
    /// [`kernels`](ArrayKernelsExt::kernels).
    ///
    /// An encoding's vtable is usually its own plugin, so most callers pass it twice:
    /// `session.register_array(Zstd, Zstd)`. A separate plugin, such as one that reads older
    /// serialized ids, serializes the arrays of `vtable` under the same id.
    fn register_array<P: ArrayPlugin, V: VTable>(&self, plugin: P, vtable: V) {
        debug_assert_eq!(
            plugin.id(),
            vtable.id(),
            "the plugin must serialize the arrays of the vtable"
        );
        self.arrays().register(plugin);
        self.kernels().register_execute(vtable);
    }

    /// Register a scalar function: its vtable for lookup by id, in
    /// [`scalar_fns`](ScalarFnSessionExt::scalar_fns), and its execution and its own `supports`,
    /// in [`kernels`](ArrayKernelsExt::kernels).
    fn register_scalar_fn<F: ScalarFnVTable>(&self, scalar_fn: F) {
        self.scalar_fns().register(scalar_fn.clone());
        self.kernels().register_scalar_fn(scalar_fn);
    }
}

impl<S: SessionExt> SessionRegisterExt for S {}

#[cfg(test)]
mod tests;
