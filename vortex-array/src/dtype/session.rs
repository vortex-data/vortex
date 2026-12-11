// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Module for managing extension dtypes in a Vortex session.

use std::any::Any;
use std::sync::Arc;

use vortex_session::ArcSwapMap;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_session::registry::Id;

use crate::dtype::extension::ExtPlugin;
use crate::dtype::extension::ExtPluginRef;

/// Registry for extension dtypes.
pub type ExtDTypeRegistry = ArcSwapMap<Id, ExtPluginRef>;

/// Session for managing extension dtypes.
#[derive(Clone, Debug, Default)]
pub struct DTypeSession {
    registry: ExtDTypeRegistry,
}

impl SessionVar for DTypeSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl DTypeSession {
    /// Register an extension DType plugin with the Vortex session.
    pub fn register<P: ExtPlugin>(&self, plugin: P) {
        self.registry
            .insert(plugin.id(), Arc::new(plugin) as ExtPluginRef);
    }

    /// Return the registry of extension dtypes.
    pub fn registry(&self) -> &ExtDTypeRegistry {
        &self.registry
    }
}

/// Extension trait for accessing the DType session.
pub trait DTypeSessionExt: SessionExt {
    /// Get the DType session.
    fn dtypes(&self) -> SessionGuard<'_, DTypeSession>;
}

impl<S: SessionExt> DTypeSessionExt for S {
    fn dtypes(&self) -> SessionGuard<'_, DTypeSession> {
        self.get::<DTypeSession>()
    }
}
