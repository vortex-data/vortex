// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::sync::Arc;

use vortex_session::ArcSwapMap;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_session::registry::Id;

use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::ScalarFnPluginRef;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::compare::Compare;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::get_item::GetItem;
use crate::scalar_fn::builtin::is_not_null::IsNotNull;
use crate::scalar_fn::builtin::literal::Literal;
use crate::scalar_fn::builtin::mask::Mask;
use crate::scalar_fn::builtin::not::Not;
use crate::scalar_fn::builtin::numeric::Numeric;
use crate::scalar_fn::builtin::pack::Pack;

/// Registry of scalar function vtables.
pub type ScalarFnRegistry = ArcSwapMap<Id, ScalarFnPluginRef>;

/// Session state for scalar function vtables and rewrite rules.
#[derive(Clone, Debug)]
pub struct ScalarFnSession {
    registry: ScalarFnRegistry,
}

impl ScalarFnSession {
    pub fn registry(&self) -> &ScalarFnRegistry {
        &self.registry
    }

    /// Register a scalar function vtable in the session, replacing any existing vtable with the same ID.
    pub fn register<V: ScalarFnVTable>(&self, vtable: V) {
        self.registry
            .insert(vtable.id(), Arc::new(vtable) as ScalarFnPluginRef);
    }
}

impl Default for ScalarFnSession {
    fn default() -> Self {
        let this = Self {
            registry: ScalarFnRegistry::default(),
        };

        // Register the functions vortex-array is built on. `vortex_functions::initialize` registers
        // the rest.
        this.register(Boolean);
        this.register(Cast);
        this.register(Compare);
        this.register(FillNull);
        this.register(GetItem);
        this.register(IsNotNull);
        this.register(Literal);
        this.register(Mask);
        this.register(Not);
        this.register(Numeric);
        this.register(Pack);

        this
    }
}

impl SessionVar for ScalarFnSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing scalar function session data.
pub trait ScalarFnSessionExt: SessionExt {
    /// Returns the scalar function vtable registry.
    fn scalar_fns(&self) -> SessionGuard<'_, ScalarFnSession> {
        self.get::<ScalarFnSession>()
    }

    /// Registers a scalar function in both the vtable registry and kernel support map.
    ///
    /// Prefer this over calling [`ScalarFnSession::register`] and
    /// [`ArrayKernels::register_scalar_fn_supports`] separately.
    ///
    /// [`ArrayKernels::register_scalar_fn_supports`]: crate::optimizer::kernels::ArrayKernels::register_scalar_fn_supports
    fn register_scalar_fn<V: ScalarFnVTable>(&self, vtable: V) {
        self.scalar_fns().register(vtable.clone());
        self.kernels().register_scalar_fn_supports(vtable);
    }
}
impl<S: SessionExt> ScalarFnSessionExt for S {}

#[cfg(test)]
mod tests {
    use vortex_session::VortexSession;

    use super::ScalarFnRegistry;
    use super::ScalarFnSession;
    use super::ScalarFnSessionExt;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::EmptyOptions;
    use crate::scalar_fn::ScalarFnVTable;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::not::Not;

    #[test]
    fn test_register_scalar_fn_registers_vtable_and_supports() {
        let session = VortexSession::empty()
            .with_some(ScalarFnSession {
                registry: ScalarFnRegistry::default(),
            })
            .with_some(KernelSession::empty());

        let bool_dtype = DType::Bool(Nullability::NonNullable);
        assert!(session.scalar_fns().registry().get(&Not.id()).is_none());
        assert!(
            !session
                .kernels()
                .supports(&Not.bind(EmptyOptions), std::slice::from_ref(&bool_dtype))
        );

        session.register_scalar_fn(Not);

        assert!(session.scalar_fns().registry().get(&Not.id()).is_some());
        assert!(
            session
                .kernels()
                .supports(&Not.bind(EmptyOptions), &[bool_dtype])
        );
    }
}
