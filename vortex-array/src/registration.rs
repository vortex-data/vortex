// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Register an encoding or a scalar function in every session registry it belongs in.
//!
//! An encoding's serde plugin lives in the [`ArraySession`](crate::session::ArraySession), its
//! rules, kernels and their support declarations in the
//! [`KernelSession`](crate::optimizer::kernels::KernelSession), and its aggregate kernels in the
//! [`AggregateFnSession`](crate::aggregate_fn::session::AggregateFnSession).
//! [`RegisterExt::encoding`] returns a handle that registers each of them as it is called, with
//! the child encoding implied and parents given by their vtables:
//!
//! ```ignore
//! session
//!     .encoding(BitPacked)
//!     .plugin(BitPackedPlugin)
//!     .execute_parent(Cast, CastExecuteAdaptor(BitPacked))
//!     .reduce_parent(Slice, const { &SliceReduceAdaptor(BitPacked) })
//!     .aggregate(IsConstant, &BitPackedIsConstantKernel);
//! session.register_scalar_fn(Cast);
//! ```
//!
//! A crate can add kernels to an encoding it does not own the same way, leaving out the plugin.

use vortex_session::SessionExt;
use vortex_session::VortexSession;

use crate::ArrayPlugin;
use crate::aggregate_fn::AggregateFnVTable;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::array::VTable;
use crate::kernel::ExecuteParentKernel;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::kernels::ReduceParent;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::session::ScalarFnSessionExt;
use crate::session::ArraySessionExt;

/// Registers encodings and scalar functions in a session.
pub trait RegisterExt: SessionExt {
    /// Returns a handle that registers what the encoding `vtable` provides, as each of its
    /// methods is called.
    fn encoding<V: VTable>(&self, vtable: V) -> EncodingRegistration<V> {
        EncodingRegistration {
            session: self.session(),
            vtable,
        }
    }

    /// Registers `scalar_fn` and its own [`ScalarFnVTable::supports`].
    fn register_scalar_fn<F: ScalarFnVTable>(&self, scalar_fn: F) {
        let session = self.session();
        session.scalar_fns().register(scalar_fn.clone());
        session.kernels().register_scalar_fn_supports(scalar_fn);
    }
}

impl<S: SessionExt> RegisterExt for S {}

/// Registers what the encoding `V` provides: see [`RegisterExt::encoding`].
pub struct EncodingRegistration<V: VTable> {
    session: VortexSession,
    vtable: V,
}

impl<V: VTable> EncodingRegistration<V> {
    /// Registers the serde plugin that reads and writes this encoding.
    pub fn plugin<P: ArrayPlugin>(&self, plugin: P) -> &Self {
        self.session.arrays().register(plugin);
        self
    }

    /// Registers `kernel` to execute `parent` when it holds a child of this encoding, with the
    /// kernel's support declaration. `parent` is a scalar function, such as `Cast`, or a parent
    /// encoding, such as `Filter`.
    pub fn execute_parent<P, Kind, K>(&self, parent: P, kernel: K) -> &Self
    where
        P: ReduceParent<Kind>,
        K: ExecuteParentKernel<V>,
    {
        self.session.kernels().register_execute_parent_kernel(
            parent.parent_id(),
            self.vtable.clone(),
            kernel,
        );
        self
    }

    /// Registers `rule` to rewrite `parent` when it holds a child of this encoding.
    pub fn reduce_parent<P, Kind, R>(&self, parent: P, rule: &'static R) -> &Self
    where
        P: ReduceParent<Kind>,
        R: ArrayParentReduceRule<V>,
    {
        self.session
            .kernels()
            .register_reduce_parent_rule(parent, self.vtable.clone(), rule);
        self
    }

    /// Registers `kernel` to compute the aggregate `aggregate` over arrays of this encoding.
    pub fn aggregate<A: AggregateFnVTable>(
        &self,
        aggregate: A,
        kernel: &'static dyn DynAggregateKernel,
    ) -> &Self {
        self.session.aggregate_fns().register_aggregate_kernel(
            self.vtable.id(),
            Some(aggregate.id()),
            kernel,
        );
        self
    }
}

#[cfg(test)]
mod tests {
    use vortex_session::VortexSession;

    use super::RegisterExt;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::PType;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::cast::Cast;

    /// Registering a function registers its own `supports` with the session's support map.
    #[test]
    fn registering_a_function_registers_its_supports() {
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let i32 = DType::Primitive(PType::I32, NonNullable);
        let identity = || {
            session
                .kernels()
                .supports(&Cast.bind(i32.clone()), std::slice::from_ref(&i32))
        };

        assert!(!identity());
        session.register_scalar_fn(Cast);
        assert!(identity());
    }
}
