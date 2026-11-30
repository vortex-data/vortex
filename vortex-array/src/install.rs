// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Install an encoding or a scalar function into every session registry it belongs in, with one
//! call.
//!
//! An encoding's serde plugin lives in the [`ArraySession`](crate::session::ArraySession), its
//! rules and kernels in the
//! [`KernelSession`](crate::optimizer::kernels::KernelSession), and its aggregate kernels in the
//! [`AggregateFnSession`](crate::aggregate_fn::session::AggregateFnSession). [`Encoding`] and
//! [`Function`] collect them, and [`InstallExt::install`] registers them all:
//!
//! ```ignore
//! session.install(
//!     Encoding::new(BitPacked)
//!         .plugin(BitPackedPlugin)
//!         .execute_parent(Cast, CastExecuteAdaptor(BitPacked))
//!         .reduce_parent(Slice, const { &SliceReduceAdaptor(BitPacked) })
//!         .aggregate(IsConstant, &BitPackedIsConstantKernel),
//! );
//! session.install(Function::new(Cast));
//! ```
//!
//! An encoding's rules and kernels also answer which child dtypes their parent supports, so
//! installing them is all it takes for
//! [`ArrayKernels::supports`](crate::optimizer::kernels::ArrayKernels::supports) to see them.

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

/// Something that registers itself in a session's registries.
pub trait Install {
    /// Registers everything this holds in `session`.
    fn install(self, session: &VortexSession);
}

/// Installs an [`Encoding`] or a [`Function`] into a session.
pub trait InstallExt: SessionExt {
    /// Registers everything `item` holds in this session.
    fn install(&self, item: impl Install) {
        item.install(&self.session());
    }
}

impl<S: SessionExt> InstallExt for S {}

type Step = Box<dyn FnOnce(&VortexSession)>;

/// The registrations of one encoding `V`: its serde plugin, the rules and kernels it provides as
/// the child of other parents, and its aggregate kernels.
///
/// A crate can also add rules or kernels to an encoding it does not own, such as a plugin's
/// kernel for its own scalar function, by leaving out the plugin.
pub struct Encoding<V: VTable> {
    vtable: V,
    steps: Vec<Step>,
}

impl<V: VTable> Encoding<V> {
    /// Registrations for the encoding `vtable`, empty until the builder methods add to them.
    pub fn new(vtable: V) -> Self {
        Self {
            vtable,
            steps: Vec::new(),
        }
    }

    /// Registers the serde plugin that reads and writes this encoding.
    pub fn plugin<P: ArrayPlugin>(mut self, plugin: P) -> Self {
        self.steps
            .push(Box::new(move |session| session.arrays().register(plugin)));
        self
    }

    /// Registers `kernel` to execute `parent` when it holds a child of this encoding. `parent` is
    /// a scalar function, such as `Cast`, or a parent encoding, such as `Filter`.
    pub fn execute_parent<P, Kind, K>(mut self, parent: P, kernel: K) -> Self
    where
        P: ReduceParent<Kind> + 'static,
        Kind: 'static,
        K: ExecuteParentKernel<V>,
    {
        let parent = parent.parent_id();
        let child = self.vtable.clone();
        self.steps.push(Box::new(move |session| {
            session
                .kernels()
                .register_execute_parent_kernel(parent, child, kernel);
        }));
        self
    }

    /// Registers `rule` to rewrite `parent` when it holds a child of this encoding.
    pub fn reduce_parent<P, Kind, R>(mut self, parent: P, rule: &'static R) -> Self
    where
        P: ReduceParent<Kind> + 'static,
        Kind: 'static,
        R: ArrayParentReduceRule<V>,
    {
        let child = self.vtable.clone();
        self.steps.push(Box::new(move |session| {
            session
                .kernels()
                .register_reduce_parent_rule(parent, child, rule);
        }));
        self
    }

    /// Registers `kernel` to compute the aggregate `aggregate` over arrays of this encoding.
    pub fn aggregate<A: AggregateFnVTable>(
        mut self,
        aggregate: A,
        kernel: &'static dyn DynAggregateKernel,
    ) -> Self {
        let array = self.vtable.id();
        let aggregate = aggregate.id();
        self.steps.push(Box::new(move |session| {
            session
                .aggregate_fns()
                .register_aggregate_kernel(array, Some(aggregate), kernel);
        }));
        self
    }
}

impl<V: VTable> Install for Encoding<V> {
    fn install(self, session: &VortexSession) {
        for step in self.steps {
            step(session);
        }
    }
}

/// The registrations of one scalar function: its vtable and its own
/// [`ScalarFnVTable::supports`].
pub struct Function<F: ScalarFnVTable>(F);

impl<F: ScalarFnVTable> Function<F> {
    /// Registrations for `scalar_fn`.
    pub fn new(scalar_fn: F) -> Self {
        Self(scalar_fn)
    }
}

impl<F: ScalarFnVTable> Install for Function<F> {
    fn install(self, session: &VortexSession) {
        session.scalar_fns().register(self.0.clone());
        session.kernels().register_scalar_fn_supports(self.0);
    }
}

#[cfg(test)]
mod tests {
    use vortex_session::VortexSession;

    use super::Function;
    use super::InstallExt;
    use crate::dtype::DType;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::PType;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::cast::Cast;

    /// Installing a function registers its own `supports` with the session's support map.
    #[test]
    fn installing_a_function_registers_its_supports() {
        let session = VortexSession::empty().with_some(KernelSession::empty());
        let i32 = DType::Primitive(PType::I32, NonNullable);
        let identity = || {
            session
                .kernels()
                .supports(&Cast.bind(i32.clone()), std::slice::from_ref(&i32))
        };

        assert!(!identity());
        session.install(Function::new(Cast));
        assert!(identity());
    }
}
