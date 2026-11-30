// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Install an encoding or a scalar function into every session registry it belongs in, with one
//! call.
//!
//! An encoding's serde plugin lives in the [`ArraySession`](crate::session::ArraySession), its
//! rules, kernels and support declarations in the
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
//! session.install(Function::new(Cast).support(TemporalCastSupport));
//! ```
//!
//! Installing an encoding or a function also registers what it declares it supports, so a
//! [`VTable::supports`] or [`ScalarFnVTable::supports`] cannot be left out of the registry.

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
use crate::support::DeclareSupport;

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

/// The registrations of one encoding `V`: its serde plugin, its support declaration, and the
/// rules and kernels it provides as the child of other parents.
pub struct Encoding<V: VTable> {
    vtable: V,
    steps: Vec<Step>,
}

impl<V: VTable> Encoding<V> {
    /// Registrations for an encoding this crate owns. Installing it also registers
    /// [`VTable::supports`] of `vtable`.
    pub fn new(vtable: V) -> Self {
        let mut this = Self::extend(vtable);
        let support = this.vtable.clone();
        this.steps.push(Box::new(move |session| {
            session.kernels().register_array_support(support);
        }));
        this
    }

    /// Registrations that add rules or kernels to an encoding another crate owns, such as a
    /// plugin's kernel for its own scalar function. Its support declaration is not registered
    /// again.
    pub fn extend(vtable: V) -> Self {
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
    /// a scalar function, such as `Cast`, or a parent encoding, such as `Filter`. The kernel's
    /// support declaration is registered with it.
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

    /// Registers another support declaration for this encoding, beyond its own
    /// [`VTable::supports`].
    pub fn support<D: DeclareSupport>(mut self, declaration: D) -> Self {
        let parent = self.vtable.id();
        self.steps.push(Box::new(move |session| {
            session.kernels().register_support(parent, declaration);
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

/// The registrations of one scalar function: its vtable and its support declarations.
pub struct Function<F: ScalarFnVTable> {
    scalar_fn: F,
    support: Vec<Box<dyn FnOnce(&VortexSession)>>,
}

impl<F: ScalarFnVTable> Function<F> {
    /// Registrations for `scalar_fn`. Installing it registers the function and its
    /// [`ScalarFnVTable::supports`].
    pub fn new(scalar_fn: F) -> Self {
        Self {
            scalar_fn,
            support: Vec::new(),
        }
    }

    /// Registers another support declaration for this function, beyond its own
    /// [`ScalarFnVTable::supports`], such as the temporal casts for `Cast`.
    pub fn support<D: DeclareSupport>(mut self, declaration: D) -> Self {
        let parent = self.scalar_fn.id();
        self.support.push(Box::new(move |session| {
            session.kernels().register_support(parent, declaration);
        }));
        self
    }
}

impl<F: ScalarFnVTable> Install for Function<F> {
    fn install(self, session: &VortexSession) {
        session.scalar_fns().register(self.scalar_fn.clone());
        session.kernels().register_scalar_fn_support(self.scalar_fn);
        for step in self.support {
            step(session);
        }
    }
}
