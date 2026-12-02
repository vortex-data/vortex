// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_session::ArcSwapMap;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::aggregate_fn::AggregateFnId;
use crate::aggregate_fn::AggregateFnPluginRef;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::AggregateFnVTable;
use crate::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::aggregate_fn::kernels::DynGroupedAggregateKernel;
use crate::array::ArrayId;
use crate::array::VTable;
use crate::arrays::Chunked;
use crate::arrays::chunked::compute::aggregate::ChunkedArrayAggregate;

/// Session state for aggregate functions and encoding-specific aggregate kernels.
///
/// The default session registers only the `all_non_distinct` aggregate and the `Chunked`
/// aggregate kernel. Sessions that compute statistics (such as `Min`, `Max`, `Sum`, or
/// `IsSorted`) must register the built-in aggregates via `vortex_aggregates::initialize`,
/// `VortexSessionDefault`, or `vortex_file::register_default_encodings`. Additional aggregate
/// functions and kernels may be registered by extensions when they are added to a
/// [`VortexSession`].
#[derive(Clone, Debug)]
pub struct AggregateFnSession {
    registry: AggregateFnRegistry,
    bound_fns: BoundAggregateFnCache,

    kernels: AggregateKernelRegistry,
    grouped_kernels: GroupedKernelRegistry,
    grouped_encoding_kernels: GroupedEncodingKernelRegistry,
}

impl SessionVar for AggregateFnSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

type AggregateKernelKey = (ArrayId, Option<AggregateFnId>);
type GroupedEncodingKernelKey = (ArrayId, AggregateFnId);
type BoundAggregateFnKey = (AggregateFnId, &'static [u8]);

/// Registry of aggregate function plugins, keyed by aggregate function id.
type AggregateFnRegistry = ArcSwapMap<AggregateFnId, AggregateFnPluginRef>;
/// Cache of bound aggregate functions resolved from static option bytes.
///
/// Entries for an aggregate ID are invalidated by [`AggregateFnSession::register`] whenever its
/// plugin is replaced.
type BoundAggregateFnCache = ArcSwapMap<BoundAggregateFnKey, AggregateFnRef>;
/// Registry of aggregate kernels, keyed by encoding and optional aggregate function.
type AggregateKernelRegistry = ArcSwapMap<AggregateKernelKey, &'static dyn DynAggregateKernel>;
/// Registry of encoding-agnostic grouped aggregate kernels, keyed by aggregate function id.
type GroupedKernelRegistry = ArcSwapMap<AggregateFnId, &'static dyn DynGroupedAggregateKernel>;
/// Registry of grouped aggregate kernels, keyed by encoding and aggregate function.
type GroupedEncodingKernelRegistry =
    ArcSwapMap<GroupedEncodingKernelKey, &'static dyn DynGroupedAggregateKernel>;

impl Default for AggregateFnSession {
    fn default() -> Self {
        let this = Self {
            registry: AggregateFnRegistry::default(),
            bound_fns: BoundAggregateFnCache::default(),
            kernels: AggregateKernelRegistry::default(),
            grouped_kernels: GroupedKernelRegistry::default(),
            grouped_encoding_kernels: GroupedEncodingKernelRegistry::default(),
        };

        // Register the built-in aggregate functions.
        this.register(AllNonDistinct);

        // Register the built-in aggregate kernels.
        this.register_aggregate_kernel(Chunked.id(), None::<AggregateFnId>, &ChunkedArrayAggregate);

        this
    }
}

impl AggregateFnSession {
    /// Returns the aggregate function plugin registered for `id`, if any.
    pub fn find_plugin(&self, id: &AggregateFnId) -> Option<AggregateFnPluginRef> {
        self.registry.get(id)
    }

    /// Resolves and caches the bound [`AggregateFnRef`] for `(id, options)` from the currently
    /// registered plugin.
    pub(crate) fn resolve_bound(
        &self,
        id: AggregateFnId,
        options: &'static [u8],
        session: &VortexSession,
    ) -> VortexResult<Option<AggregateFnRef>> {
        let key = (id, options);
        if let Some(bound_fn) = self.bound_fns.get(&key) {
            return Ok(Some(bound_fn));
        }

        let Some(plugin) = self.find_plugin(&id) else {
            return Ok(None);
        };
        let bound_fn = plugin.deserialize(options, session)?;
        if self.is_current_plugin(id, &plugin) {
            self.bound_fns.insert(key, bound_fn.clone());
        }
        Ok(Some(bound_fn))
    }

    fn is_current_plugin(&self, id: AggregateFnId, cur: &AggregateFnPluginRef) -> bool {
        self.registry
            .read(|r| r.get(&id).is_some_and(|p| Arc::ptr_eq(p, cur)))
    }

    /// Register an aggregate function vtable in the session, replacing any existing vtable with
    /// the same ID.
    pub fn register<V: AggregateFnVTable>(&self, vtable: V) {
        let id = vtable.id();
        let pluginref = Arc::new(vtable) as AggregateFnPluginRef;
        self.registry.insert(id, pluginref);
        self.bound_fns.retain(|(cached_id, _), _| *cached_id != id);
    }

    /// Returns the aggregate kernel registered for `array_id` and `agg_fn_id`, if any.
    ///
    /// Lookup first checks for a kernel registered for the exact aggregate function, then falls
    /// back to a kernel registered for all aggregate functions on the same array encoding.
    pub fn find_aggregate_kernel(
        &self,
        array_id: impl Into<ArrayId>,
        agg_fn_id: impl Into<AggregateFnId>,
    ) -> Option<&'static dyn DynAggregateKernel> {
        let id = array_id.into();
        let fn_id = agg_fn_id.into();
        self.kernels
            .read(|kernels| lookup_aggregate_kernel(kernels, id, fn_id))
    }

    /// Registers an aggregate kernel for an array encoding.
    ///
    /// When `agg_fn_id` is `Some`, the kernel is used only for that aggregate function. When
    /// `agg_fn_id` is `None`, the kernel is used as the fallback for aggregate functions on the
    /// array encoding that do not have a more specific kernel.
    pub fn register_aggregate_kernel(
        &self,
        array_id: impl Into<ArrayId>,
        agg_fn_id: Option<impl Into<AggregateFnId>>,
        kernel: &'static dyn DynAggregateKernel,
    ) {
        let id = (array_id.into(), agg_fn_id.map(|id| id.into()));
        self.kernels.insert(id, kernel);
    }

    /// Returns the grouped aggregate kernel registered for `agg_fn_id`, if any.
    ///
    /// These kernels are independent of the element encoding and are checked for each element
    /// representation, after any kernel registered for the current element encoding.
    pub fn find_grouped_kernel(
        &self,
        agg_fn_id: impl Into<AggregateFnId>,
    ) -> Option<&'static dyn DynGroupedAggregateKernel> {
        let fn_id = agg_fn_id.into();
        self.grouped_kernels
            .read(|kernels| kernels.get(&fn_id).copied())
    }

    /// Registers a grouped aggregate kernel for an aggregate function.
    pub fn register_grouped_kernel(
        &self,
        agg_fn_id: impl Into<AggregateFnId>,
        kernel: &'static dyn DynGroupedAggregateKernel,
    ) {
        let fn_id = agg_fn_id.into();
        self.grouped_kernels.insert(fn_id, kernel)
    }

    /// Returns the grouped aggregate kernel registered for `array_id` and `agg_fn_id`, if any.
    ///
    /// These kernels are matched against each intermediate element encoding while the grouped
    /// accumulator executes the element array.
    pub fn find_grouped_encoding_kernel(
        &self,
        array_id: impl Into<ArrayId>,
        agg_fn_id: impl Into<AggregateFnId>,
    ) -> Option<&'static dyn DynGroupedAggregateKernel> {
        let id = array_id.into();
        let fn_id = agg_fn_id.into();
        self.grouped_encoding_kernels
            .read(|kernels| kernels.get(&(id, fn_id)).copied())
    }

    /// Registers a grouped aggregate kernel for a specific aggregate function and array encoding.
    pub fn register_grouped_encoding_kernel(
        &self,
        array_id: impl Into<ArrayId>,
        agg_fn_id: impl Into<AggregateFnId>,
        kernel: &'static dyn DynGroupedAggregateKernel,
    ) {
        let id = array_id.into();
        let fn_id = agg_fn_id.into();
        self.grouped_encoding_kernels.insert((id, fn_id), kernel)
    }

    #[cfg(any(test, feature = "_test-harness"))]
    pub fn retain_kernels(&self, mut keep: impl FnMut(&dyn std::fmt::Debug) -> bool) -> Self {
        let kernels = AggregateKernelRegistry::default();
        for (key, kernel) in self.kernels.snapshot().iter().filter(|(_, k)| keep(k)) {
            kernels.insert(*key, *kernel);
        }
        Self {
            kernels,
            ..self.clone()
        }
    }

    /// Captures the currently registered aggregate kernels, so repeated lookups skip the session
    /// and registry loads.
    pub(crate) fn kernels_snapshot(&self) -> AggregateKernels {
        AggregateKernels {
            kernels: self.kernels.snapshot(),
            grouped_kernels: self.grouped_kernels.snapshot(),
            grouped_encoding_kernels: self.grouped_encoding_kernels.snapshot(),
        }
    }
}

/// A point-in-time snapshot of the aggregate kernel registries of an [`AggregateFnSession`].
///
/// Lookups follow the same rules as the corresponding `find_*` methods on
/// [`AggregateFnSession`].
#[derive(Clone, Debug)]
pub(crate) struct AggregateKernels {
    kernels: Arc<HashMap<AggregateKernelKey, &'static dyn DynAggregateKernel>>,
    grouped_kernels: Arc<HashMap<AggregateFnId, &'static dyn DynGroupedAggregateKernel>>,
    grouped_encoding_kernels:
        Arc<HashMap<GroupedEncodingKernelKey, &'static dyn DynGroupedAggregateKernel>>,
}

impl AggregateKernels {
    /// See [`AggregateFnSession::find_aggregate_kernel`].
    pub(crate) fn find_aggregate_kernel(
        &self,
        array_id: ArrayId,
        agg_fn_id: AggregateFnId,
    ) -> Option<&'static dyn DynAggregateKernel> {
        lookup_aggregate_kernel(&self.kernels, array_id, agg_fn_id)
    }

    /// See [`AggregateFnSession::find_grouped_kernel`].
    pub(crate) fn find_grouped_kernel(
        &self,
        agg_fn_id: AggregateFnId,
    ) -> Option<&'static dyn DynGroupedAggregateKernel> {
        self.grouped_kernels.get(&agg_fn_id).copied()
    }

    /// See [`AggregateFnSession::find_grouped_encoding_kernel`].
    pub(crate) fn find_grouped_encoding_kernel(
        &self,
        array_id: ArrayId,
        agg_fn_id: AggregateFnId,
    ) -> Option<&'static dyn DynGroupedAggregateKernel> {
        self.grouped_encoding_kernels
            .get(&(array_id, agg_fn_id))
            .copied()
    }
}

fn lookup_aggregate_kernel(
    kernels: &HashMap<AggregateKernelKey, &'static dyn DynAggregateKernel>,
    array_id: ArrayId,
    agg_fn_id: AggregateFnId,
) -> Option<&'static dyn DynAggregateKernel> {
    kernels
        .get(&(array_id, Some(agg_fn_id)))
        .or_else(|| kernels.get(&(array_id, None)))
        .copied()
}

/// Extension trait for accessing aggregate function session data.
pub trait AggregateFnSessionExt: SessionExt {
    /// Returns the aggregate function session data.
    fn aggregate_fns(&self) -> SessionGuard<'_, AggregateFnSession> {
        self.get::<AggregateFnSession>()
    }
}
impl<S: SessionExt> AggregateFnSessionExt for S {}
