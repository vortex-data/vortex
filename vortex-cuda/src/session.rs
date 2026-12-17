// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::Weak;

use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use vortex::array::ArrayId;
use vortex::array::VortexSessionExecute;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::session::SessionExt;
use vortex::session::SessionGuard;
use vortex::session::SessionVar;
use vortex::utils::aliases::dash_map::DashMap;
use vortex_cuda_driver::CudaContext;
use vortex_cuda_driver::sys;

use crate::ExportDeviceArray;
use crate::arrow::CanonicalDeviceArrayExport;
use crate::executor::CudaExecute;
pub use crate::executor::CudaExecutionCtx;
use crate::initialize_cuda;
use crate::kernel::KernelLoader;
use crate::memory_pool::PrivateMemoryPool;
use crate::pinned::PinnedByteBufferPool;
use crate::stream::VortexCudaStream;
use crate::stream_pool::VortexCudaStreamPool;

/// Default maximum number of streams in the pool.
const DEFAULT_STREAM_POOL_CAPACITY: usize = 4;

/// Shares the context across live default sessions without keeping it alive permanently.
/// The last owner dropping releases our context reference and frees its owned memory pool;
/// a later session initializes them again.
static DEFAULT_CUDA_CONTEXT: Mutex<Weak<CudaContext>> = Mutex::new(Weak::new());

// Default-context sharing is session policy, not driver policy. Taking the cache explicitly lets
// lifetime tests exercise it without interference from other tests using the global cache.
fn get_or_init_default_context(cache: &Mutex<Weak<CudaContext>>) -> VortexResult<Arc<CudaContext>> {
    // Serialize creation as well as lookup so concurrent sessions share one pool.
    let mut cached = cache.lock();
    if let Some(context) = cached.upgrade() {
        return Ok(context);
    }
    let context = CudaContext::new(0)
        .map_err(|err| vortex_err!("failed to initialize CUDA device 0: {err}"))?;
    *cached = Arc::downgrade(&context);
    Ok(context)
}

/// Arrow Device layout used when exporting variable-length UTF-8 and binary arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VarBinExportLayout {
    /// Offset-based Arrow `Utf8`/`Binary` with one contiguous values buffer.
    #[default]
    VarBin,
    /// Arrow `Utf8View`/`BinaryView` with 16-byte views and variadic data buffers.
    VarBinView,
}

/// Controls whether Arrow Device exports keep dictionary encoding or fully decode it,
/// including dictionaries nested inside structs and lists.
///
/// For example, indices `[0, 1, 0]` and dictionary values `["apple", "pear"]` export as:
///
/// - [`Preserve`](Self::Preserve): separate index and dictionary-value arrays, with an Arrow
///   dictionary type.
/// - [`Decode`](Self::Decode): the plain string array `["apple", "pear", "apple"]`, with no
///   dictionary indices or dictionary child.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DictionaryExport {
    /// Keep separate index and dictionary-value arrays rather than expanding repeated values.
    /// The Arrow schema retains the dictionary type, including its index type.
    #[default]
    Preserve,
    /// Expand dictionaries into plain values for a stable schema across batches.
    /// May increase device memory use; device-resident inputs require CUDA decoding support.
    Decode,
}

/// Coarse integration mechanisms. Defaults preserve the existing pin scan paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegrationOptions {
    /// Decode directly into requested engine carriers, preserve selected dictionaries and
    /// use the small string-dictionary export. Otherwise export native Arrow values.
    pub engine_types: bool,
    /// Use an explicitly supplied engine pool. Otherwise use a private CUDA async pool.
    pub engine_memory: bool,
    /// Prepare immutable resident trees and scan expressions once.
    pub prepared_scans: bool,
    /// Evaluate scan predicates on CUDA and materialize only their selected rows.
    pub encoded_filters: bool,
    /// Enable the independent two-wave resident decode/filter path.
    pub fused_filter: bool,
    /// Enable fused strings when fused filtering is active.
    pub fused_strings: bool,
    /// Enable fused membership when fused filtering is active.
    pub fused_membership: bool,
    /// Enable fused decline memo when fused filtering is active.
    pub fused_decline_memo: bool,
}

impl Default for IntegrationOptions {
    fn default() -> Self {
        Self {
            engine_types: true,
            engine_memory: true,
            prepared_scans: true,
            encoded_filters: true,
            fused_filter: false,
            fused_strings: true,
            fused_membership: true,
            fused_decline_memo: true,
        }
    }
}

/// CUDA session for GPU accelerated execution.
///
/// Maintains a registry of CUDA kernel implementations for array encodings.
/// Holds the CUDA context for all GPU operations and caches compiled PTX modules.
/// Default sessions share a lazily initialized context and its device memory pool, but have
/// independent kernel registries, stream pools, and export settings.
#[derive(Clone, Debug)]
pub struct CudaSession {
    context: Arc<CudaContext>,
    kernels: Arc<DashMap<ArrayId, &'static dyn CudaExecute>>,
    export_device_array: Arc<dyn ExportDeviceArray>,
    varbin_export_layout: VarBinExportLayout,
    dictionary_export: DictionaryExport,
    integration_options: IntegrationOptions,
    kernel_loader: Arc<KernelLoader>,
    stream_pool: Arc<VortexCudaStreamPool>,
    engine_stream_pool: Option<Arc<VortexCudaStreamPool>>,
    private_pool: Arc<OnceCell<Arc<PrivateMemoryPool>>>,
    pinned_buffer_pool: Arc<PinnedByteBufferPool>,
    staging_buffer_pool: Arc<PinnedByteBufferPool>,
}

impl CudaSession {
    /// Creates a CUDA session with an explicit context and default stream pool capacity.
    ///
    /// Uses the supplied context as-is, bypassing default CUDA context sharing. Prefer
    /// [`Self::try_default`] to share the default context and its Vortex-owned memory pool.
    pub fn with_context(context: Arc<CudaContext>) -> Self {
        let stream_pool_capacity = DEFAULT_STREAM_POOL_CAPACITY;
        let stream_pool = Arc::new(VortexCudaStreamPool::new(
            Arc::clone(&context),
            stream_pool_capacity,
        ));
        let pinned_buffer_pool =
            Arc::new(PinnedByteBufferPool::new(Arc::clone(&context)).cacheable());
        let staging_buffer_pool = Arc::new(PinnedByteBufferPool::new(Arc::clone(&context)));
        Self {
            context,
            kernels: Arc::new(DashMap::default()),
            kernel_loader: Arc::new(KernelLoader::new()),
            export_device_array: Arc::new(CanonicalDeviceArrayExport),
            varbin_export_layout: VarBinExportLayout::default(),
            dictionary_export: DictionaryExport::default(),
            integration_options: IntegrationOptions::default(),
            stream_pool,
            engine_stream_pool: None,
            private_pool: Arc::default(),
            pinned_buffer_pool,
            staging_buffer_pool,
        }
    }

    /// Sets the stream pool capacity without changing the CUDA context or its memory pool.
    ///
    /// Replaces this session's stream pool. Existing streams and other session clones keep
    /// using the previous pool's streams.
    ///
    /// # Panics
    ///
    /// Panics if `stream_pool_capacity` is zero.
    pub fn with_stream_pool_capacity(mut self, stream_pool_capacity: usize) -> Self {
        self.stream_pool = Arc::new(self.stream_pool.with_capacity(stream_pool_capacity));
        if let Some(pool) = &mut self.engine_stream_pool {
            *pool = Arc::new(pool.with_capacity(stream_pool_capacity));
        }
        self
    }

    /// Configure integration mechanisms. Existing contexts retain their configuration.
    /// Disabling engine memory creates a private pool with a u64::MAX release threshold,
    /// so stream synchronizations do not discard its reusable pages.
    pub fn with_integration_options(mut self, options: IntegrationOptions) -> VortexResult<Self> {
        if !options.engine_memory && self.integration_options.engine_memory {
            let pool = Arc::clone(self.private_pool.get_or_try_init(|| {
                PrivateMemoryPool::new(Arc::clone(&self.context)).map(Arc::new)
            })?);
            self.engine_stream_pool = Some(Arc::clone(&self.stream_pool));
            self.stream_pool = Arc::new(
                VortexCudaStreamPool::new(
                    Arc::clone(&self.context),
                    self.stream_pool.max_capacity(),
                )
                .with_memory_pool(pool),
            );
        } else if options.engine_memory
            && !self.integration_options.engine_memory
            && let Some(pool) = self.engine_stream_pool.take()
        {
            self.stream_pool = pool;
        }
        self.integration_options = options;
        Ok(self)
    }

    /// Integration policy inherited by new export contexts and resident openers.
    pub fn integration_options(&self) -> IntegrationOptions {
        self.integration_options
    }

    /// Return a session using a host-owned pool for every newly acquired stream.
    /// Existing streams/contexts retain their original allocator. The owner travels with outputs.
    pub fn with_memory_pool(mut self, pool: Arc<dyn crate::CudaMemoryPool>) -> Self {
        self.integration_options.engine_memory = true;
        self.engine_stream_pool = None;
        self.stream_pool = Arc::new(
            VortexCudaStreamPool::new(Arc::clone(&self.context), self.stream_pool.max_capacity())
                .with_memory_pool(pool),
        );
        self
    }

    /// Selects the Arrow Device layout for variable-length UTF-8 and binary exports.
    pub fn with_varbin_export_layout(mut self, layout: VarBinExportLayout) -> Self {
        self.varbin_export_layout = layout;
        self
    }

    /// Returns the Arrow Device layout used for variable-length UTF-8 and binary exports.
    pub fn varbin_export_layout(&self) -> VarBinExportLayout {
        self.varbin_export_layout
    }

    /// Selects whether Arrow Device exports preserve or decode dictionaries.
    pub fn with_dictionary_export(mut self, policy: DictionaryExport) -> Self {
        self.dictionary_export = policy;
        self
    }

    /// Returns the dictionary policy used for Arrow Device exports.
    pub fn dictionary_export(&self) -> DictionaryExport {
        if self.integration_options.engine_types {
            self.dictionary_export
        } else {
            DictionaryExport::Decode
        }
    }

    /// Creates a default CUDA session using device 0, with all GPU array kernels preloaded.
    ///
    /// The context and its fixed Vortex-owned memory pool are shared with other live default
    /// sessions. They are released when the last owner drops, including streams and buffers that
    /// outlive their
    /// sessions. A later session initializes a new context. Initialization failures are not cached.
    ///
    /// The memory pool is shared, but operation errors return directly to each caller. Use
    /// [`Self::with_context`] with a separate wrapper for independent allocation policy.
    /// Separate wrappers created with [`CudaContext::new`] still use the same native primary
    /// context; use [`CudaContext::new_non_primary`] when a separate native context is required.
    ///
    /// Unlike [`Default::default`], this returns an error instead of panicking when CUDA cannot be
    /// initialized.
    pub fn try_default() -> VortexResult<Self> {
        Self::try_new(0)
    }

    /// Creates a CUDA session on the selected device, with all GPU array kernels registered.
    ///
    /// Returns an error for unavailable or unrepresentable ordinals and unavailable drivers.
    /// Restores the calling thread's current CUDA context on success and failure.
    pub fn try_new(device_ordinal: usize) -> VortexResult<Self> {
        vortex_ensure!(
            device_ordinal <= i32::MAX as usize,
            External: std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("CUDA device ordinal {device_ordinal} exceeds i32::MAX")));
        vortex_cuda_driver::device::init().map_err(vortex::error::VortexError::external)?;
        let mut previous = CurrentContext::capture()?;
        let context = if device_ordinal == 0 {
            get_or_init_default_context(&DEFAULT_CUDA_CONTEXT)?
        } else {
            CudaContext::new(device_ordinal).map_err(vortex::error::VortexError::external)?
        };
        let session = Self::with_context(context);
        initialize_cuda(&session);
        previous.restore()?;
        Ok(session)
    }

    /// Returns the context used by this session without binding it to the calling thread.
    /// The session retains ownership of the context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// Borrow the effective pool without creating a stream. A null handle means
    /// the session uses the device allocator.
    pub fn mem_pool(&self) -> sys::CUmemoryPool {
        self.stream_pool.mem_pool()
    }

    /// Creates a new CUDA execution context.
    pub fn create_execution_ctx(
        vortex_session: &vortex::session::VortexSession,
    ) -> VortexResult<CudaExecutionCtx> {
        let stream = vortex_session.cuda_session().stream()?;
        Ok(CudaExecutionCtx::new(
            stream,
            vortex_session.create_execution_ctx(),
        ))
    }

    /// Returns a CUDA stream from the pool.
    ///
    /// The pool reuses existing streams in round-robin fashion.
    pub fn stream(&self) -> VortexResult<VortexCudaStream> {
        self.stream_pool.stream()
    }

    /// Returns the cacheable pinned pool for CPU reads, readbacks and fallback decode.
    pub fn pinned_buffer_pool(&self) -> &Arc<PinnedByteBufferPool> {
        &self.pinned_buffer_pool
    }

    /// Returns the upload-only pinned pool for file and host-reader staging.
    pub fn staging_buffer_pool(&self) -> &Arc<PinnedByteBufferPool> {
        &self.staging_buffer_pool
    }

    /// Registers CUDA support for an array encoding.
    ///
    /// # Arguments
    ///
    /// * `array_id` - The encoding ID to register support for
    /// * `executor` - A static reference to the CUDA support implementation
    pub fn register_kernel(
        &self,
        array_id: impl Into<ArrayId>,
        executor: &'static dyn CudaExecute,
    ) {
        self.kernels.insert(array_id.into(), executor);
    }

    /// Retrieves the CUDA support implementation for an encoding, if registered.
    ///
    /// # Arguments
    ///
    /// * `array_id` - The encoding ID to look up
    pub fn kernel(&self, array_id: &ArrayId) -> Option<&'static dyn CudaExecute> {
        self.kernels.get(array_id).map(|entry| *entry.value())
    }

    /// Loads a CUDA kernel function by module name and type suffixes.
    ///
    /// This is a lower-level version of `load_function` that accepts string suffixes
    /// directly, useful for types that don't have a `PType` (e.g., i128, i256).
    ///
    /// The kernel name is generated as `{module_name}_{suffix[0]}_{suffix[1]}...`
    ///
    /// # Arguments
    ///
    /// * `module_name` - Kernel source name without the `.cu` extension
    /// * `type_suffixes` - List of type suffix strings to generate kernel name
    ///
    /// # Errors
    ///
    /// Returns an error if the module was not embedded or the kernel cannot be loaded.
    pub fn load_function_with_suffixes(
        &self,
        module_name: &str,
        type_suffixes: &[&str],
    ) -> VortexResult<vortex_cuda_driver::CudaFunction> {
        self.kernel_loader
            .load_function(module_name, type_suffixes, &self.context)
    }

    /// Get a handle to the exporter that converts Vortex arrays to `ArrowDeviceArray`.
    pub fn export_device_array(&self) -> &Arc<dyn ExportDeviceArray> {
        &self.export_device_array
    }
}

// The caller keeps a captured context alive. CUDA initialization and driver cleanup may bind
// another context; restore even when setup unwinds or its final restoration returns an error.
struct CurrentContext(Option<sys::CUcontext>, bool);

impl CurrentContext {
    fn capture() -> VortexResult<Self> {
        Ok(Self(
            vortex_cuda_driver::device::current_context()
                .map_err(|err| vortex_err!("cannot capture current CUDA context: {err}"))?,
            false,
        ))
    }

    fn restore(&mut self) -> VortexResult<()> {
        if self.1 {
            return Ok(());
        }
        // SAFETY: This is the still-live context borrowed from the calling thread, or null.
        unsafe {
            vortex_cuda_driver::device::set_current_context(self.0.unwrap_or(std::ptr::null_mut()))
        }
        .map_err(|err| vortex_err!("cannot restore current CUDA context: {err}"))?;
        self.1 = true;
        Ok(())
    }
}

impl Drop for CurrentContext {
    fn drop(&mut self) {
        if let Err(error) = self.restore() {
            tracing::error!(%error, "Failed to restore CUDA context");
        }
    }
}

impl Default for CudaSession {
    /// Creates a default CUDA session using device 0, with all GPU array kernels preloaded.
    ///
    /// # Panics
    ///
    /// Panics if CUDA device 0 cannot be initialized.
    #[expect(clippy::expect_used)]
    fn default() -> Self {
        Self::try_default().expect("Failed to initialize CUDA device 0")
    }
}

impl SessionVar for CudaSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing the CUDA session from a Vortex session.
pub trait CudaSessionExt: SessionExt {
    /// Returns the CUDA session.
    fn cuda_session(&self) -> SessionGuard<'_, CudaSession> {
        self.get::<CudaSession>()
    }
}
impl<S: SessionExt> CudaSessionExt for S {}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::Barrier;
    use std::sync::Weak;
    use std::thread;

    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex::error::VortexResult;
    use vortex::error::vortex_err;
    use vortex_cuda_driver::CudaContext;

    use super::CudaSession;
    use super::get_or_init_default_context;

    #[crate::test]
    fn default_sessions_share_context_but_not_session_state() -> VortexResult<()> {
        let first = CudaSession::try_default()?;
        let second = CudaSession::try_default()?;

        assert!(Arc::ptr_eq(&first.context, &second.context));
        assert_eq!(first.context.mem_pool(), second.context.mem_pool());
        assert!(!Arc::ptr_eq(&first.kernels, &second.kernels));
        assert!(!Arc::ptr_eq(&first.stream_pool, &second.stream_pool));
        assert!(!Arc::ptr_eq(
            &first.pinned_buffer_pool,
            &second.pinned_buffer_pool
        ));
        Ok(())
    }

    #[crate::test]
    fn explicit_context_is_preserved_when_configuring_stream_pool() -> VortexResult<()> {
        let default = CudaSession::try_default()?;
        let context = CudaContext::new(0)
            .map_err(|err| vortex_err!("failed to initialize CUDA device 0: {err}"))?;
        let original = CudaSession::with_context(Arc::clone(&context));
        let original_capacity = original.stream_pool.max_capacity();
        let configured = original.clone().with_stream_pool_capacity(2);

        assert_eq!(configured.stream_pool.max_capacity(), 2);
        assert_eq!(original.stream_pool.max_capacity(), original_capacity);
        assert!(!Arc::ptr_eq(&configured.stream_pool, &original.stream_pool));
        assert!(Arc::ptr_eq(&configured.context, &context));
        assert!(Arc::ptr_eq(configured.stream()?.context(), &context));
        assert!(!Arc::ptr_eq(&configured.context, &default.context));
        Ok(())
    }

    #[rstest]
    #[case::stream(false)]
    #[case::buffer(true)]
    #[crate::test]
    fn cached_context_lives_until_last_resource_drops(
        #[case] keep_buffer: bool,
    ) -> VortexResult<()> {
        // A local cache isolates lifetime assertions from other tests' default sessions.
        let cache = Mutex::new(Weak::new());
        let session = CudaSession::with_context(get_or_init_default_context(&cache)?);
        let weak = Arc::downgrade(&session.context);
        let stream = session.stream()?;
        let buffer = keep_buffer
            .then(|| stream.device_alloc::<u8>(1))
            .transpose()?;

        drop(session);
        assert!(weak.upgrade().is_some());
        drop(stream);
        assert_eq!(weak.upgrade().is_some(), keep_buffer);
        drop(buffer);
        assert!(weak.upgrade().is_none());

        let recreated = get_or_init_default_context(&cache)?;
        assert!(!Weak::ptr_eq(&weak, &Arc::downgrade(&recreated)));
        Ok(())
    }

    #[crate::test]
    fn concurrent_initialization_shares_context() -> VortexResult<()> {
        let cache = Mutex::new(Weak::new());
        let barrier = Barrier::new(2);
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                barrier.wait();
                get_or_init_default_context(&cache)
            });
            barrier.wait();
            let context = get_or_init_default_context(&cache)?;
            let other = worker.join().expect("context worker panicked")?;
            assert!(Arc::ptr_eq(&context, &other));
            Ok(())
        })
    }
}
