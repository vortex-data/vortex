// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use tracing::debug;
use tracing::trace;
use vortex::array::ArrayRef;
use vortex::array::ArrayVTable;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Extension;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::Struct;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::bool::BoolSlots;
use vortex::array::arrays::decimal::DecimalSlots;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::fixed_size_list::FixedSizeListSlots;
use vortex::array::arrays::listview::ListViewSlots;
use vortex::array::arrays::primitive::PrimitiveSlots;
use vortex::array::arrays::struct_::StructDataParts;
use vortex::array::arrays::struct_::StructSlots;
use vortex::array::arrays::varbinview::VarBinViewSlots;
use vortex::array::buffer::BufferHandle;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::DecimalType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaEvent;
use vortex_cuda_driver::CudaFunction;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchArgs;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::ValidAsZeroBits;

use crate::CudaSession;
use crate::DictionaryExport;
use crate::ExportDeviceArray;
use crate::VarBinExportLayout;
use crate::arrow::small_dict::HostDictionary;
use crate::hybrid_dispatch;
use crate::kernel::DefaultLaunchStrategy;
use crate::kernel::LaunchStrategy;
use crate::kernel::LaunchStrategyExt;
use crate::kernel::default_launch_config;
use crate::kernel::launch_cuda_kernel_with_config;
use crate::kernel::string::device_sms;
use crate::kernel::string::launch_shape;
use crate::session::CudaSessionExt;
use crate::stream::VortexCudaStream;

/// CUDA kernel events recorded before and after kernel launch.
#[derive(Debug)]
pub struct CudaKernelEvents {
    /// Event recorded before kernel launch.
    pub before_launch: CudaEvent,
    /// Event recorded after kernel launch.
    pub after_launch: CudaEvent,
}

impl CudaKernelEvents {
    pub fn duration(&self) -> VortexResult<Duration> {
        self.before_launch
            .elapsed_ms(&self.after_launch) // synchronizes
            .map_err(|e| vortex_err!("failed to get elapsed time: {}", e))
            .map(|f| Duration::from_secs_f32(f / 1000.0))
    }
}

/// Controls which GPU dispatch strategy is used when executing arrays.
///
/// By default, `execute_cuda` tries fused dynamic dispatch first,
/// then falls back to standalone per-encoding kernels. Benchmarks and tests
/// can force a specific strategy to get stable, isolated measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CudaDispatchMode {
    /// Automatically choose the best strategy (current default behavior).
    /// Tries fused → partially-fused → standalone → CPU fallback.
    #[default]
    Auto,
    /// Only use standalone per-encoding `CudaExecute` kernels.
    /// Skips the fused/partially-fused dynamic dispatch planner entirely.
    StandaloneOnly,
    /// Only use fused or partially-fused dynamic dispatch.
    /// Returns an error if the array is not dyn-dispatch-compatible.
    DynDispatchOnly,
}

/// CUDA execution context.
///
/// Provides access to the CUDA context and stream for kernel execution.
/// Handles memory allocation and data transfers between host and device.
pub struct CudaExecutionCtx {
    stream: VortexCudaStream,
    ctx: ExecutionCtx,
    cuda_session: CudaSession,
    strategy: Arc<dyn LaunchStrategy>,
    dispatch_mode: CudaDispatchMode,
    require_gpu_decode: bool,
    pub(crate) dictionary_export_fields: Option<Vec<String>>,
    pub(crate) export_preserve_dictionary: bool,
    pub(crate) integer_export_fields: Vec<(String, PType)>,
    pub(crate) export_integer_type: Option<PType>,
    pub(crate) fused_filter: Option<crate::fused_filter::FusedFilterRequest>,
    pub(crate) fused_export_active: bool,
    pub(crate) defer_checked_output: bool,
    pub(crate) small_binary_dictionaries: Vec<(ArrayRef, Arc<HostDictionary>)>,
    // Prepared tables for the current fused batch, independent of the bounded cache.
    pub(crate) fused_binary_dictionaries: Vec<Arc<HostDictionary>>,
    checked_output_flag: Option<CudaSlice<u32>>,
    checked_output_errors: Vec<Arc<str>>,
    pub(crate) decimal_export_fields: Vec<(String, DecimalType)>,
    pub(crate) export_field_depth: usize,
    pub(crate) export_decimal_type: Option<DecimalType>,
}

impl CudaExecutionCtx {
    /// Creates a new CUDA execution context.
    pub(crate) fn new(stream: VortexCudaStream, ctx: ExecutionCtx) -> Self {
        let cuda_session = (*ctx.session().cuda_session()).clone();
        Self {
            stream,
            ctx,
            cuda_session,
            strategy: Arc::new(DefaultLaunchStrategy),
            dispatch_mode: CudaDispatchMode::Auto,
            require_gpu_decode: Default::default(),
            dictionary_export_fields: Default::default(),
            export_preserve_dictionary: Default::default(),
            integer_export_fields: Default::default(),
            export_integer_type: Default::default(),
            fused_filter: Default::default(),
            fused_export_active: false,
            defer_checked_output: Default::default(),
            small_binary_dictionaries: Default::default(),
            fused_binary_dictionaries: Default::default(),
            checked_output_flag: Default::default(),
            checked_output_errors: Default::default(),
            decimal_export_fields: Default::default(),
            export_field_depth: Default::default(),
            export_decimal_type: Default::default(),
        }
    }

    /// Preserve only eligible, single-level string dictionaries in these top-level fields.
    /// All other fields retain the decoded export contract, including nested dictionaries.
    pub fn with_dictionary_export_fields(mut self, fields: Vec<String>) -> Self {
        self.dictionary_export_fields =
            Some(if self.cuda_session.integration_options().engine_types {
                fields
            } else {
                Vec::new()
            });
        self
    }

    pub(crate) fn has_selective_dictionary_export(&self) -> bool {
        self.dictionary_export_fields
            .as_ref()
            .is_some_and(|fields| !fields.is_empty())
    }

    pub(crate) fn preserve_dictionary(&self) -> bool {
        if !self.cuda_session.integration_options().engine_types {
            return false;
        }
        self.dictionary_export_fields.as_ref().map_or_else(
            || self.cuda_session().dictionary_export() == DictionaryExport::Preserve,
            |_| self.export_preserve_dictionary,
        )
    }

    /// Export named top-level decimals directly as checked i32/i64 carriers. The caller must
    /// restore the declared logical type at its scan boundary. Other fields are unchanged.
    pub fn with_decimal_export_fields(mut self, fields: Vec<(String, DecimalType)>) -> Self {
        self.decimal_export_fields = if self.cuda_session.integration_options().engine_types {
            fields
        } else {
            Vec::new()
        };
        self
    }

    /// Configure a resident two-wave decode. Source metadata supplies the pin-scoped cache.
    pub fn with_fused_filter(
        mut self,
        request: crate::fused_filter::FusedFilterRequest,
    ) -> VortexResult<Self> {
        request.validate()?;
        vortex_ensure!(
            self.cuda_session.integration_options().fused_filter,
            "fused filter integration is disabled"
        );
        vortex_ensure!(
            self.cuda_session.integration_options().fused_membership
                || request.membership.is_empty(),
            "fused membership integration is disabled"
        );
        vortex_ensure!(
            self.cuda_session.integration_options().fused_strings || request.equalities.is_empty(),
            "fused string equalities are disabled"
        );
        self.fused_filter = Some(request);
        Ok(self)
    }

    /// Export named integer/DATE fields directly into checked physical carriers.
    /// Callers must restore logical SQL metadata. Unsupported shapes must be declined at inspection.
    pub fn with_integer_export_fields(mut self, fields: Vec<(String, PType)>) -> Self {
        self.integer_export_fields = if self.cuda_session.integration_options().engine_types {
            fields
        } else {
            Vec::new()
        };
        self
    }

    // All final checked stores in an export OR into the same flag on this stream.
    pub(crate) fn take_checked_output_flag(&mut self) -> VortexResult<CudaSlice<u32>> {
        if let Some(flag) = self.checked_output_flag.take() {
            return Ok(flag);
        }
        let mut flag = self.device_alloc::<u32>(1)?;
        self.stream()
            .memset_zeros(&mut flag)
            .map_err(|err| vortex_err!("checked export flag: {err}"))?;
        Ok(flag)
    }

    pub(crate) fn put_checked_output_flag(
        &mut self,
        flag: CudaSlice<u32>,
        error: impl Into<Arc<str>>,
    ) {
        let error = error.into();
        self.checked_output_flag = Some(flag);
        if !self.checked_output_errors.contains(&error) {
            self.checked_output_errors.push(error);
        }
    }

    pub(crate) async fn validate_checked_output(&mut self) -> VortexResult<()> {
        if self.defer_checked_output {
            return Ok(());
        }
        self.validate_selection().await
    }
    pub(crate) async fn validate_selection(&mut self) -> VortexResult<()> {
        let Some(flag) = self.checked_output_flag.take() else {
            return Ok(());
        };
        let errors = std::mem::take(&mut self.checked_output_errors);
        let host = self
            .cuda_session()
            .pinned_buffer_pool()
            .get(size_of::<u32>())?;
        let value = host.read_u32(&flag, self.stream()).await?;
        vortex_ensure!(
            value == 0,
            "checked export overflow or invalid index: {}",
            errors.join(", ")
        );
        Ok(())
    }

    /// Reject CPU decompression substituted for an unavailable or failed GPU decoder.
    /// Canonical/empty handling, host predicates, metadata preparation and Arrow representation
    /// work remain permitted. This per-context setting defaults to false and applies recursively.
    pub fn with_require_gpu_decode(mut self, required: bool) -> Self {
        self.require_gpu_decode = required;
        self
    }

    /// Whether this context prohibits CPU decoder fallback (not all host-side execution).
    pub fn require_gpu_decode(&self) -> bool {
        self.require_gpu_decode
    }

    /// Choose the Arrow layout for variable-length values in this context.
    pub fn with_varbin_export_layout(mut self, layout: VarBinExportLayout) -> Self {
        self.cuda_session = self.cuda_session.with_varbin_export_layout(layout);
        self
    }

    pub(crate) fn discard_checked_output(&mut self) {
        self.checked_output_flag = None;
        self.checked_output_errors.clear();
    }

    /// Get a mutable handle to the CPU execution context.
    pub fn execution_ctx(&mut self) -> &mut ExecutionCtx {
        &mut self.ctx
    }

    /// A context with the same settings on another stream from the session's pool, so that work
    /// enqueued on each can run concurrently. Order work across the two with events.
    pub fn fork(&self) -> VortexResult<Self> {
        Ok(Self {
            stream: self.cuda_session.stream()?,
            ctx: self.ctx.session().create_execution_ctx(),
            cuda_session: self.cuda_session.clone(),
            strategy: Arc::clone(&self.strategy),
            dispatch_mode: self.dispatch_mode,
            require_gpu_decode: self.require_gpu_decode,
            dictionary_export_fields: self.dictionary_export_fields.clone(),
            export_preserve_dictionary: self.export_preserve_dictionary,
            integer_export_fields: self.integer_export_fields.clone(),
            export_integer_type: self.export_integer_type,
            fused_filter: self.fused_filter.clone(),
            fused_export_active: self.fused_export_active,
            defer_checked_output: Default::default(),
            small_binary_dictionaries: self.small_binary_dictionaries.clone(),
            fused_binary_dictionaries: self.fused_binary_dictionaries.clone(),
            checked_output_flag: Default::default(),
            checked_output_errors: Default::default(),
            decimal_export_fields: self.decimal_export_fields.clone(),
            export_field_depth: self.export_field_depth,
            export_decimal_type: self.export_decimal_type,
        })
    }

    /// Set the launch strategy for the execution context.
    ///
    /// This can only be set on setup (an "owned" context) and not from within
    /// a kernel execution.
    pub fn with_launch_strategy(mut self, launch_strategy: Arc<dyn LaunchStrategy>) -> Self {
        self.strategy = launch_strategy;
        self
    }

    /// Set the dispatch mode for the execution context.
    ///
    /// This controls whether `execute_cuda` uses fused dynamic dispatch,
    /// standalone per-encoding kernels, or the automatic (default) strategy.
    pub fn with_dispatch_mode(mut self, dispatch_mode: CudaDispatchMode) -> Self {
        self.dispatch_mode = dispatch_mode;
        self
    }

    /// Override the dictionary export policy for this context without changing its backing session.
    pub fn with_dictionary_export(mut self, policy: DictionaryExport) -> Self {
        self.cuda_session = self.cuda_session.with_dictionary_export(policy);
        self
    }

    /// Perform an external kernel launch, recording events if the configured [`LaunchStrategy`]
    /// requests them.
    ///
    /// nvCOMP launches its own kernels, so we bracket the whole call rather than each kernel.
    pub fn launch_external<F: FnMut() -> VortexResult<()>>(
        &self,
        len: usize,
        function: F,
    ) -> VortexResult<()> {
        self.strategy
            .as_ref()
            .with_strategy(&self.stream, len, function)
    }

    /// Launch a Kernel function with args setup done by the provided `build_args` closure.
    ///
    /// Kernels launched this way will use the default launch configuration, which provides no
    /// shared memory bytes, and uses grid parameters based on the ideal thread block size for
    /// the given `len`.
    pub fn launch_kernel<'a, F>(
        &'a mut self,
        function: &'a CudaFunction,
        len: usize,
        build_args: F,
    ) -> VortexResult<()>
    where
        F: FnOnce(&mut LaunchArgs<'a>),
    {
        self.launch_kernel_config(function, default_launch_config(len)?, len, build_args)
    }

    /// Launch variable-work rows with an explicit trailing rows-per-thread scalar.
    pub(crate) fn launch_string_kernel<'a, F>(
        &'a mut self,
        function: &'a CudaFunction,
        len: usize,
        build_args: F,
    ) -> VortexResult<()>
    where
        F: FnOnce(&mut LaunchArgs<'a>),
    {
        if len == 0 {
            return Ok(());
        }
        let sms = device_sms(self.stream.context())?;
        let (config, rows_per_thread) = launch_shape(len, sms)?;
        self.launch_kernel_config(function, config, len, |args| {
            build_args(args);
            args.arg(rows_per_thread);
        })
    }

    /// Launch a function with args provided by the `build_args` closure, with an explicit
    /// [`LaunchConfig`], for kernels which need specific grid and shared memory configuration.
    pub fn launch_kernel_config<'a, F>(
        &'a mut self,
        function: &'a CudaFunction,
        cfg: LaunchConfig,
        len: usize,
        build_args: F,
    ) -> VortexResult<()>
    where
        F: FnOnce(&mut LaunchArgs<'a>),
    {
        let mut launcher = self.launch_builder(function);
        build_args(&mut launcher);

        let event_flags = self.strategy.event_flags();
        if let Some(events) = launch_cuda_kernel_with_config(&mut launcher, cfg, event_flags)? {
            self.strategy.on_complete(&events, len)?;
        }
        Ok(())
    }

    /// Loads a CUDA kernel function by module name and ptype(s).
    ///
    /// # Arguments
    ///
    /// * `module_name` - Kernel source name without the `.cu` extension
    /// * `ptypes` - List of ptype strings for the kernel name
    ///
    /// # Errors
    ///
    /// Returns an error if kernel loading fails.
    pub fn load_function(&self, module_name: &str, ptypes: &[PType]) -> VortexResult<CudaFunction> {
        let type_suffixes: Vec<String> = ptypes.iter().map(|ptype| ptype.to_string()).collect();
        self.load_function_with_suffixes(
            module_name,
            type_suffixes
                .iter()
                .map(|t| t.as_str())
                .collect::<Vec<_>>()
                .as_slice(),
        )
    }

    /// Loads a CUDA kernel function by module name and type suffixes.
    ///
    /// This is a lower-level version of [`load_function`][Self::load_function] that accepts
    /// string suffixes directly, useful for types that don't have a `PType` (e.g., i128, i256).
    ///
    /// # Arguments
    ///
    /// * `module_name` - Kernel source name without the `.cu` extension
    /// * `type_suffixes` - List of type suffix strings for the kernel name
    ///
    /// # Errors
    ///
    /// Returns an error if kernel loading fails.
    pub(crate) fn load_function_with_suffixes(
        &self,
        module_name: &str,
        type_suffixes: &[&str],
    ) -> VortexResult<CudaFunction> {
        self.cuda_session
            .load_function_with_suffixes(module_name, type_suffixes)
    }

    /// Returns a launch builder for a CUDA kernel function.
    ///
    /// Arguments can be added to the kernel launch with `.arg(&buffer)`. Buffers written by the
    /// kernel must be passed with `.arg(&mut buffer)` so their writes are tracked.
    ///
    /// # Arguments
    ///
    /// * `func` - CUDA kernel function to launch
    pub fn launch_builder<'a>(&'a self, func: &'a CudaFunction) -> LaunchArgs<'a> {
        self.stream.launch_builder(func)
    }

    /// Allocates a typed buffer on the GPU.
    pub fn device_alloc<T: DeviceRepr + Send + Sync + 'static>(
        &self,
        len: usize,
    ) -> VortexResult<CudaSlice<T>> {
        self.stream.device_alloc(len)
    }

    /// Copies host data to the device.
    ///
    /// Callers can reuse or free `data` on return: non-empty uploads wait for the payload copy
    /// (and any preceding work on this stream) to finish before returning. Tail-padding zeroing is
    /// enqueued afterward on this stream and may still be in flight; later work on this stream and
    /// tracked reads on other streams are ordered after it.
    pub fn copy_to_device<T>(&self, data: &[T]) -> VortexResult<BufferHandle>
    where
        T: DeviceRepr + ValidAsZeroBits + Debug + Send + Sync + 'static,
    {
        self.stream.copy_to_device(data)
    }

    /// Uploads small host descriptors or constant tables via the session's pooled page-locked
    /// buffers so enqueueing the H2D DMA never synchronizes this CUDA stream.
    pub(crate) fn clone_htod_pooled<T>(&self, values: &[T]) -> VortexResult<CudaSlice<T>>
    where
        T: DeviceRepr + ValidAsZeroBits + Send + Sync + 'static,
    {
        let byte_len = size_of_val(values);
        let mut device = self.device_alloc::<T>(values.len())?;
        if byte_len == 0 {
            return Ok(device);
        }
        if byte_len > 64 * 1024 {
            self.stream
                .memcpy_htod_borrowed(values, &mut device)
                .map_err(vortex::error::VortexError::external)?;
            return Ok(device);
        }
        let mut pinned = self.cuda_session.pinned_buffer_pool().get(byte_len)?;
        // SAFETY: `T: DeviceRepr` is `Copy` plain data, so `values` spans `byte_len` initialized
        // bytes, and `T: ValidAsZeroBits` accepts any written byte pattern.
        let src_bytes =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        pinned.as_mut_slice().copy_from_slice(src_bytes);
        let mut dst_bytes = unsafe { device.transmute_mut::<u8>(byte_len) }
            .ok_or_else(|| vortex_err!("pooled upload view extent mismatch"))?;
        pinned.copy_to_device(&self.stream, 0..byte_len, &mut dst_bytes)?;
        Ok(device)
    }

    /// Ensures a buffer is resident on the device, copying from host if necessary.
    ///
    /// If the buffer is already on the device it is returned as-is. Otherwise copies from host
    /// to device like [`copy_to_device`](Self::copy_to_device), preserving the source alignment
    /// with a metadata-only update.
    ///
    /// # Errors
    ///
    /// Returns an error if the transfer fails or the device allocation cannot satisfy the source
    /// alignment. No additional copy is performed to realign the buffer.
    pub fn ensure_on_device(&self, handle: BufferHandle) -> VortexResult<BufferHandle> {
        if handle.is_on_device() {
            return Ok(handle);
        }
        let host_buffer = handle
            .as_host_opt()
            .ok_or_else(|| vortex_err!("Buffer is not on host"))?
            .clone();
        let alignment = host_buffer.alignment();
        self.stream
            .copy_to_device(host_buffer.as_ref())?
            .ensure_aligned(alignment)
    }

    /// Returns a reference to the underlying [`VortexCudaStream`].
    ///
    /// Through [`Deref`][std::ops::Deref], this also provides access to the
    /// inner [`Arc<CudaStream>`] and all of its stream methods.
    pub fn stream(&self) -> &VortexCudaStream {
        &self.stream
    }

    /// Returns the Vortex session backing this CUDA execution context.
    pub(crate) fn session(&self) -> &vortex::session::VortexSession {
        self.ctx.session()
    }

    /// Returns the current dispatch mode.
    pub fn dispatch_mode(&self) -> CudaDispatchMode {
        self.dispatch_mode
    }

    /// Returns a reference to the CUDA session.
    pub(crate) fn cuda_session(&self) -> &CudaSession {
        &self.cuda_session
    }

    /// Get a handle to the exporter that can convert arrays into `ArrowDeviceArray`.
    pub fn exporter(&self) -> &Arc<dyn ExportDeviceArray> {
        self.cuda_session.export_device_array()
    }

    pub fn synchronize_stream(&self) -> VortexResult<()> {
        self.stream
            .synchronize()
            .map_err(|e| vortex_err!("cuda error: {e}"))
    }
}

/// Support trait for CUDA-accelerated decompression of arrays.
///
/// # Execution model
///
/// Work is enqueued onto a single CUDA stream and executes in FIFO order.
/// Kernel launches are synchronous fire-and-forget: They enqueue work and
/// return immediately. The returned [`Canonical`] may reference device buffers
/// with in-flight writes.
///
/// ## Borrowed vs. pooled host memory
///
/// Borrowed host slices can be reused as soon as [`CudaExecutionCtx::copy_to_device`] returns:
/// non-empty uploads synchronize the stream after the payload copy so CUDA no longer reads the
/// source, while any tail-padding zeroing enqueued afterward may remain in flight.
///
/// Copies from pooled pinned buffers can overlap with CPU work. The pool keeps the page-locked
/// allocation alive until the DMA transfer completes.
///
/// ## Synchronisation
///
/// To insert an explicit sync point, use `await_stream_callback`, which completes
/// when all preceding stream work — including in-flight kernels — has finished.
#[async_trait]
pub trait CudaExecute: 'static + Send + Sync + Debug {
    /// Executes the array on CUDA, returning a canonical array.
    ///
    /// # Errors
    ///
    /// Returns an error if execution fails on the GPU.
    async fn execute(&self, array: ArrayRef, ctx: &mut CudaExecutionCtx)
    -> VortexResult<Canonical>;
}

pub(crate) async fn execute_validity_cuda(
    validity: Validity,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Validity> {
    let Validity::Array(array) = validity else {
        return Ok(validity);
    };

    vortex_ensure_eq!(array.len(), len, "validity array length mismatch");
    vortex_ensure!(
        matches!(array.dtype(), DType::Bool(Nullability::NonNullable)),
        "validity array must be non-nullable boolean, got {}",
        array.dtype()
    );

    let canonical = array.execute_cuda(ctx).await?;
    let Canonical::Bool(bool_array) = canonical else {
        vortex_bail!("CUDA validity execution produced {}", canonical.dtype());
    };

    let BoolDataParts { bits, meta } = bool_array.into_data().into_parts(len);
    let bits = ctx.ensure_on_device(bits)?;
    Ok(Validity::Array(
        BoolArray::new_handle(bits, meta.offset(), meta.len(), Validity::NonNullable).into_array(),
    ))
}

pub(crate) fn execute_canonical_validity_cuda(
    canonical: Canonical,
    ctx: &mut CudaExecutionCtx,
) -> BoxFuture<'_, VortexResult<Canonical>> {
    async move {
        let validity_slot = match &canonical {
            Canonical::Bool(_) => Some(BoolSlots::VALIDITY_CHILD),
            Canonical::Primitive(_) => Some(PrimitiveSlots::VALIDITY_CHILD),
            Canonical::Decimal(_) => Some(DecimalSlots::VALIDITY_CHILD),
            Canonical::VarBinView(_) => Some(VarBinViewSlots::VALIDITY_CHILD),
            Canonical::List(_) => Some(ListViewSlots::VALIDITY_CHILD),
            Canonical::FixedSizeList(_) => Some(FixedSizeListSlots::VALIDITY_CHILD),
            Canonical::Struct(_) => Some(StructSlots::VALIDITY_CHILD),
            // These layouts delegate validity to their storage or type IDs, or have none.
            _ => None,
        };
        let mut array = canonical.into_array();
        let has_array_validity =
            validity_slot.is_some() && matches!(array.validity()?, Validity::Array(_));
        for index in 0..array.slots().len() {
            let Some(child) = array.slots()[index].clone() else {
                continue;
            };
            let replacement = if Some(index) == validity_slot && has_array_validity {
                if child.is::<Bool>() && !child.is_host() {
                    continue;
                }
                let validity =
                    execute_validity_cuda(Validity::Array(child), array.len(), ctx).await?;
                let Validity::Array(bits) = validity else {
                    vortex_bail!("array-backed CUDA validity must remain array-backed");
                };
                bits
            } else if child.is_canonical() {
                let child = child.execute::<Canonical>(ctx.execution_ctx())?;
                execute_canonical_validity_cuda(child, ctx)
                    .await?
                    .into_array()
            } else {
                continue;
            };
            if array.slots()[index]
                .as_ref()
                .is_some_and(|child| ArrayRef::ptr_eq(child, &replacement))
            {
                continue;
            }
            // SAFETY: CUDA validity execution changes only physical representation; the
            // child retains its logical values, dtype and length, and parent stats stay valid.
            array = unsafe { array.with_slot(index, replacement)? };
        }
        array.execute::<Canonical>(ctx.execution_ctx())
    }
    .boxed()
}

/// Extension trait for executing arrays on CUDA.
#[async_trait]
pub trait CudaArrayExt {
    /// Recursively walks the encoding tree, dispatching each layer to its
    /// registered [`CudaExecute`] implementation and returning a canonical array
    /// on the device.
    ///
    /// See [`CudaExecute`] for details on the execution model.
    ///
    /// Falls back to CPU execution if no CUDA support is registered for the
    /// encoding.
    async fn execute_cuda(self, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical>;
}

#[async_trait]
impl CudaArrayExt for ArrayRef {
    #[expect(clippy::unwrap_used)]
    async fn execute_cuda(self, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
        let array = self.optimize_ctx(&ctx.ctx)?;

        if array.encoding_id() == Struct.id() {
            let len = array.len();
            let StructDataParts {
                fields,
                struct_fields,
                validity,
                ..
            } = array.try_downcast::<Struct>().unwrap().into_data_parts();

            let mut cuda_fields = Vec::with_capacity(fields.len());
            for field in fields.iter() {
                cuda_fields.push(field.clone().execute_cuda(ctx).await?.into_array());
            }

            return Ok(Canonical::Struct(StructArray::new(
                struct_fields.names().clone(),
                cuda_fields,
                len,
                validity,
            )));
        }

        // Extension arrays match AnyCanonical regardless of how their storage
        // is encoded, so the canonical early-return below would skip them with
        // the storage still compressed. Recurse into the storage so compressed
        // storage decodes on the GPU.
        if let Some(ext) = array.as_opt::<Extension>() {
            let storage = ext.storage_array().clone().execute_cuda(ctx).await?;
            return Ok(Canonical::Extension(ExtensionArray::new(
                ext.ext_dtype().clone(),
                storage.into_array(),
            )));
        }

        if array.is_canonical() || array.is_empty() {
            trace!(encoding = ?array.encoding_id(), "skipping canonical");
            let canonical = array.execute(&mut ctx.ctx)?;
            return execute_canonical_validity_cuda(canonical, ctx).await;
        }

        // Try all GPU execution strategies: fused dynamic dispatch, partial
        // fusion with subtree fallbacks, and single-kernel fallback.
        // If none succeed, fall back to CPU execution only when all buffers
        // remain host-resident.
        let gpu_error = match hybrid_dispatch::try_gpu_dispatch(&array, ctx).await {
            Ok(canonical) => return execute_canonical_validity_cuda(canonical, ctx).await,
            Err(e) => {
                debug!(
                    encoding = %array.encoding_id(),
                    error = %e,
                    "No GPU execution path available, falling back to CPU"
                );
                e
            }
        };

        if crate::DeviceAllocationFailure::is_in(&gpu_error) {
            return Err(gpu_error);
        }
        if ctx.require_gpu_decode() {
            return Err(
                gpu_error.with_context(format!("GPU decode required for {}", array.encoding_id()))
            );
        }
        if !array.is_host() {
            vortex_bail!(
                "GPU execution for encoding {} failed ({gpu_error}); CPU fallback with device-resident buffers is not supported",
                array.encoding_id()
            );
        }

        array.execute(&mut ctx.ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use rstest::rstest;
    use vortex::array::Canonical;
    use vortex::array::IntoArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::match_each_decimal_value_type;
    use vortex::array::validity::Validity;
    use vortex::buffer::Alignment;
    use vortex::buffer::Buffer;
    use vortex::dtype::DecimalDType;
    use vortex::dtype::DecimalType;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::error::vortex_err;
    use vortex_cuda_driver::PushKernelArg;
    use vortex_cuda_driver::sys::CUevent_flags;

    use crate::CanonicalCudaExt;
    use crate::CudaKernelEvents;
    use crate::CudaSession;
    use crate::LaunchStrategy;
    use crate::cuda_session;

    #[derive(Debug)]
    struct CountLaunches {
        record: bool,
        calls: AtomicUsize,
    }

    impl LaunchStrategy for CountLaunches {
        fn event_flags(&self) -> Option<CUevent_flags> {
            self.record.then_some(CUevent_flags::CU_EVENT_DEFAULT)
        }

        fn on_complete(&self, events: &CudaKernelEvents, len: usize) -> VortexResult<()> {
            assert_eq!(len, 1);
            events.duration()?;
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    #[rstest]
    #[case::events_disabled(false, 0)]
    #[case::events_enabled(true, 2)]
    #[crate::test]
    async fn optional_launch_events(
        #[case] record: bool,
        #[case] expected_callbacks: usize,
    ) -> VortexResult<()> {
        let strategy = Arc::new(CountLaunches {
            record,
            calls: AtomicUsize::new(0),
        });
        let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?
            .with_launch_strategy(Arc::<CountLaunches>::clone(&strategy));
        let mut ran_external = false;
        ctx.launch_external(1, || {
            ran_external = true;
            Ok(())
        })?;
        assert!(ran_external);

        let kernel = ctx.load_function("constant_numeric", &[PType::U32])?;
        let mut output = ctx.device_alloc::<u32>(1)?;
        ctx.launch_kernel(&kernel, 1, |args| {
            args.arg(&mut output).arg(&42u32).arg(&1u64);
        })?;
        let values = ctx
            .stream()
            .clone_dtoh(&output)
            .map_err(|e| vortex_err!("Failed to read kernel output: {e}"))?;
        assert_eq!(values, [42]);
        assert_eq!(strategy.calls.load(Ordering::Relaxed), expected_callbacks);
        Ok(())
    }

    #[rstest]
    #[case::i8(DecimalType::I8, 2)]
    #[case::i16(DecimalType::I16, 4)]
    #[case::i32(DecimalType::I32, 9)]
    #[case::i64(DecimalType::I64, 18)]
    #[case::i128(DecimalType::I128, 38)]
    #[case::i256(DecimalType::I256, 76)]
    #[crate::test]
    async fn ensure_on_device_preserves_decimal_alignment(
        #[case] values_type: DecimalType,
        #[case] precision: u8,
        #[values(0..4, 1..3, 0..0)] range: Range<usize>,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let expected = match_each_decimal_value_type!(values_type, |D| {
            let alignment = if range.start == 0 {
                Alignment::DEFAULT_ALIGNMENT
            } else {
                Alignment::of::<D>()
            };
            DecimalArray::new(
                Buffer::from_iter([D::default(); 4])
                    .aligned(alignment)
                    .slice(range),
                DecimalDType::new(precision, 0),
                Validity::NonNullable,
                ctx.execution_ctx(),
            )
        });
        let parts = expected.clone().into_data_parts();
        let alignment = parts.values.alignment();
        let values = ctx.ensure_on_device(parts.values)?;
        assert!(values.is_on_device());
        assert_eq!(values.alignment(), alignment);

        let allocation = Arc::clone(values.as_device_opt().expect("uploaded to CUDA"));
        let values = ctx.ensure_on_device(values)?;
        assert!(Arc::ptr_eq(
            &allocation,
            values.as_device_opt().expect("still on CUDA"),
        ));

        let actual = Canonical::Decimal(DecimalArray::try_new_handle(
            values,
            parts.values_type,
            parts.decimal_dtype,
            parts.validity,
            ctx.execution_ctx(),
        )?)
        .into_host(ctx.execution_ctx())
        .await?
        .into_array();
        assert_arrays_eq!(actual, expected.into_array(), ctx.execution_ctx());
        Ok(())
    }
}
