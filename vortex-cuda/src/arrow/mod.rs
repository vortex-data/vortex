// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module implements the Arrow C Device data interface extension for sharing GPU-resident
//! data.
//!
//! This is an extension to the Arrow C Data Interface.
//!
//! More documentation at <https://arrow.apache.org/docs/format/CDeviceDataInterface.html>

mod canonical;
#[cfg(test)]
mod dictionary_tests;
mod list_view;
mod offsets;
pub(crate) mod small_dict;
use std::collections::VecDeque;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_void;
use std::fmt::Debug;
use std::mem;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::ptr;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::ffi::FFI_ArrowSchema;
use async_trait::async_trait;
pub(crate) use canonical::CanonicalDeviceArrayExport;
pub(crate) use offsets::I32Offsets;
pub(crate) use offsets::i32_offset_overflow;
pub(crate) use offsets::i32_offsets_from_lengths;
use offsets::is_i32_offset_overflow;
use vortex::array::ArrayRef;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Dict;
use vortex::array::arrays::FixedSizeList;
use vortex::array::arrays::List;
use vortex::array::arrays::ListView;
use vortex::array::arrays::Struct;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex::array::arrays::list::ListArraySlotsExt;
use vortex::array::arrays::listview::ListViewArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::stream::SendableArrayStream;
use vortex::array::validity::Validity;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::DecimalType;
use vortex::dtype::PType;
use vortex::dtype::StructFields;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::current::CurrentThreadRuntime;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_cuda_driver::CudaEvent;
use vortex_cuda_driver::CudaStream;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::sys::CUevent as cudaEvent_t;

use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::DictionaryExport;
use crate::VarBinExportLayout;

mod arrow_c_abi {
    #![allow(dead_code)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(non_upper_case_globals)]
    #![allow(clippy::absolute_paths)]

    include!(concat!(env!("OUT_DIR"), "/arrow_c_abi.rs"));
}

pub use arrow_c_abi::ArrowArray;
pub use arrow_c_abi::ArrowDeviceArray;
pub use arrow_c_abi::ArrowDeviceArrayStream;
pub use arrow_c_abi::ArrowDeviceType;
use arrow_c_abi::ArrowSchema;

#[cfg(feature = "_test-harness")]
#[doc(hidden)]
pub mod test_harness {
    pub use crate::arrow::canonical::count_arrow_validity_nulls;
    pub use crate::arrow::canonical::repack_arrow_bitmap;
}

/// CUDA device memory.
pub const ARROW_DEVICE_CUDA: ArrowDeviceType = arrow_c_abi::ARROW_DEVICE_CUDA as ArrowDeviceType;

/// A pointer to a device-specific synchronization event, or null if synchronization is not needed.
pub type SyncEvent = *mut c_void;

impl ArrowArray {
    pub fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

impl ArrowDeviceArray {
    /// Create a released array with zeroed device metadata for callback output storage.
    pub fn empty() -> Self {
        Self {
            array: ArrowArray::empty(),
            device_id: 0,
            device_type: 0,
            sync_event: ptr::null_mut(),
            reserved: Default::default(),
        }
    }
}

unsafe impl Send for ArrowArray {}
unsafe impl Sync for ArrowArray {}
// SAFETY: `ArrowDeviceArray` adds POD device identifiers and an optional pointer to the
// `CUevent` owned by `ArrowArray`'s `PrivateData` (`CudaEvent`, which is `Send + Sync`).
unsafe impl Send for ArrowDeviceArray {}
unsafe impl Sync for ArrowDeviceArray {}

/// Releases exported children if exporting a sibling or constructing their parent fails.
struct PendingArrowChildren {
    children: Vec<ArrowArray>,
    dictionary: Option<ArrowArray>,
}

impl Drop for PendingArrowChildren {
    fn drop(&mut self) {
        for array in self.children.iter_mut().chain(self.dictionary.iter_mut()) {
            if let Some(release) = array.release {
                // SAFETY: The guard uniquely owns these exported arrays until they are
                // transferred to PrivateData. The callback releases their contents, not
                // the ArrowArray storage, which remains owned by the guard's containers.
                unsafe { release(array) };
            }
        }
    }
}

pub(crate) struct PrivateData {
    /// Hold a reference to the CudaStream so that it stays alive even after CudaExecutionCtx
    /// has been dropped.
    pub(crate) cuda_stream: Arc<CudaStream>,
    /// The single boxed slice which owns all buffers that the Rust code allocated on the device.
    #[allow(dead_code, reason = "buffers are retained for deferred drop")]
    pub(crate) buffers: Box<[Option<BufferHandle>]>,
    /// Boxed slice of buffer pointers. We return a pointer to the start of this allocation over
    /// the interface, so we hold it here so the Box contents are not freed.
    pub(crate) buffer_ptrs: Box<[*const c_void]>,
    pub(crate) export_event: CudaEvent,
    pub(crate) export_event_ptr: cudaEvent_t,
    pub(crate) children: Box<[*mut ArrowArray]>,
    pub(crate) dictionary: *mut ArrowArray,
}

impl PrivateData {
    /// Create private data for arrays that own buffers and child arrays but no dictionary.
    pub(crate) fn new(
        buffers: Vec<Option<BufferHandle>>,
        children: Vec<ArrowArray>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Box<Self>> {
        Self::new_with_dictionary(buffers, children, None, ctx)
    }

    /// Create private data and optionally own an Arrow dictionary child.
    pub(crate) fn new_with_dictionary(
        buffers: Vec<Option<BufferHandle>>,
        children: Vec<ArrowArray>,
        dictionary: Option<ArrowArray>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Box<Self>> {
        let mut pending_children = PendingArrowChildren {
            children,
            dictionary,
        };
        let buffers = buffers.into_boxed_slice();
        let buffer_ptrs: Box<[*const c_void]> = buffers
            .iter()
            .map(|buf| {
                match buf {
                    None => {
                        // null pointer
                        Ok(ptr::null())
                    }
                    Some(handle) => {
                        // The buffer may have been populated on a different pooled stream.
                        // Access it through the driver's stream-aware API so this export stream
                        // waits for pending writes before its Arrow sync event is recorded.
                        let view = handle.cuda_view::<u8>()?;
                        let (device_ptr, record_read) =
                            view.device_ptr(ctx.stream()).map_err(|err| {
                                VortexError::external(err)
                                    .with_context("Failed to access CUDA Arrow export buffer")
                            })?;
                        record_read.finish().map_err(|err| {
                            VortexError::external(err)
                                .with_context("Failed to track CUDA Arrow export buffer read")
                        })?;
                        usize::try_from(device_ptr)
                            .map(|ptr| ptr as *const c_void)
                            .map_err(|_| vortex_err!("CUDA device pointer does not fit in usize"))
                    }
                }
            })
            .collect::<VortexResult<Vec<_>>>()?
            .into_boxed_slice();

        let export_event = ctx
            .stream()
            .record_event(None)
            .map_err(|_| vortex_err!("failed to create CUDA export event"))?;

        let children = mem::take(&mut pending_children.children)
            .into_iter()
            .map(|array| Box::into_raw(Box::new(array)))
            .collect::<Box<[_]>>();
        let dictionary = pending_children
            .dictionary
            .take()
            .map(|array| Box::into_raw(Box::new(array)))
            .unwrap_or(ptr::null_mut());

        Ok(Box::new(Self {
            buffers,
            buffer_ptrs,
            cuda_stream: Arc::clone(ctx.stream()),
            children,
            dictionary,
            export_event_ptr: export_event.cu_event().cast(),
            export_event,
        }))
    }

    /// Return a stable pointer to the recorded CUDA export event handle.
    pub(crate) fn sync_event(&mut self) -> SyncEvent {
        (&raw mut self.export_event_ptr).cast()
    }
}

/// A Vortex array exported as an Arrow schema and Arrow Device array pair.
#[derive(Debug)]
pub struct ArrowDeviceArrayWithSchema {
    /// The Arrow C Data schema describing [`Self::array`].
    ///
    /// For top-level Vortex struct arrays this is an Arrow schema (a struct with one child per
    /// field). For top-level non-struct arrays this is a single Arrow field schema matching the
    /// column-shaped device array.
    pub schema: FFI_ArrowSchema,
    /// The Arrow C Device array containing the exported device-resident buffers.
    pub array: ArrowDeviceArray,
}

#[async_trait]
pub trait DeviceArrayExt {
    /// Export this array as an Arrow C Device array.
    ///
    /// The returned array owns any device buffers allocated during export. Call the embedded
    /// Arrow release callback when the consumer is done with the array.
    ///
    /// Arrow arrays are not self-describing, so callers that use this method directly must provide
    /// a matching schema out-of-band. Prefer [`Self::export_device_array_with_schema`] unless a
    /// consumer already has the CUDA export schema.
    async fn export_device_array(
        self,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArray>;

    /// Export this array as an Arrow C Device array together with its matching Arrow C schema.
    ///
    /// Arrow arrays are not self-describing: consumers need both the [`ArrowDeviceArray`] and an
    /// Arrow schema to interpret the buffer layout. This helper derives the schema that matches the
    /// CUDA device export layout and returns it alongside the device array.
    ///
    /// Top-level struct arrays are exported as table-like Arrow schemas and struct-shaped device
    /// arrays. Top-level non-struct arrays are exported as column-shaped field schemas and
    /// column-shaped device arrays; this method does not wrap them in a single-field struct.
    ///
    /// Decimal exports use the Arrow width implied by precision, with a minimum of 32 bits.
    async fn export_device_array_with_schema(
        self,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArrayWithSchema>;
}

#[async_trait]
impl DeviceArrayExt for ArrayRef {
    async fn export_device_array(
        self,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArray> {
        let exporter = Arc::clone(ctx.exporter());
        exporter.export_device_array(self, ctx).await
    }

    async fn export_device_array_with_schema(
        self,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArrayWithSchema> {
        let exporter = Arc::clone(ctx.exporter());
        exporter.export_device_array_with_schema(self, ctx).await
    }
}

/// POSIX EIO for Arrow stream producer/export failures.
const LIBC_EIO: c_int = 5;

/// POSIX EINVAL for invalid Arrow stream callback arguments or released streams.
const LIBC_EINVAL: c_int = 22;

#[derive(Debug, Clone, PartialEq)]
enum ArrowDeviceStreamSchema {
    Schema(Schema),
    Field(Field),
}

impl ArrowDeviceStreamSchema {
    /// Convert an Arrow C schema into the stream schema shape for `dtype`.
    fn from_ffi(schema: &FFI_ArrowSchema, dtype: &DType) -> VortexResult<Self> {
        if matches!(dtype, DType::Struct(..)) {
            Ok(Self::Schema(Schema::try_from(schema)?))
        } else {
            Ok(Self::Field(Field::try_from(schema)?))
        }
    }

    /// Convert a Vortex dtype into a stream schema when no stream array is available.
    ///
    /// This uses only the logical dtype, so it can differ from a non-empty stream's first-array
    /// schema for encodings the dtype does not capture: a dictionary column reports a plain field
    /// here but `DataType::Dictionary` once a concrete array is seen.
    fn from_dtype(dtype: &DType, ctx: &mut CudaExecutionCtx) -> VortexResult<Self> {
        let dtype = arrow_device_export_dtype(dtype);
        if let DType::Struct(struct_dtype, _) = &dtype {
            Ok(Self::Schema(Schema::new(
                arrow_device_export_struct_fields(struct_dtype, ctx)?,
            )))
        } else {
            let previous_integer = ctx.export_integer_type;
            let previous_decimal = ctx.export_decimal_type;
            ctx.export_integer_type = top_level_integer_target("", ctx);
            ctx.export_decimal_type = top_level_decimal_target("", ctx);
            let field = arrow_device_export_field("", &dtype, ctx);
            ctx.export_integer_type = previous_integer;
            ctx.export_decimal_type = previous_decimal;
            field.map(Self::Field)
        }
    }

    /// Export this stream schema as an owned Arrow C schema.
    fn to_ffi(&self) -> VortexResult<FFI_ArrowSchema> {
        match self {
            Self::Schema(schema) => Ok(FFI_ArrowSchema::try_from(schema)?),
            Self::Field(field) => Ok(FFI_ArrowSchema::try_from(field)?),
        }
    }
}

type ArrayStreamIterator = Box<dyn Iterator<Item = VortexResult<ArrayRef>>>;

struct DeviceArrayStreamPrivateData {
    array_iter: ArrayStreamIterator,
    fused: Option<crate::fused_filter::FusedStream>,
    memo_outcome: crate::fused_filter::FusedFilterOutcome,
    memo_request: Option<crate::fused_filter::FusedFilterRequest>,
    ctx: CudaExecutionCtx,
    /// Runtime used by Arrow stream callbacks to pull from `array_iter` and block on per-array
    /// CUDA exports. It must match the runtime that owns the underlying Vortex scan tasks so those
    /// tasks are polled while callbacks are producing arrays.
    runtime: CurrentThreadRuntime,
    dtype: DType,
    schema: Option<ArrowDeviceStreamSchema>,
    // Conditional projection uses the paired array/schema API, never Arrow stream callbacks.
    variable_batch_schema: bool,
    checked_schemas: VecDeque<ArrowDeviceStreamSchema>,
    pending_array: Option<ArrowDeviceArray>,
    /// Row slices of a pulled array still to export, in stream order (see
    /// `export_stream_array_splitting`).
    split_arrays: VecDeque<ArrayRef>,
    checked_arrays: VecDeque<ArrowDeviceArray>,
    checked_prepared: bool,
    checked_error: Option<Arc<VortexError>>,
    device_id: i64,
    last_error: Option<CString>,
    last_error_owner: Option<Arc<VortexError>>,
}

impl DeviceArrayStreamPrivateData {
    /// Clear the last stream error before a new callback invocation.
    fn clear_error(&mut self) {
        self.last_error = None;
        self.last_error_owner = None;
    }

    /// Store the last stream error and return the requested Arrow callback error code.
    ///
    /// Interior NUL bytes are replaced so `get_last_error` is never null while a non-zero status
    /// is reported.
    fn set_error(&mut self, error: impl ToString, code: c_int) -> c_int {
        let message = error.to_string().replace('\0', " ");
        self.last_error = Some(CString::new(message).unwrap_or_default());
        code
    }

    fn set_owned_error(&mut self, error: VortexError, code: c_int) -> c_int {
        let status = self.set_error(&error, code);
        self.last_error_owner = Some(Arc::new(error));
        status
    }

    /// Derive decoded schemas from the dtype without pulling a batch. Preserved dictionaries
    /// require the first array, held in `pending_array` for the following `get_next`.
    fn get_or_init_schema(&mut self) -> VortexResult<&ArrowDeviceStreamSchema> {
        if self.needs_checked_export() {
            self.prepare_checked_export()?;
        }
        if self.schema.is_none() {
            let first = if self.ctx.has_selective_dictionary_export()
                || self.ctx.cuda_session().dictionary_export() == DictionaryExport::Preserve
            {
                self.pull_array()
            } else {
                None
            };
            match first {
                Some(array) => {
                    self.pending_array = Some(self.export_stream_array_splitting(array?)?);
                }
                None => {
                    self.schema = Some(ArrowDeviceStreamSchema::from_dtype(
                        &self.dtype,
                        &mut self.ctx,
                    )?);
                }
            }
        }

        self.schema
            .as_ref()
            .ok_or_else(|| vortex_err!("ArrowDeviceArrayStream schema was not initialized"))
    }

    fn needs_checked_export(&self) -> bool {
        self.fused.is_some()
            || self.memo_request.is_some()
            || self.memo_outcome.input_rows != 0
            || !self.ctx.integer_export_fields.is_empty()
            || !self.ctx.decimal_export_fields.is_empty()
    }

    // A pin consumes the complete split. Submit all its natural blocks before the single
    // checked-store readback, and keep every Arrow owner private until validation succeeds.
    fn prepare_checked_export(&mut self) -> VortexResult<()> {
        if let Some(error) = &self.checked_error {
            return Err(Arc::clone(error).into());
        }
        if self.checked_prepared {
            return Ok(());
        }
        self.checked_prepared = true;
        self.ctx.defer_checked_output = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            loop {
                let array = self.next_array_unchecked()?;
                if array.array.release.is_none() {
                    break;
                }
                self.checked_arrays.push_back(array);
                if self.variable_batch_schema {
                    self.checked_schemas.push_back(
                        self.schema
                            .clone()
                            .ok_or_else(|| vortex_err!("missing fused batch schema"))?,
                    );
                }
            }
            self.ctx.defer_checked_output = false;
            self.runtime.block_on(self.ctx.validate_checked_output())
        }))
        .unwrap_or_else(|_| Err(vortex_err!("checked carrier export panicked")));
        self.ctx.defer_checked_output = false;
        if let Err(error) = result {
            self.ctx.discard_checked_output();
            for mut array in self.checked_arrays.drain(..) {
                release_device_array(&mut array);
            }
            self.checked_schemas.clear();
            let error = Arc::new(error);
            self.checked_error = Some(Arc::clone(&error));
            return Err(error.into());
        }
        if self.memo_outcome.input_rows != 0 {
            self.memo_outcome.batches = self.checked_arrays.len() as u64;
        }
        Ok(())
    }

    fn next_array(&mut self) -> VortexResult<ArrowDeviceArray> {
        if !self.needs_checked_export() {
            return self.next_array_unchecked();
        }
        self.prepare_checked_export()?;
        Ok(self
            .checked_arrays
            .pop_front()
            .unwrap_or_else(|| ArrowDeviceArray {
                device_id: self.device_id,
                device_type: ARROW_DEVICE_CUDA,
                ..ArrowDeviceArray::empty()
            }))
    }

    fn next_array_unchecked(&mut self) -> VortexResult<ArrowDeviceArray> {
        if let Some(array) = self.pending_array.take() {
            return Ok(array);
        }
        if let Some(array) = self.split_arrays.pop_front() {
            return self.export_stream_array_splitting(array);
        }
        match self.pull_array() {
            Some(array) => self.export_stream_array_splitting(array?),
            None => Ok(ArrowDeviceArray {
                device_id: self.device_id,
                device_type: ARROW_DEVICE_CUDA,
                ..ArrowDeviceArray::empty()
            }),
        }
    }

    fn pull_array(&mut self) -> Option<VortexResult<ArrayRef>> {
        let result = if let Some(fused) = &mut self.fused {
            fused.pull(self.array_iter.as_mut(), &self.runtime, &mut self.ctx)
        } else {
            self.array_iter.next()
        };
        match (&self.memo_request, result) {
            (Some(request), Some(Ok(array))) => Some(self.runtime.block_on(
                crate::fused_filter::plain_output(array, request, &mut self.ctx),
            )),
            (_, result) => result,
        }
    }

    /// Queue physical chunks and bisect batches whose offsets exceed i32. Preserved dictionaries
    /// can change schema across slices, and slicing a list need not shrink its child.
    fn export_stream_array_splitting(
        &mut self,
        mut array: ArrayRef,
    ) -> VortexResult<ArrowDeviceArray> {
        let splittable = self.ctx.cuda_session().dictionary_export() == DictionaryExport::Decode
            && !self.ctx.has_selective_dictionary_export()
            && !contains_list(&self.dtype);
        loop {
            // A selected scan can return multiple layout chunks in one stream item.
            if self.ctx.require_gpu_decode()
                && !array.is_empty()
                && let Some(chunks) = array.as_opt::<Chunked>()
            {
                for index in (1..chunks.nchunks()).rev() {
                    self.split_arrays.push_front(chunks.chunk(index).clone());
                }
                array = chunks.chunk(0).clone();
                continue;
            }
            match self.export_stream_array(array.clone()) {
                Err(error) if splittable && array.len() > 1 && is_i32_offset_overflow(&error) => {
                    let mid = array.len() / 2;
                    self.split_arrays.push_front(array.slice(mid..array.len())?);
                    array = array.slice(0..mid)?;
                }
                result => return result,
            }
        }
    }

    fn export_stream_array(&mut self, array: ArrayRef) -> VortexResult<ArrowDeviceArray> {
        vortex_ensure!(
            array.dtype() == &self.dtype || self.ctx.fused_export_active,
            "stream array dtype changed from {} to {}",
            self.dtype,
            array.dtype()
        );

        if self.ctx.cuda_session().dictionary_export() == DictionaryExport::Decode
            && !self.ctx.has_selective_dictionary_export()
            && !self.ctx.fused_export_active
        {
            self.get_or_init_schema()?;
            let mut device_array = self
                .runtime
                .block_on(array.export_device_array(&mut self.ctx))?;
            if let Err(error) = self.check_device(&device_array) {
                release_device_array(&mut device_array);
                return Err(error);
            }
            return Ok(device_array);
        }

        let ArrowDeviceArrayWithSchema {
            schema: ffi_schema,
            array: mut device_array,
        } = self
            .runtime
            .block_on(array.export_device_array_with_schema(&mut self.ctx))?;

        // The FFI schema releases itself on drop; rejected arrays need explicit release.
        if let Err(error) = self.check_device(&device_array) {
            release_device_array(&mut device_array);
            return Err(error);
        }
        let exported_schema = match ArrowDeviceStreamSchema::from_ffi(&ffi_schema, &self.dtype) {
            Ok(schema) => schema,
            Err(error) => {
                release_device_array(&mut device_array);
                return Err(error);
            }
        };
        if self.variable_batch_schema {
            self.schema = Some(exported_schema);
        } else if let Some(stream_schema) = &self.schema {
            if stream_schema != &exported_schema {
                release_device_array(&mut device_array);
                return Err(vortex_err!(
                    "stream array Arrow schema changed from {:?} to {:?}; an Arrow C device stream \
                     requires every array to share one schema, so chunks must not vary their \
                     encoding (for example a dictionary-encoded chunk among plain chunks)",
                    stream_schema,
                    exported_schema
                ));
            }
        } else {
            self.schema = Some(exported_schema);
        }
        Ok(device_array)
    }

    fn check_device(&self, device_array: &ArrowDeviceArray) -> VortexResult<()> {
        vortex_ensure_eq!(
            device_array.device_type,
            ARROW_DEVICE_CUDA,
            "stream array exported on non-CUDA device type"
        );
        vortex_ensure_eq!(
            device_array.device_id,
            self.device_id,
            "stream array moved from CUDA device"
        );
        Ok(())
    }
}

impl Drop for DeviceArrayStreamPrivateData {
    /// Release a first stream array if `get_schema` exported it and `get_next` never returned it.
    fn drop(&mut self) {
        if let Some(mut array) = self.pending_array.take() {
            release_device_array(&mut array);
        }
        for mut array in self.checked_arrays.drain(..) {
            release_device_array(&mut array);
        }
    }
}

/// Extension trait for exporting a Vortex array stream as an Arrow Device stream.
pub trait DeviceArrayStreamExt {
    /// Export this stream as an [`ArrowDeviceArrayStream`].
    ///
    /// Reuses one [`CudaExecutionCtx`] and rejects changes of device or Arrow schema.
    /// The returned stream owns the input; release it through its `release` callback.
    ///
    /// By default, the schema comes from the first batch, or the dtype for empty streams.
    /// With [`DictionaryExport::Decode`], it comes from the dtype without polling a batch;
    /// read/decode errors surface in `get_next`.
    ///
    /// Drive the returned stream from one thread. `runtime` must be the runtime that owns the
    /// underlying scan tasks and per-array exports.
    fn export_device_array_stream(
        self,
        session: &VortexSession,
        runtime: &CurrentThreadRuntime,
    ) -> VortexResult<ArrowDeviceArrayStream>;
}

impl DeviceArrayStreamExt for SendableArrayStream {
    /// Drive this stream on `runtime` and export it.
    fn export_device_array_stream(
        self,
        session: &VortexSession,
        runtime: &CurrentThreadRuntime,
    ) -> VortexResult<ArrowDeviceArrayStream> {
        let ctx = crate::CudaSession::create_execution_ctx(session)?;
        Ok(ArrowDeviceArrayStream::new(self, ctx, runtime))
    }
}

impl ArrowDeviceArrayStream {
    /// Read the current two-wave outcome after consuming the stream through EOF.
    ///
    /// # Safety
    /// This must be a live stream created by [`Self::new`] with its original private data.
    /// The caller must have exclusive access to the stream state across all copies
    /// for this call. No callback, including `get_last_error`, may run concurrently.
    pub unsafe fn fused_filter_outcome(&self) -> crate::fused_filter::FusedFilterOutcome {
        if self.private_data.is_null() {
            return Default::default();
        }
        // SAFETY: This live stream owns its private data until release.
        let private = unsafe { &*self.private_data.cast::<DeviceArrayStreamPrivateData>() };
        private
            .fused
            .as_ref()
            .map_or(private.memo_outcome, |f| f.outcome)
    }

    /// Consume one batch together with its schema. Required for conditional projection.
    /// A released array marks EOF. Ordinary Arrow callbacks reject variable-schema requests.
    ///
    /// # Safety
    /// This must be a live stream created by [`Self::new`] with its original private data.
    /// The caller must have exclusive access to that state for the call, including through
    /// any copies of the C stream, and must keep the runtime alive.
    pub unsafe fn next_fused_batch(&mut self) -> VortexResult<ArrowDeviceArrayWithSchema> {
        // SAFETY: This library-owned stream retains its private state until release.
        let state = unsafe { device_stream_private_data(self) }
            .ok_or_else(|| vortex_err!("released fused stream"))?;
        let mut array = state.next_array()?;
        let schema = if array.array.release.is_none() {
            Ok(FFI_ArrowSchema::empty())
        } else {
            state
                .checked_schemas
                .pop_front()
                .or_else(|| state.schema.clone())
                .ok_or_else(|| vortex_err!("missing fused batch schema"))
                .and_then(|s| s.to_ffi())
        };
        match schema {
            Ok(schema) => Ok(ArrowDeviceArrayWithSchema { schema, array }),
            Err(error) => {
                release_device_array(&mut array);
                Err(error)
            }
        }
    }

    /// Like [`DeviceArrayStreamExt::export_device_array_stream`], using an owned execution context.
    pub fn new(
        array_stream: SendableArrayStream,
        mut ctx: CudaExecutionCtx,
        runtime: &CurrentThreadRuntime,
    ) -> Self {
        let dtype = ctx.fused_filter.as_ref().map_or_else(
            || array_stream.dtype().clone(),
            |r| r.output_dtype(array_stream.dtype()),
        );
        let metadata = array_stream.source_metadata();
        let resident = metadata
            .as_ref()
            .and_then(|m| m.downcast_ref::<crate::file::ResidentScanRequest>());
        let mut memo_outcome = crate::fused_filter::FusedFilterOutcome::default();
        let mut memo_request = None;
        let variable_batch_schema = ctx
            .fused_filter
            .as_ref()
            .is_some_and(|r| !r.filter_only_fields.is_empty());
        let fused = ctx.fused_filter.take().and_then(|request| {
            let mut fields = request.field_key();
            if let Some(projection) = &request.projected_fields {
                fields.push("<projection>".to_owned());
                fields.extend(projection.iter().cloned());
            }
            let plan = resident.and_then(|r| r.plan(&ctx, fields));
            let reason = if ctx.cuda_session().integration_options().fused_decline_memo {
                plan.as_ref().and_then(|p| p.lock().memo(&request))
            } else {
                None
            };
            if let Some(reason) = reason {
                memo_outcome.selection_unprofitable = reason.ends_with("max_selectivity");
                memo_outcome.input_rows = resident.map_or(0, |r| r.rows());
                memo_outcome.survivors = memo_outcome.input_rows;
                tracing::trace!(
                    rows = memo_outcome.input_rows,
                    %reason,
                    "reusing fused filter decline"
                );
                if request.projected_fields.is_some() || !request.equalities.is_empty() {
                    memo_request = Some(request);
                }
                None
            } else {
                Some(crate::fused_filter::FusedStream::new(plan, request))
            }
        });
        ctx.fused_export_active = fused.is_some() || memo_request.is_some();
        let array_iter: ArrayStreamIterator =
            if fused.as_ref().is_some_and(|f| f.uses_prepared_batches) {
                // The original lazy stream is dropped before its first poll: no layout preparation,
                // expression execution, reader uploads, or generic export runs on a cache hit.
                drop(array_stream);
                Box::new(std::iter::empty())
            } else if fused.is_none()
                && let Some(batches) = resident.and_then(|r| r.cached_batches(&ctx))
            {
                drop(array_stream);
                Box::new((0..batches.len()).map(move |index| Ok(batches[index].clone())))
            } else if fused.is_none()
                && let Some(resident) = resident.filter(|r| r.can_cache_batches(&ctx)).cloned()
            {
                Box::new(CachingResidentArrayIter {
                    inner: Box::new(runtime.block_on_stream(array_stream)),
                    resident: Some(resident),
                    recorded: Vec::new(),
                })
            } else {
                Box::new(runtime.block_on_stream(array_stream))
            };
        let private_data = Box::new(DeviceArrayStreamPrivateData {
            device_id: ctx.stream().context().ordinal() as i64,
            array_iter,
            fused,
            memo_outcome,
            memo_request,
            ctx,
            runtime: runtime.clone(),
            dtype,
            schema: None,
            variable_batch_schema,
            checked_schemas: VecDeque::new(),
            pending_array: None,
            split_arrays: VecDeque::new(),
            checked_arrays: VecDeque::new(),
            checked_prepared: false,
            checked_error: None,
            last_error: None,
            last_error_owner: None,
        });

        Self {
            device_type: ARROW_DEVICE_CUDA,
            get_schema: Some(device_stream_get_schema),
            get_next: Some(device_stream_get_next),
            get_last_error: Some(device_stream_get_last_error),
            release: Some(device_stream_release),
            private_data: Box::into_raw(private_data).cast(),
        }
    }
}

struct CachingResidentArrayIter {
    inner: ArrayStreamIterator,
    resident: Option<crate::file::ResidentScanRequest>,
    recorded: Vec<ArrayRef>,
}

impl Iterator for CachingResidentArrayIter {
    type Item = VortexResult<ArrayRef>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some(Ok(array)) => {
                if self.resident.is_some() {
                    self.recorded.push(array.clone());
                }
                Some(Ok(array))
            }
            Some(Err(err)) => {
                self.resident = None;
                self.recorded.clear();
                Some(Err(err))
            }
            None => {
                if let Some(resident) = self.resident.take() {
                    resident.store_batches(mem::take(&mut self.recorded).into());
                }
                None
            }
        }
    }
}

/// Whether `dtype` may nest a list-like child (list, map, union or variant) anywhere, through
/// struct fields and extension storage.
fn contains_list(dtype: &DType) -> bool {
    match dtype {
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_) => false,
        DType::Struct(fields, _) => fields.fields().any(|field| contains_list(&field)),
        DType::Extension(ext) => contains_list(ext.storage_dtype()),
        _ => true,
    }
}

/// Returns the stream state stored in `private_data`.
unsafe fn device_stream_private_data<'a>(
    stream: *mut ArrowDeviceArrayStream,
) -> Option<&'a mut DeviceArrayStreamPrivateData> {
    let stream = unsafe { stream.as_mut()? };
    unsafe {
        stream
            .private_data
            .cast::<DeviceArrayStreamPrivateData>()
            .as_mut()
    }
}

/// Release an Arrow C schema if it is live.
pub fn release_schema(schema: &mut FFI_ArrowSchema) {
    if let Some(release) = schema.release() {
        unsafe { release(schema) };
    }
}

/// Release an Arrow device array if it is live.
pub fn release_device_array(array: &mut ArrowDeviceArray) {
    if let Some(release) = array.array.release {
        unsafe { release(&raw mut array.array) };
    }
}

/// Write the stream's Arrow schema, deriving it from the dtype or first array as needed.
unsafe extern "C" fn device_stream_get_schema(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    let Some(state) = (unsafe { device_stream_private_data(stream) }) else {
        return LIBC_EINVAL;
    };
    state.clear_error();
    if state.variable_batch_schema {
        return state.set_error(
            "conditional projection requires next_fused_batch",
            LIBC_EINVAL,
        );
    }

    if out.is_null() {
        return state.set_error("null ArrowSchema output", LIBC_EINVAL);
    }

    let result = catch_unwind(AssertUnwindSafe(|| -> VortexResult<()> {
        let schema = state.get_or_init_schema()?.to_ffi()?;
        // SAFETY: out is non-null; the caller provides writable ArrowSchema storage.
        unsafe { ptr::write(out.cast::<FFI_ArrowSchema>(), schema) };
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => state.set_owned_error(err, LIBC_EIO),
        Err(_) => state.set_error("panic in ArrowDeviceArrayStream::get_schema", LIBC_EIO),
    }
}

/// Write the next exported Arrow device array, or a released array at end of stream.
unsafe extern "C" fn device_stream_get_next(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowDeviceArray,
) -> c_int {
    let Some(state) = (unsafe { device_stream_private_data(stream) }) else {
        return LIBC_EINVAL;
    };
    state.clear_error();
    if state.variable_batch_schema {
        return state.set_error(
            "conditional projection requires next_fused_batch",
            LIBC_EINVAL,
        );
    }

    if out.is_null() {
        return state.set_error("null ArrowDeviceArray output", LIBC_EINVAL);
    }

    let result = catch_unwind(AssertUnwindSafe(|| -> VortexResult<()> {
        let array = state.next_array()?;
        // SAFETY: out is non-null; the caller provides writable ArrowDeviceArray storage.
        unsafe { ptr::write(out, array) };
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => state.set_owned_error(err, LIBC_EIO),
        Err(_) => state.set_error("panic in ArrowDeviceArrayStream::get_next", LIBC_EIO),
    }
}

/// Return the most recent callback error message, or null if no error is stored.
unsafe extern "C" fn device_stream_get_last_error(
    stream: *mut ArrowDeviceArrayStream,
) -> *const c_char {
    let Some(state) = (unsafe { device_stream_private_data(stream) }) else {
        return ptr::null();
    };

    state
        .last_error
        .as_ref()
        .map_or(ptr::null(), |error| error.as_ptr())
}

/// Free the stream state and null its callbacks. The null `release` makes a second call a no-op.
unsafe extern "C" fn device_stream_release(stream: *mut ArrowDeviceArrayStream) {
    let Some(stream_ref) = (unsafe { stream.as_mut() }) else {
        return;
    };
    if stream_ref.release.is_none() {
        return;
    }

    stream_ref.get_schema = None;
    stream_ref.get_next = None;
    stream_ref.get_last_error = None;
    stream_ref.release = None;

    let private_data = mem::replace(&mut stream_ref.private_data, ptr::null_mut());
    if !private_data.is_null() {
        drop(catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(
                private_data.cast::<DeviceArrayStreamPrivateData>(),
            ));
        })));
    }
}

/// Build the Arrow C schema that describes the exported device array.
pub(crate) fn arrow_schema_for_array(
    array: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<FFI_ArrowSchema> {
    if !ctx.has_selective_dictionary_export()
        && ctx.cuda_session().dictionary_export() == DictionaryExport::Decode
    {
        return ArrowDeviceStreamSchema::from_dtype(array.dtype(), ctx)?.to_ffi();
    }

    if let Some(struct_array) = array.as_opt::<Struct>() {
        return Ok(FFI_ArrowSchema::try_from(Schema::new(
            arrow_device_export_struct_fields_for_array(
                struct_array.names().iter(),
                struct_array.iter_unmasked_fields(),
                ctx,
            )?,
        ))?);
    }

    Ok(FFI_ArrowSchema::try_from(
        arrow_device_export_field_for_array("", array, ctx)?,
    )?)
}

/// Build struct fields from a logical dtype when no concrete child arrays are available.
fn arrow_device_export_struct_fields(
    struct_dtype: &StructFields,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Vec<Field>> {
    let mut fields = Vec::with_capacity(struct_dtype.nfields());
    for (field_name, field_dtype) in struct_dtype.names().iter().zip(struct_dtype.fields()) {
        let previous_integer = ctx.export_integer_type;
        ctx.export_integer_type = top_level_integer_target(field_name.as_ref(), ctx);
        let previous = ctx.export_decimal_type;
        ctx.export_decimal_type = top_level_decimal_target(field_name.as_ref(), ctx);
        let field = arrow_device_export_field(field_name.as_ref(), &field_dtype, ctx);
        ctx.export_integer_type = previous_integer;
        ctx.export_decimal_type = previous;
        fields.push(field?);
    }
    Ok(fields)
}

/// Build struct fields from concrete arrays so nested encodings like dictionaries are preserved.
fn arrow_device_export_struct_fields_for_array<'a>(
    names: impl IntoIterator<Item = &'a vortex::dtype::FieldName>,
    fields: impl IntoIterator<Item = &'a ArrayRef>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Vec<Field>> {
    names
        .into_iter()
        .zip(fields)
        .map(|(name, array)| {
            let preserve_dictionary =
                preserve_top_level_string_dictionary(name.as_ref(), array, ctx)?;
            let previous_integer = ctx.export_integer_type;
            ctx.export_integer_type = top_level_integer_target(name.as_ref(), ctx);
            let previous_decimal = ctx.export_decimal_type;
            let previous_dictionary = ctx.export_preserve_dictionary;
            ctx.export_decimal_type = top_level_decimal_target(name.as_ref(), ctx);
            ctx.export_preserve_dictionary = preserve_dictionary;
            let field = arrow_device_export_field_for_array(name.as_ref(), array, ctx);
            ctx.export_integer_type = previous_integer;
            ctx.export_decimal_type = previous_decimal;
            ctx.export_preserve_dictionary = previous_dictionary;
            field
        })
        .collect()
}

pub(crate) fn top_level_integer_target(name: &str, ctx: &CudaExecutionCtx) -> Option<PType> {
    (ctx.export_field_depth == 0)
        .then(|| {
            ctx.integer_export_fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, target)| *target)
        })
        .flatten()
}

pub(crate) fn top_level_decimal_target(name: &str, ctx: &CudaExecutionCtx) -> Option<DecimalType> {
    (ctx.export_field_depth == 0)
        .then(|| {
            ctx.decimal_export_fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, target)| *target)
        })
        .flatten()
}

/// Schema and buffer export must make exactly the same preservation decision.
pub(crate) fn preserve_top_level_string_dictionary(
    name: &str,
    array: &ArrayRef,
    ctx: &CudaExecutionCtx,
) -> VortexResult<bool> {
    if !ctx.cuda_session().integration_options().engine_types {
        return Ok(false);
    }
    let Some(fields) = &ctx.dictionary_export_fields else {
        return Ok(ctx.cuda_session().dictionary_export() == DictionaryExport::Preserve);
    };
    if ctx.export_field_depth != 0 || !fields.iter().any(|field| field == name) {
        return Ok(false);
    }
    let Some(dict) = array.as_opt::<Dict>() else {
        return Ok(false);
    };
    if dict.values().as_opt::<Dict>().is_some() || !matches!(dict.values().dtype(), DType::Utf8(_))
    {
        return Ok(false);
    }
    // This shape constructs fill_null in Dict::validity(), which has no CUDA executor.
    Ok(!matches!(
        (dict.codes().validity()?, dict.values().validity()?),
        (Validity::Array(_), Validity::Array(_))
    ))
}

/// Build the Arrow field matching how this concrete array will be exported.
fn arrow_device_export_field_for_array(
    name: impl AsRef<str>,
    array: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Field> {
    let name = name.as_ref();

    if ctx.export_integer_type.is_some() || !ctx.preserve_dictionary() {
        return arrow_device_export_field(name, &arrow_device_export_dtype(array.dtype()), ctx);
    }
    if let Some(dict) = array.as_opt::<Dict>() {
        let codes_dtype = arrow_device_export_dictionary_codes_dtype(dict.codes().dtype())?;
        let codes_type = arrow_device_export_field("", &codes_dtype, ctx)?
            .data_type()
            .clone();
        let values_type = arrow_device_export_field_for_array("", dict.values(), ctx)?
            .data_type()
            .clone();
        return Ok(Field::new(
            name,
            DataType::Dictionary(Box::new(codes_type), Box::new(values_type)),
            array.dtype().is_nullable(),
        ));
    }

    if let Some(struct_array) = array.as_opt::<Struct>() {
        ctx.export_field_depth += 1;
        let children = arrow_device_export_struct_fields_for_array(
            struct_array.names().iter(),
            struct_array.iter_unmasked_fields(),
            ctx,
        );
        ctx.export_field_depth -= 1;
        return Ok(Field::new(
            name,
            DataType::Struct(children?.into()),
            array.dtype().is_nullable(),
        ));
    }

    let mut list_field = |elements: &ArrayRef| {
        ctx.export_field_depth += 1;
        let element =
            arrow_device_export_field_for_array(Field::LIST_FIELD_DEFAULT_NAME, elements, ctx);
        ctx.export_field_depth -= 1;
        Ok(Field::new_list(name, element?, array.dtype().is_nullable()))
    };
    if let Some(list) = array.as_opt::<List>() {
        return list_field(list.elements());
    }

    if let Some(list) = array.as_opt::<ListView>() {
        return list_field(list.elements());
    }

    if let Some(list) = array.as_opt::<FixedSizeList>() {
        return list_field(list.elements());
    }

    arrow_device_export_field(name, &arrow_device_export_dtype(array.dtype()), ctx)
}

/// Return the signed dictionary code dtype used by Arrow Device export.
fn arrow_device_export_dictionary_codes_dtype(codes_dtype: &DType) -> VortexResult<DType> {
    // cuDF's Arrow Device importer only accepts signed dictionary indices.
    let ptype = match codes_dtype.as_ptype() {
        PType::U8 => PType::I16,
        PType::U16 => PType::I32,
        PType::U32 | PType::U64 => PType::I64,
        ptype @ (PType::I8 | PType::I16 | PType::I32 | PType::I64) => ptype,
        ptype => {
            return Err(vortex_err!("dictionary codes must be integer, got {ptype}"));
        }
    };

    Ok(DType::Primitive(ptype, codes_dtype.nullability()))
}

/// Build the Arrow field for a dtype-only export schema fallback.
fn arrow_device_export_field(
    name: impl AsRef<str>,
    dtype: &DType,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Field> {
    if let Some(target) = ctx.export_integer_type {
        let dtype = DType::Primitive(target, dtype.nullability());
        return ctx
            .execution_ctx()
            .session()
            .arrow()
            .to_arrow_field(name.as_ref(), &dtype);
    }
    if let (Some(target), DType::Decimal(decimal, _)) = (ctx.export_decimal_type, dtype) {
        let (precision, data_type) = match target {
            DecimalType::I32 => (
                9,
                DataType::Decimal32(decimal.precision().min(9), decimal.scale()),
            ),
            DecimalType::I64 => (
                18,
                DataType::Decimal64(decimal.precision().min(18), decimal.scale()),
            ),
            _ => vortex_bail!("physical decimal export supports only i32/i64"),
        };
        vortex_ensure!(
            decimal.scale() <= precision,
            "decimal export scale exceeds precision"
        );
        return Ok(Field::new(name.as_ref(), data_type, dtype.is_nullable()));
    }
    let field = ctx
        .execution_ctx()
        .session()
        .arrow()
        .to_arrow_field(name.as_ref(), dtype)?;

    let data_type = match (ctx.cuda_session().varbin_export_layout(), dtype) {
        (VarBinExportLayout::VarBin, DType::Utf8(_)) => DataType::Utf8,
        (VarBinExportLayout::VarBin, DType::Binary(_)) => DataType::Binary,
        (VarBinExportLayout::VarBinView, DType::Utf8(_)) => DataType::Utf8View,
        (VarBinExportLayout::VarBinView, DType::Binary(_)) => DataType::BinaryView,
        (_, DType::Decimal(decimal_dtype, _)) => {
            arrow_device_export_decimal_data_type(*decimal_dtype)
        }
        (_, DType::Struct(struct_dtype, _)) => {
            ctx.export_field_depth += 1;
            let children = arrow_device_export_struct_fields(struct_dtype, ctx);
            ctx.export_field_depth -= 1;
            DataType::Struct(children?.into())
        }
        // List elements are exported through the same layout-dependent paths as top-level
        // arrays, so their fields must be rebuilt recursively. Without this, an element such
        // as Utf8 would keep `to_arrow_field`'s Utf8View mapping while the data is exported
        // with the offset-based layout.
        (_, DType::List(element_dtype, _)) => {
            ctx.export_field_depth += 1;
            let element =
                arrow_device_export_field(Field::LIST_FIELD_DEFAULT_NAME, element_dtype, ctx);
            ctx.export_field_depth -= 1;
            DataType::List(Arc::new(element?))
        }
        _ => return Ok(field),
    };

    Ok(
        Field::new(field.name().clone(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

/// Return the Arrow decimal type with the device-export physical width.
fn arrow_device_export_decimal_data_type(decimal_dtype: DecimalDType) -> DataType {
    match cuda_decimal_value_type(decimal_dtype) {
        DecimalType::I32 => DataType::Decimal32(decimal_dtype.precision(), decimal_dtype.scale()),
        DecimalType::I64 => DataType::Decimal64(decimal_dtype.precision(), decimal_dtype.scale()),
        DecimalType::I128 => DataType::Decimal128(decimal_dtype.precision(), decimal_dtype.scale()),
        DecimalType::I256 => DataType::Decimal256(decimal_dtype.precision(), decimal_dtype.scale()),
        decimal_type => unreachable!("unsupported decimal value type {decimal_type}"),
    }
}

/// Return the decimal storage width Arrow expects for a precision.
pub(crate) fn cuda_decimal_value_type(decimal_dtype: DecimalDType) -> DecimalType {
    match decimal_dtype.precision() {
        1..=9 => DecimalType::I32,
        10..=18 => DecimalType::I64,
        19..=38 => DecimalType::I128,
        39..=76 => DecimalType::I256,
        p => unreachable!("precision {p} is invalid for a DecimalDType"),
    }
}

/// Adapt Vortex logical dtypes to the Arrow Device layout this exporter emits.
fn arrow_device_export_dtype(dtype: &DType) -> DType {
    match dtype {
        DType::List(element, nullability) => {
            DType::List(Arc::new(arrow_device_export_dtype(element)), *nullability)
        }
        DType::FixedSizeList(element, _, nullability) => {
            DType::List(Arc::new(arrow_device_export_dtype(element)), *nullability)
        }
        DType::Struct(fields, nullability) => DType::Struct(
            StructFields::new(
                fields.names().clone(),
                fields
                    .fields()
                    .map(|dtype| arrow_device_export_dtype(&dtype))
                    .collect(),
            ),
            *nullability,
        ),
        dtype => dtype.clone(),
    }
}

/// A type that can convert a Vortex array into an [`ArrowDeviceArray`].
#[async_trait]
pub trait ExportDeviceArray: Debug + Send + Sync + 'static {
    /// Export a Vortex array as an [`ArrowDeviceArray`].
    ///
    /// The Arrow Device Array is part of the Arrow C Device data interface extension to the Arrow
    /// specification. It enables passing Vortex arrays to other processes that consume Arrow
    /// arrays, such as cudf.
    ///
    /// See <https://arrow.apache.org/docs/format/CDeviceDataInterface.html>.
    async fn export_device_array(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArray>;

    /// Export a Vortex array as an [`ArrowDeviceArray`] with a matching Arrow C schema.
    async fn export_device_array_with_schema(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArrayWithSchema> {
        let schema = arrow_schema_for_array(&array, ctx)?;
        let array = self.export_device_array(array, ctx).await?;
        Ok(ArrowDeviceArrayWithSchema { schema, array })
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;
    use std::ffi::CStr;
    use std::mem;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use arrow_schema::DataType;
    use arrow_schema::ffi::FFI_ArrowSchema;
    use futures::stream;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::stream::ArrayStreamAdapter;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::error::vortex_err;
    use vortex::io::runtime::current::CurrentThreadRuntime;
    use vortex::session::VortexSession;
    use vortex_cuda_macros::test as cuda_test;

    use crate::CudaSession;
    use crate::arrow::ARROW_DEVICE_CUDA;
    use crate::arrow::ArrowArray;
    use crate::arrow::ArrowDeviceArray;
    use crate::arrow::ArrowDeviceArrayStream;
    use crate::arrow::ArrowSchema;
    use crate::arrow::DeviceArrayStreamExt;
    use crate::arrow::LIBC_EINVAL;
    use crate::arrow::PendingArrowChildren;
    use crate::arrow::PrivateData;
    use crate::arrow::release_device_array;
    use crate::arrow::release_schema;
    use crate::device_buffer::test_support::cuda_address;

    unsafe extern "C" fn count_release(array: *mut ArrowArray) {
        // SAFETY: The callback receives the live array created by counted_array.
        let array = unsafe { &mut *array };
        // SAFETY: counted_array transfers one Arc reference to private_data, released once here.
        let count = unsafe { Arc::from_raw(array.private_data.cast::<AtomicUsize>()) };
        count.fetch_add(1, Ordering::Relaxed);
        array.release = None;
        array.private_data = ptr::null_mut();
    }

    fn counted_array(count: &Arc<AtomicUsize>) -> ArrowArray {
        ArrowArray {
            release: Some(count_release),
            private_data: Arc::into_raw(Arc::clone(count)).cast_mut().cast(),
            ..ArrowArray::empty()
        }
    }

    #[test]
    fn pending_children_releases_children_and_dictionary() {
        let counts: [Arc<AtomicUsize>; 3] = from_fn(|_| Arc::new(AtomicUsize::new(0)));
        let pending = PendingArrowChildren {
            children: vec![
                counted_array(&counts[0]),
                ArrowArray::empty(),
                counted_array(&counts[1]),
            ],
            dictionary: Some(counted_array(&counts[2])),
        };

        drop(pending);

        for count in counts {
            assert_eq!(count.load(Ordering::Relaxed), 1);
            assert_eq!(Arc::strong_count(&count), 1);
        }
    }

    #[test]
    fn pending_children_releases_earlier_exports_on_error() {
        let count = Arc::new(AtomicUsize::new(0));
        let result = (|| -> VortexResult<()> {
            let mut pending = PendingArrowChildren {
                children: Vec::new(),
                dictionary: None,
            };
            let exports = [
                Ok(counted_array(&count)),
                Err(vortex_err!("child export failed")),
            ];
            for exported in exports {
                pending.children.push(exported?);
            }
            Ok(())
        })();

        assert!(result.is_err());
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(Arc::strong_count(&count), 1);
    }

    #[test]
    fn pending_children_transfers_ownership_without_releasing() {
        let counts: [Arc<AtomicUsize>; 3] = from_fn(|_| Arc::new(AtomicUsize::new(0)));
        let mut pending = PendingArrowChildren {
            children: vec![counted_array(&counts[0]), counted_array(&counts[1])],
            dictionary: Some(counted_array(&counts[2])),
        };
        let transferred = PendingArrowChildren {
            children: mem::take(&mut pending.children),
            dictionary: pending.dictionary.take(),
        };

        drop(pending);
        for count in &counts {
            assert_eq!(count.load(Ordering::Relaxed), 0);
            assert_eq!(Arc::strong_count(count), 2);
        }

        drop(transferred);
        for count in counts {
            assert_eq!(count.load(Ordering::Relaxed), 1);
            assert_eq!(Arc::strong_count(&count), 1);
        }
    }

    /// Copy a CUDA buffer to the host; requires a live array from this exporter.
    pub(super) fn private_data_buffer_bytes(
        array: &ArrowArray,
        index: usize,
    ) -> VortexResult<ByteBuffer> {
        // SAFETY: Only called on live arrays produced by our exporter, before their release.
        let private = unsafe { &*array.private_data.cast::<PrivateData>() };
        let buffer = private.buffers[index]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing exported buffer {index}"))?;
        assert!(index < usize::try_from(array.n_buffers)?);
        assert!(!array.buffers.is_null());
        // SAFETY: The live export exposes n_buffers readable buffer pointers.
        let exported_ptr = unsafe { *array.buffers.add(index) } as u64;
        assert_eq!(exported_ptr, cuda_address(buffer)?);
        buffer.try_to_host_sync()
    }

    pub(super) fn last_error(stream: &mut ArrowDeviceArrayStream) -> VortexResult<String> {
        let get_last_error = stream
            .get_last_error
            .ok_or_else(|| vortex_err!("stream missing get_last_error callback"))?;
        let error = unsafe { get_last_error(stream as *mut ArrowDeviceArrayStream) };
        Ok(if error.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(error) }
                .to_string_lossy()
                .into_owned()
        })
    }

    #[cuda_test]
    fn test_export_device_array_stream_schema_next_eos_release() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with::<CudaSession>();
        let array = PrimitiveArray::from_iter(0u32..5).into_array();
        let stream = array.to_array_stream().boxed();
        let mut device_stream = stream.export_device_array_stream(&session, &runtime)?;
        assert_eq!(device_stream.device_type, ARROW_DEVICE_CUDA);

        let mut schema = FFI_ArrowSchema::empty();
        let get_schema = device_stream
            .get_schema
            .ok_or_else(|| vortex_err!("stream missing get_schema callback"))?;
        let status = unsafe {
            get_schema(
                &raw mut device_stream,
                (&raw mut schema).cast::<ArrowSchema>(),
            )
        };
        assert_eq!(status, 0);
        let field = arrow_schema::Field::try_from(&schema)?;
        assert_eq!(field, arrow_schema::Field::new("", DataType::UInt32, false));

        let get_next = device_stream
            .get_next
            .ok_or_else(|| vortex_err!("stream missing get_next callback"))?;
        let mut first_array = ArrowDeviceArray::empty();
        let status = unsafe { get_next(&raw mut device_stream, &raw mut first_array) };
        assert_eq!(status, 0);
        assert_eq!(first_array.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(first_array.array.length, 5);
        assert!(first_array.array.release.is_some());

        assert_eq!(
            vortex::buffer::Buffer::<u32>::from_byte_buffer(private_data_buffer_bytes(
                &first_array.array,
                1
            )?)
            .as_slice(),
            &[0, 1, 2, 3, 4],
        );

        let mut eos = ArrowDeviceArray::empty();
        let status = unsafe { get_next(&raw mut device_stream, &raw mut eos) };
        assert_eq!(status, 0);
        assert_eq!(eos.device_type, ARROW_DEVICE_CUDA);
        assert!(eos.array.release.is_none());

        unsafe {
            release_device_array(&mut first_array);
            release_schema(&mut schema);
            let release = device_stream
                .release
                .ok_or_else(|| vortex_err!("stream missing release callback"))?;
            release(&raw mut device_stream);
            release(&raw mut device_stream);
        }
        assert!(device_stream.release.is_none());
        Ok(())
    }

    #[cuda_test]
    fn test_export_device_array_stream_empty_stream_schema_and_eos() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with::<CudaSession>();
        let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
        let stream =
            ArrayStreamAdapter::new(dtype, stream::empty::<VortexResult<ArrayRef>>()).boxed();
        let mut device_stream = stream.export_device_array_stream(&session, &runtime)?;

        let get_schema = device_stream
            .get_schema
            .ok_or_else(|| vortex_err!("stream missing get_schema callback"))?;
        let mut schema = FFI_ArrowSchema::empty();
        let status = unsafe {
            get_schema(
                &raw mut device_stream,
                (&raw mut schema).cast::<ArrowSchema>(),
            )
        };
        assert_eq!(status, 0);
        let field = arrow_schema::Field::try_from(&schema)?;
        assert_eq!(field, arrow_schema::Field::new("", DataType::UInt32, false));

        let get_next = device_stream
            .get_next
            .ok_or_else(|| vortex_err!("stream missing get_next callback"))?;
        let mut eos = ArrowDeviceArray::empty();
        let status = unsafe { get_next(&raw mut device_stream, &raw mut eos) };
        assert_eq!(status, 0);
        assert!(eos.array.release.is_none());

        unsafe {
            release_schema(&mut schema);
            let release = device_stream
                .release
                .ok_or_else(|| vortex_err!("stream missing release callback"))?;
            release(&raw mut device_stream);
        }
        Ok(())
    }

    #[cuda_test]
    fn test_export_device_array_stream_null_outputs_report_error() -> VortexResult<()> {
        let runtime = CurrentThreadRuntime::new();
        let session = VortexSession::default().with::<CudaSession>();
        let array = PrimitiveArray::from_iter(0u32..5).into_array();
        let stream = array.to_array_stream().boxed();
        let mut device_stream = stream.export_device_array_stream(&session, &runtime)?;

        let get_schema = device_stream
            .get_schema
            .ok_or_else(|| vortex_err!("stream missing get_schema callback"))?;
        let status = unsafe { get_schema(&raw mut device_stream, ptr::null_mut()) };
        assert_eq!(status, LIBC_EINVAL);
        assert_eq!(last_error(&mut device_stream)?, "null ArrowSchema output");

        let get_next = device_stream
            .get_next
            .ok_or_else(|| vortex_err!("stream missing get_next callback"))?;
        let status = unsafe { get_next(&raw mut device_stream, ptr::null_mut()) };
        assert_eq!(status, LIBC_EINVAL);
        assert_eq!(
            last_error(&mut device_stream)?,
            "null ArrowDeviceArray output"
        );

        unsafe {
            let release = device_stream
                .release
                .ok_or_else(|| vortex_err!("stream missing release callback"))?;
            release(&raw mut device_stream);
        }
        Ok(())
    }
}
