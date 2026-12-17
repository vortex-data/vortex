// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exports Vortex arrays as Arrow device arrays backed by CUDA buffers.

use std::mem;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::future::join_all;
use tracing::error;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::DecimalArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::Extension;
use vortex::array::arrays::FixedSizeList;
use vortex::array::arrays::FixedSizeListArray;
use vortex::array::arrays::List;
use vortex::array::arrays::ListArray;
use vortex::array::arrays::ListView;
use vortex::array::arrays::ListViewArray;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::Struct;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::WidenArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::decimal::DecimalDataParts;
use vortex::array::arrays::decimal::converted_buffer;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::dict::DictOwnedExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex::array::arrays::fixed_size_list::FixedSizeListDataParts;
use vortex::array::arrays::list::ListDataParts;
use vortex::array::arrays::listview::ListViewArraySlotsExt;
use vortex::array::arrays::listview::list_from_list_view;
use vortex::array::arrays::primitive::PrimitiveArrayExt;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::slice::SliceReduce;
use vortex::array::arrays::struct_::StructDataParts;
use vortex::array::arrays::varbinview::VarBinViewDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::buffer::DeviceBuffer;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::match_each_decimal_value_type;
use vortex::array::match_each_integer_ptype;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::DType;
use vortex::dtype::DecimalType;
use vortex::dtype::NativeDecimalType;
use vortex::dtype::NativePType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::i256;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex::encodings::fsst::FSST;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::extension::datetime::AnyTemporal;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::sys;
use vortex_onpair::OnPair;

use super::release_device_array;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::CudaReadGuards;
use crate::DictionaryExport;
use crate::VarBinExportLayout;
use crate::arrow::ARROW_DEVICE_CUDA;
use crate::arrow::ArrowArray;
use crate::arrow::ArrowDeviceArray;
use crate::arrow::ArrowDeviceArrayWithSchema;
use crate::arrow::ExportDeviceArray;
use crate::arrow::PendingArrowChildren;
use crate::arrow::PrivateData;
use crate::arrow::SyncEvent;
use crate::arrow::arrow_device_export_dictionary_codes_dtype;
use crate::arrow::arrow_schema_for_array;
use crate::arrow::cuda_decimal_value_type;
use crate::arrow::list_view::export_device_list_view;
use crate::arrow::offsets::read_offset_summary;
use crate::arrow::small_dict::export_small;
use crate::arrow::small_dict::host_dictionary;
use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
use crate::device_buffer::cuda_aligned_bitmap_view;
use crate::executor::CudaArrayExt;
use crate::executor::CudaDispatchMode;
use crate::executor::execute_validity_cuda;
use crate::kernel::DecodedVarBin;
use crate::kernel::decode_fsst_varbin;
use crate::kernel::decode_onpair_varbin;
use crate::kernel::narrow::decode_integer_carrier;
use crate::kernel::narrow::supports_integer_carrier;
use crate::prefix_scan::exclusive_sum_i32;
use crate::stream::zero_padding;

const BITMAP_THREADS_PER_BLOCK: u32 = 256;
const MAX_BITMAP_BLOCKS: u32 = 4096;

/// Own the complete C export until validation transfers it to the caller.
struct PendingDeviceArray(Option<ArrowDeviceArray>);

impl Drop for PendingDeviceArray {
    fn drop(&mut self) {
        if let Some(array) = &mut self.0 {
            release_device_array(array);
        }
    }
}

// Borrow the context through a guard so dropping an export at any await restores its policy.
struct ExportContextGuard<'a> {
    ctx: &'a mut CudaExecutionCtx,
    defer_checked_output: bool,
    integer: Option<PType>,
    decimal: Option<DecimalType>,
    dictionary: bool,
    depth: usize,
    discard_checked_output: bool,
}

impl<'a> ExportContextGuard<'a> {
    fn for_root(ctx: &'a mut CudaExecutionCtx, array: &ArrayRef) -> Self {
        let scope = Self::new(ctx);
        if scope.ctx.export_field_depth == 0 && !array.is::<Struct>() {
            if let Some(target) = super::top_level_integer_target("", scope.ctx) {
                scope.ctx.export_integer_type = Some(target);
            }
            if let Some(target) = super::top_level_decimal_target("", scope.ctx) {
                scope.ctx.export_decimal_type = Some(target);
            }
        }
        scope
    }

    fn new(ctx: &'a mut CudaExecutionCtx) -> Self {
        Self {
            defer_checked_output: ctx.defer_checked_output,
            integer: ctx.export_integer_type,
            decimal: ctx.export_decimal_type,
            dictionary: ctx.export_preserve_dictionary,
            depth: ctx.export_field_depth,
            ctx,
            discard_checked_output: false,
        }
    }
}

impl Drop for ExportContextGuard<'_> {
    fn drop(&mut self) {
        self.ctx.defer_checked_output = self.defer_checked_output;
        self.ctx.export_integer_type = self.integer;
        self.ctx.export_decimal_type = self.decimal;
        self.ctx.export_preserve_dictionary = self.dictionary;
        self.ctx.export_field_depth = self.depth;
        if self.discard_checked_output {
            self.ctx.discard_checked_output();
        }
    }
}

/// An implementation of `ExportDeviceArray` that exports Vortex arrays to `ArrowDeviceArray` by
/// first decoding the array on the GPU and then converting the canonical type to the nearest
/// Arrow equivalent.
#[derive(Debug)]
pub(crate) struct CanonicalDeviceArrayExport;

#[async_trait]
impl ExportDeviceArray for CanonicalDeviceArrayExport {
    async fn export_device_array(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArray> {
        // Scoped so no raw sync-event binding is held across the validation await.
        let mut array = PendingDeviceArray(Some({
            let mut scope = ExportContextGuard::for_root(ctx, &array);
            scope.discard_checked_output = !scope.defer_checked_output;
            scope.ctx.defer_checked_output = true;
            let result = export_array(array, scope.ctx).await;
            if result.is_ok() {
                scope.discard_checked_output = false;
            }
            drop(scope);
            let (arrow_array, sync_event) = result?;
            ArrowDeviceArray {
                array: arrow_array,
                device_id: ctx.stream().context().ordinal() as i64,
                device_type: ARROW_DEVICE_CUDA,
                sync_event,
                reserved: Default::default(),
            }
        }));
        ctx.validate_checked_output().await?;
        Ok(array.0.take().vortex_expect("validated device array"))
    }

    async fn export_device_array_with_schema(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArrayWithSchema> {
        let array = match ctx.cuda_session().dictionary_export() {
            DictionaryExport::Preserve => {
                rebuild_array_for_export_schema(array, ctx.execution_ctx())?
            }
            // Decode schemas use only dtype; keep encodings for recursion and FSST/OnPair export.
            DictionaryExport::Decode => array,
        };
        let scope = ExportContextGuard::for_root(ctx, &array);
        let schema = arrow_schema_for_array(&array, scope.ctx)?;
        let array = self.export_device_array(array, scope.ctx).await?;
        Ok(ArrowDeviceArrayWithSchema { schema, array })
    }
}

// Keep dictionary codes and values separate when a device slice reaches schema or buffer export.
fn reduce_dictionary_slice(array: ArrayRef) -> VortexResult<ArrayRef> {
    if let Some(slice) = array.as_opt::<Slice>()
        && let Some(dict) = slice.child().as_opt::<Dict>()
        && let Some(reduced) = <Dict as SliceReduce>::slice(dict, slice.slice_range().clone())?
    {
        return Ok(reduced);
    }
    Ok(array)
}

/// Rebuild arrays whose exported layout differs from their original layout.
fn rebuild_array_for_export_schema(
    array: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let array = match reduce_dictionary_slice(array)?.try_downcast::<Dict>() {
        Ok(dict) => {
            let parts = dict.into_parts();
            let values = rebuild_array_for_export_schema(parts.values, ctx)?;
            return Ok(DictArray::try_new(parts.codes, values)?.into_array());
        }
        Err(array) => array,
    };
    let array = match array.try_downcast::<Struct>() {
        Ok(struct_array) => {
            let len = struct_array.len();
            let StructDataParts {
                struct_fields,
                fields,
                validity,
            } = struct_array.into_data_parts();
            let fields = fields
                .iter()
                .map(|field| rebuild_array_for_export_schema(field.clone(), ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            return Ok(
                StructArray::try_new(struct_fields.names().clone(), fields, len, validity)?
                    .into_array(),
            );
        }
        Err(array) => array,
    };
    let array = match array.try_downcast::<List>() {
        Ok(list) => {
            let ListDataParts {
                elements,
                offsets,
                validity,
                ..
            } = list.into_data_parts();
            let elements = rebuild_array_for_export_schema(elements, ctx)?;
            return Ok(ListArray::try_new(elements, offsets, validity, ctx)?.into_array());
        }
        Err(array) => array,
    };
    let array = match array.try_downcast::<FixedSizeList>() {
        Ok(fixed_size_list) => {
            let len = fixed_size_list.len();
            let list_size = fixed_size_list.list_size();
            let FixedSizeListDataParts {
                elements, validity, ..
            } = fixed_size_list.into_data_parts();
            let elements = rebuild_array_for_export_schema(elements, ctx)?;
            return Ok(
                FixedSizeListArray::try_new(elements, list_size, validity, len)?.into_array(),
            );
        }
        Err(array) => array,
    };
    let array = match array.try_downcast::<ListView>() {
        Ok(listview)
            if listview.as_ref().is_host() && listview.elements().as_opt::<Dict>().is_some() =>
        {
            return rebuild_array_for_export_schema(
                list_from_list_view(listview, ctx)?.into_array(),
                ctx,
            );
        }
        Ok(listview) => return Ok(listview.into_array()),
        Err(array) => array,
    };

    Ok(array)
}

/// Export arrays whose Arrow layout depends on their concrete children before CUDA
/// canonicalization can erase that structure (for example nested dictionaries).
/// All other arrays are executed on CUDA, then exported directly from the canonical result.
fn export_array(
    array: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> BoxFuture<'_, VortexResult<(ArrowArray, SyncEvent)>> {
    Box::pin(async {
        if let Some(target) = ctx.export_integer_type.take() {
            // Fused scan outputs already have checked storage. Preserve their buffers.
            let mut storage = array.clone();
            while let Some(extension) = storage.as_opt::<Extension>() {
                storage = extension.storage_array().clone();
            }
            if ctx.fused_export_active
                && let Some(primitive) = storage.as_opt::<Primitive>()
                && primitive.ptype() == target
            {
                ctx.export_integer_type = Some(target);
                return export_canonical(Canonical::Primitive(primitive.into_owned()), ctx).await;
            }
            let result = decode_integer_carrier(array, target, ctx).await;
            ctx.export_integer_type = Some(target);
            return export_canonical(result?, ctx).await;
        }
        // A single MSP is the complete unscaled integer. Decode it directly into
        // the requested carrier without materializing the canonical decimal width.
        // A slice moves onto the MSP: executing the slice would decode the whole
        // child at its canonical width before slicing.
        let (decimal_root, decimal_range) = match array.as_opt::<Slice>() {
            Some(slice) if slice.child().is::<DecimalByteParts>() => {
                (slice.child().clone(), Some(slice.slice_range().clone()))
            }
            _ => (array.clone(), None),
        };
        if let Some(decimal) = decimal_root.as_opt::<DecimalByteParts>().filter(|_| {
            ctx.export_decimal_type.is_some()
                && ctx.dispatch_mode() != CudaDispatchMode::StandaloneOnly
        }) {
            let dtype = *decimal
                .dtype()
                .as_decimal_opt()
                .vortex_expect("decimal dtype");
            let target = ctx
                .export_decimal_type
                .unwrap_or_else(|| cuda_decimal_value_type(dtype));
            let ptype = match target {
                DecimalType::I32 => Some(PType::I32),
                DecimalType::I64 => Some(PType::I64),
                _ => None,
            };
            let mut msp = WidenArray::to_stored_integer(decimal.msp());
            if decimal.lower_parts().is_empty()
                && supports_integer_carrier(&msp)
                && let Some(ptype) = ptype
            {
                if let Some(range) = decimal_range {
                    let sliced = match msp.as_opt::<Primitive>() {
                        Some(primitive) => {
                            <Primitive as SliceReduce>::slice(primitive, range.clone())?
                        }
                        None => None,
                    };
                    msp = match sliced {
                        Some(sliced) => sliced,
                        None => msp.slice(range)?,
                    };
                }
                // A fused output already holds checked values at the carrier width in a
                // per-batch allocation, so it exports as is. Resident storage still copies:
                // the consumer may own the exported buffer, and nulls must read as zero.
                let same_width = msp
                    .as_opt::<Primitive>()
                    .filter(|primitive| {
                        ctx.fused_export_active
                            && primitive.ptype() == ptype
                            && matches!(
                                primitive.as_ref().validity(),
                                Ok(Validity::NonNullable | Validity::AllValid)
                            )
                    })
                    .map(|primitive| primitive.into_owned());
                let values = match same_width {
                    Some(primitive) => primitive,
                    None => decode_integer_carrier(msp, ptype, ctx)
                        .await?
                        .into_primitive(),
                };
                let len = values.len();
                let parts = values.into_data_parts();
                let buffer = ctx.ensure_on_device(parts.buffer)?;
                let (validity, null_count) =
                    export_arrow_validity_buffer(parts.validity, len, 0, ctx).await?;
                return export_fixed_size(buffer, len, 0, validity, null_count, ctx);
            }
        }

        let array = match reduce_dictionary_slice(array)?.try_downcast::<Dict>() {
            Ok(dict) if ctx.preserve_dictionary() => {
                return export_dict(dict, ctx).await;
            }
            Ok(dict)
                if matches!(dict.dtype(), DType::Utf8(_) | DType::Binary(_))
                    && ctx.cuda_session().varbin_export_layout() == VarBinExportLayout::VarBin =>
            {
                return export_dict_binary(dict, ctx).await;
            }
            Ok(dict) => dict.into_array(),
            Err(array) => array,
        };
        let array = match array.try_downcast::<Struct>() {
            Ok(struct_array) => return export_struct(struct_array, ctx).await,
            Err(array) => array,
        };
        let array = match array.try_downcast::<List>() {
            Ok(list) => {
                return export_list(list, ListChildExport::PreserveConcreteLayout, ctx).await;
            }
            Err(array) => array,
        };
        let array = match array.try_downcast::<FixedSizeList>() {
            Ok(fixed_size_list) => return export_fixed_size_list(fixed_size_list, ctx).await,
            Err(array) => array,
        };
        let array = match array.try_downcast::<ListView>() {
            Ok(list_view) => return export_list_view(list_view, ctx).await,
            Err(array) => array,
        };
        // The offset-based FSST export always uses the standalone varbin kernel;
        // `CudaDispatchMode` only governs `execute_cuda`'s fused-vs-standalone planning.
        let array = match array.try_downcast::<FSST>() {
            Ok(fsst) if ctx.cuda_session().varbin_export_layout() == VarBinExportLayout::VarBin => {
                let decoded = decode_fsst_varbin(fsst, ctx).await?;
                return export_decoded_varbin(decoded, ctx).await;
            }
            Ok(fsst) => fsst.into_array(),
            Err(array) => array,
        };
        // OnPair takes the same offset-based export shortcut as FSST.
        let array = match array.try_downcast::<OnPair>() {
            Ok(onpair)
                if ctx.cuda_session().varbin_export_layout() == VarBinExportLayout::VarBin =>
            {
                let decoded = decode_onpair_varbin(onpair, ctx).await?;
                return export_decoded_varbin(decoded, ctx).await;
            }
            Ok(onpair) => onpair.into_array(),
            Err(array) => array,
        };

        if let Some(decimal) = canonicalize_host_decimal(&array, ctx.execution_ctx())? {
            return export_decimal(decimal, ctx).await;
        }
        let cuda_array = array.execute_cuda(ctx).await?;
        export_canonical(cuda_array, ctx).await
    })
}

/// Export a canonical CUDA array using the Arrow C Device layout for its logical type.
fn export_canonical(
    cuda_array: Canonical,
    ctx: &mut CudaExecutionCtx,
) -> BoxFuture<'_, VortexResult<(ArrowArray, SyncEvent)>> {
    Box::pin(async {
        match cuda_array {
            Canonical::Struct(struct_array) => export_struct(struct_array, ctx).await,
            Canonical::Primitive(primitive) => {
                let len = primitive.len();
                let PrimitiveDataParts {
                    buffer, validity, ..
                } = primitive.into_data_parts();

                let (validity_buffer, null_count) =
                    export_arrow_validity_buffer(validity, len, 0, ctx).await?;
                let buffer = ctx.ensure_on_device(buffer)?;

                export_fixed_size(buffer, len, 0, validity_buffer, null_count, ctx)
            }
            Canonical::Null(null_array) => {
                let len = null_array.len();

                // The null array has no buffers, no children, just metadata.
                let mut array = ArrowArray::empty();
                array.length = len as i64;
                array.null_count = len as i64;
                array.release = Some(release_array);

                // we don't need a sync event for Null since no data is copied.
                Ok((array, ptr::null_mut()))
            }
            Canonical::Decimal(decimal) => export_decimal(decimal, ctx).await,
            Canonical::Extension(extension) => {
                if !extension.ext_dtype().is::<AnyTemporal>() {
                    vortex_bail!("only support temporal extension types currently");
                }

                let values = extension
                    .storage_array()
                    .clone()
                    .execute::<PrimitiveArray>(ctx.execution_ctx())?;
                let len = extension.len();

                let PrimitiveDataParts {
                    buffer, validity, ..
                } = values.into_data_parts();

                let (validity_buffer, null_count) =
                    export_arrow_validity_buffer(validity, len, 0, ctx).await?;

                let buffer = ctx.ensure_on_device(buffer)?;
                export_fixed_size(buffer, len, 0, validity_buffer, null_count, ctx)
            }
            Canonical::Bool(bool_array) => export_bool(bool_array, ctx).await,
            Canonical::List(listview) => export_list_view(listview, ctx).await,
            Canonical::FixedSizeList(fixed_size_list) => {
                export_fixed_size_list(fixed_size_list, ctx).await
            }
            Canonical::VarBinView(varbinview) => {
                if ctx.cuda_session().varbin_export_layout() == VarBinExportLayout::VarBin {
                    return export_varbin(varbinview, ctx).await;
                }
                export_varbinview(varbinview, ctx).await
            }
            c => {
                vortex_bail!("unsupported Arrow Device export for {} array", c.dtype())
            }
        }
    })
}

async fn export_bool(
    array: BoolArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = array.len();
    let validity = array.validity()?;
    let BoolDataParts { bits, meta } = array.into_data().into_parts(len);
    let (validity_buffer, null_count) =
        export_arrow_validity_buffer(validity, len, meta.offset(), ctx).await?;

    let bits = ctx.ensure_on_device(bits)?;
    // cuDF reads bool values as padded mask words. Values and validity share Arrow's offset.
    let bits = if len == 0 {
        bits
    } else {
        export_arrow_bitmap(&bits, meta.offset(), len, meta.offset(), ctx)?
    };
    export_fixed_size(bits, len, meta.offset(), validity_buffer, null_count, ctx)
}

/// Export a Vortex dictionary array as an Arrow Device dictionary array.
///
/// Owns the codes buffers and recursively exported dictionary values.
async fn export_dict(
    array: DictArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = array.len();
    let validity = array.validity()?;
    let parts = array.into_parts();
    let PrimitiveDataParts { buffer, .. } = export_dictionary_codes(parts.codes, ctx).await?;
    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    let codes_buffer = ctx.ensure_on_device(buffer)?;
    // Arrow permits null dictionary values, so preserve the child's validity bitmap. The outer
    // bitmap independently marks each row whose code selects a null dictionary value, ensuring
    // consumers that require non-null dictionary keys do not lose the logical nulls.
    let (dictionary, _) = export_array(parts.values, ctx).await?;

    let mut private_data = PrivateData::new_with_dictionary(
        vec![validity_buffer, Some(codes_buffer)],
        vec![],
        Some(dictionary),
        ctx,
    )?;
    let sync_event = private_data.sync_event();
    let dictionary = private_data.dictionary;

    let arrow_array = ArrowArray {
        length: len as i64,
        null_count,
        offset: 0,
        n_buffers: 2,
        buffers: private_data.buffer_ptrs.as_mut_ptr(),
        n_children: 0,
        children: ptr::null_mut(),
        release: Some(release_array),
        dictionary,
        private_data: Box::into_raw(private_data).cast(),
    };

    Ok((arrow_array, sync_event))
}

async fn export_dictionary_codes(
    codes: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<PrimitiveDataParts> {
    let target_dtype = arrow_device_export_dictionary_codes_dtype(codes.dtype())?;
    let target_ptype = target_dtype.as_ptype();
    let codes = if codes.dtype() == &target_dtype {
        codes
    } else {
        codes.cast(target_dtype)?
    }
    .execute_cuda(ctx)
    .await?;
    let Canonical::Primitive(codes) = codes else {
        vortex_bail!("dictionary codes must be primitive, got {}", codes.dtype());
    };

    let parts = codes.into_data_parts();
    vortex_ensure_eq!(
        parts.ptype,
        target_ptype,
        "dictionary codes export produced an unexpected ptype"
    );
    Ok(parts)
}

fn canonicalize_host_decimal(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<DecimalArray>> {
    // Compressed byte parts must reach execute_cuda so their children decode on the GPU and
    // unsupported parts obey the context's CPU fallback policy.
    if array.as_opt::<DecimalByteParts>().is_some() {
        return Ok(None);
    }
    if matches!(array.dtype(), DType::Decimal(..)) && array.is_host() {
        return Ok(Some(array.clone().execute::<DecimalArray>(ctx)?));
    }
    Ok(None)
}

/// Exports decimals with value buffers cast to Arrow's Decimal32/64/128/256 layout.
///
/// Adapt decoded decimal storage to the Arrow width. Host narrowing is checked before upload;
/// device narrowing checks valid slots through the root export's shared overflow flag.
async fn export_decimal(
    decimal: DecimalArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let target_type = ctx
        .export_decimal_type
        .unwrap_or_else(|| cuda_decimal_value_type(decimal.decimal_dtype()));
    let host_values = narrow_host_decimal_buffer(&decimal, target_type, ctx.execution_ctx())?;
    let len = decimal.len();
    let DecimalDataParts {
        values,
        values_type,
        validity,
        ..
    } = decimal.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    let values_type = if host_values.is_some() {
        target_type
    } else {
        values_type
    };
    let values = export_decimal_values(
        host_values.unwrap_or(values),
        values_type,
        target_type,
        validity_buffer.as_ref(),
        len,
        ctx,
    )
    .await?;

    export_fixed_size(values, len, 0, validity_buffer, null_count, ctx)
}

fn narrow_host_decimal_buffer(
    decimal: &DecimalArray,
    target: DecimalType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BufferHandle>> {
    if decimal.values_type().byte_width() <= target.byte_width() || !decimal.as_ref().is_host() {
        return Ok(None);
    }
    let mask = decimal.validity()?.execute_mask(decimal.len(), ctx)?;
    let buffer = match_each_decimal_value_type!(target, |T| {
        converted_buffer::<T>(decimal, &mask)?.into_byte_buffer()
    });
    Ok(Some(BufferHandle::new_host(buffer)))
}

/// Ensure the values buffer is on-device and has the Arrow-required decimal width.
///
/// Host storage has already been checked and narrowed. Wider device storage is checked on CUDA.
async fn export_decimal_values(
    values: BufferHandle,
    values_type: DecimalType,
    target_type: DecimalType,
    validity: Option<&BufferHandle>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let values = ctx.ensure_on_device(values)?;
    if values_type == target_type {
        return Ok(values);
    }

    match_each_decimal_value_type!(values_type, |S| {
        export_decimal_values_from::<S>(values, target_type, validity, len, ctx).await
    })
}

/// Dispatch from a concrete storage type `S` to the Arrow-required output width.
async fn export_decimal_values_from<S>(
    values: BufferHandle,
    target_type: DecimalType,
    validity: Option<&BufferHandle>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle>
where
    S: NativeDecimalType + DeviceRepr,
{
    match target_type {
        DecimalType::I32 => decimal_cast::<S, i32>(values, validity, len, ctx).await,
        DecimalType::I64 => decimal_cast::<S, i64>(values, validity, len, ctx).await,
        DecimalType::I128 => decimal_cast::<S, i128>(values, validity, len, ctx).await,
        DecimalType::I256 => decimal_cast::<S, i256>(values, validity, len, ctx).await,
        target_type => {
            vortex_bail!("cannot export DecimalArray as Arrow decimal value type {target_type}")
        }
    }
}

/// Launches the CUDA kernel that casts from Vortex storage type `S` to Arrow output type `D`.
///
/// Device narrowing shares the export's checked-store flag with integer carriers.
/// The root exporter validates it before publishing any output.
async fn decimal_cast<S, D>(
    values: BufferHandle,
    validity: Option<&BufferHandle>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle>
where
    S: NativeDecimalType + DeviceRepr,
    D: NativeDecimalType + DeviceRepr,
{
    if len == 0 {
        return ctx.ensure_on_device(BufferHandle::new_host(
            Buffer::<D>::empty().into_byte_buffer(),
        ));
    }

    let mut output_buffer = ctx.device_alloc::<D>(len)?;

    let values_view = values.cuda_view::<S>()?;
    let len_u64 = len as u64;
    let source = S::DECIMAL_TYPE.to_string();
    let target = D::DECIMAL_TYPE.to_string();
    if size_of::<S>() > size_of::<D>() {
        let mut overflow = ctx.take_checked_output_flag()?;
        let validity_view = validity
            .map(|bitmap| bitmap.cuda_view::<u8>())
            .transpose()?;
        let no_validity = 0u64;
        let cuda_function =
            ctx.load_function_with_suffixes("decimal_cast", &["checked", &source, &target])?;
        ctx.launch_kernel(&cuda_function, len, |args| {
            args.arg(&values_view).arg(&mut output_buffer);
            if let Some(validity_view) = &validity_view {
                args.arg(validity_view);
            } else {
                args.arg(&no_validity);
            }
            args.arg(&mut overflow).arg(&len_u64);
        })?;
        ctx.put_checked_output_flag(
            overflow,
            format!("decimal value in {source} device storage does not fit {target}"),
        );
        ctx.validate_checked_output().await?;
    } else {
        let cuda_function = ctx.load_function_with_suffixes("decimal_cast", &[&source, &target])?;
        ctx.launch_kernel(&cuda_function, len, |args| {
            args.arg(&values_view).arg(&mut output_buffer).arg(&len_u64);
        })?;
    }

    Ok(BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(
        output_buffer,
    )?)))
}

/// Export Vortex binary views as an Arrow Device array with `Utf8View`/`BinaryView` layout.
async fn export_varbinview(
    varbinview: VarBinViewArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = varbinview.len();
    let VarBinViewDataParts {
        views,
        buffers: data_buffers,
        validity,
        ..
    } = varbinview.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;

    let views = ctx.ensure_on_device(views)?;
    let mut buffers = Vec::with_capacity(data_buffers.len() + 3);
    buffers.push(validity_buffer);
    buffers.push(Some(views));
    for buffer in data_buffers.iter() {
        buffers.push(Some(ctx.ensure_on_device(buffer.clone())?));
    }
    // Nanoarrow's Utf8View/BinaryView C layout stores the variadic data buffer sizes
    // as the final buffer slot, after the null bitmap, views, and data buffers.
    let variadic_buffer_sizes = data_buffers
        .iter()
        .map(|buffer| i64::try_from(buffer.len()))
        .collect::<Result<Vec<_>, _>>()?;
    buffers.push(Some(ctx.ensure_on_device(BufferHandle::new_host(
        Buffer::from(variadic_buffer_sizes).into_byte_buffer(),
    ))?));

    let n_buffers = i64::try_from(buffers.len())?;
    let mut private_data = PrivateData::new(buffers, vec![], ctx)?;
    let sync_event = private_data.sync_event();
    let arrow_array = ArrowArray {
        length: len as i64,
        null_count,
        offset: 0,
        // Arrow Utf8View/BinaryView layout: optional null bitmap, views, data buffers,
        // and trailing variadic buffer sizes.
        n_buffers,
        buffers: private_data.buffer_ptrs.as_mut_ptr(),
        n_children: 0,
        children: ptr::null_mut(),
        release: Some(release_array),
        dictionary: ptr::null_mut(),
        private_data: Box::into_raw(private_data).cast(),
    };

    Ok((arrow_array, sync_event))
}

// Gather dictionary payloads directly into Arrow offsets/chars. Only dictionary values have
// 16-byte views; expanding one such view per output row would multiply traffic for short strings.
async fn export_dict_binary(
    dict: DictArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    // Fixed-width fused routes retain the prepared host dictionary. Variable-width
    // routes still supply device scratch; do not download that scratch each batch.
    let small = ctx.cuda_session().integration_options().engine_types
        && (!ctx.fused_export_active || dict.values().is_host());
    export_dict_binary_impl(dict, ctx, small).await
}

async fn export_dict_binary_impl(
    dict: DictArray,
    ctx: &mut CudaExecutionCtx,
    small_dictionaries: bool,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let codes = dict
        .codes()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let small = if small_dictionaries {
        host_dictionary(dict.values().clone(), ctx).await?
    } else {
        None
    };
    if let Some(dictionary) = &small
        && codes
            .len()
            .checked_mul(dictionary.max_width)
            .is_some_and(|bound| bound <= i32::MAX as usize)
    {
        return export_small(codes, dictionary, ctx).await;
    }
    let values = match small {
        Some(dictionary) => dictionary.values.clone(),
        None => dict
            .values()
            .clone()
            .execute_cuda(ctx)
            .await?
            .into_varbinview(),
    };
    let len = codes.len();
    let values_len = values.len();
    // Gather validity alongside lengths, without Validity::take's lazy fill_null on nullable
    // codes. Null code slots may contain arbitrary indices and must never be dereferenced.
    let codes_validity = export_dict_binary_mask(codes.validity()?, len, ctx).await?;
    let values_validity = export_dict_binary_mask(values.validity()?, values_len, ctx).await?;
    let bitmap_bytes = len.div_ceil(8);
    let mut validity = if len != 0 && (codes_validity.is_some() || values_validity.is_some()) {
        let mut bitmap =
            ctx.device_alloc::<u8>(bitmap_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING))?;
        ctx.stream()
            .memset_zeros(&mut bitmap)
            .map_err(|e| vortex_err!("dict binary validity: {e}"))?;
        Some(bitmap)
    } else {
        None
    };
    let code_type = codes.ptype();
    let codes = ctx.ensure_on_device(codes.into_data_parts().buffer)?;
    let VarBinViewDataParts { views, buffers, .. } = values.into_data_parts();
    let views = ctx.ensure_on_device(views)?;
    let mut data = Vec::with_capacity(buffers.len());
    for buffer in buffers.iter() {
        data.push(ctx.ensure_on_device(buffer.clone())?);
    }
    let mut lens = data
        .iter()
        .map(|buffer| u64::try_from(buffer.len()))
        .collect::<Result<Vec<_>, _>>()?;
    if lens.is_empty() {
        lens.push(0);
    }
    let lens = ctx.copy_to_device(&lens)?;
    let mut status = ctx.device_alloc::<u32>(2)?;
    ctx.stream()
        .memset_zeros(&mut status)
        .map_err(|e| vortex_err!("dict binary status: {e}"))?;
    let mut lengths = ctx.device_alloc::<i32>(len + 1)?;
    let codes_validity_view = codes_validity
        .as_ref()
        .map(|v| v.cuda_view::<u8>())
        .transpose()?;
    let values_validity_view = values_validity
        .as_ref()
        .map(|v| v.cuda_view::<u8>())
        .transpose()?;
    let views_view = views.cuda_view::<u8>()?;
    let lens_view = lens.cuda_view::<u64>()?;
    let len_u64 = len as u64;
    let values_len_u64 = values_len as u64;
    let buffer_count = data.len() as u64;
    let no_validity = 0u64;
    match_each_integer_ptype!(code_type, |C| {
        let codes_view = codes.cuda_view::<C>()?;
        let suffix = C::PTYPE.to_string();
        let kernel = ctx.load_function_with_suffixes("arrow_binary", &["dict_init", &suffix])?;
        ctx.launch_kernel(&kernel, len + 1, |args| {
            args.arg(&codes_view).arg(&views_view);
            if let Some(view) = &codes_validity_view {
                args.arg(view);
            } else {
                args.arg(&no_validity);
            }
            if let Some(view) = &values_validity_view {
                args.arg(view);
            } else {
                args.arg(&no_validity);
            }
            if let Some(bitmap) = validity.as_mut() {
                args.arg(bitmap);
            } else {
                args.arg(&no_validity);
            }
            args.arg(&lens_view)
                .arg(&mut lengths)
                .arg(&mut status)
                .arg(&buffer_count)
                .arg(&values_len_u64)
                .arg(&len_u64);
        })?;
    });
    let offsets = exclusive_sum_i32(&lengths, ctx)?;
    let [status, total] = read_offset_summary(&offsets, status, ctx).await?;
    check_binary_status(status)?;
    let total = usize::try_from(total)?;
    let offsets = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(offsets)?));
    let (validity_buffer, null_count) = if let Some(bitmap) = validity {
        let bitmap = BufferHandle::new_device(
            CudaDeviceBuffer::new_with_zeroed_tail(bitmap, bitmap_bytes)?.slice(0..bitmap_bytes),
        );
        let null_count = count_arrow_validity_nulls(&bitmap, len, 0, ctx)?;
        (Some(bitmap), null_count)
    } else {
        (None, 0)
    };
    let mut output = ctx.device_alloc::<u8>(total.max(1))?;
    if total != 0 {
        let stream = ctx.stream().clone();
        let mut guards = CudaReadGuards::with_capacity(data.len());
        let mut addresses = Vec::with_capacity(data.len().max(1));
        for buffer in &data {
            addresses.push(guards.track_read(buffer, &stream)?);
        }
        if addresses.is_empty() {
            addresses.push(0);
        }
        let ptrs = ctx.copy_to_device(&addresses)?;
        let ptrs_view = ptrs.cuda_view::<u64>()?;
        let offsets_view = offsets.cuda_view::<i32>()?;
        let launch_result = match_each_integer_ptype!(code_type, |C| {
            let codes_view = codes.cuda_view::<C>()?;
            let suffix = C::PTYPE.to_string();
            let kernel =
                ctx.load_function_with_suffixes("arrow_binary", &["dict_gather", &suffix])?;
            // One thread per row copies its payload directly from the dictionary's inline or
            // outlined storage. Offsets/status validation completed before any dereference.
            ctx.launch_string_kernel(&kernel, len, |args| {
                args.arg(&codes_view)
                    .arg(&views_view)
                    .arg(&ptrs_view)
                    .arg(&offsets_view)
                    .arg(&mut output)
                    .arg(&len_u64);
            })
        });
        guards.finish_after(launch_result, "dictionary payload buffers")?;
    }
    let values = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output)?)).slice(0..total);
    export_varbin_buffers(len, validity_buffer, null_count, offsets, values, ctx)
}

// Export the child masks without counting nulls: the length kernel produces the row mask,
// whose null count is computed once after validating the dictionary indices and views.
pub(super) async fn export_dict_binary_mask(
    validity: Validity,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Option<BufferHandle>> {
    if len == 0 {
        return Ok(None);
    }
    match execute_validity_cuda(validity, len, ctx).await? {
        Validity::NonNullable | Validity::AllValid => Ok(None),
        Validity::AllInvalid => Ok(Some(device_zeroed_byte_buffer(len.div_ceil(8), ctx)?)),
        Validity::Array(array) => {
            let array = array.try_downcast::<Bool>().map_err(|array| {
                vortex_err!(
                    "canonical dictionary validity must be bool, got {}",
                    array.dtype()
                )
            })?;
            let BoolDataParts { bits, meta } = array.into_data().into_parts(len);
            let bitmap = ctx.ensure_on_device(bits)?;
            Ok(Some(export_arrow_bitmap(
                &bitmap,
                meta.offset(),
                len,
                0,
                ctx,
            )?))
        }
    }
}

/// Export Vortex binary views as an Arrow Device array with standard `Utf8`/`Binary` layout.
async fn export_varbin(
    varbinview: VarBinViewArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = varbinview.len();
    let VarBinViewDataParts {
        views,
        buffers: data_buffers,
        validity,
        ..
    } = varbinview.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    let views = ctx.ensure_on_device(views)?;
    let (offsets, values) =
        export_binary_buffers(&views, &data_buffers, validity_buffer.as_ref(), len, ctx).await?;
    export_varbin_buffers(len, validity_buffer, null_count, offsets, values, ctx)
}

/// Export an offset-based decompression result (FSST or OnPair) with the
/// standard Arrow `Utf8`/`Binary` layout.
async fn export_decoded_varbin(
    decoded: DecodedVarBin,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let DecodedVarBin {
        dtype,
        len,
        offsets,
        values,
        validity,
    } = decoded;
    vortex_ensure!(
        matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
        "offset-based decode produced invalid variable-length dtype {dtype}"
    );
    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    export_varbin_buffers(len, validity_buffer, null_count, offsets, values, ctx)
}

pub(super) fn export_varbin_buffers(
    len: usize,
    validity_buffer: Option<BufferHandle>,
    null_count: i64,
    offsets: BufferHandle,
    values: BufferHandle,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let buffers = vec![validity_buffer, Some(offsets), Some(values)];
    let mut private_data = PrivateData::new(buffers, vec![], ctx)?;
    let sync_event = private_data.sync_event();
    let arrow_array = ArrowArray {
        length: len as i64,
        null_count,
        offset: 0,
        // Arrow Utf8/Binary layout: optional null bitmap, i32 offsets, contiguous bytes.
        n_buffers: 3,
        buffers: private_data.buffer_ptrs.as_mut_ptr(),
        n_children: 0,
        children: ptr::null_mut(),
        release: Some(release_array),
        dictionary: ptr::null_mut(),
        private_data: Box::into_raw(private_data).cast(),
    };

    Ok((arrow_array, sync_event))
}

/// Build Arrow Binary offsets and values from VarBinView buffers on the active CUDA stream.
async fn export_binary_buffers(
    views: &BufferHandle,
    data_buffers: &[BufferHandle],
    validity: Option<&BufferHandle>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(BufferHandle, BufferHandle)> {
    let mut device_data_buffers = Vec::with_capacity(data_buffers.len());
    let mut len_values = Vec::with_capacity(data_buffers.len().max(1));
    for buffer in data_buffers {
        let device_buffer = ctx.ensure_on_device(buffer.clone())?;
        len_values.push(u64::try_from(device_buffer.len())?);
        device_data_buffers.push(device_buffer);
    }
    if len_values.is_empty() {
        // Kernels never dereference this when data_buffer_count is zero, but the argument
        // still needs a real device allocation.
        len_values.push(0);
    }
    let data_buffer_lens = ctx.copy_to_device(&len_values)?;
    let mut summary = ctx.device_alloc::<u32>(2)?;
    ctx.stream()
        .memset_zeros(&mut summary)
        .map_err(|err| vortex_err!("Failed to zero Arrow Binary status buffer: {err}"))?;

    let scan_input = init_binary_scan(
        views,
        validity,
        &data_buffer_lens,
        device_data_buffers.len(),
        &mut summary,
        len,
        ctx,
    )?;
    let offsets = exclusive_sum_i32(&scan_input, ctx)?;
    let [status, total] = read_offset_summary(&offsets, summary, ctx).await?;
    // Both view references and offsets must be valid before gather dereferences them.
    check_binary_status(status)?;
    let total_bytes = usize::try_from(total)?;
    let output_offsets = BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(offsets)?));
    let output_values = gather_binary_values(
        views,
        &device_data_buffers,
        &output_offsets,
        total_bytes,
        len,
        ctx,
    )?;

    Ok((output_offsets, output_values))
}

fn check_binary_status(status: u32) -> VortexResult<()> {
    match status {
        0 => Ok(()),
        1 => vortex_bail!(
            "cannot export BinaryView as Arrow Binary: a view references an invalid data buffer"
        ),
        2 => Err(super::i32_offset_overflow(
            "cannot export BinaryView as Arrow Binary: offsets exceed i32 range required by Arrow Binary",
        )),
        status => vortex_bail!("unexpected Arrow Binary export status {status}"),
    }
}

fn init_binary_scan(
    views: &BufferHandle,
    validity: Option<&BufferHandle>,
    data_buffer_lens: &BufferHandle,
    data_buffer_count: usize,
    status: &mut CudaSlice<u32>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<CudaSlice<i32>> {
    let scan_len = len + 1;
    let views_view = views.cuda_view::<u8>()?;
    // A null pointer signals an all-valid array to the kernel.
    let validity_view = validity.map(|v| v.cuda_view::<u8>()).transpose()?;
    let null_validity_ptr: sys::CUdeviceptr = 0;
    let lens_view = data_buffer_lens.cuda_view::<u64>()?;
    let data_buffer_count_u64 = data_buffer_count as u64;
    let len_u64 = len as u64;
    let mut scan_input = ctx.device_alloc::<i32>(scan_len)?;
    let kernel = ctx.load_function_with_suffixes("arrow_binary", &["init_scan"])?;

    ctx.launch_kernel(&kernel, scan_len, |args| {
        args.arg(&views_view);
        match &validity_view {
            Some(view) => {
                args.arg(view);
            }
            None => {
                args.arg(&null_validity_ptr);
            }
        }
        args.arg(&lens_view)
            .arg(&mut scan_input)
            .arg(&mut *status)
            .arg(&data_buffer_count_u64)
            .arg(&len_u64);
    })?;

    Ok(scan_input)
}

fn gather_binary_values(
    views: &BufferHandle,
    data_buffers: &[BufferHandle],
    offsets: &BufferHandle,
    total_bytes: usize,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let mut output_values = ctx.device_alloc::<u8>(total_bytes.max(1))?;

    if total_bytes != 0 {
        let views_view = views.cuda_view::<u8>()?;
        let offsets_view = offsets.cuda_view::<i32>()?;
        let len_u64 = len as u64;
        let total_bytes_u64 = total_bytes as u64;
        let kernel = ctx.load_function_with_suffixes("arrow_binary", &["gather"])?;

        // Data buffers are passed indirectly via a device pointer table rather than as `CudaView`
        // launch args. Keep their read guards alive until after `arrow_binary_gather` is enqueued
        // so cross-stream frees wait for the kernel to finish reading them.
        let stream = ctx.stream().clone();
        let mut ptr_values = Vec::with_capacity(data_buffers.len().max(1));
        let mut guards = CudaReadGuards::with_capacity(data_buffers.len());
        for buffer in data_buffers {
            ptr_values.push(guards.track_read(buffer, &stream)?);
        }
        if ptr_values.is_empty() {
            // Kernels never dereference this when all views are inline, but the argument
            // still needs a real device allocation.
            ptr_values.push(0);
        }
        let data_buffer_ptrs = ctx.copy_to_device(&ptr_values)?;
        let ptrs_view = data_buffer_ptrs.cuda_view::<u64>()?;

        let launch_result = ctx.launch_kernel(&kernel, total_bytes, |args| {
            args.arg(&views_view)
                .arg(&ptrs_view)
                .arg(&offsets_view)
                .arg(&mut output_values)
                .arg(&len_u64)
                .arg(&total_bytes_u64);
        });
        guards.finish_after(launch_result, "Arrow Binary data buffers")?;
    }

    Ok(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output_values)?))
            .slice(0..total_bytes),
    )
}

/// Export Vortex validity as an Arrow Device validity byte buffer.
///
/// Returns `None` for the buffer when Arrow can omit validity because all rows are valid.
///
/// Returned buffers use zeroed cuDF-sized padding so mask reads stay in bounds.
/// Bits at positions `>= len + arrow_offset` within the final data byte are unspecified, as
/// Arrow permits.
pub(super) async fn export_arrow_validity_buffer(
    validity: Validity,
    len: usize,
    arrow_offset: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(Option<BufferHandle>, i64)> {
    // Empty arrays do not need a validity buffer; avoid zero-sized CUDA allocations.
    if len == 0 {
        return Ok((None, 0));
    }

    // Validity is exported separately from the array data. Decode it here so Arrow
    // gets a device-resident validity buffer alongside the array it belongs to.
    let validity = execute_validity_cuda(validity, len, ctx).await?;
    match validity {
        Validity::NonNullable | Validity::AllValid => Ok((None, 0)),
        // For non-Null Arrow layouts, callers still export the normal value buffers.
        // This only marks every row null via buffer 0, the validity bitmap.
        Validity::AllInvalid => Ok((
            Some(device_zeroed_byte_buffer(
                arrow_bitmap_byte_len(len, arrow_offset)?,
                ctx,
            )?),
            i64::try_from(len)?,
        )),
        Validity::Array(array) => {
            let array = array.try_downcast::<Bool>().map_err(|array| {
                vortex_err!(
                    "canonical validity array must be bool, got {}",
                    array.dtype()
                )
            })?;
            let BoolDataParts { bits, meta } = array.into_data().into_parts(len);
            let bitmap = ctx.ensure_on_device(bits)?;
            let bitmap = export_arrow_bitmap(&bitmap, meta.offset(), len, arrow_offset, ctx)?;
            // Keep nullable exports self-describing for consumers that require exact null counts.
            let null_count = count_arrow_validity_nulls(&bitmap, len, arrow_offset, ctx)?;
            Ok((Some(bitmap), null_count))
        }
    }
}

/// Byte length of a bitmap with `len` bits at the given offset.
fn arrow_bitmap_byte_len(len: usize, arrow_offset: usize) -> VortexResult<usize> {
    Ok(len
        .checked_add(arrow_offset)
        .ok_or_else(|| vortex_err!("Arrow bitmap bit length overflows usize"))?
        .div_ceil(8))
}

/// Allocate a zeroed bitmap with cuDF-safe padding.
fn device_zeroed_byte_buffer(
    byte_len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    vortex_ensure!(
        byte_len > 0,
        "zero-length validity buffers should be omitted"
    );
    let allocation_len = byte_len.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
    let buffer = ctx
        .stream()
        .alloc_zeros::<u8>(allocation_len)
        .map_err(|err| vortex_err!("Failed to allocate zeroed Arrow validity buffer: {err}"))?;
    // The whole allocation is zeroed, including cuDF tail padding.
    Ok(BufferHandle::new_device(
        CudaDeviceBuffer::new_with_zeroed_tail(buffer, 0)?.slice(0..byte_len),
    ))
}

/// Export a bitmap with cuDF-safe storage, repacking it when the bit offsets differ.
fn export_arrow_bitmap(
    bitmap: &BufferHandle,
    input_offset: usize,
    len: usize,
    arrow_offset: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    if input_offset != arrow_offset {
        return repack_arrow_bitmap(bitmap, input_offset, len, arrow_offset, ctx);
    }

    let output_bytes = arrow_bitmap_byte_len(len, arrow_offset)?;
    let allocation_bytes = output_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
    // cuDF reads both validity and bool values as 4-byte-aligned mask words.
    if bitmap
        .cuda_device_address()?
        .is_multiple_of(size_of::<u32>() as u64)
        && bitmap.has_zeroed_tail_padding(output_bytes, allocation_bytes)?
    {
        return Ok(bitmap.slice(0..output_bytes));
    }

    copy_arrow_bitmap(bitmap, output_bytes, ctx)
}

/// Copy a bitmap into cuDF-padded storage without shifting bits.
fn copy_arrow_bitmap(
    input_buffer: &BufferHandle,
    output_bytes: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    vortex_ensure!(
        output_bytes > 0,
        "zero-length validity buffers should be omitted"
    );
    vortex_ensure!(
        input_buffer.len() >= output_bytes,
        "Arrow validity bitmap has {} bytes, expected at least {output_bytes}",
        input_buffer.len()
    );

    let allocation_bytes = output_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
    let mut output = ctx.device_alloc::<u8>(allocation_bytes)?;

    let input_view = input_buffer.cuda_view::<u8>()?.slice(0..output_bytes);
    ctx.stream()
        .memcpy_dtod(&input_view, &mut output)
        .map_err(|err| vortex_err!("Failed to copy Arrow validity buffer: {err}"))?;
    // The copy initializes the logical bytes; only the tail needs zeroing.
    zero_padding(ctx.stream(), &mut output, output_bytes)?;

    Ok(BufferHandle::new_device(
        CudaDeviceBuffer::new_with_zeroed_tail(output, output_bytes)?.slice(0..output_bytes),
    ))
}

pub fn count_arrow_validity_nulls(
    bitmap: &BufferHandle,
    len: usize,
    arrow_offset: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<i64> {
    if len == 0 {
        return Ok(0);
    }

    let expected_bytes = arrow_bitmap_byte_len(len, arrow_offset)?;
    vortex_ensure!(
        bitmap.len() >= expected_bytes,
        "Arrow validity bitmap has {} bytes, expected at least {expected_bytes}",
        bitmap.len()
    );

    let mut count = ctx.device_alloc::<u64>(1)?;
    ctx.stream()
        .memset_zeros(&mut count)
        .map_err(|err| vortex_err!("Failed to zero Arrow validity count buffer: {err}"))?;

    let input_view = bitmap.cuda_view::<u8>()?;
    let len = u64::try_from(len)?;
    let arrow_offset = u64::try_from(arrow_offset)?;

    let kernel = ctx.load_function_with_suffixes("arrow_validity", &["count_valid"])?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "capped at MAX_BITMAP_BLOCKS"
    )]
    let num_blocks = expected_bytes
        .div_ceil(BITMAP_THREADS_PER_BLOCK as usize)
        .clamp(1, MAX_BITMAP_BLOCKS as usize) as u32;
    let config = LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (BITMAP_THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    ctx.launch_kernel_config(&kernel, config, expected_bytes, |args| {
        args.arg(&input_view)
            .arg(&mut count)
            .arg(&len)
            .arg(&arrow_offset);
    })?;

    let valid_count = ctx
        .stream()
        .clone_dtoh(&count)
        .map_err(|err| vortex_err!("Failed to copy Arrow validity count to host: {err}"))?
        .into_iter()
        .next()
        .ok_or_else(|| vortex_err!("Arrow validity count kernel returned no output"))?;

    Ok(i64::try_from(len - valid_count)?)
}

/// Repack validity or bool values on the GPU to match Arrow's bit offset.
/// The output retains its logical byte length with zeroed, cuDF-sized tail padding.
pub fn repack_arrow_bitmap(
    input_buffer: &BufferHandle,
    input_offset: usize,
    len: usize,
    arrow_offset: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let output_bytes = arrow_bitmap_byte_len(len, arrow_offset)?;
    vortex_ensure!(
        output_bytes > 0,
        "zero-length validity buffers should be omitted"
    );
    // The nonzero byte count guarantees at least one u64 output word.
    let output_words = output_bytes.div_ceil(size_of::<u64>());
    // `device_alloc::<u64>` takes a word count, while the padding policy is expressed in bytes.
    // Round up so the padded byte allocation is fully represented by whole u64 words.
    let allocation_words = output_bytes
        .next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING)
        .div_ceil(size_of::<u64>());

    let expected_input_bytes = arrow_bitmap_byte_len(len, input_offset)?;
    vortex_ensure!(
        input_buffer.len() >= expected_input_bytes,
        "Arrow validity bitmap has {} bytes, expected at least {expected_input_bytes}",
        input_buffer.len()
    );

    let mut output = ctx.device_alloc::<u64>(allocation_words)?;

    let (input_view, prefix_bytes) = cuda_aligned_bitmap_view(input_buffer)?;
    let len = u64::try_from(len)?;
    let input_offset = u64::try_from(input_offset)? + (prefix_bytes * 8) as u64;
    let arrow_offset = u64::try_from(arrow_offset)?;
    let input_bytes = u64::try_from(input_view.len())?;

    let kernel = ctx.load_function_with_suffixes("arrow_validity", &["repack"])?;
    // The kernel's grid-stride loop covers words beyond the capped grid.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "capped at MAX_BITMAP_BLOCKS"
    )]
    let num_blocks = output_words
        .div_ceil(BITMAP_THREADS_PER_BLOCK as usize)
        .min(MAX_BITMAP_BLOCKS as usize) as u32;
    let config = LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (BITMAP_THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    ctx.launch_kernel_config(&kernel, config, output_words, |args| {
        args.arg(&input_view)
            .arg(&mut output)
            .arg(&len)
            .arg(&input_offset)
            .arg(&arrow_offset)
            .arg(&input_bytes);
    })?;

    // The kernel masks unused bits in its last word; only unwritten words need zeroing.
    zero_padding(ctx.stream(), &mut output, output_words)?;
    Ok(BufferHandle::new_device(
        CudaDeviceBuffer::new_with_zeroed_tail(output, output_bytes)?.slice(0..output_bytes),
    ))
}

/// Export a Vortex list-view as an Arrow Device array with `List` layout.
async fn export_list_view(
    listview: ListViewArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    // cuDF imports standard Arrow `List`, while Vortex canonical lists are list-views.
    // Try the GPU path first; host list-views can fall back to a CPU rebuild.
    let is_host = listview.as_ref().is_host();
    let gpu_err = match export_device_list_view(listview.clone(), ctx).await {
        Ok(exported) => return Ok(exported),
        Err(err) => err,
    };

    // CPU rebuild requires host-resident buffers; device-resident arrays keep the GPU error.
    if !is_host {
        return Err(gpu_err);
    }

    // The CPU fallback packs ListView ranges into a contiguous List.
    export_list(
        list_from_list_view(listview, ctx.execution_ctx())?,
        ListChildExport::RebuiltListViewChild,
        ctx,
    )
    .await
}

/// Export a standard Vortex list as an Arrow Device array with `List` layout.
async fn export_list(
    array: ListArray,
    child_export: ListChildExport,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = array.len();
    let ListDataParts {
        elements,
        offsets,
        validity,
        ..
    } = array.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    let offsets_buffer = export_arrow_list_offsets(offsets, ctx).await?;
    export_list_layout(
        elements,
        len,
        validity_buffer,
        null_count,
        offsets_buffer,
        child_export,
        ctx,
    )
    .await
}

#[derive(Clone, Copy)]
pub(super) enum ListChildExport {
    /// Preserve concrete child layouts, such as dictionaries,
    /// so exported data matches the schema.
    PreserveConcreteLayout,
    /// Canonicalize temporary encodings introduced by the host ListView
    /// rebuild, while still preserving rebuilt dictionary children.
    ///
    /// This is not equivalent to `export_array`: the take-based rebuild wraps
    /// children in transient encodings (for example `take` returns `Dict`
    /// arrays nested inside struct fields) that the pre-computed export schema
    /// does not include, so they must be canonicalized away before export.
    RebuiltListViewChild,
}

impl ListChildExport {
    async fn export(
        self,
        elements: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowArray> {
        let elements = elements.optimize_ctx(ctx.execution_ctx())?;

        let (elements_child, _) = match self {
            ListChildExport::PreserveConcreteLayout => export_array(elements, ctx).await?,
            ListChildExport::RebuiltListViewChild if elements.as_opt::<Dict>().is_some() => {
                export_array(elements, ctx).await?
            }
            ListChildExport::RebuiltListViewChild => {
                export_canonical(elements.execute_cuda(ctx).await?, ctx).await?
            }
        };
        Ok(elements_child)
    }
}

/// Build the shared Arrow Device `List` parent once offsets and validity are ready.
pub(super) async fn export_list_layout(
    elements: ArrayRef,
    len: usize,
    validity_buffer: Option<BufferHandle>,
    null_count: i64,
    offsets_buffer: BufferHandle,
    child_export: ListChildExport,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let elements_child = {
        let scope = ExportContextGuard::new(ctx);
        scope.ctx.export_field_depth += 1;
        scope.ctx.export_integer_type = None;
        scope.ctx.export_decimal_type = None;
        scope.ctx.export_preserve_dictionary = false;
        child_export.export(elements, scope.ctx).await?
    };

    let mut private_data = PrivateData::new(
        vec![validity_buffer, Some(offsets_buffer)],
        vec![elements_child],
        ctx,
    )?;
    let sync_event = private_data.sync_event();

    let mut arrow_list = ArrowArray::empty();
    arrow_list.length = len as i64;
    arrow_list.null_count = null_count;
    arrow_list.n_buffers = 2;
    arrow_list.buffers = private_data.buffer_ptrs.as_mut_ptr();
    arrow_list.n_children = 1;
    arrow_list.children = private_data.children.as_mut_ptr();
    arrow_list.release = Some(release_array);
    arrow_list.private_data = Box::into_raw(private_data).cast();

    Ok((arrow_list, sync_event))
}

/// Export a Vortex fixed-size-list as an Arrow Device array with `List` layout.
///
/// cuDF's Arrow Device import accepts `List`/`LargeList` as cuDF `LIST`, but rejects
/// `FixedSizeList`, so emit equivalent standard Arrow `List` offsets.
async fn export_fixed_size_list(
    array: FixedSizeListArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = array.len();
    let list_size = array.list_size();
    let FixedSizeListDataParts {
        elements, validity, ..
    } = array.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;
    let offsets_buffer = fixed_size_list_offsets(len, list_size, ctx)?;

    export_list_layout(
        elements,
        len,
        validity_buffer,
        null_count,
        offsets_buffer,
        ListChildExport::PreserveConcreteLayout,
        ctx,
    )
    .await
}

fn fixed_size_list_offsets(
    len: usize,
    list_size: u32,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let list_size = i32::try_from(list_size).map_err(|_| {
        vortex_err!(
            "cannot export FixedSizeList with list size {list_size}: Arrow List offsets require i32"
        )
    })?;
    let len_i32 = i32::try_from(len)?;
    len_i32
        .checked_mul(list_size)
        .ok_or_else(|| vortex_err!("FixedSizeList Arrow List offsets exceed i32 range"))?;

    let output_len = len
        .checked_add(1)
        .ok_or_else(|| vortex_err!("FixedSizeList Arrow List offsets length overflows usize"))?;
    let mut offsets = ctx.device_alloc::<i32>(output_len)?;
    let base = 0i32;
    let output_len_u64 = output_len as u64;
    let kernel = ctx.load_function_with_suffixes("sequence", &["i32"])?;

    ctx.launch_kernel(&kernel, output_len, |args| {
        args.arg(&mut offsets)
            .arg(&base)
            .arg(&list_size)
            .arg(&output_len_u64);
    })?;

    Ok(BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(
        offsets,
    )?)))
}

/// Return Arrow Device `List` offsets as an `i32` device buffer.
async fn export_arrow_list_offsets(
    offsets: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let offsets = if offsets.dtype().as_ptype() == PType::I32 {
        offsets
    } else {
        offsets.cast(DType::Primitive(PType::I32, Nullability::NonNullable))?
    };
    let offsets = offsets.execute_cuda(ctx).await?;
    let Canonical::Primitive(offsets) = offsets else {
        vortex_bail!("list offsets must be primitive, got {}", offsets.dtype());
    };

    let PrimitiveDataParts { ptype, buffer, .. } = offsets.into_data_parts();
    vortex_ensure_eq!(
        ptype,
        PType::I32,
        "list offsets cast to i32 produced an unexpected ptype"
    );

    ctx.ensure_on_device(buffer)
}

async fn export_struct(
    array: StructArray,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    let len = array.len();
    let StructDataParts {
        validity,
        fields,
        struct_fields,
    } = array.into_data_parts();

    let (validity_buffer, null_count) = export_arrow_validity_buffer(validity, len, 0, ctx).await?;

    // Release earlier exports if a later child fails or this future is cancelled.
    let mut pending = PendingArrowChildren {
        children: Vec::with_capacity(fields.len()),
        dictionary: None,
    };

    // Export the fields concurrently, each on its own stream, so that while one field waits for
    // a readback (e.g. a string total that sizes its output) the others keep the GPU busy.
    let mut field_ctxs = fields
        .iter()
        .zip(struct_fields.names().iter())
        .map(|(field, name)| {
            let mut child = ctx.fork()?;
            child.export_integer_type = super::top_level_integer_target(name.as_ref(), ctx);
            child.export_decimal_type = super::top_level_decimal_target(name.as_ref(), ctx);
            child.export_preserve_dictionary =
                super::preserve_top_level_string_dictionary(name.as_ref(), field, ctx)?;
            child.export_field_depth += 1;
            Ok(child)
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let exports = join_all(fields.iter().zip(field_ctxs.iter_mut()).map(
        |(field, field_ctx)| async move {
            let (arrow_field, _) = export_array(field.clone(), field_ctx).await?;
            // Release the field if a sibling fails or the join is cancelled.
            let exported = PendingArrowChildren {
                children: vec![arrow_field],
                dictionary: None,
            };
            field_ctx.validate_checked_output().await?;
            let done = field_ctx
                .stream()
                .record_event(None)
                .map_err(|err| vortex_err!("Failed to record CUDA field export event: {err}"));
            Ok::<_, VortexError>((exported, done))
        },
    ))
    .await;

    // Keep every exported field for release before reporting the first error.
    let mut first_error = None;
    let mut field_events = Vec::with_capacity(fields.len());
    for export in exports {
        match export {
            Ok((mut exported, done)) => {
                pending.children.append(&mut exported.children);
                field_events.push(done);
            }
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    // The struct's sync event, recorded on this stream, must cover every field's stream.
    for done in field_events {
        ctx.stream()
            .wait(&done?)
            .map_err(|err| vortex_err!("Failed to wait for CUDA field export: {err}"))?;
    }

    let mut private_data =
        PrivateData::new(vec![validity_buffer], mem::take(&mut pending.children), ctx)?;
    let sync_event: SyncEvent = private_data.sync_event();

    // Populate the ArrowArray with the child arrays.
    let mut arrow_struct = ArrowArray::empty();
    arrow_struct.length = len as i64;
    arrow_struct.null_count = null_count;
    arrow_struct.n_children = fields.len() as i64;
    arrow_struct.children = private_data.children.as_mut_ptr();

    // StructArray has one buffer slot for its optional validity bitmap.
    arrow_struct.n_buffers = 1;
    arrow_struct.buffers = private_data.buffer_ptrs.as_mut_ptr();
    arrow_struct.release = Some(release_array);
    arrow_struct.private_data = Box::into_raw(private_data).cast();

    Ok((arrow_struct, sync_event))
}

/// Export fixed-size array data that owns a single buffer of values.
fn export_fixed_size(
    buffer: BufferHandle,
    len: usize,
    offset: usize,
    validity: Option<BufferHandle>,
    null_count: i64,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(ArrowArray, SyncEvent)> {
    vortex_ensure!(
        buffer.is_on_device(),
        "buffer must already be copied to device before calling"
    );

    let mut private_data = PrivateData::new(vec![validity, Some(buffer)], vec![], ctx)?;
    let sync_event: SyncEvent = private_data.sync_event();

    // Return a copy of the CudaEvent
    let arrow_array = ArrowArray {
        length: len as i64,
        null_count,
        offset: offset as i64,
        // 1 (optional) buffer for nulls, one buffer for the data
        n_buffers: 2,
        buffers: private_data.buffer_ptrs.as_mut_ptr(),
        n_children: 0,
        children: ptr::null_mut(),
        release: Some(release_array),
        dictionary: ptr::null_mut(),
        private_data: Box::into_raw(private_data).cast(),
    };

    Ok((arrow_array, sync_event))
}

unsafe extern "C" fn release_array(array: *mut ArrowArray) {
    // SAFETY: this is only safe if we're dropping an ArrowArray that was
    // created from Rust code. This is necessary to ensure that the fields
    // inside the CudaPrivateData get dropped to free native/GPU memory.
    unsafe {
        if array.is_null() || (*array).release.is_none() {
            return;
        }

        let private_data_ptr = ptr::replace(&raw mut (*array).private_data, ptr::null_mut());

        if !private_data_ptr.is_null() {
            let mut private_data = Box::from_raw(private_data_ptr.cast::<PrivateData>());
            // Queue a non-blocking wait so CudaSlice::Drop frees after export work.
            if let Err(err) = private_data.cuda_stream.wait(&private_data.export_event) {
                // Arrow release callbacks cannot return errors to their caller.
                error!(error = ?err, "Failed to enqueue CUDA Arrow release wait");
            }
            release_children(&mut private_data);
            release_dictionary(&mut private_data);
        }

        // update the release function to NULL to avoid any possibility of double-frees.
        (*array).release = None;
    }
}

/// Release all owned child arrays stored in private data.
unsafe fn release_children(private_data: &mut PrivateData) {
    unsafe {
        let children = mem::take(&mut private_data.children);
        for child in children {
            release_array_ptr(child);
        }
    }
}

/// Release the owned dictionary array, if this Arrow array has one.
unsafe fn release_dictionary(private_data: &mut PrivateData) {
    unsafe {
        let dictionary = ptr::replace(&raw mut private_data.dictionary, ptr::null_mut());
        release_array_ptr(dictionary);
    }
}

/// Release an ArrowArray pointer allocated for private data.
unsafe fn release_array_ptr(array: *mut ArrowArray) {
    unsafe {
        if !array.is_null() {
            if let Some(release) = (*array).release {
                release(array);
            }
            // Owned arrays are allocated with Box::into_raw in PrivateData, so the release callback
            // must also reclaim the ArrowArray allocation itself.
            drop(Box::from_raw(array));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::Schema;
    use rstest::rstest;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::DecimalArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::FixedSizeListArray;
    use vortex::array::arrays::ListArray;
    use vortex::array::arrays::ListViewArray;
    use vortex::array::arrays::NullArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::Slice;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::arrays::WidenArray;
    use vortex::array::arrays::primitive::PrimitiveArrayExt;
    use vortex::array::arrays::varbinview::BinaryView;
    use vortex::array::assert_arrays_eq;
    use vortex::array::buffer::BufferHandle;
    use vortex::array::builtins::ArrayBuiltins;
    use vortex::array::optimizer::ArrayOptimizer;
    use vortex::array::validity::Validity;
    use vortex::arrow::ArrowSessionExt;
    use vortex::arrow::ExecuteArrowExt;
    use vortex::buffer::BitBuffer;
    use vortex::buffer::Buffer;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::DType;
    use vortex::dtype::DecimalDType;
    use vortex::dtype::DecimalType;
    use vortex::dtype::FieldNames;
    use vortex::dtype::NativeDecimalType;
    use vortex::dtype::NativePType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::dtype::half::f16;
    use vortex::dtype::i256;
    use vortex::encodings::decimal_byte_parts::DecimalByteParts;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fsst::FSST;
    use vortex::encodings::fsst::FSSTArrayExt;
    use vortex::encodings::fsst::fsst_compress;
    use vortex::encodings::fsst::fsst_train_compressor;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::error::vortex_bail;
    use vortex::error::vortex_err;
    use vortex::extension::datetime::TimeUnit;
    use vortex::session::VortexSession;
    use vortex::temporal::arrays::TemporalArray;

    use crate::CudaBufferExt;
    use crate::CudaDeviceBuffer;
    use crate::CudaDispatchMode;
    use crate::CudaExecutionCtx;
    use crate::DictionaryExport;
    use crate::arrow::ARROW_DEVICE_CUDA;
    use crate::arrow::ArrowArray;
    use crate::arrow::ArrowDeviceArray;
    use crate::arrow::DeviceArrayExt;
    use crate::arrow::PrivateData;
    use crate::arrow::arrow_schema_for_array;
    use crate::arrow::canonical::BITMAP_THREADS_PER_BLOCK;
    use crate::arrow::canonical::MAX_BITMAP_BLOCKS;
    use crate::arrow::canonical::count_arrow_validity_nulls;
    use crate::arrow::canonical::export_arrow_validity_buffer;
    use crate::arrow::canonical::repack_arrow_bitmap;
    use crate::arrow::dictionary_tests::upload;
    use crate::arrow::tests::private_data_buffer_bytes;
    use crate::device_buffer::CUDF_VALIDITY_BUFFER_PADDING;
    use crate::device_buffer::test_support::cuda_address;
    use crate::device_buffer::test_support::cuda_backing_allocation;
    use crate::executor::CudaArrayExt;
    use crate::session::CudaSession;
    use crate::session::VarBinExportLayout;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex::temporal::initialize(&session);
        session
    });

    fn device_bool(
        bits: BitBuffer,
        validity: Validity,
        ctx: &CudaExecutionCtx,
    ) -> VortexResult<BoolArray> {
        let (offset, len, bytes) = bits.into_inner();
        let buffer = ctx.stream().copy_to_device(bytes.as_ref())?;
        BoolArray::try_new_from_handle(buffer, offset, len, validity)
    }
    unsafe fn release_exported_array(array: *mut ArrowArray) {
        unsafe {
            if let Some(release) = (*array).release {
                release(array);
            }
        }
    }

    fn cuda_ctx_with_varbin_layout(layout: VarBinExportLayout) -> VortexResult<CudaExecutionCtx> {
        let session = VortexSession::empty()
            .with_some(CudaSession::try_default()?.with_varbin_export_layout(layout));
        vortex::file::register_default_encodings(&session);
        CudaSession::create_execution_ctx(&session)
    }

    // Compress values into a concrete FSST array so exports take the direct FSST path.
    fn fsst_array_from(
        values: &[Option<&'static [u8]>],
        dtype: DType,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let varbin = VarBinArray::from_iter(values.iter().copied(), dtype).into_array();
        let compressor = fsst_train_compressor(&varbin, ctx.execution_ctx())?;
        Ok(fsst_compress(&varbin, &compressor, ctx.execution_ctx())?.into_array())
    }

    // Assert an exported varbin array against the logical values: offsets are the prefix sum
    // of lengths (nulls contribute zero), values are the non-null bytes concatenated, and the
    // Arrow null bitmap marks exactly the null slots.
    fn assert_varbin_contents(
        array: &ArrowArray,
        values: &[Option<&'static [u8]>],
    ) -> VortexResult<()> {
        let mut expected_offsets = vec![0i32];
        let mut expected_values = Vec::new();
        for value in values {
            if let Some(value) = value {
                expected_values.extend_from_slice(value);
            }
            expected_offsets.push(i32::try_from(expected_values.len())?);
        }
        let null_count = values.iter().filter(|value| value.is_none()).count();

        assert_binary_layout(
            array,
            i64::try_from(values.len())?,
            i64::try_from(null_count)?,
            &expected_offsets,
            &expected_values,
        )?;

        if null_count > 0 {
            let bitmap = private_data_buffer_bytes(array, 0)?;
            for (index, value) in values.iter().enumerate() {
                let bit = (bitmap.as_ref()[index / 8] >> (index % 8)) & 1;
                assert_eq!(bit == 1, value.is_some(), "validity bit {index}");
            }
        }
        Ok(())
    }

    // Assert Arrow Device metadata that consumers use before reading buffers.
    fn assert_device_metadata(
        device_array: &ArrowDeviceArray,
        expected_device_id: i64,
        expect_sync_event: bool,
    ) {
        assert_eq!(device_array.device_id, expected_device_id);
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(device_array.reserved, [0, 0, 0]);
        assert_eq!(device_array.sync_event.is_null(), !expect_sync_event);
    }

    // Assert an exported array has a device null bitmap in buffer slot 0.
    fn assert_null_buffer(array: &ArrowArray, expected_null_count: i64) -> VortexResult<()> {
        assert_eq!(array.null_count, expected_null_count);
        let buffers =
            unsafe { std::slice::from_raw_parts(array.buffers, usize::try_from(array.n_buffers)?) };
        assert!(!buffers[0].is_null());
        Ok(())
    }

    // Read Arrow validity at the exported bit offset, including synthesized bitmaps.
    async fn assert_nullable_export(
        array: ArrayRef,
        expected_n_buffers: i64,
        expected_null_count: i64,
        expected_validity: &[bool],
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrowDeviceArray> {
        let device_array = array.export_device_array(ctx).await?;
        assert_eq!(device_array.array.n_buffers, expected_n_buffers);
        assert_null_buffer(&device_array.array, expected_null_count)?;
        assert_eq!(
            usize::try_from(device_array.array.length)?,
            expected_validity.len()
        );
        let offset = usize::try_from(device_array.array.offset)?;
        let bits = BitBuffer::new(
            private_data_buffer_bytes(&device_array.array, 0)?,
            offset + expected_validity.len(),
        );
        assert_eq!(
            bits.slice(offset..offset + expected_validity.len()),
            BitBuffer::from_iter(expected_validity.iter().copied())
        );
        Ok(device_array)
    }

    // Assert common Utf8View/BinaryView export metadata and buffers.
    fn assert_varbinview_shape(
        array: &ArrowArray,
        expected_len: i64,
        expected_null_count: i64,
    ) -> VortexResult<()> {
        assert_eq!(array.length, expected_len);
        assert_eq!(array.null_count, expected_null_count);
        assert_eq!(array.offset, 0);
        assert_eq!(array.n_children, 0);
        assert!(array.release.is_some());
        assert!(!array.private_data.is_null());
        assert!(array.n_buffers >= 3);

        let n_buffers = usize::try_from(array.n_buffers)?;
        let buffers = unsafe { std::slice::from_raw_parts(array.buffers, n_buffers) };
        assert_eq!(buffers[0].is_null(), expected_null_count == 0);
        assert!(buffers[1..].iter().all(|buffer| !buffer.is_null()));

        let private_data = unsafe { &*array.private_data.cast::<PrivateData>() };
        assert_eq!(
            private_data.buffers[1]
                .as_ref()
                .vortex_expect("views buffer should be present")
                .len(),
            usize::try_from(expected_len)? * size_of::<BinaryView>()
        );
        assert_eq!(
            private_data.buffers[n_buffers - 1]
                .as_ref()
                .vortex_expect("variadic buffer sizes should be present")
                .len(),
            (n_buffers - 3) * size_of::<i64>()
        );

        Ok(())
    }

    // Assert exact variadic buffer count and data-buffer lengths.
    fn assert_varbinview_layout(
        array: &ArrowArray,
        expected_len: i64,
        expected_null_count: i64,
        expected_data_buffer_lengths: &[usize],
    ) -> VortexResult<()> {
        assert_varbinview_shape(array, expected_len, expected_null_count)?;

        let expected_n_buffers = expected_data_buffer_lengths.len() + 3;
        assert_eq!(usize::try_from(array.n_buffers)?, expected_n_buffers);

        let private_data = unsafe { &*array.private_data.cast::<PrivateData>() };
        for (buffer, expected_len) in private_data.buffers
            [2..2 + expected_data_buffer_lengths.len()]
            .iter()
            .zip(expected_data_buffer_lengths)
        {
            assert_eq!(
                buffer
                    .as_ref()
                    .vortex_expect("variadic data buffer should be present")
                    .len(),
                *expected_len
            );
        }
        Ok(())
    }

    // Build a VarBinView fixture with out-of-line values in separate data buffers.
    fn multi_buffer_varbinview(dtype: DType) -> (ArrayRef, [usize; 2]) {
        let first = ByteBuffer::copy_from("first value stored out-of-line".as_bytes());
        let second = ByteBuffer::copy_from("second value stored out-of-line".as_bytes());
        let buffer_lengths = [first.len(), second.len()];
        let views = Buffer::from_iter([
            BinaryView::make_view(b"inline", 0, 0),
            BinaryView::make_view(&first, 0, 0),
            BinaryView::make_view(&second, 1, 0),
        ]);

        let array = VarBinViewArray::try_new(
            views,
            Arc::from([first, second]),
            dtype,
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )
        .vortex_expect("valid multi-buffer VarBinViewArray")
        .into_array();

        (array, buffer_lengths)
    }

    async fn primitive_on_device<T: NativePType>(
        values: impl IntoIterator<Item = T>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let primitive = PrimitiveArray::from_iter(values);
        let handle = ctx.ensure_on_device(primitive.buffer_handle().clone())?;
        Ok(
            PrimitiveArray::from_buffer_handle(handle, T::PTYPE, Validity::NonNullable)
                .into_array(),
        )
    }

    async fn primitive_i32_on_device(
        values: impl IntoIterator<Item = i32>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        primitive_on_device(values, ctx).await
    }

    #[expect(clippy::cast_possible_truncation)]
    async fn integer_array_on_device(
        ptype: PType,
        values: &[i64],
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        match ptype {
            PType::U8 => primitive_on_device(values.iter().map(|&value| value as u8), ctx).await,
            PType::U16 => primitive_on_device(values.iter().map(|&value| value as u16), ctx).await,
            PType::U32 => primitive_on_device(values.iter().map(|&value| value as u32), ctx).await,
            PType::U64 => primitive_on_device(values.iter().map(|&value| value as u64), ctx).await,
            PType::I8 => primitive_on_device(values.iter().map(|&value| value as i8), ctx).await,
            PType::I16 => primitive_on_device(values.iter().map(|&value| value as i16), ctx).await,
            PType::I32 => primitive_on_device(values.iter().map(|&value| value as i32), ctx).await,
            PType::I64 => primitive_on_device(values.iter().copied(), ctx).await,
            ptype => {
                vortex_bail!("test helper only supports integer PTypes, got {ptype}")
            }
        }
    }

    async fn nullable_primitive_i32_on_device(
        values: impl IntoIterator<Item = Option<i32>>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let primitive = PrimitiveArray::from_option_iter(values);
        let handle = ctx.ensure_on_device(primitive.buffer_handle().clone())?;
        Ok(
            PrimitiveArray::from_buffer_handle(handle, PType::I32, primitive.validity()?)
                .into_array(),
        )
    }

    fn private_data_buffer_i32_values(
        array: &ArrowArray,
        buffer_idx: usize,
    ) -> VortexResult<Vec<i32>> {
        Ok(Buffer::<i32>::from_byte_buffer(private_data_buffer_bytes(array, buffer_idx)?).to_vec())
    }

    fn private_data_buffer_i16_values(
        array: &ArrowArray,
        buffer_idx: usize,
    ) -> VortexResult<Vec<i16>> {
        Ok(Buffer::<i16>::from_byte_buffer(private_data_buffer_bytes(array, buffer_idx)?).to_vec())
    }

    // Normal uploads add 64-byte padding that can hide out-of-bounds reads and missing export
    // padding. Use exact-sized allocations so these tests exercise those cases.
    fn upload_unpadded(bytes: &ByteBuffer, ctx: &CudaExecutionCtx) -> VortexResult<BufferHandle> {
        let mut allocation = ctx.device_alloc::<u8>(bytes.len())?;
        ctx.stream()
            .memcpy_htod(bytes.as_ref(), &mut allocation)
            .map_err(|err| vortex_err!("Failed to upload unpadded test buffer: {err}"))?;
        Ok(BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(
            allocation,
        )?)))
    }

    /// Assert cuDF word alignment and zeroed tail padding, returning the logical bytes on the host.
    /// With `exact_allocation`, also require the backing allocation to match the padded size.
    fn assert_bitmap_padding(
        buffer: &BufferHandle,
        logical_bytes: usize,
        exact_allocation: bool,
    ) -> VortexResult<ByteBuffer> {
        assert!(buffer.is_on_device());
        assert_eq!(buffer.len(), logical_bytes);
        let pointer = cuda_address(buffer)?;
        assert!(pointer.is_multiple_of(size_of::<u32>() as u64));
        let padded_bytes = logical_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
        let backing = cuda_backing_allocation(buffer)?;
        let start = usize::try_from(pointer - cuda_address(&backing)?)?;
        // Sliced exports may retain a larger allocation; repacked outputs must be exact-sized.
        if exact_allocation {
            assert_eq!(backing.len(), padded_bytes);
        }
        assert!(start + padded_bytes <= backing.len());
        let bytes = backing.try_to_host_sync()?;
        assert!(
            bytes[start + logical_bytes..start + padded_bytes]
                .iter()
                .all(|byte| *byte == 0)
        );
        Ok(bytes.slice_unaligned(start..start + logical_bytes))
    }

    // Assert Arrow Binary export uses the standard null bitmap, i32 offsets, and values layout.
    fn assert_binary_layout(
        array: &ArrowArray,
        expected_len: i64,
        expected_null_count: i64,
        expected_offsets: &[i32],
        expected_values: &[u8],
    ) -> VortexResult<()> {
        assert_eq!(array.length, expected_len);
        assert_eq!(array.null_count, expected_null_count);
        assert_eq!(array.offset, 0);
        assert_eq!(array.n_buffers, 3);
        assert_eq!(array.n_children, 0);
        assert!(array.release.is_some());
        assert!(!array.private_data.is_null());

        let buffers =
            unsafe { std::slice::from_raw_parts(array.buffers, usize::try_from(array.n_buffers)?) };
        assert_eq!(buffers[0].is_null(), expected_null_count == 0);
        assert!(!buffers[1].is_null());
        assert!(!buffers[2].is_null());
        assert_eq!(private_data_buffer_i32_values(array, 1)?, expected_offsets);
        assert_eq!(
            private_data_buffer_bytes(array, 2)?.as_ref(),
            expected_values
        );

        Ok(())
    }

    fn assert_exported_decimal_values<T: NativeDecimalType>(
        array: &ArrowArray,
        expected: &[T],
    ) -> VortexResult<()> {
        let values = Buffer::<T>::from_byte_buffer(private_data_buffer_bytes(array, 1)?);
        assert_eq!(values.as_slice(), expected);
        Ok(())
    }

    // Build a nested struct fixture with an out-of-line string-view value.
    fn nested_struct_array() -> ArrayRef {
        let nested = StructArray::new(
            FieldNames::from_iter(["b", "c"]),
            vec![
                PrimitiveArray::from_iter(0i64..5).into_array(),
                VarBinViewArray::from_iter_str([
                    "one",
                    "two",
                    "this is a longer string for out-of-line storage",
                    "four",
                    "five",
                ])
                .into_array(),
            ],
            5,
            Validity::NonNullable,
        )
        .into_array();

        StructArray::new(
            FieldNames::from_iter(["a", "nested"]),
            vec![PrimitiveArray::from_iter(0u32..5).into_array(), nested],
            5,
            Validity::NonNullable,
        )
        .into_array()
    }

    fn exported_decimal_values(
        array: &ArrowArray,
        precision: u8,
    ) -> VortexResult<Vec<Option<i128>>> {
        let len = usize::try_from(array.length)?;
        let bytes = private_data_buffer_bytes(array, 1)?;
        let values: Vec<i128> = match precision {
            0..=9 => {
                assert_eq!(bytes.len(), len * size_of::<i32>());
                Buffer::<i32>::from_byte_buffer(bytes)
                    .iter()
                    .map(|&value| i128::from(value))
                    .collect()
            }
            10..=18 => {
                assert_eq!(bytes.len(), len * size_of::<i64>());
                Buffer::<i64>::from_byte_buffer(bytes)
                    .iter()
                    .map(|&value| i128::from(value))
                    .collect()
            }
            19..=38 => {
                assert_eq!(bytes.len(), len * size_of::<i128>());
                Buffer::<i128>::from_byte_buffer(bytes).to_vec()
            }
            _ => vortex_bail!("unsupported test decimal precision {precision}"),
        };
        let validity = if array.null_count == 0 {
            BitBuffer::from_iter(std::iter::repeat_n(true, len))
        } else {
            BitBuffer::new(private_data_buffer_bytes(array, 0)?, len)
        };
        assert_eq!(
            array.null_count,
            i64::try_from(len - validity.true_count())?
        );
        Ok(values
            .into_iter()
            .zip(validity.iter())
            .map(|(value, valid)| valid.then_some(value))
            .collect())
    }

    // Fused scans wrap a carrier narrower than the canonical width in DecimalByteParts and
    // slice the result. The export reads the sliced MSP without a canonical round trip. A
    // canonical-width (i64) MSP exported as i32 takes the checked carrier decode.
    #[rstest]
    #[case::narrow_plain(false, false)]
    #[case::narrow_packed(true, false)]
    #[case::canonical_plain(false, true)]
    #[crate::test]
    async fn test_pin_decimal_sliced_byte_parts_carrier(
        #[case] packed: bool,
        #[case] canonical: bool,
        #[values(DecimalType::I32, DecimalType::I64)] target: DecimalType,
    ) -> VortexResult<()> {
        let session = crate::cuda_session();
        let mut cpu = session.create_execution_ctx();
        let values = PrimitiveArray::from_option_iter(
            (0i32..2051).map(|i| (i % 7 != 0).then_some(i % 100 - 50)),
        )
        .into_array();
        let msp = if canonical {
            values
                .cast(DType::Primitive(PType::I64, Nullability::Nullable))?
                .execute::<PrimitiveArray>(&mut cpu)?
                .into_array()
        } else if packed {
            let unsigned = PrimitiveArray::from_option_iter(
                (0i32..2051).map(|i| (i % 7 != 0).then_some(i % 100)),
            )
            .into_array();
            let packed = BitPacked::encode(&unsigned, 7, &mut cpu)?.into_array();
            WidenArray::try_new(packed, DType::Primitive(PType::I64, Nullability::Nullable))?
                .into_array()
        } else {
            WidenArray::try_new(values, DType::Primitive(PType::I64, Nullability::Nullable))?
                .into_array()
        };
        let array = DecimalByteParts::try_new(msp, DecimalDType::new(15, 2))?.into_array();
        for range in [17..2049, 0..1024] {
            let expected = range
                .clone()
                .map(|i| (i % 7 != 0).then_some((i % 100) as i128 - if packed { 0 } else { 50 }))
                .collect::<Vec<_>>();
            let sliced = array.slice(range)?;
            assert!(sliced.is::<Slice>());
            let mut outputs = Vec::new();
            for mode in [CudaDispatchMode::Auto, CudaDispatchMode::StandaloneOnly] {
                let mut ctx = CudaSession::create_execution_ctx(&session)?
                    .with_dispatch_mode(mode)
                    .with_decimal_export_fields(vec![("".to_owned(), target)]);
                let mut exported = sliced
                    .clone()
                    .export_device_array_with_schema(&mut ctx)
                    .await?;
                outputs.push(exported_decimal_values(
                    &exported.array.array,
                    if target == DecimalType::I32 { 9 } else { 15 },
                )?);
                // SAFETY: Each iteration uniquely owns its complete export.
                unsafe { release_exported_array(&raw mut exported.array.array) };
            }
            for output in outputs {
                assert_eq!(output, expected);
            }
        }
        Ok(())
    }

    #[rstest]
    #[case::u8(PrimitiveArray::from_iter(0u8..10).into_array(), 10, DataType::UInt8)]
    #[case::u16(PrimitiveArray::from_iter(0u16..10).into_array(), 10, DataType::UInt16)]
    #[case::u32(PrimitiveArray::from_iter(0u32..10).into_array(), 10, DataType::UInt32)]
    #[case::u64(PrimitiveArray::from_iter(0u64..10).into_array(), 10, DataType::UInt64)]
    #[case::i8(PrimitiveArray::from_iter(0i8..10).into_array(), 10, DataType::Int8)]
    #[case::i16(PrimitiveArray::from_iter(0i16..10).into_array(), 10, DataType::Int16)]
    #[case::i32(PrimitiveArray::from_iter(0i32..10).into_array(), 10, DataType::Int32)]
    #[case::i64(PrimitiveArray::from_iter(0i64..10).into_array(), 10, DataType::Int64)]
    #[case::f16(
        PrimitiveArray::from_iter([f16::from_f32(1.0), f16::from_f32(2.0)]).into_array(),
        2,
        DataType::Float16
    )]
    #[case::f32(
        PrimitiveArray::from_iter([1.0f32, 2.0, 3.0]).into_array(),
        3,
        DataType::Float32
    )]
    #[case::f64(
        PrimitiveArray::from_iter([1.0f64, 2.0, 3.0]).into_array(),
        3,
        DataType::Float64
    )]
    #[crate::test]
    async fn test_export_primitive(
        #[case] array: ArrayRef,
        #[case] expected_len: i64,
        #[case] expected_data_type: DataType,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut exported = array
            .clone()
            .export_device_array_with_schema(&mut ctx)
            .await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", expected_data_type, false));
        assert_eq!(exported.array.array.length, expected_len);
        assert_eq!(exported.array.array.null_count, 0);
        assert_eq!(exported.array.array.offset, 0);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(exported.array.array.n_children, 0);
        assert!(exported.array.array.release.is_some());
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        let actual = PrimitiveArray::from_buffer_handle(
            BufferHandle::new_host(private_data_buffer_bytes(&exported.array.array, 1)?),
            array.dtype().as_ptype(),
            Validity::NonNullable,
        );
        assert_arrays_eq!(actual, array, ctx.execution_ctx());

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_null() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = NullArray::new(7).into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;

        assert_eq!(device_array.array.length, 7);
        assert_eq!(device_array.array.null_count, 7);
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_dictionary() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let out_of_line = "a dictionary value stored out-of-line";
        let array = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(1), Some(0)]).into_array(),
            VarBinViewArray::from_iter_str(["alpha", out_of_line]).into_array(),
        )?
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new(
                "",
                DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
                true,
            )
        );
        assert_eq!(exported.array.array.length, 4);
        assert_eq!(exported.array.array.null_count, 1);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(exported.array.array.n_children, 0);
        assert!(!exported.array.array.dictionary.is_null());
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        let private_data = unsafe { &*exported.array.array.private_data.cast::<PrivateData>() };
        assert_eq!(
            private_data.buffers[1]
                .as_ref()
                .vortex_expect("codes buffer should be present")
                .len(),
            4 * size_of::<i16>()
        );

        let dictionary = unsafe { &*exported.array.array.dictionary };
        assert_binary_layout(
            dictionary,
            2,
            0,
            &[0, 5, i32::try_from(5 + out_of_line.len())?],
            ["alpha", out_of_line].concat().as_bytes(),
        )?;

        let codes = private_data_buffer_i16_values(&exported.array.array, 1)?;
        assert_eq!([codes[0], codes[2], codes[3]], [0, 1, 0]);
        assert_eq!(
            BitBuffer::new(private_data_buffer_bytes(&exported.array.array, 0)?, 4),
            BitBuffer::from_iter([true, false, true, true])
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_dictionary_propagates_value_nulls_to_codes() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = DictArray::try_new(
            PrimitiveArray::from_iter([0u8, 1, 2, 1]).into_array(),
            VarBinViewArray::from_iter_nullable_str([
                Some("alpha"),
                None,
                Some("a dictionary value stored out-of-line"),
            ])
            .into_array(),
        )?
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        assert_eq!(exported.array.array.null_count, 2);
        assert_eq!(
            private_data_buffer_bytes(&exported.array.array, 0)?.as_ref(),
            &[0b0000_0101]
        );
        let dictionary = unsafe { &*exported.array.array.dictionary };
        assert_eq!(dictionary.null_count, 1);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_struct_preserves_dictionary_child() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let dictionary = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(1)]).into_array(),
            VarBinViewArray::from_iter_str(["alpha", "beta"]).into_array(),
        )?
        .into_array();
        let array = StructArray::new(
            FieldNames::from_iter(["dict"]),
            vec![dictionary],
            3,
            Validity::NonNullable,
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new(
                "",
                DataType::Struct(Fields::from(vec![Field::new(
                    "dict",
                    DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
                    true,
                )])),
                false,
            )
        );
        assert_eq!(exported.array.array.n_children, 1);
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let dict_child = unsafe { &*children[0] };
        assert!(!dict_child.dictionary.is_null());
        assert_eq!(dict_child.null_count, 1);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_dictionary_with_nullable_values() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = DictArray::try_new(
            PrimitiveArray::from_iter([0u8, 1, 0]).into_array(),
            PrimitiveArray::from_option_iter([Some(10i32), None]).into_array(),
        )?
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new(
                "",
                DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Int32)),
                true,
            )
        );
        assert_eq!(exported.array.array.null_count, 1);
        assert_eq!(
            private_data_buffer_bytes(&exported.array.array, 0)?.as_ref(),
            &[0b0000_0101]
        );
        assert_eq!(
            private_data_buffer_i16_values(&exported.array.array, 1)?,
            [0, 1, 0]
        );
        let dictionary = unsafe { &*exported.array.array.dictionary };
        assert_eq!(dictionary.null_count, 1);
        assert_eq!(private_data_buffer_i32_values(dictionary, 1)?.len(), 2);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    fn widened_decimal<T: NativeDecimalType>(
        values: impl IntoIterator<Item = T>,
        precision: u8,
        scale: i8,
    ) -> ArrayRef {
        let child = DecimalArray::from_iter(values, DecimalDType::new(T::MAX_PRECISION, scale));
        let dtype = DType::Decimal(
            DecimalDType::new(precision, scale),
            Nullability::NonNullable,
        );
        WidenArray::try_new(child.into_array(), dtype)
            .vortex_expect("the target has a wider canonical width")
            .into_array()
    }

    const MAX_P10: i64 = 9_999_999_999;
    const MAX_P19: i128 = 9_999_999_999_999_999_999;

    async fn assert_exported_decimal<T: NativeDecimalType>(
        array: ArrayRef,
        expected_data_type: DataType,
        expected_values: Vec<T>,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", expected_data_type, false));
        assert_eq!(
            exported.array.array.length,
            i64::try_from(expected_values.len())?
        );
        assert_eq!(exported.array.array.null_count, 0);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(exported.array.array.n_children, 0);
        assert!(exported.array.array.release.is_some());
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        let private_data = unsafe { &*exported.array.array.private_data.cast::<PrivateData>() };
        let value_buffer = private_data.buffers[1]
            .as_ref()
            .vortex_expect("value buffer should be present");
        assert_eq!(value_buffer.len(), expected_values.len() * size_of::<T>());
        assert_exported_decimal_values(&exported.array.array, &expected_values)?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[rstest]
    #[case::i8(
        DecimalArray::from_iter([1i8, -2, 3], DecimalDType::new(2, 1)).into_array(),
        DataType::Decimal32(2, 1),
        vec![1i32, -2, 3]
    )]
    #[case::i16(
        DecimalArray::from_iter([100i16, -200, 300], DecimalDType::new(4, 2)).into_array(),
        DataType::Decimal32(4, 2),
        vec![100i32, -200, 300]
    )]
    #[case::i32(
        DecimalArray::from_iter([10_000i32, -20_000, 30_000], DecimalDType::new(9, 2)).into_array(),
        DataType::Decimal32(9, 2),
        vec![10_000i32, -20_000, 30_000]
    )]
    #[crate::test]
    async fn test_export_decimal32(
        #[case] array: ArrayRef,
        #[case] expected_data_type: DataType,
        #[case] expected_values: Vec<i32>,
    ) -> VortexResult<()> {
        assert_exported_decimal(array, expected_data_type, expected_values).await
    }

    #[rstest]
    #[case::widen_i32(
        widened_decimal([1_000_000i32, -2_000_000, 3_000_000], 10, 2),
        DataType::Decimal64(10, 2),
        vec![1_000_000i64, -2_000_000, 3_000_000]
    )]
    #[case::precision_10_bounds(
        DecimalArray::from_iter([-MAX_P10, 0, MAX_P10], DecimalDType::new(10, 0)).into_array(),
        DataType::Decimal64(10, 0),
        vec![-MAX_P10, 0, MAX_P10]
    )]
    #[case::i64(
        DecimalArray::from_iter([1_000_000i64, -2_000_000, 3_000_000], DecimalDType::new(18, 2)).into_array(),
        DataType::Decimal64(18, 2),
        vec![1_000_000i64, -2_000_000, 3_000_000]
    )]
    #[crate::test]
    async fn test_export_decimal64(
        #[case] array: ArrayRef,
        #[case] expected_data_type: DataType,
        #[case] expected_values: Vec<i64>,
    ) -> VortexResult<()> {
        assert_exported_decimal(array, expected_data_type, expected_values).await
    }

    #[rstest]
    #[case::precision_19_bounds(
        DecimalArray::from_iter([-MAX_P19, 0, MAX_P19], DecimalDType::new(19, 0)).into_array(),
        DataType::Decimal128(19, 0),
        vec![-MAX_P19, 0, MAX_P19]
    )]
    #[case::i128(
        DecimalArray::from_iter([1i128, -2, 3], DecimalDType::new(38, 2)).into_array(),
        DataType::Decimal128(38, 2),
        vec![1i128, -2, 3]
    )]
    #[crate::test]
    async fn test_export_decimal128(
        #[case] array: ArrayRef,
        #[case] expected_data_type: DataType,
        #[case] expected_values: Vec<i128>,
    ) -> VortexResult<()> {
        assert_exported_decimal(array, expected_data_type, expected_values).await
    }

    #[crate::test]
    async fn test_export_empty_decimal() -> VortexResult<()> {
        assert_exported_decimal(
            DecimalArray::new(
                Buffer::<i32>::empty(),
                DecimalDType::new(9, 2),
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
            .into_array(),
            DataType::Decimal32(9, 2),
            Vec::<i32>::new(),
        )
        .await
    }

    #[crate::test]
    async fn test_export_empty_decimal_widening() -> VortexResult<()> {
        assert_exported_decimal(
            DecimalArray::new(
                Buffer::<i8>::empty(),
                DecimalDType::new(2, 2),
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
            .into_array(),
            DataType::Decimal32(2, 2),
            Vec::<i32>::new(),
        )
        .await
    }

    #[crate::test]
    async fn test_export_decimal_from_wider_arrow_import() -> VortexResult<()> {
        let field = Field::new("", DataType::Decimal128(10, 2), false);
        let source = DecimalArray::from_iter([0i64, 1, -2], DecimalDType::new(10, 2)).into_array();
        let arrow = source.execute_arrow(Some(&field), &mut SESSION.create_execution_ctx())?;
        let imported = SESSION.arrow().from_arrow_array(arrow, &field)?;
        assert_exported_decimal(imported, DataType::Decimal64(10, 2), vec![0i64, 1, -2]).await
    }

    #[rstest]
    #[case::widen_i64(
        widened_decimal([-1i64 << 55, 0, 1 << 55], 39, 0),
        DataType::Decimal256(39, 0),
        [-1 << 55, 0, 1 << 55].map(i256::from_i128).to_vec()
    )]
    #[case::widen_i128(
        widened_decimal([1i128, -2, 3], 39, 2),
        DataType::Decimal256(39, 2),
        vec![i256::from_i128(1), i256::from_i128(-2), i256::from_i128(3)]
    )]
    #[case::i256(
        DecimalArray::from_iter(
            [i256::from_parts(0, -1), i256::from_i128(0), i256::from_parts(0, 1)],
            DecimalDType::new(76, 2),
        )
        .into_array(),
        DataType::Decimal256(76, 2),
        vec![i256::from_parts(0, -1), i256::from_i128(0), i256::from_parts(0, 1)]
    )]
    #[crate::test]
    async fn test_export_decimal256(
        #[case] array: ArrayRef,
        #[case] expected_data_type: DataType,
        #[case] expected_values: Vec<i256>,
    ) -> VortexResult<()> {
        assert_exported_decimal(array, expected_data_type, expected_values).await
    }

    #[crate::test]
    async fn test_export_temporal() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = TemporalArray::new_date(
            PrimitiveArray::from_iter([100i32, 200, 300]).into_array(),
            TimeUnit::Days,
        )
        .into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;

        assert_eq!(device_array.array.length, 3);
        assert_eq!(device_array.array.null_count, 0);
        assert_eq!(device_array.array.n_buffers, 2);
        assert_eq!(device_array.array.n_children, 0);
        assert!(device_array.array.release.is_some());
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);

        assert_eq!(
            private_data_buffer_i32_values(&device_array.array, 1)?,
            [100, 200, 300]
        );

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    #[rstest]
    #[case::host(3, false)]
    #[case::device(3, true)]
    #[case::empty(0, false)]
    #[crate::test]
    async fn test_export_bool(#[case] len: usize, #[case] on_device: bool) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;

        let bits = BitBuffer::from_iter([true, false, true].into_iter().take(len));
        let array = if on_device {
            device_bool(bits, Validity::NonNullable, &ctx)?
        } else {
            BoolArray::from(bits)
        }
        .into_array();
        let input_values = on_device.then(|| array.buffer_handles()[0].clone());
        let mut device_array = array.export_device_array(&mut ctx).await?;

        assert_eq!(device_array.array.length, i64::try_from(len)?);
        assert_eq!(device_array.array.offset, 0);
        assert_eq!(device_array.array.null_count, 0);
        assert_eq!(device_array.array.n_buffers, 2);
        assert_eq!(device_array.array.n_children, 0);
        assert!(device_array.array.release.is_some());
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);

        if let Some(input_values) = input_values {
            // SAFETY: The live export owns PrivateData until release below.
            let private = unsafe { &*device_array.array.private_data.cast::<PrivateData>() };
            let values = private.buffers[1]
                .as_ref()
                .ok_or_else(|| vortex_err!("expected exported bool values"))?;
            assert_eq!(cuda_address(values)?, cuda_address(&input_values)?);
        }

        assert_eq!(
            BitBuffer::new(private_data_buffer_bytes(&device_array.array, 1)?, len),
            BitBuffer::from_iter([true, false, true].into_iter().take(len)),
        );

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    #[rstest]
    #[case::byte_aligned(8, 33, 0)]
    #[case::bit_offset(13, 65, 0)]
    #[case::last_byte(9, 1, 0)]
    #[case::aligned_unpadded(64, 33, 0)]
    #[case::middle_slice(13, 65, 17)]
    #[case::word_boundary(31, 34, 0)]
    #[case::below_padding_block(13, 499, 0)]
    // 520 uploaded rows sliced at 13: offset 5, 507 rows, exactly 64 validity bytes.
    #[case::full_padding_block(13, 507, 0)]
    #[case::above_padding_block(13, 515, 0)]
    #[crate::test]
    async fn test_export_byte_sliced_bool_values(
        #[case] start: usize,
        #[case] len: usize,
        #[case] suffix_len: usize,
        #[values(false, true)] nullable: bool,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let source_len = start + len + suffix_len;
        let source_bits = BitBuffer::from_iter((0..source_len).map(|idx| idx % 5 < 2));
        let values = upload_unpadded(source_bits.inner(), &ctx)?;
        let valid_bits = BitBuffer::from_iter((0..source_len).map(|idx| idx % 3 != 0));
        let validity = if nullable {
            Validity::Array(
                device_bool(valid_bits.clone(), Validity::NonNullable, &ctx)?.into_array(),
            )
        } else {
            Validity::NonNullable
        };
        let array = BoolArray::try_new_from_handle(values, 0, source_len, validity)?;
        let range = start..start + len;
        let mut exported = array
            .slice(range.clone())?
            .export_device_array(&mut ctx)
            .await?;
        ctx.synchronize_stream()?;

        let offset = usize::try_from(exported.array.offset)?;
        assert_eq!(offset, start % 8);
        assert_eq!(exported.array.length, i64::try_from(len)?);
        assert_eq!(exported.array.n_buffers, 2);
        // SAFETY: The export owns live PrivateData until release below.
        let private = unsafe { &*exported.array.private_data.cast::<PrivateData>() };
        let logical_bytes = (offset + len).div_ceil(8);
        let padded_bytes = logical_bytes.next_multiple_of(CUDF_VALIDITY_BUFFER_PADDING);
        for (index, expected) in [(1, source_bits), (0, valid_bits)] {
            if index == 0 && !nullable {
                assert!(private.buffers[0].is_none());
                continue;
            }
            let buffer = private.buffers[index]
                .as_ref()
                .ok_or_else(|| vortex_err!("expected exported bool buffer {index}"))?;
            let bytes = assert_bitmap_padding(buffer, logical_bytes, false)?;
            assert!(buffer.has_zeroed_tail_padding(logical_bytes, padded_bytes)?);
            assert_eq!(
                BitBuffer::new(bytes, offset + len).slice(offset..offset + len),
                expected.slice(range.clone())
            );
        }
        let null_count = if nullable {
            range.filter(|idx| idx % 3 == 0).count()
        } else {
            0
        };
        assert_eq!(exported.array.null_count, i64::try_from(null_count)?);
        // SAFETY: This is the sole release of the successfully exported array.
        unsafe { release_exported_array(&raw mut exported.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_varbinview_opt_in() -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBinView)?;

        let out_of_line = "this is a longer string for out-of-line storage";
        let array = VarBinViewArray::from_iter_str(["hello", "world", out_of_line]).into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;

        assert_varbinview_layout(&device_array.array, 3, 0, &[out_of_line.len()])?;
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_binary_inline_outline_values() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let out_of_line = b"this binary payload is longer than twelve bytes";
        let array = VarBinViewArray::from_iter_nullable_bin([
            Some(b"" as &[u8]),
            Some(b"\x00\xff\xfe"),
            None,
            Some(b"short"),
            Some(out_of_line),
        ])
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Binary, true));
        assert_binary_layout(
            &exported.array.array,
            5,
            1,
            &[0, 0, 3, 3, 8, i32::try_from(8 + out_of_line.len())?],
            &[b"\x00\xff\xfe".as_slice(), b"short", out_of_line].concat(),
        )?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_binary_empty_and_all_null() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let empty = VarBinViewArray::from_iter_nullable_bin(std::iter::empty::<Option<&[u8]>>())
            .into_array();
        let mut exported = empty.export_device_array_with_schema(&mut ctx).await?;
        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Binary, true));
        assert_binary_layout(&exported.array.array, 0, 0, &[0], b"")?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);
        unsafe { release_exported_array(&raw mut exported.array.array) };

        let all_null =
            VarBinViewArray::from_iter_nullable_bin([None::<&[u8]>, None::<&[u8]>]).into_array();
        let mut exported = all_null.export_device_array_with_schema(&mut ctx).await?;
        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Binary, true));
        assert_binary_layout(&exported.array.array, 2, 2, &[0, 0, 0], b"")?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);
        unsafe { release_exported_array(&raw mut exported.array.array) };

        Ok(())
    }

    #[crate::test]
    async fn test_export_binary_invalid_data_buffer_ref_errors() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let view = BinaryView::make_view(b"this references a missing data buffer", 0, 0);
        let array = VarBinViewArray::new_handle(
            BufferHandle::new_host(Buffer::from_iter([view]).into_byte_buffer()),
            Arc::from([]),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
        )
        .into_array();

        let err = array
            .export_device_array_with_schema(&mut ctx)
            .await
            .expect_err("missing binary data buffer should fail");
        assert!(
            err.to_string()
                .contains("a view references an invalid data buffer")
        );

        Ok(())
    }

    #[crate::test]
    async fn test_export_binary_i32_offset_overflow_errors() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let view = BinaryView::new_ref(i32::MAX as u32 + 1, [0; 4], 0, 0);
        let array = VarBinViewArray::new_handle(
            BufferHandle::new_host(Buffer::from_iter([view]).into_byte_buffer()),
            Arc::from([]),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
        )
        .into_array();

        let err = array
            .export_device_array_with_schema(&mut ctx)
            .await
            .expect_err("oversized binary value should fail Arrow Binary export");
        assert!(
            err.to_string()
                .contains("offsets exceed i32 range required by Arrow Binary")
        );

        Ok(())
    }

    #[crate::test]
    async fn test_export_list() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = ListArray::try_new(
            PrimitiveArray::from_iter(0i32..5).into_array(),
            PrimitiveArray::from_iter([0i32, 2, 2, 5]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )?
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(Field::LIST_FIELD_DEFAULT_NAME, DataType::Int32, false),
                false,
            )
        );
        assert_eq!(exported.array.array.length, 3);
        assert_eq!(exported.array.array.null_count, 0);
        assert_eq!(exported.array.array.n_buffers, 2);
        let buffers = unsafe { std::slice::from_raw_parts(exported.array.array.buffers, 2) };
        assert!(buffers[0].is_null());
        assert!(!buffers[1].is_null());
        assert_eq!(exported.array.array.n_children, 1);
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let elements = unsafe { &*children[0] };
        assert_eq!(elements.length, 5);
        assert_eq!(elements.n_buffers, 2);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 2, 5]
        );
        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            (0..5).collect::<Vec<_>>()
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // Regression test: when the export schema is derived from the dtype alone (the top-level
    // array is not one of the concretely-handled encodings), list element fields must still
    // reflect the session's varbin export layout, or consumers would read the offset-based
    // element data through a view-typed schema.
    #[rstest]
    #[case::varbin(VarBinExportLayout::VarBin, DataType::Utf8, 3)]
    #[case::varbin_view(VarBinExportLayout::VarBinView, DataType::Utf8View, 4)]
    #[crate::test]
    async fn test_export_chunked_list_utf8_element_matches_schema(
        #[case] layout: VarBinExportLayout,
        #[case] expected_element_type: DataType,
        #[case] expected_element_n_buffers: i64,
    ) -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(layout)?;

        let elements = VarBinViewArray::from_iter_str([
            "hello",
            "world",
            "this is a longer string for out-of-line storage",
        ])
        .into_array();
        let chunk = ListArray::try_new(
            elements,
            PrimitiveArray::from_iter([0i32, 2, 3]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )?
        .into_array();
        let dtype = chunk.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk], dtype)?.into_array();

        let mut exported = chunked.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        let DataType::List(element_field) = field.data_type() else {
            vortex_bail!("expected List schema, got {:?}", field.data_type());
        };
        assert_eq!(element_field.data_type(), &expected_element_type);

        assert_eq!(exported.array.array.n_children, 1);
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let element_array = unsafe { &*children[0] };
        assert_eq!(element_array.n_buffers, expected_element_n_buffers);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // Standard Arrow Utf8/Binary uses i32 offsets. Oversized FSST exports keep that stable schema
    // and return a clear error rather than changing layout based on batch contents.
    #[crate::test]
    async fn test_oversized_fsst_varbin_export_errors() -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBin)?;

        let varbin = VarBinArray::from_iter(
            [Some(&b"short"[..]), Some(&b"another value"[..])],
            DType::Utf8(Nullability::NonNullable),
        )
        .into_array();
        let compressor = fsst_train_compressor(&varbin, ctx.execution_ctx())?;
        let fsst = fsst_compress(&varbin, &compressor, ctx.execution_ctx())?;

        // Same codes, but uncompressed lengths whose sum exceeds i32::MAX.
        let oversized = FSST::try_new_with_symbol_table(
            DType::Utf8(Nullability::NonNullable),
            fsst.symbol_table(),
            fsst.codes(),
            PrimitiveArray::from_iter([i32::MAX, i32::MAX]).into_array(),
            ctx.execution_ctx(),
        )?
        .into_array();
        let schema = arrow_schema_for_array(&oversized, &mut ctx)?;
        assert_eq!(
            Field::try_from(&schema)?,
            Field::new("", DataType::Utf8, false)
        );

        let error = oversized
            .export_device_array(&mut ctx)
            .await
            .err()
            .vortex_expect("oversized FSST varbin export must fail");
        assert!(
            error
                .to_string()
                .contains("length sum exceeds Arrow i32 offset range")
        );
        Ok(())
    }

    // Content coverage for the direct FSST varbin export: offsets, values, and null bitmap,
    // not just schema shape.
    #[rstest]
    #[case::utf8_inline_and_outlined(
        vec![Some(&b""[..]),
             Some(&b"short"[..]),
             Some(&b"this value is stored out of line in the heap"[..])],
        DType::Utf8(Nullability::NonNullable),
    )]
    #[case::partial_nulls(
        vec![Some(&b"alpha"[..]), None, Some(&b"gamma"[..]), None, Some(&b"epsilon"[..])],
        DType::Utf8(Nullability::Nullable),
    )]
    #[case::all_nulls(
        vec![None, None, None, None, None],
        DType::Binary(Nullability::Nullable),
    )]
    #[case::all_empty(
        vec![Some(&b""[..]), Some(&b""[..]), Some(&b""[..])],
        DType::Binary(Nullability::NonNullable),
    )]
    #[case::empty(vec![], DType::Utf8(Nullability::NonNullable))]
    // Cross multiple scan tiles with a ragged tail and a row pattern that shifts at tile boundaries.
    #[case::large_ragged_binary(
        [Some(&b"\xff"[..]), None, Some(&b""[..]), Some(&b"longer binary value"[..]), Some(&b"ab"[..])]
            .into_iter()
            .cycle()
            .take(131_075)
            .collect(),
        DType::Binary(Nullability::Nullable),
    )]
    #[crate::test]
    async fn test_export_fsst_varbin_contents(
        #[case] values: Vec<Option<&'static [u8]>>,
        #[case] dtype: DType,
        #[values(DictionaryExport::Preserve, DictionaryExport::Decode)] policy: DictionaryExport,
    ) -> VortexResult<()> {
        // Reject standalone FSST execution to catch eager canonicalization before direct export.
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBin)?
            .with_dictionary_export(policy)
            .with_dispatch_mode(CudaDispatchMode::DynDispatchOnly);
        let fsst = fsst_array_from(&values, dtype.clone(), &mut ctx)?;
        // CUDA FSST needs a host symbol table. Upload codes and lengths to prevent CPU fallback.
        let mut slots = Vec::new();
        for slot in fsst.slots().iter() {
            slots.push(match slot {
                Some(child) => Some(upload(child.clone(), &mut ctx)?),
                None => None,
            });
        }
        // SAFETY: Child values are unchanged; upload only changes buffer placement.
        let fsst = unsafe { fsst.with_slots(slots.into()) }?;
        if !fsst.is_empty() {
            assert!(!fsst.is_host());
            assert!(fsst.clone().execute_cuda(&mut ctx).await.is_err());
        }

        let mut exported = fsst.export_device_array_with_schema(&mut ctx).await?;
        let expected_data_type = if matches!(dtype, DType::Utf8(_)) {
            DataType::Utf8
        } else {
            DataType::Binary
        };
        assert_eq!(
            Field::try_from(&exported.schema)?,
            Field::new("", expected_data_type, dtype.is_nullable())
        );
        assert_varbin_contents(&exported.array.array, &values)?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // A sliced FSST array keeps its encoding, so the direct varbin export must respect the
    // slice's codes offsets and validity.
    #[crate::test]
    async fn test_export_sliced_fsst_varbin() -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBin)?;
        let values: &[Option<&'static [u8]>] = &[
            Some(&b"alpha"[..]),
            Some(&b"this value is stored out of line in the heap"[..]),
            None,
            Some(&b"delta"[..]),
            Some(&b"echo"[..]),
        ];
        let fsst = fsst_array_from(values, DType::Utf8(Nullability::Nullable), &mut ctx)?;
        let sliced = fsst.slice(1..4)?.optimize_ctx(ctx.execution_ctx())?;
        assert!(sliced.as_opt::<FSST>().is_some());

        let mut exported = sliced.export_device_array_with_schema(&mut ctx).await?;
        assert_eq!(
            Field::try_from(&exported.schema)?,
            Field::new("", DataType::Utf8, true)
        );
        assert_varbin_contents(&exported.array.array, &values[1..4])?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // FSST fields inside a struct take the direct varbin export path through the child
    // recursion, and the struct schema reflects the offset-based layout.
    #[crate::test]
    async fn test_export_struct_with_fsst_field() -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBin)?;
        let values: &[Option<&'static [u8]>] = &[
            Some(&b"short"[..]),
            Some(&b"this value is stored out of line in the heap"[..]),
        ];
        let fsst = fsst_array_from(values, DType::Utf8(Nullability::NonNullable), &mut ctx)?;
        let array = StructArray::new(
            FieldNames::from_iter(["s"]),
            vec![fsst],
            values.len(),
            Validity::NonNullable,
        )
        .into_array();

        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;
        assert_eq!(
            Schema::try_from(&exported.schema)?,
            Schema::new(vec![Field::new("s", DataType::Utf8, false)])
        );
        assert_eq!(exported.array.array.n_children, 1);
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        assert_varbin_contents(unsafe { &*children[0] }, values)?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // FSST dictionary values take the direct varbin export path, and the dictionary schema
    // reflects the offset-based layout.
    #[crate::test]
    async fn test_export_dict_with_fsst_values() -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(VarBinExportLayout::VarBin)?;
        let values: &[Option<&'static [u8]>] = &[
            Some(&b"alpha"[..]),
            Some(&b"this dictionary value is stored out of line"[..]),
        ];
        let fsst = fsst_array_from(values, DType::Utf8(Nullability::NonNullable), &mut ctx)?;
        let array = DictArray::try_new(PrimitiveArray::from_iter([0u8, 1, 0]).into_array(), fsst)?
            .into_array();

        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;
        assert_eq!(
            Field::try_from(&exported.schema)?,
            Field::new(
                "",
                DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
                false,
            )
        );
        assert!(!exported.array.array.dictionary.is_null());
        let dictionary = unsafe { &*exported.array.array.dictionary };
        assert_varbin_contents(dictionary, values)?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_host_contiguous_list_view() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = ListViewArray::new(
            PrimitiveArray::from_iter(0i32..5).into_array(),
            PrimitiveArray::from_iter([0i32, 2, 2]).into_array(),
            PrimitiveArray::from_iter([2i32, 0, 3]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        assert_eq!(exported.array.array.length, 3);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 2, 5]
        );
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        assert_eq!(exported.array.array.n_children, 1);
        let elements = unsafe { &**exported.array.array.children };
        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            [0, 1, 2, 3, 4]
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_host_non_contiguous_nested_list_view_falls_back_to_cpu() -> VortexResult<()>
    {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = StructArray::new(
            FieldNames::from_iter(["x"]),
            vec![PrimitiveArray::from_iter(0i32..4).into_array()],
            4,
            Validity::NonNullable,
        )
        .into_array();
        let array = ListViewArray::new(
            elements,
            PrimitiveArray::from_iter([0i32, 1]).into_array(),
            PrimitiveArray::from_iter([3i32, 2]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        assert_eq!(exported.array.array.length, 2);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 3, 5]
        );
        let list_children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let struct_child = unsafe { &*list_children[0] };
        assert_eq!(struct_child.length, 5);
        let struct_children = unsafe { std::slice::from_raw_parts(struct_child.children, 1) };
        let field_child = unsafe { &*struct_children[0] };
        assert_eq!(
            private_data_buffer_i32_values(field_child, 1)?,
            [0, 1, 2, 1, 2]
        );
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_host_non_contiguous_dictionary_list_view_schema_matches_rebuilt_child()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u8), None, Some(1), Some(2)]).into_array(),
            PrimitiveArray::from_iter([10i32, 20, 30]).into_array(),
        )?
        .into_array();
        let array = ListViewArray::new(
            elements,
            PrimitiveArray::from_iter([0i32, 1]).into_array(),
            PrimitiveArray::from_iter([3i32, 2]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(
                    Field::LIST_FIELD_DEFAULT_NAME,
                    DataType::Dictionary(
                        Box::new(DataType::Int64),
                        Box::new(DataType::Dictionary(
                            Box::new(DataType::Int16),
                            Box::new(DataType::Int32),
                        )),
                    ),
                    true,
                ),
                false,
            )
        );
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 3, 5]
        );
        let list_children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let dict_child = unsafe { &*list_children[0] };
        assert!(!dict_child.dictionary.is_null());
        assert_eq!(dict_child.length, 5);
        assert_eq!(dict_child.n_buffers, 2);
        let nested_dict = unsafe { &*dict_child.dictionary };
        assert!(!nested_dict.dictionary.is_null());

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // Regression test: the host list-view rebuild uses a take for large lists, which preserves
    // dictionary elements. The schema must describe the rebuilt child layout.
    #[crate::test]
    async fn test_export_host_large_lists_dictionary_list_view_schema_matches_rebuilt_child()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = DictArray::try_new(
            PrimitiveArray::from_option_iter(
                (0..256u32).map(|i| (i % 5 != 0).then_some((i % 3) as u8)),
            )
            .into_array(),
            PrimitiveArray::from_iter([10i32, 20, 30]).into_array(),
        )?
        .into_array();
        let array = ListViewArray::new(
            elements,
            PrimitiveArray::from_iter([128i32, 0]).into_array(),
            PrimitiveArray::from_iter([128i32, 128]).into_array(),
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(
                    Field::LIST_FIELD_DEFAULT_NAME,
                    DataType::Dictionary(
                        Box::new(DataType::Int64),
                        Box::new(DataType::Dictionary(
                            Box::new(DataType::Int16),
                            Box::new(DataType::Int32),
                        )),
                    ),
                    true,
                ),
                false,
            )
        );
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 128, 256]
        );
        let list_children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let child = unsafe { &*list_children[0] };
        assert!(!child.dictionary.is_null());
        assert_eq!(child.length, 256);
        assert_eq!(child.n_buffers, 2);
        let nested_dict = unsafe { &*child.dictionary };
        assert!(!nested_dict.dictionary.is_null());

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[rstest]
    #[case::i32_i32(PType::I32, PType::I32)]
    #[case::u32_u16(PType::U32, PType::U16)]
    #[case::i64_u8(PType::I64, PType::U8)]
    #[case::u64_i16(PType::U64, PType::I16)]
    #[crate::test]
    async fn test_export_device_contiguous_list_view(
        #[case] offsets_ptype: PType,
        #[case] sizes_ptype: PType,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = primitive_i32_on_device(0..5, &mut ctx).await?;
        let offsets = integer_array_on_device(offsets_ptype, &[0, 2, 2], &mut ctx).await?;
        let sizes = integer_array_on_device(sizes_ptype, &[2, 0, 3], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(Field::LIST_FIELD_DEFAULT_NAME, DataType::Int32, false),
                false,
            )
        );
        assert_eq!(exported.array.array.length, 3);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 2, 5]
        );
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        assert_eq!(exported.array.array.n_children, 1);
        let elements = unsafe { &**exported.array.array.children };
        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            [0, 1, 2, 3, 4]
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[rstest]
    #[case::utf8(
        multi_buffer_varbinview(DType::Utf8(Nullability::NonNullable)),
        VarBinExportLayout::VarBin,
        DataType::Utf8
    )]
    #[case::binary(
        multi_buffer_varbinview(DType::Binary(Nullability::NonNullable)),
        VarBinExportLayout::VarBin,
        DataType::Binary
    )]
    #[case::utf8_view(
        multi_buffer_varbinview(DType::Utf8(Nullability::NonNullable)),
        VarBinExportLayout::VarBinView,
        DataType::Utf8View
    )]
    #[case::binary_view(
        multi_buffer_varbinview(DType::Binary(Nullability::NonNullable)),
        VarBinExportLayout::VarBinView,
        DataType::BinaryView
    )]
    #[crate::test]
    async fn test_export_varbinview_multiple_variadic_buffers(
        #[case] fixture: (ArrayRef, [usize; 2]),
        #[case] layout: VarBinExportLayout,
        #[case] expected_data_type: DataType,
    ) -> VortexResult<()> {
        let mut ctx = cuda_ctx_with_varbin_layout(layout)?;

        let (array, expected_data_buffer_lengths) = fixture;
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", expected_data_type, false));
        if layout == VarBinExportLayout::VarBin {
            assert_binary_layout(
                &exported.array.array,
                3,
                0,
                &[0, 6, 36, 67],
                b"inlinefirst value stored out-of-linesecond value stored out-of-line",
            )?;
        } else {
            assert_varbinview_layout(&exported.array.array, 3, 0, &expected_data_buffer_lengths)?;
        }
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[rstest]
    #[case::i64(PrimitiveArray::from_iter([0i64, 2, 2, 5]).into_array())]
    #[case::u64(PrimitiveArray::from_iter([0u64, 2, 2, 5]).into_array())]
    #[crate::test]
    async fn test_export_list_with_non_i32_offsets(#[case] offsets: ArrayRef) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = ListArray::try_new(
            PrimitiveArray::from_iter(0i32..5).into_array(),
            offsets,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )?
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        assert_eq!(exported.array.array.length, 3);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 2, 5]
        );

        assert_eq!(exported.array.array.n_children, 1);
        let elements = unsafe { &**exported.array.array.children };
        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            [0, 1, 2, 3, 4]
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[rstest]
    #[case::i32_i32(PType::I32, PType::I32)]
    #[case::u32_u16(PType::U32, PType::U16)]
    #[case::i64_u8(PType::I64, PType::U8)]
    #[case::u64_i16(PType::U64, PType::I16)]
    #[crate::test]
    async fn test_export_device_non_contiguous_primitive_list_view(
        #[case] offsets_ptype: PType,
        #[case] sizes_ptype: PType,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = primitive_i32_on_device([10, 11, 12, 13, 14], &mut ctx).await?;
        let offsets = integer_array_on_device(offsets_ptype, &[3, 0, 2], &mut ctx).await?;
        let sizes = integer_array_on_device(sizes_ptype, &[2, 2, 1], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        assert_eq!(exported.array.array.length, 3);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 4, 5]
        );
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let elements = unsafe { &*children[0] };
        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            [13, 14, 10, 11, 12]
        );
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    /// Checks that rebuilding list offsets preserves the distinction between null and empty rows.
    ///
    /// Both rows contribute zero children and therefore have identical start and end offsets.
    /// Only the exported parent's validity bitmap distinguishes them.
    #[crate::test]
    async fn test_export_device_list_view_rebuild_preserves_parent_nulls() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let array = ListViewArray::new(
            primitive_i32_on_device([10, 11, 12, 13, 14], &mut ctx).await?,
            primitive_i32_on_device([3, 0, 2, 1], &mut ctx).await?,
            primitive_i32_on_device([2, 0, 0, 2], &mut ctx).await?,
            Validity::from_iter([true, false, true, true]),
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array(&mut ctx).await?;
        let parent = &exported.array;
        assert_eq!(exported.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(parent.length, 4);
        assert_eq!(parent.null_count, 1);
        assert_eq!(
            private_data_buffer_bytes(parent, 0)?.as_ref()[0] & 0b1111,
            0b1101
        );
        assert_eq!(private_data_buffer_i32_values(parent, 1)?, [0, 2, 2, 2, 4]);
        assert_eq!(parent.n_children, 1);
        let child = unsafe { &**parent.children };
        assert_eq!(private_data_buffer_i32_values(child, 1)?, [13, 14, 11, 12]);
        unsafe { release_exported_array(&raw mut exported.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_device_non_contiguous_dictionary_list_view() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let codes = primitive_on_device([0u8, 1, 2, 0, 1], &mut ctx).await?;
        let values = PrimitiveArray::from_iter([10i32, 20, 30]).into_array();
        let elements = DictArray::try_new(codes, values)?.into_array();
        let offsets = primitive_i32_on_device([3, 0, 2], &mut ctx).await?;
        let sizes = primitive_i32_on_device([2, 2, 1], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(
                    Field::LIST_FIELD_DEFAULT_NAME,
                    DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Int32)),
                    false,
                ),
                false,
            )
        );
        assert_eq!(exported.array.array.length, 3);
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 4, 5]
        );
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let elements = unsafe { &*children[0] };
        assert!(!elements.dictionary.is_null());
        assert_eq!(
            private_data_buffer_i16_values(elements, 1)?,
            [0, 1, 0, 1, 2]
        );
        let dictionary = unsafe { &*elements.dictionary };
        assert_eq!(private_data_buffer_i32_values(dictionary, 1)?, [10, 20, 30]);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_device_non_contiguous_dictionary_list_view_nullable_values()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let codes = primitive_on_device([0u8, 1, 2, 0, 1], &mut ctx).await?;
        let values = PrimitiveArray::from_option_iter([Some(10i32), None, Some(30)]).into_array();
        let elements = DictArray::try_new(codes, values)?.into_array();
        let offsets = primitive_i32_on_device([3, 0, 2], &mut ctx).await?;
        let sizes = primitive_i32_on_device([2, 2, 1], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let elements = unsafe { &*children[0] };
        assert_eq!(elements.null_count, 2);
        assert_eq!(
            private_data_buffer_bytes(elements, 0)?.as_ref(),
            &[0b0001_0101]
        );
        assert_eq!(
            private_data_buffer_i16_values(elements, 1)?,
            [0, 1, 0, 1, 2]
        );
        let dictionary = unsafe { &*elements.dictionary };
        assert_eq!(dictionary.null_count, 1);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_device_non_contiguous_dictionary_list_view_nullable_codes_errors()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let codes = PrimitiveArray::from_option_iter([Some(0u8), None, Some(2), Some(0), Some(1)]);
        let codes_handle = ctx.ensure_on_device(codes.buffer_handle().clone())?;
        let codes = PrimitiveArray::from_buffer_handle(codes_handle, PType::U8, codes.validity()?)
            .into_array();
        let values =
            PrimitiveArray::from_option_iter([Some(10i32), Some(20), Some(30)]).into_array();
        let elements = DictArray::try_new(codes, values)?.into_array();
        let offsets = primitive_i32_on_device([3, 0, 2], &mut ctx).await?;
        let sizes = primitive_i32_on_device([2, 2, 1], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let err = match array.export_device_array(&mut ctx).await {
            Ok(mut exported) => {
                unsafe { release_exported_array(&raw mut exported.array) };
                vortex_bail!("nullable dictionary codes should be unsupported")
            }
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("nullable dictionary codes"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[rstest]
    #[case::out_of_bounds(&[3], &[2], "offsets/sizes are invalid")]
    #[case::negative_offset(&[-1], &[1], "offsets exceed i32 range")]
    #[crate::test]
    async fn test_export_device_invalid_list_view_returns_error(
        #[case] offsets_values: &[i64],
        #[case] sizes_values: &[i64],
        #[case] expected_error: &str,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = primitive_i32_on_device(0..4, &mut ctx).await?;
        let offsets = integer_array_on_device(PType::I32, offsets_values, &mut ctx).await?;
        let sizes = integer_array_on_device(PType::I32, sizes_values, &mut ctx).await?;
        let array = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::NonNullable)
        }
        .into_array();
        let err = match array.export_device_array(&mut ctx).await {
            Ok(mut exported) => {
                unsafe { release_exported_array(&raw mut exported.array) };
                vortex_bail!("invalid device list view should be unsupported")
            }
            Err(err) => err,
        };

        assert!(
            err.to_string().contains(expected_error),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[crate::test]
    async fn test_export_device_non_contiguous_nested_list_view_returns_error() -> VortexResult<()>
    {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let field = primitive_i32_on_device(0..4, &mut ctx).await?;
        let elements = StructArray::new(
            FieldNames::from_iter(["x"]),
            vec![field],
            4,
            Validity::NonNullable,
        )
        .into_array();
        let offsets = primitive_i32_on_device([0, 1], &mut ctx).await?;
        let sizes = primitive_i32_on_device([3, 2], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let err = match array.export_device_array(&mut ctx).await {
            Ok(mut exported) => {
                unsafe { release_exported_array(&raw mut exported.array) };
                vortex_bail!("non-contiguous nested list view should be unsupported")
            }
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("GPU child rebuild only supports primitive children"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[crate::test]
    async fn test_export_device_non_contiguous_nullable_primitive_list_view_returns_error()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let elements = nullable_primitive_i32_on_device(
            [Some(10), None, Some(12), Some(13), Some(14)],
            &mut ctx,
        )
        .await?;
        let offsets = primitive_i32_on_device([3, 0, 2], &mut ctx).await?;
        let sizes = primitive_i32_on_device([2, 2, 1], &mut ctx).await?;
        let array = ListViewArray::new(
            elements,
            offsets,
            sizes,
            Validity::NonNullable,
            ctx.execution_ctx(),
        )
        .into_array();
        let err = match array.export_device_array(&mut ctx).await {
            Ok(mut exported) => {
                unsafe { release_exported_array(&raw mut exported.array) };
                vortex_bail!("non-contiguous nullable primitive list view should be unsupported")
            }
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("GPU child validity rebuild is not implemented"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[crate::test]
    async fn test_export_fixed_size_list_as_list() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = FixedSizeListArray::new(
            PrimitiveArray::from_iter(0i32..6).into_array(),
            2,
            Validity::NonNullable,
            3,
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(
            field,
            Field::new_list(
                "",
                Field::new(Field::LIST_FIELD_DEFAULT_NAME, DataType::Int32, false),
                false,
            )
        );
        assert_eq!(exported.array.array.length, 3);
        assert_eq!(exported.array.array.null_count, 0);
        assert_eq!(exported.array.array.n_buffers, 2);
        let buffers = unsafe { std::slice::from_raw_parts(exported.array.array.buffers, 2) };
        assert!(buffers[0].is_null());
        assert!(!buffers[1].is_null());
        assert_eq!(
            private_data_buffer_i32_values(&exported.array.array, 1)?,
            [0, 2, 4, 6]
        );
        assert_eq!(exported.array.array.n_children, 1);
        let children = unsafe { std::slice::from_raw_parts(exported.array.array.children, 1) };
        let elements = unsafe { &*children[0] };
        assert_eq!(elements.length, 6);
        assert_eq!(elements.n_buffers, 2);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        assert_eq!(
            private_data_buffer_i32_values(elements, 1)?,
            (0..6).collect::<Vec<_>>()
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // Check device metadata for data-bearing and metadata-only exports.
    #[crate::test]
    async fn test_export_device_metadata() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");
        let expected_device_id = ctx.stream().context().ordinal() as i64;

        let array = PrimitiveArray::from_iter(0u32..5).into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;
        assert_device_metadata(&device_array, expected_device_id, true);
        assert!(!device_array.array.private_data.is_null());
        unsafe { release_exported_array(&raw mut device_array.array) };

        let array = NullArray::new(5).into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;
        assert_device_metadata(&device_array, expected_device_id, false);
        assert!(device_array.array.private_data.is_null());
        unsafe { release_exported_array(&raw mut device_array.array) };

        Ok(())
    }

    // Check sliced arrays preserve the expected Arrow length/offset metadata.
    #[crate::test]
    async fn test_export_sliced_arrays() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let primitive = PrimitiveArray::from_iter(0u32..10)
            .into_array()
            .slice(3..8)?;
        let mut device_array = primitive.export_device_array(&mut ctx).await?;
        assert_eq!(device_array.array.length, 5);
        assert_eq!(device_array.array.offset, 0);
        assert_eq!(device_array.array.n_buffers, 2);
        assert_eq!(
            Buffer::<u32>::from_byte_buffer(private_data_buffer_bytes(&device_array.array, 1)?)
                .as_slice(),
            &[3, 4, 5, 6, 7]
        );
        unsafe { release_exported_array(&raw mut device_array.array) };

        let bools = BoolArray::from_iter([true, false, true, true, false, false, true, false])
            .into_array()
            .slice(1..6)?;
        let mut device_array = bools.export_device_array(&mut ctx).await?;
        assert_eq!(device_array.array.length, 5);
        assert_eq!(device_array.array.offset, 1);
        assert_eq!(
            BitBuffer::new(private_data_buffer_bytes(&device_array.array, 1)?, 6).slice(1..6),
            BitBuffer::from_iter([false, true, true, false, false])
        );
        assert_eq!(device_array.array.n_buffers, 2);
        unsafe { release_exported_array(&raw mut device_array.array) };

        Ok(())
    }

    #[crate::test]
    async fn test_export_sliced_varbinview_arrays() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let utf8 = VarBinViewArray::from_iter_nullable_str([
            Some("skip this out-of-line value before the slice"),
            Some("hello"),
            None,
            Some("this out-of-line value remains in the slice"),
        ])
        .into_array()
        .slice(1..4)?;
        let mut exported = utf8.export_device_array_with_schema(&mut ctx).await?;
        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Utf8, true));
        let sliced_out_of_line = "this out-of-line value remains in the slice";
        assert_binary_layout(
            &exported.array.array,
            3,
            1,
            &[0, 5, 5, i32::try_from(5 + sliced_out_of_line.len())?],
            ["hello", sliced_out_of_line].concat().as_bytes(),
        )?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        let private_data = unsafe { &*exported.array.array.private_data.cast::<PrivateData>() };
        let null_buffer = private_data.buffers[0]
            .as_ref()
            .vortex_expect("sliced null buffer should be present");
        let null_bits = BitBuffer::new(null_buffer.to_host_sync(), 3)
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(null_bits, [true, false, true]);
        unsafe { release_exported_array(&raw mut exported.array.array) };

        let binary = VarBinViewArray::from_iter_nullable_bin([
            Some(b"skip this out-of-line value before the slice" as &[u8]),
            None,
            Some(b"\x00\xff"),
            Some(b"this out-of-line binary value remains in the slice"),
        ])
        .into_array()
        .slice(1..4)?;
        let mut exported = binary.export_device_array_with_schema(&mut ctx).await?;
        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Binary, true));
        let sliced_out_of_line = b"this out-of-line binary value remains in the slice";
        assert_binary_layout(
            &exported.array.array,
            3,
            1,
            &[0, 0, 2, i32::try_from(2 + sliced_out_of_line.len())?],
            &[b"\x00\xff".as_slice(), sliced_out_of_line].concat(),
        )?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);
        unsafe { release_exported_array(&raw mut exported.array.array) };

        Ok(())
    }

    #[rstest]
    #[case::multi_block(10_001, false)]
    #[case::capped_grid(8 * 256 * 4096 + 1, true)]
    #[crate::test]
    async fn test_count_arrow_validity_nulls_capped_grid(
        #[case] len: usize,
        #[case] capped: bool,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let arrow_offset = 13;
        let bitmap_bits = arrow_offset + len;
        // Dirty prefix and tail bits must not count as valid rows.
        let source = BitBuffer::from_iter(
            std::iter::repeat_n(true, arrow_offset)
                .chain((0..len).map(|idx| idx % 3 != 0))
                .chain(std::iter::repeat_n(
                    true,
                    bitmap_bits.next_multiple_of(8) - bitmap_bits,
                )),
        );
        let input = upload_unpadded(source.inner(), &ctx)?;
        assert_eq!(
            input.len() > (BITMAP_THREADS_PER_BLOCK * MAX_BITMAP_BLOCKS) as usize,
            capped
        );

        let null_count = count_arrow_validity_nulls(&input, len, arrow_offset, &mut ctx)?;
        let expected_nulls = (0..len).filter(|idx| idx % 3 == 0).count();
        assert_eq!(null_count, i64::try_from(expected_nulls)?);
        Ok(())
    }

    #[rstest]
    #[case::input_ahead_of_arrow(5, 3, 9, 0)]
    #[case::arrow_ahead_of_input(3, 70, 9, 1)]
    #[case::equal_offsets(7, 7, 9, 7)]
    #[case::byte_aligned_input(0, 9, 9, 1)]
    #[case::word_aligned_offsets(64, 128, 130, 0)]
    #[case::multi_word(13, 0, 301, 15)]
    #[case::single_tail_bit(7, 0, 1, 1)]
    #[case::exact_word(0, 0, 64, 0)]
    #[case::word_boundary(7, 3, 65, 7)]
    #[case::below_padding_block(7, 3, 501, 1)]
    #[case::full_padding_block(7, 3, 509, 7)]
    #[case::above_padding_block(7, 3, 517, 1)]
    #[case::multi_block(13, 5, 20_001, 0)]
    #[case::large_multi_block(13, 5, 100_001, 7)]
    // One more word than the production grid can cover in its first iteration.
    #[case::capped_grid(13, 5, 64 * 256 * 4096 + 1, 7)]
    #[crate::test]
    async fn test_repack_arrow_bitmap_offsets(
        #[case] input_offset: usize,
        #[case] arrow_offset: usize,
        #[case] len: usize,
        #[case] byte_offset: usize,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;

        let logical_bits = (0..len).map(|idx| idx % 3 != 0);
        // Dirty prefix and tail bits must not leak into the exported rows or padding.
        let source_bits = byte_offset * 8 + input_offset + len;
        let source = BitBuffer::from_iter(
            std::iter::repeat_n(true, byte_offset * 8 + input_offset)
                .chain(logical_bits.clone())
                .chain(std::iter::repeat_n(
                    true,
                    source_bits.next_multiple_of(8) - source_bits,
                )),
        );
        let input_bytes = source.inner();
        let input_buffer =
            upload_unpadded(input_bytes, &ctx)?.slice(byte_offset..input_bytes.len());
        assert_eq!(
            cuda_address(&input_buffer)? % 8,
            u64::try_from(byte_offset % 8)?
        );
        let output_bits = len + arrow_offset;
        let output = repack_arrow_bitmap(&input_buffer, input_offset, len, arrow_offset, &mut ctx)?;
        ctx.synchronize_stream()?;

        let expected =
            BitBuffer::from_iter(std::iter::repeat_n(false, arrow_offset).chain(logical_bits));
        assert_eq!(
            assert_bitmap_padding(&output, output_bits.div_ceil(8), true)?,
            expected.into_inner().2
        );

        Ok(())
    }

    #[rstest]
    #[crate::test]
    async fn test_export_byte_sliced_device_validity(
        #[values(false, true)] boolean_values: bool,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let len = 100;
        let range = 13..78;
        let valid_bits = BitBuffer::from_iter((0..len).map(|idx| idx % 3 != 0));
        let validity = Validity::Array(
            device_bool(valid_bits.clone(), Validity::NonNullable, &ctx)?.into_array(),
        );
        let array = if boolean_values {
            // Values and validity have different bit offsets, requiring validity repacking
            // even when the exported values retain their own Arrow offset.
            let values = BitBuffer::from_iter((0..len + 3).map(|idx| idx % 2 == 0));
            device_bool(values.slice(3..len + 3), validity, &ctx)?.into_array()
        } else {
            let values = Buffer::from_iter(0..i32::try_from(len)?);
            let values = ctx.stream().copy_to_device(values.as_ref())?;
            PrimitiveArray::from_buffer_handle(values, PType::I32, validity).into_array()
        };
        let mut exported = array
            .slice(range.clone())?
            .export_device_array(&mut ctx)
            .await?;
        ctx.synchronize_stream()?;

        assert_eq!(exported.array.length, i64::try_from(range.len())?);
        assert_eq!(exported.array.offset, 0);
        assert_eq!(
            exported.array.null_count,
            i64::try_from(range.clone().filter(|idx| idx % 3 == 0).count())?
        );
        assert_eq!(
            BitBuffer::new(private_data_buffer_bytes(&exported.array, 0)?, range.len()),
            valid_bits.slice(range.clone())
        );
        let values = private_data_buffer_bytes(&exported.array, 1)?;
        if boolean_values {
            assert_eq!(
                BitBuffer::new(values, range.len()),
                BitBuffer::from_iter(range.clone().map(|idx| (idx + 3) % 2 == 0))
            );
        } else {
            assert_eq!(
                Buffer::<i32>::from_byte_buffer(values),
                Buffer::from_iter(i32::try_from(range.start)?..i32::try_from(range.end)?)
            );
        }
        // SAFETY: This is the sole release of the successfully exported array.
        unsafe { release_exported_array(&raw mut exported.array) };
        Ok(())
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::truncated(7, 2)]
    #[case::overflow(usize::MAX, 1)]
    #[crate::test]
    async fn test_repack_arrow_bitmap_rejects_invalid_range(
        #[case] input_offset: usize,
        #[case] len: usize,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let input = ctx.ensure_on_device(BufferHandle::new_host(ByteBuffer::from(vec![0xff])))?;
        assert!(repack_arrow_bitmap(&input, input_offset, len, 0, &mut ctx).is_err());
        Ok(())
    }

    #[crate::test]
    async fn test_export_validity_buffer_pads_matching_offset() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let len = 3;
        let arrow_offset = 0;
        let (buffer, null_count) = export_arrow_validity_buffer(
            Validity::from(BitBuffer::from_iter([true, false, true])),
            len,
            arrow_offset,
            &mut ctx,
        )
        .await?;
        ctx.synchronize_stream()?;

        assert_eq!(null_count, 1);
        let buffer = buffer.vortex_expect("nullable validity should export a null buffer");
        let output_bytes = (len + arrow_offset).div_ceil(8);
        let bytes = assert_bitmap_padding(&buffer, output_bytes, true)?;
        assert_eq!(
            BitBuffer::new(bytes, len + arrow_offset),
            BitBuffer::from_iter([true, false, true])
        );

        Ok(())
    }

    #[rstest]
    #[case::unsliced(0)]
    #[case::sliced(8)]
    #[crate::test]
    async fn test_export_validity_buffer_reuses_matching_padded_device_bitmap(
        #[case] byte_offset: usize,
    ) -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let len = 449;
        let logical_bits = (0..len).map(|idx| idx % 3 != 0);
        let source = BitBuffer::from_iter(
            std::iter::repeat_n(true, byte_offset * 8).chain(logical_bits.clone()),
        );
        let input = ctx.stream().copy_to_device(source.inner().as_ref())?;
        let input_ptr = cuda_address(&input)? + byte_offset as u64;
        // Slicing to the end preserves the zeroed tail, measured from the allocation base.
        let input = input.slice(byte_offset..input.len());
        let validity =
            BoolArray::try_new_from_handle(input, 0, len, Validity::NonNullable)?.into_array();
        let (buffer, null_count) =
            export_arrow_validity_buffer(Validity::Array(validity), len, 0, &mut ctx).await?;

        assert_eq!(
            null_count,
            i64::try_from(logical_bits.clone().filter(|bit| !bit).count())?
        );
        let buffer = buffer.vortex_expect("nullable validity should export a null buffer");
        assert_eq!(cuda_address(&buffer)?, input_ptr);
        let bytes = assert_bitmap_padding(&buffer, len.div_ceil(8), false)?;
        assert_eq!(
            BitBuffer::new(bytes, len),
            BitBuffer::from_iter(logical_bits)
        );
        Ok(())
    }

    #[crate::test]
    async fn test_export_validity_buffer_copies_matching_offset_without_tail_padding()
    -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let len = 3;
        let source = BitBuffer::from_iter((0..80).map(|idx| idx % 3 != 1));
        let (input_offset, _, input_buffer) = source.into_inner();
        let input_buffer = ctx.ensure_on_device(BufferHandle::new_host(input_buffer))?;
        let input_ptr = cuda_address(&input_buffer)?;
        let validity = BoolArray::new_handle(
            input_buffer.clone(),
            input_offset,
            len,
            Validity::NonNullable,
        )
        .into_array();

        let (buffer, null_count) =
            export_arrow_validity_buffer(Validity::Array(validity), len, input_offset, &mut ctx)
                .await?;
        ctx.synchronize_stream()?;

        assert_eq!(null_count, 1);
        let buffer = buffer.vortex_expect("nullable validity should export a null buffer");
        assert_ne!(cuda_address(&buffer)?, input_ptr);
        let output_bytes = (len + input_offset).div_ceil(8);
        let bytes = assert_bitmap_padding(&buffer, output_bytes, true)?;
        assert_eq!(
            BitBuffer::new(bytes, len + input_offset),
            BitBuffer::from_iter(
                std::iter::repeat_n(false, input_offset).chain([true, false, true])
            )
        );

        Ok(())
    }

    #[crate::test]
    async fn test_export_empty_validity_buffer_is_omitted() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let (buffer, null_count) =
            export_arrow_validity_buffer(Validity::AllInvalid, 0, 0, &mut ctx).await?;

        assert_eq!(null_count, 0);
        assert!(buffer.is_none());

        Ok(())
    }

    #[crate::test]
    async fn test_export_all_false_validity_buffer_is_zeroed_on_device() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let len = 4;
        let arrow_offset = 5;
        let (buffer, null_count) = export_arrow_validity_buffer(
            Validity::from(BitBuffer::from_iter(std::iter::repeat_n(false, len))),
            len,
            arrow_offset,
            &mut ctx,
        )
        .await?;
        ctx.synchronize_stream()?;

        assert_eq!(null_count, i64::try_from(len)?);
        let buffer = buffer.vortex_expect("all-false validity should export a null buffer");
        let bytes = assert_bitmap_padding(&buffer, (len + arrow_offset).div_ceil(8), true)?;
        assert!(bytes.iter().all(|byte| *byte == 0));

        Ok(())
    }

    // Check nullable primitives export Arrow null bitmaps on device.
    #[crate::test]
    async fn test_export_nullable_primitive() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut primitive = assert_nullable_export(
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array(),
            2,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;
        let values = private_data_buffer_i32_values(&primitive.array, 1)?;
        assert_eq!([values[0], values[2]], [1, 3]);

        unsafe { release_exported_array(&raw mut primitive.array) };

        let mut all_null_primitive = assert_nullable_export(
            PrimitiveArray::from_option_iter([None::<i32>, None]).into_array(),
            2,
            2,
            &[false, false],
            &mut ctx,
        )
        .await?;
        unsafe { release_exported_array(&raw mut all_null_primitive.array) };

        Ok(())
    }

    // Check nullable bool exports preserve Arrow offset metadata.
    #[crate::test]
    async fn test_export_nullable_bool() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut bools = assert_nullable_export(
            BoolArray::from_iter([Some(true), None, Some(false), Some(true)])
                .into_array()
                .slice(1..4)?,
            2,
            1,
            &[false, true, true],
            &mut ctx,
        )
        .await?;
        assert_eq!(bools.array.offset, 1);
        let bits = BitBuffer::new(private_data_buffer_bytes(&bools.array, 1)?, 4);
        assert_eq!(bits.slice(2..4), BitBuffer::from_iter([false, true]));

        unsafe { release_exported_array(&raw mut bools.array) };

        Ok(())
    }

    // Check synthesized all-null bool validity is large enough for Arrow offset-based reads.
    #[crate::test]
    async fn test_export_all_null_sliced_bool_validity_covers_arrow_offset() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut bools = assert_nullable_export(
            BoolArray::from_iter([None; 10]).into_array().slice(7..9)?,
            2,
            2,
            &[false, false],
            &mut ctx,
        )
        .await?;
        assert_eq!(bools.array.offset, 7);

        let private_data = unsafe { &*bools.array.private_data.cast::<PrivateData>() };
        let null_buffer = private_data.buffers[0]
            .as_ref()
            .vortex_expect("null buffer should be present");
        assert_eq!(null_buffer.len(), 2);

        unsafe { release_exported_array(&raw mut bools.array) };

        Ok(())
    }

    // Check nullable decimal exports include Arrow null bitmaps.
    #[crate::test]
    async fn test_export_nullable_decimal() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut decimal = assert_nullable_export(
            DecimalArray::from_option_iter(
                [Some(100i16), None, Some(300)],
                DecimalDType::new(4, 2),
            )
            .into_array(),
            2,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;

        let private_data = unsafe { &*decimal.array.private_data.cast::<PrivateData>() };
        let value_buffer = private_data.buffers[1]
            .as_ref()
            .vortex_expect("value buffer should be present");
        assert_eq!(value_buffer.len(), 3 * size_of::<i32>());
        let values = Buffer::<i32>::from_byte_buffer(private_data_buffer_bytes(&decimal.array, 1)?);
        assert_eq!([values[0], values[2]], [100, 300]);

        unsafe { release_exported_array(&raw mut decimal.array) };

        Ok(())
    }

    // Check nullable temporal exports include Arrow null bitmaps.
    #[crate::test]
    async fn test_export_nullable_temporal() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut temporal = assert_nullable_export(
            TemporalArray::new_date(
                PrimitiveArray::from_option_iter([Some(100i32), None, Some(300)]).into_array(),
                TimeUnit::Days,
            )
            .into_array(),
            2,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;
        let values = private_data_buffer_i32_values(&temporal.array, 1)?;
        assert_eq!([values[0], values[2]], [100, 300]);

        unsafe { release_exported_array(&raw mut temporal.array) };

        Ok(())
    }

    // Check nullable variable-length exports include Arrow null bitmaps.
    #[crate::test]
    async fn test_export_nullable_varbinview() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut varbinview = assert_nullable_export(
            VarBinViewArray::from_iter_nullable_str([
                Some("one"),
                None,
                Some("this is a longer string for out-of-line storage"),
            ])
            .into_array(),
            3,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;
        assert_varbin_contents(
            &varbinview.array,
            &[
                Some(b"one"),
                None,
                Some(b"this is a longer string for out-of-line storage"),
            ],
        )?;

        unsafe { release_exported_array(&raw mut varbinview.array) };

        Ok(())
    }

    // Check nullable struct exports include Arrow null bitmaps.
    #[crate::test]
    async fn test_export_nullable_struct() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut struct_array = assert_nullable_export(
            StructArray::try_new(
                FieldNames::from_iter(["a"]),
                vec![PrimitiveArray::from_iter(0u32..3).into_array()],
                3,
                Validity::from_iter([true, false, true]),
            )?
            .into_array(),
            1,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;
        unsafe { release_exported_array(&raw mut struct_array.array) };

        Ok(())
    }

    // Non-canonical row validity should export as a device-resident bitmap.
    #[crate::test]
    async fn test_export_struct_non_canonical_validity() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let validity = DictArray::try_new(
            PrimitiveArray::from_iter([0u32, 1, 0]).into_array(),
            BoolArray::from_iter([true, false]).into_array(),
        )?
        .into_array();
        assert!(!validity.is_canonical());

        let mut struct_array = assert_nullable_export(
            StructArray::try_new(
                FieldNames::from_iter(["a"]),
                vec![PrimitiveArray::from_iter(0u32..3).into_array()],
                3,
                Validity::Array(validity),
            )?
            .into_array(),
            1,
            1,
            &[true, false, true],
            &mut ctx,
        )
        .await?;
        unsafe { release_exported_array(&raw mut struct_array.array) };

        Ok(())
    }

    // Check nested struct children expose cuDF-compatible Arrow Device layouts.
    #[crate::test]
    async fn test_export_nested_struct_child_layout() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut device_array = nested_struct_array().export_device_array(&mut ctx).await?;

        assert_eq!(device_array.array.n_buffers, 1);
        assert_eq!(device_array.array.n_children, 2);
        let children = unsafe {
            std::slice::from_raw_parts(
                device_array.array.children,
                usize::try_from(device_array.array.n_children)?,
            )
        };

        let primitive_child = unsafe { &*children[0] };
        assert_eq!(primitive_child.n_buffers, 2);
        assert_eq!(primitive_child.n_children, 0);

        let nested_child = unsafe { &*children[1] };
        assert_eq!(nested_child.n_buffers, 1);
        assert_eq!(nested_child.n_children, 2);
        let nested_children = unsafe {
            std::slice::from_raw_parts(
                nested_child.children,
                usize::try_from(nested_child.n_children)?,
            )
        };

        let nested_primitive_child = unsafe { &*nested_children[0] };
        assert_eq!(nested_primitive_child.n_buffers, 2);
        assert_eq!(nested_primitive_child.n_children, 0);

        let string_child = unsafe { &*nested_children[1] };
        assert_eq!(string_child.n_buffers, 3);
        assert_eq!(string_child.n_children, 0);
        let string_buffers = unsafe {
            std::slice::from_raw_parts(
                string_child.buffers,
                usize::try_from(string_child.n_buffers)?,
            )
        };
        assert!(string_buffers[0].is_null());
        assert!(!string_buffers[1].is_null());
        assert!(!string_buffers[2].is_null());

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    // Check parent release recursively releases children and is safe to repeat.
    #[crate::test]
    async fn test_release_is_idempotent_and_releases_children() -> VortexResult<()> {
        static CHILD_RELEASES: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn count_child_release(array: *mut ArrowArray) {
            CHILD_RELEASES.fetch_add(1, Ordering::SeqCst);
            unsafe { super::release_array(array) };
        }
        CHILD_RELEASES.store(0, Ordering::SeqCst);
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut device_array = nested_struct_array().export_device_array(&mut ctx).await?;

        assert!(device_array.array.release.is_some());
        assert!(!device_array.array.private_data.is_null());
        assert_eq!(device_array.array.n_children, 2);
        let children = unsafe {
            std::slice::from_raw_parts(
                device_array.array.children,
                usize::try_from(device_array.array.n_children)?,
            )
        };
        assert!(children.iter().all(|child| !child.is_null()));
        assert!(
            children
                .iter()
                .all(|child| unsafe { (**child).release.is_some() })
        );

        let nested_child = children[1];
        assert_eq!(unsafe { (*nested_child).n_children }, 2);
        let nested_children = unsafe {
            std::slice::from_raw_parts(
                (*nested_child).children,
                usize::try_from((*nested_child).n_children)?,
            )
        };
        assert!(nested_children.iter().all(|child| !child.is_null()));
        assert!(
            nested_children
                .iter()
                .all(|child| unsafe { (**child).release.is_some() })
        );

        for child in children.iter().chain(nested_children) {
            unsafe { (**child).release = Some(count_child_release) };
        }
        unsafe { release_exported_array(&raw mut device_array.array) };
        assert_eq!(CHILD_RELEASES.load(Ordering::SeqCst), 4);
        assert!(device_array.array.release.is_none());
        assert!(device_array.array.private_data.is_null());

        unsafe { release_exported_array(&raw mut device_array.array) };
        assert_eq!(CHILD_RELEASES.load(Ordering::SeqCst), 4);
        assert!(device_array.array.release.is_none());

        Ok(())
    }

    #[crate::test]
    async fn test_export_struct() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = StructArray::new(
            FieldNames::from_iter(["a", "b"]),
            vec![
                PrimitiveArray::from_iter(0u32..5).into_array(),
                PrimitiveArray::from_iter(0i64..5).into_array(),
            ],
            5,
            Validity::NonNullable,
        )
        .into_array();
        let mut device_array = array.export_device_array(&mut ctx).await?;

        assert_eq!(device_array.array.length, 5);
        assert_eq!(device_array.array.null_count, 0);
        // Struct has a single (null) validity buffer
        assert_eq!(device_array.array.n_buffers, 1);
        assert_eq!(device_array.array.n_children, 2);
        assert!(device_array.array.release.is_some());
        assert_eq!(device_array.device_type, ARROW_DEVICE_CUDA);

        let children = unsafe {
            std::slice::from_raw_parts(
                device_array.array.children,
                usize::try_from(device_array.array.n_children)?,
            )
        };
        assert_eq!(
            Buffer::<u32>::from_byte_buffer(private_data_buffer_bytes(
                unsafe { &*children[0] },
                1
            )?)
            .as_slice(),
            &[0, 1, 2, 3, 4]
        );
        assert_eq!(
            Buffer::<i64>::from_byte_buffer(private_data_buffer_bytes(
                unsafe { &*children[1] },
                1
            )?)
            .as_slice(),
            &[0, 1, 2, 3, 4]
        );

        unsafe { release_exported_array(&raw mut device_array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_struct_with_schema() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = StructArray::new(
            FieldNames::from_iter(["a", "b", "c"]),
            vec![
                PrimitiveArray::from_iter(0u32..5).into_array(),
                PrimitiveArray::from_iter(0i64..5).into_array(),
                VarBinViewArray::from_iter_str(["one", "two", "three", "four", "five"])
                    .into_array(),
            ],
            5,
            Validity::NonNullable,
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let schema = Schema::try_from(&exported.schema)?;
        assert_eq!(
            schema,
            Schema::new(vec![
                Field::new("a", DataType::UInt32, false),
                Field::new("b", DataType::Int64, false),
                Field::new("c", DataType::Utf8, false),
            ])
        );
        assert_eq!(exported.array.array.length, 5);
        assert_eq!(exported.array.array.n_buffers, 1);
        assert_eq!(exported.array.array.n_children, 3);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        let children = unsafe {
            std::slice::from_raw_parts(
                exported.array.array.children,
                usize::try_from(exported.array.array.n_children)?,
            )
        };
        assert_eq!(
            Buffer::<u32>::from_byte_buffer(private_data_buffer_bytes(
                unsafe { &*children[0] },
                1
            )?)
            .as_slice(),
            &[0, 1, 2, 3, 4]
        );
        assert_eq!(
            Buffer::<i64>::from_byte_buffer(private_data_buffer_bytes(
                unsafe { &*children[1] },
                1
            )?)
            .as_slice(),
            &[0, 1, 2, 3, 4]
        );
        assert_varbin_contents(
            unsafe { &*children[2] },
            &[
                Some(b"one"),
                Some(b"two"),
                Some(b"three"),
                Some(b"four"),
                Some(b"five"),
            ],
        )?;

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    // Check nested struct device exports carry the matching Arrow schema.
    #[crate::test]
    async fn test_export_nested_struct_with_schema() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let mut exported = nested_struct_array()
            .export_device_array_with_schema(&mut ctx)
            .await?;

        let schema = Schema::try_from(&exported.schema)?;
        assert_eq!(
            schema,
            Schema::new(vec![
                Field::new("a", DataType::UInt32, false),
                Field::new(
                    "nested",
                    DataType::Struct(Fields::from(vec![
                        Field::new("b", DataType::Int64, false),
                        Field::new("c", DataType::Utf8, false),
                    ])),
                    false,
                ),
            ])
        );
        assert_eq!(exported.array.array.length, 5);
        assert_eq!(exported.array.array.n_children, 2);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_nested_struct_decimal_with_schema() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let nested = StructArray::new(
            FieldNames::from_iter(["amount"]),
            vec![
                DecimalArray::from_iter([100i32, -200, 300], DecimalDType::new(9, 2)).into_array(),
            ],
            3,
            Validity::NonNullable,
        )
        .into_array();
        let array = StructArray::new(
            FieldNames::from_iter(["nested"]),
            vec![nested],
            3,
            Validity::NonNullable,
        )
        .into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let schema = Schema::try_from(&exported.schema)?;
        assert_eq!(
            schema,
            Schema::new(vec![Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![Field::new(
                    "amount",
                    DataType::Decimal32(9, 2),
                    false,
                )])),
                false,
            )])
        );

        let children = unsafe {
            std::slice::from_raw_parts(
                exported.array.array.children,
                usize::try_from(exported.array.array.n_children)?,
            )
        };
        let nested_child = unsafe { &*children[0] };
        let nested_children = unsafe {
            std::slice::from_raw_parts(
                nested_child.children,
                usize::try_from(nested_child.n_children)?,
            )
        };
        let decimal_child = unsafe { &*nested_children[0] };
        let private_data = unsafe { &*decimal_child.private_data.cast::<PrivateData>() };
        let value_buffer = private_data.buffers[1]
            .as_ref()
            .vortex_expect("value buffer should be present");
        assert_eq!(value_buffer.len(), 3 * size_of::<i32>());

        assert_eq!(
            private_data_buffer_i32_values(decimal_child, 1)?,
            [100, -200, 300]
        );

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_primitive_with_schema_is_column_shaped() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let array = PrimitiveArray::from_iter(0u32..5).into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::UInt32, false));
        assert_eq!(exported.array.array.length, 5);
        assert_eq!(exported.array.array.n_buffers, 2);
        assert_eq!(exported.array.array.n_children, 0);
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }

    #[crate::test]
    async fn test_export_varbinview_with_schema_uses_utf8_layout() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let japanese = "こんにちは";
        let long_emoji = "🦀 and 🚀 make this string out-of-line";
        let values = ["", "hello", "é", "🦀", japanese, long_emoji];
        let array = VarBinViewArray::from_iter_str(values).into_array();
        let mut exported = array.export_device_array_with_schema(&mut ctx).await?;

        let field = Field::try_from(&exported.schema)?;
        assert_eq!(field, Field::new("", DataType::Utf8, false));
        let mut expected_offsets = Vec::with_capacity(values.len() + 1);
        expected_offsets.push(0i32);
        for value in values {
            expected_offsets.push(
                expected_offsets
                    .last()
                    .copied()
                    .vortex_expect("offsets is non-empty")
                    + i32::try_from(value.len())?,
            );
        }
        assert_binary_layout(
            &exported.array.array,
            6,
            0,
            &expected_offsets,
            values.concat().as_bytes(),
        )?;
        assert_eq!(exported.array.device_type, ARROW_DEVICE_CUDA);

        unsafe { release_exported_array(&raw mut exported.array.array) };
        Ok(())
    }
}
