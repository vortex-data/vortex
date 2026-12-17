// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA scan predicates and selection before materialization. Masks are host-visible because
//! the layout scheduler uses Mask. Its per-split device selection is shared across projected
//! columns and dies with the mask; pins retain neither decoded payload nor selected rows.

pub(crate) mod selection;

use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::Bool;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Constant;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::Extension;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::Filter;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::ScalarFnArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::Struct;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinArray;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::decimal::DecimalArrayExt;
use vortex::array::arrays::dict::DictArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::arrays::struct_::StructDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_integer_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::DType;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::decimal_byte_parts::DecimalBytePartsArraySlotsExt;
use vortex::encodings::fastlanes::BitPackedArray;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::BitWidthsView;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fsst::FSST;
use vortex::encodings::fsst::FSSTArray;
use vortex::encodings::fsst::FSSTArrayExt;
use vortex::encodings::fsst::FSSTArraySlotsExt;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArrayExt;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::functions::between::Between;
use vortex::functions::is_null::IsNull;
use vortex::functions::like::Like;
use vortex::functions::list_contains::InList;
use vortex::functions::list_contains::PreparedSet;
use vortex::mask::Mask;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::boolean::Boolean;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::fill_null::FillNull;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex::scalar_fn::builtin::not::Not;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::BitPackedExecutor;
#[cfg(test)]
use crate::CanonicalCudaExt;
use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::executor::execute_canonical_validity_cuda;
use crate::executor::execute_validity_cuda;
use crate::kernel::narrow::global_reference;
use crate::kernel::patches::build_gpu_patches;
use crate::kernel::patches::types::load_device_patches;
use crate::kernel::patches::types::slice_device_patches;

fn opcode(op: CompareOperator) -> u32 {
    match op {
        CompareOperator::Eq => 0,
        CompareOperator::NotEq => 1,
        CompareOperator::Lt => 2,
        CompareOperator::Lte => 3,
        CompareOperator::Gt => 4,
        CompareOperator::Gte => 5,
    }
}

// These kernels process one row per thread. The default launcher assumes 32 elements per
// thread and would leave most of their output uninitialized.
fn row_launch_config(len: usize) -> VortexResult<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(len.div_ceil(128))?, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

// Sign/magnitude avoids truncating an out-of-domain constant to a narrow physical carrier.
fn number(scalar: &Scalar) -> Option<(u64, u32)> {
    let value = if scalar.dtype().is_decimal() {
        scalar.as_decimal().decimal_value()?.cast::<i128>()?
    } else {
        let ptype = PType::try_from(scalar.dtype()).ok()?;
        if !ptype.is_int() {
            return None;
        }
        if ptype.is_signed_int() {
            i128::from(scalar.as_primitive().as_::<i64>()?)
        } else {
            i128::from(scalar.as_primitive().as_::<u64>()?)
        }
    };
    Some((
        u64::try_from(value.unsigned_abs()).ok()?,
        u32::from(value < 0),
    ))
}

fn translated_predicate<T: NativePType>(
    magnitude: u64,
    negative: u32,
    op: u32,
) -> VortexResult<(u64, u32)> {
    // Translate the literal to an ordered physical integer domain. The kernel rotates
    // raw packed values by (minimum - reference), preserving FoR's wrapping arithmetic
    // even at signed boundaries. Out-of-carrier constants fold without truncation.
    let bits = 8 * size_of::<T>();
    let minimum = if T::PTYPE.is_signed_int() {
        -(1i128 << (bits - 1))
    } else {
        0
    };
    let maximum = if T::PTYPE.is_signed_int() {
        (1i128 << (bits - 1)) - 1
    } else {
        (1i128 << bits) - 1
    };
    let constant = if negative != 0 {
        -i128::from(magnitude)
    } else {
        i128::from(magnitude)
    };
    let result = if constant < minimum || constant > maximum {
        let order = if constant < minimum { 1 } else { -1 };
        let answer = match op {
            0 => false,
            1 => true,
            2 => order < 0,
            3 => order <= 0,
            4 => order > 0,
            _ => order >= 0,
        };
        (0u64, if answer { 2u32 } else { 1u32 })
    } else {
        (u64::try_from(constant - minimum)?, 0u32)
    };
    Ok(result)
}

/// Copy buffers recursively through pinned storage without executing device-backed CPU kernels.
pub(crate) fn copy_to_host<'a>(
    array: ArrayRef,
    ctx: &'a CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if array.is_host() {
            return Ok(array);
        }
        let mut array = array;
        for index in 0..array.slots().len() {
            if let Some(child) = array.slots()[index].clone() {
                let host = copy_to_host(child, ctx).await?;
                // SAFETY: Only placement changes, preserving slot values, dtype and length.
                array = unsafe { array.with_slot(index, host)? };
            }
        }
        let mut buffers = Vec::with_capacity(array.nbuffers());
        for buffer in array.buffer_handles() {
            buffers.push(BufferHandle::new_host(
                selection::readback(&buffer, ctx).await?,
            ));
        }
        // SAFETY: Each pinned copy preserves bytes, alignment and extent.
        unsafe { array.with_buffers(buffers) }
    }
    .boxed()
}

async fn validity_bytes(
    validity: Validity,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let validity = execute_validity_cuda(validity, len, ctx).await?;
    let (bits, offset, mode) = match validity {
        Validity::Array(bits) => {
            let bits = bits.execute_cuda(ctx).await?.into_bool();
            let BoolDataParts { bits, meta } = bits.into_data().into_parts(len);
            (
                ctx.ensure_on_device(bits)?,
                u64::try_from(meta.offset())?,
                2u32,
            )
        }
        Validity::AllInvalid => (selection::device(ctx.device_alloc::<u8>(0)?), 0, 1),
        _ => (selection::device(ctx.device_alloc::<u8>(0)?), 0, 0),
    };
    let view = bits.cuda_view::<u8>()?;
    let mut output = ctx.device_alloc::<u8>(len)?;
    let rows = u64::try_from(len)?;
    if len > 0 {
        let kernel = ctx.load_function_with_suffixes("selection", &["valid"])?;
        ctx.launch_kernel_config(&kernel, row_launch_config(len)?, len, |args| {
            args.arg(&view)
                .arg(&mut output)
                .arg(&rows)
                .arg(&offset)
                .arg(&mode);
        })?;
    }
    Ok(selection::device(output))
}

async fn predicate_bytes(
    array: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    if let Some(constant) = array.as_opt::<Constant>() {
        let value = constant.scalar().as_bool().value().map_or(2u8, u8::from);
        let mut output = ctx.device_alloc::<u8>(array.len())?;
        let rows = u64::try_from(array.len())?;
        if rows > 0 {
            let kernel = ctx.load_function_with_suffixes("selection", &["constant"])?;
            ctx.launch_kernel_config(
                &kernel,
                row_launch_config(array.len())?,
                array.len(),
                |args| {
                    args.arg(&mut output).arg(&rows).arg(&value);
                },
            )?;
        }
        return Ok(selection::device(output));
    }
    let len = array.len();
    let array = array.execute_cuda(ctx).await?.into_bool();
    let validity = execute_validity_cuda(array.validity()?, len, ctx).await?;
    let (known, known_offset, mode) = match validity {
        Validity::Array(known) => {
            let known = known.execute_cuda(ctx).await?.into_bool();
            let BoolDataParts { bits, meta } = known.into_data().into_parts(len);
            (
                ctx.ensure_on_device(bits)?,
                u64::try_from(meta.offset())?,
                2u32,
            )
        }
        Validity::AllInvalid => (selection::device(ctx.device_alloc::<u8>(0)?), 0, 1),
        _ => (selection::device(ctx.device_alloc::<u8>(0)?), 0, 0),
    };
    let BoolDataParts { bits, meta } = array.into_data().into_parts(len);
    let bits = ctx.ensure_on_device(bits)?;
    let bits = bits.cuda_view::<u8>()?;
    let known = known.cuda_view::<u8>()?;
    let offset = u64::try_from(meta.offset())?;
    let rows = u64::try_from(len)?;
    let mut output = ctx.device_alloc::<u8>(len)?;
    if len > 0 {
        let kernel = ctx.load_function_with_suffixes("selection", &["unpack"])?;
        ctx.launch_kernel_config(&kernel, row_launch_config(len)?, len, |args| {
            args.arg(&bits)
                .arg(&known)
                .arg(&mut output)
                .arg(&rows)
                .arg(&offset)
                .arg(&known_offset)
                .arg(&mode);
        })?;
    }
    Ok(selection::device(output))
}

async fn bool_result(
    bytes: BufferHandle,
    validity: Validity,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullable = validity.nullability().is_nullable();
    let valid = validity_bytes(validity, len, ctx).await?;
    let valid = valid.cuda_view::<u8>()?;
    let bytes = bytes.cuda_view::<u8>()?;
    let mut bits = ctx.stream().device_alloc_bitmap(len.div_ceil(8))?;
    let mut known = ctx.stream().device_alloc_bitmap(len.div_ceil(8))?;
    let rows = u64::try_from(len)?;
    if len > 0 {
        let kernel = ctx.load_function_with_suffixes("selection", &["pack"])?;
        ctx.launch_kernel_config(&kernel, row_launch_config(len.div_ceil(8))?, len, |args| {
            args.arg(&bytes)
                .arg(&valid)
                .arg(&mut bits)
                .arg(&mut known)
                .arg(&rows);
        })?;
    }
    let validity = if nullable {
        Validity::Array(
            BoolArray::try_new_from_handle(
                selection::device(known),
                0,
                len,
                Validity::NonNullable,
            )?
            .into_array(),
        )
    } else {
        Validity::NonNullable
    };
    Ok(BoolArray::try_new_from_handle(selection::device(bits), 0, len, validity)?.into_array())
}

async fn combine(
    left: ArrayRef,
    right: ArrayRef,
    op: u32,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let len = left.len();
    vortex_ensure!(len == right.len(), "predicate length mismatch");
    let nullability = left.dtype().nullability() | right.dtype().nullability();
    let left = predicate_bytes(left, ctx).await?;
    let right = if op == 2 {
        left.clone()
    } else {
        predicate_bytes(right, ctx).await?
    };
    let left = left.cuda_view::<u8>()?;
    let right = right.cuda_view::<u8>()?;
    let mut output = ctx.device_alloc::<u8>(len)?;
    let rows = u64::try_from(len)?;
    if len > 0 {
        let kernel = ctx.load_function_with_suffixes("selection", &["logic"])?;
        ctx.launch_kernel_config(&kernel, row_launch_config(len)?, len, |args| {
            args.arg(&left)
                .arg(&right)
                .arg(&mut output)
                .arg(&rows)
                .arg(&op);
        })?;
    }
    bool_result(selection::device(output), nullability.into(), len, ctx).await
}

#[cfg(test)]
pub(crate) async fn evaluate(
    array: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let result = evaluate_device(array, ctx).await?;
    copy_to_host(result, ctx).await
}

/// Convert the final predicate to the scheduler's packed host mask, discarding UNKNOWN on device.
pub(crate) async fn evaluate_mask(
    array: ArrayRef,
    incoming: Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Mask> {
    if incoming.all_false() {
        return Ok(incoming);
    }
    let mut result = evaluate_device(array, ctx).await?;
    if !incoming.all_true() {
        result = combine(
            result,
            BoolArray::new(incoming.to_bit_buffer(), Validity::NonNullable).into_array(),
            0,
            ctx,
        )
        .await?;
    }
    let len = result.len();
    let bytes = predicate_bytes(result, ctx).await?;
    // pack clears truth at UNKNOWN positions, so no host validity plane is needed.
    let result = bool_result(bytes, Validity::AllValid, len, ctx).await?;
    ctx.validate_selection().await?;
    let bits = result
        .try_downcast::<Bool>()
        .map_err(|_| vortex_err!("expected final predicate bitmap"))?
        .into_data()
        .into_parts(len)
        .bits;
    selection::host_mask(bits.slice(0..len.div_ceil(8)), len, ctx).await
}

/// Evaluate a lazy predicate while retaining SQL's three-valued Boolean semantics. Only the
/// final null_as_false conversion discards UNKNOWN. Unsupported scalar functions execute over
/// CUDA-decoded host operands, never by CPU decoding a device-resident encoded buffer.
pub(crate) fn evaluate_device<'a>(
    array: ArrayRef,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if let Some(dict) = array.as_opt::<Dict>() {
            let values = evaluate_device(dict.values().clone(), ctx).await?;
            return expand_predicate(dict.codes().clone(), values, None, array.len(), ctx).await;
        }
        if let Some(run) = array.as_opt::<RunEnd>() {
            let values = evaluate_device(run.values().clone(), ctx).await?;
            return expand_predicate(
                run.ends().clone(),
                values,
                Some(run.offset()),
                array.len(),
                ctx,
            )
            .await;
        }
        if let Some(filter) = array.as_opt::<Filter>() {
            let child = evaluate_device(filter.child().clone(), ctx).await?;
            return select(child, filter.data().filter_mask().clone(), ctx).await;
        }
        if let Some(slice) = array.as_opt::<Slice>() {
            let child = evaluate_device(slice.child().clone(), ctx).await?;
            return Ok(child
                .slice(slice.slice_range().clone())?
                .execute_cuda(ctx)
                .await?
                .into_array());
        }
        if let Some(function) = array.as_opt::<ScalarFn>() {
            if let Some(get) = function.scalar_fn().downcast_ref::<GetItem>()
                && let Some(record) = function.child_at(0).as_opt::<Struct>()
            {
                let field = record.unmasked_field_by_name(get.options())?.clone();
                let value = evaluate_device(field, ctx).await?;
                let parent = record.validity()?;
                if matches!(parent, Validity::NonNullable) {
                    return Ok(value);
                }
                let len = value.len();
                let bits = value.execute_cuda(ctx).await?.into_bool();
                let validity = match parent.and(bits.validity()?)? {
                    Validity::Array(valid) => Validity::Array(evaluate_device(valid, ctx).await?),
                    known => known,
                };
                let BoolDataParts { bits, meta } = bits.into_data().into_parts(len);
                return Ok(
                    BoolArray::try_new_from_handle(bits, meta.offset(), len, validity)?
                        .into_array(),
                );
            }
            if let Some(between) = function.scalar_fn().downcast_ref::<Between>()
                && let Some(lower) = function.child_at(1).as_constant()
                && let Some(upper) = function.child_at(2).as_constant()
            {
                let left = compare_device(
                    function.child_at(0).clone(),
                    lower.clone(),
                    if between.options().lower_strict.is_strict() {
                        4
                    } else {
                        5
                    },
                    ctx,
                )
                .await?;
                let right = compare_device(
                    function.child_at(0).clone(),
                    upper.clone(),
                    if between.options().upper_strict.is_strict() {
                        2
                    } else {
                        3
                    },
                    ctx,
                )
                .await?;
                return combine(left, right, 0, ctx).await;
            }
            if let Some(in_list) = function.scalar_fn().downcast_ref::<InList>()
                && in_list.options().is_total_order()
                && let Some(list) = function
                    .child_at(1)
                    .as_constant()
                    .or_else(|| PreparedSet::set_of(function.child_at(1)).map(|set| set.list()))
            {
                if let Some(values) = list.as_list().elements() {
                    let mut result = ConstantArray::new(false, array.len()).into_array();
                    for scalar in values {
                        let comparison =
                            compare_device(function.child_at(0).clone(), scalar, 0, ctx).await?;
                        result = combine(result, comparison, 1, ctx).await?;
                    }
                    // Empty lists still propagate a NULL needle under SQL IN semantics.
                    if list.as_list().is_empty() && array.dtype().is_nullable() {
                        let zeros = predicate_bytes(
                            ConstantArray::new(false, array.len()).into_array(),
                            ctx,
                        )
                        .await?;
                        let validity = execute_validity_cuda(
                            function.child_at(0).validity()?,
                            array.len(),
                            ctx,
                        )
                        .await?;
                        result = bool_result(zeros, validity, array.len(), ctx).await?;
                    }
                    return Ok(result);
                }
                return Ok(
                    ConstantArray::new(Scalar::null(array.dtype().clone()), array.len())
                        .into_array(),
                );
            }
            let is_null = function.scalar_fn().downcast_ref::<IsNull>().is_some();
            let is_not_null = function.scalar_fn().downcast_ref::<IsNotNull>().is_some();
            if is_null || is_not_null {
                let child = function.child_at(0);
                let rebind = |input: ArrayRef| {
                    ScalarFnArray::try_new(function.scalar_fn().clone(), vec![input])
                        .map(IntoArray::into_array)
                };
                if let Some(ext) = child.as_opt::<Extension>() {
                    return evaluate_device(rebind(ext.storage_array().clone())?, ctx).await;
                }
                if let Some(decimal) = child.as_opt::<DecimalByteParts>() {
                    return evaluate_device(rebind(decimal.msp().clone())?, ctx).await;
                }
                let expanded = if let Some(dict) = child.as_opt::<Dict>() {
                    let keys = evaluate_device(rebind(dict.values().clone())?, ctx).await?;
                    Some(
                        expand_predicate(dict.codes().clone(), keys, None, child.len(), ctx)
                            .await?,
                    )
                } else if let Some(run) = child.as_opt::<RunEnd>() {
                    let values = evaluate_device(rebind(run.values().clone())?, ctx).await?;
                    Some(
                        expand_predicate(
                            run.ends().clone(),
                            values,
                            Some(run.offset()),
                            child.len(),
                            ctx,
                        )
                        .await?,
                    )
                } else {
                    None
                };
                if let Some(expanded) = expanded {
                    let bytes = predicate_bytes(expanded, ctx).await?;
                    let view = bytes.cuda_view::<u8>()?;
                    let mut output = ctx.device_alloc::<u8>(array.len())?;
                    let rows = u64::try_from(array.len())?;
                    let is_null = u32::from(is_null);
                    if rows > 0 {
                        let kernel =
                            ctx.load_function_with_suffixes("selection", &["null_test"])?;
                        ctx.launch_kernel_config(
                            &kernel,
                            row_launch_config(array.len())?,
                            array.len(),
                            |args| {
                                args.arg(&view).arg(&mut output).arg(&rows).arg(&is_null);
                            },
                        )?;
                    }
                    return bool_result(
                        selection::device(output),
                        Validity::NonNullable,
                        array.len(),
                        ctx,
                    )
                    .await;
                }
                let valid = validity_bytes(child.validity()?, array.len(), ctx).await?;
                let result = bool_result(valid, Validity::NonNullable, array.len(), ctx).await?;
                return if is_not_null {
                    Ok(result)
                } else {
                    combine(result.clone(), result, 2, ctx).await
                };
            }
            // Gather propagates null codes, and evaluating every dictionary value
            // must not introduce errors on values that no row references.
            let signature = function.scalar_fn().signature();
            if signature.is_strict()
                && function.child_count() > 0
                && let Some(dict) = function.child_at(0).as_opt::<Dict>()
                && (dict.has_all_values_referenced() || signature.is_infallible())
                && function.iter_children().skip(1).all(|c| c.is::<Constant>())
            {
                let len = dict.values().len();
                let mut children = vec![dict.values().clone()];
                for child in function.iter_children().skip(1) {
                    children.push(
                        ConstantArray::new(child.as_::<Constant>().scalar().clone(), len)
                            .into_array(),
                    );
                }
                let predicate =
                    ScalarFnArray::try_new_with_len(function.scalar_fn().clone(), children, len)?
                        .into_array();
                let values = evaluate_device(predicate, ctx).await?;
                return expand_predicate(dict.codes().clone(), values, None, array.len(), ctx)
                    .await;
            }
            if let Some(compare) = function.scalar_fn().downcast_ref::<Compare>()
                && compare.options().compare_mode().is_total_order()
                && let Some(constant) = function.child_at(1).as_opt::<Constant>()
            {
                return compare_device(
                    function.child_at(0).clone(),
                    constant.scalar().clone(),
                    opcode(compare.options().operator()),
                    ctx,
                )
                .await;
            }
            if let Some(like) = function.scalar_fn().downcast_ref::<Like>()
                && !like.options().negated
                && !like.options().case_insensitive
                && let Some(constant) = function.child_at(1).as_opt::<Constant>()
                && let Some(pattern) = constant.scalar().as_utf8().value()
                && let Some((needle, op)) = simple_like(pattern.as_bytes())
            {
                let child = function.child_at(0).clone();
                let validity = execute_validity_cuda(child.validity()?, child.len(), ctx).await?;
                return string_compare(child, &needle, op, validity, ctx).await;
            }
            if let Some(boolean) = function.scalar_fn().downcast_ref::<Boolean>() {
                let op = match boolean.options() {
                    BooleanOperator::And => 0,
                    BooleanOperator::Or => 1,
                };
                let left = evaluate_device(function.child_at(0).clone(), ctx).await?;
                let right = evaluate_device(function.child_at(1).clone(), ctx).await?;
                return combine(left, right, op, ctx).await;
            }
            if function.scalar_fn().downcast_ref::<Not>().is_some() {
                let child = evaluate_device(function.child_at(0).clone(), ctx).await?;
                return combine(child.clone(), child, 2, ctx).await;
            }
            let scalar_fn = function.scalar_fn().clone();
            let fill_null = scalar_fn.is::<FillNull>();
            let children = function.children();
            let mut host = Vec::with_capacity(children.len());
            for (index, child) in children.into_iter().enumerate() {
                // FillNull materializes its lazy fill as a Constant. Evaluating a
                // Boolean fill here would turn it into a full-length bitmap.
                host.push(if child.is::<Constant>() || (fill_null && index == 1) {
                    child
                } else if child.dtype().is_boolean() {
                    let result = evaluate_device(child, ctx).await?;
                    copy_to_host(result, ctx).await?
                } else {
                    let decoded = child.execute_cuda(ctx).await?.into_array();
                    copy_to_host(decoded, ctx).await?
                });
            }
            return ScalarFnArray::try_new_with_len(scalar_fn, host, array.len())?
                .into_array()
                .execute::<Canonical>(ctx.execution_ctx())
                .map(Canonical::into_array);
        }
        if array.is_host() {
            return array
                .execute::<Canonical>(ctx.execution_ctx())
                .map(Canonical::into_array);
        }
        Ok(array.execute_cuda(ctx).await?.into_array())
    }
    .boxed()
}

#[cfg(test)]
async fn compare(
    array: ArrayRef,
    scalar: Scalar,
    op: u32,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let result = compare_device(array, scalar, op, ctx).await?;
    copy_to_host(result, ctx).await
}

fn compare_device<'a>(
    array: ArrayRef,
    scalar: Scalar,
    op: u32,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if array.is::<Constant>() {
            let op = [
                CompareOperator::Eq,
                CompareOperator::NotEq,
                CompareOperator::Lt,
                CompareOperator::Lte,
                CompareOperator::Gt,
                CompareOperator::Gte,
            ][op as usize];
            let rhs = ConstantArray::new(scalar, array.len()).into_array();
            return Compare::try_new(array, rhs, op, CompareMode::TOTAL_ORDER)?
                .into_array()
                .execute::<Canonical>(ctx.execution_ctx())
                .map(Canonical::into_array);
        }
        if scalar.is_null() {
            return Ok(ConstantArray::new(
                Scalar::null(DType::Bool(vortex::dtype::Nullability::Nullable)),
                array.len(),
            )
            .into_array());
        }
        if let Some(ext) = array.as_opt::<Extension>() {
            return compare_device(
                ext.storage_array().clone(),
                scalar.as_extension().to_storage_scalar(),
                op,
                ctx,
            )
            .await;
        }
        if let Some(dict) = array.as_opt::<Dict>() {
            let values = compare_device(dict.values().clone(), scalar, op, ctx).await?;
            return expand_predicate(dict.codes().clone(), values, None, array.len(), ctx).await;
        }
        if let Some(run) = array.as_opt::<RunEnd>() {
            let values = compare_device(run.values().clone(), scalar, op, ctx).await?;
            return expand_predicate(
                run.ends().clone(),
                values,
                Some(run.offset()),
                array.len(),
                ctx,
            )
            .await;
        }
        let validity = execute_validity_cuda(array.validity()?, array.len(), ctx)
            .await?
            .union_nullability(scalar.dtype().nullability());
        if let Some((magnitude, negative)) = number(&scalar) {
            if let Some(decimal) = array.as_opt::<DecimalByteParts>()
                && decimal.lower_parts().is_empty()
            {
                // Compare raw unscaled integers, preserving the decimal column's scale.
                let raw = scalar
                    .as_decimal()
                    .decimal_value()
                    .and_then(|v| v.cast::<i64>());
                if let Some(raw) = raw {
                    return compare_device(
                        decimal.msp().clone(),
                        Scalar::primitive(raw, scalar.dtype().nullability()),
                        op,
                        ctx,
                    )
                    .await;
                }
            }
            let (encoded, reference) = if let Some(for_array) = array.as_opt::<FoR>() {
                (
                    for_array.encoded().clone(),
                    global_reference(for_array.references()),
                )
            } else {
                (array.clone(), None)
            };
            if let Some((bp, patch_range)) = BitPackedExecutor::try_specialize(encoded.clone())?
                && bp.bit_widths().is_global()
                && (!array.is::<FoR>() || reference.is_some())
            {
                let ptype = bp.ptype(bp.dtype());
                return match_each_integer_ptype!(ptype, |T| {
                    let reference = reference
                        .as_ref()
                        .map(|s| s.as_primitive().as_::<T>())
                        .unwrap_or_else(|| Some(T::default()))
                        .ok_or_else(|| vortex_err!("invalid FoR reference"))?;
                    let bytes = bitpacked::<T>(
                        bp,
                        reference,
                        patch_range,
                        None,
                        Some((magnitude, negative, op)),
                        ctx,
                    )
                    .await?;
                    bool_result(bytes, validity, array.len(), ctx).await
                });
            }
            // Other encodings use their checked CUDA decoder, then compare the physical integer.
            let canonical = if array.is::<FoR>() && reference.is_some() {
                encoded.execute_cuda(ctx).await?
            } else {
                array.clone().execute_cuda(ctx).await?
            };
            let primitive = match canonical {
                Canonical::Primitive(p) if p.ptype().is_int() => Some(p),
                Canonical::Decimal(d) => {
                    let ptype = match d.values_type() {
                        vortex::dtype::DecimalType::I8 => Some(PType::I8),
                        vortex::dtype::DecimalType::I16 => Some(PType::I16),
                        vortex::dtype::DecimalType::I32 => Some(PType::I32),
                        vortex::dtype::DecimalType::I64 => Some(PType::I64),
                        _ => None,
                    };
                    ptype.map(|p| {
                        PrimitiveArray::from_buffer_handle(
                            d.buffer_handle().clone(),
                            p,
                            validity.clone(),
                        )
                    })
                }
                _ => None,
            };
            if let Some(primitive) = primitive {
                return match_each_integer_ptype!(primitive.ptype(), |T| {
                    let input = ctx.ensure_on_device(primitive.buffer_handle().clone())?;
                    let view = input.cuda_view::<T>()?;
                    let mut output = ctx.device_alloc::<u8>(array.len())?;
                    let kernel = ctx.load_function("encoded_compare", &[T::PTYPE])?;
                    let len = u64::try_from(array.len())?;
                    let (threshold, fold) = translated_predicate::<T>(magnitude, negative, op)?;
                    let reference = reference
                        .as_ref()
                        .map(|s| s.as_primitive().as_::<T>())
                        .unwrap_or_else(|| Some(T::default()))
                        .ok_or_else(|| vortex_err!("invalid FoR reference"))?;
                    if len > 0 {
                        ctx.launch_kernel_config(
                            &kernel,
                            row_launch_config(array.len())?,
                            array.len(),
                            |args| {
                                args.arg(&view)
                                    .arg(&mut output)
                                    .arg(&len)
                                    .arg(&threshold)
                                    .arg(&fold)
                                    .arg(&op)
                                    .arg(&reference);
                            },
                        )?;
                    }
                    bool_result(
                        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(
                            output,
                        ))),
                        validity,
                        array.len(),
                        ctx,
                    )
                    .await
                });
            }
        }
        if matches!(array.dtype(), DType::Utf8(_))
            && let Some(needle) = scalar.as_utf8().value()
        {
            return string_compare(array, needle.as_bytes(), op, validity, ctx).await;
        }
        // Floating-point and wide decimals retain exact
        // Vortex scalar semantics. Only the predicate operand is decoded/read back here.
        let decoded = array.execute_cuda(ctx).await?.into_array();
        let decoded = copy_to_host(decoded, ctx).await?;
        let rhs = ConstantArray::new(scalar, decoded.len()).into_array();
        let op = [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ][op as usize];
        Compare::try_new(decoded, rhs, op, CompareMode::TOTAL_ORDER)?
            .into_array()
            .execute::<Canonical>(ctx.execution_ctx())
            .map(Canonical::into_array)
    }
    .boxed()
}

async fn expand_predicate(
    indices: ArrayRef,
    values: ArrayRef,
    offset: Option<usize>,
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullability = values.dtype().nullability() | indices.dtype().nullability();
    let values_len = u64::try_from(values.len())?;
    let values = predicate_bytes(values, ctx).await?;
    let values_view = values.cuda_view::<u8>()?;
    let validity = if offset.is_some() {
        vortex_ensure!(!indices.dtype().is_nullable(), "nullable run ends");
        Validity::NonNullable
    } else {
        vortex_ensure!(indices.len() == len, "dictionary code count");
        indices.validity()?
    };
    let valid = validity_bytes(validity, len, ctx).await?;
    let valid_view = valid.cuda_view::<u8>()?;
    let indices = indices.execute_cuda(ctx).await?.into_primitive();
    let input_len = u64::try_from(indices.len())?;
    if offset.is_some() {
        vortex_ensure!(input_len == values_len, "run end/value count");
    }
    let input = ctx.ensure_on_device(indices.buffer_handle().clone())?;
    let mode = if offset.is_some() { "run" } else { "dict" };
    let offset = u64::try_from(offset.unwrap_or(0))?;
    let rows = u64::try_from(len)?;
    let mut output = ctx.device_alloc::<u8>(len)?;
    let mut status = ctx.take_checked_output_flag()?;
    match_each_integer_ptype!(indices.ptype(), |I| {
        let input_view = input.cuda_view::<I>()?;
        let kernel =
            ctx.load_function_with_suffixes("encoded_gather", &[mode, &I::PTYPE.to_string()])?;
        if len > 0 {
            ctx.launch_kernel_config(&kernel, row_launch_config(len)?, len, |args| {
                args.arg(&input_view)
                    .arg(&input_len)
                    .arg(&values_view)
                    .arg(&values_len)
                    .arg(&mut output)
                    .arg(&valid_view)
                    .arg(&mut status)
                    .arg(&rows)
                    .arg(&offset);
            })?;
        }
        Ok::<_, vortex::error::VortexError>(())
    })?;
    ctx.put_checked_output_flag(status, "invalid dictionary predicate code or run ends");
    bool_result(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(output))),
        nullability.into(),
        len,
        ctx,
    )
    .await
}

/// Bitpack compare and selected-row producer share patch preparation and actual-use guards.
async fn bitpacked<T: NativePType + DeviceRepr>(
    array: BitPackedArray,
    reference: T,
    patch_range: Option<Range<usize>>,
    mask: Option<&Mask>,
    predicate: Option<(u64, u32, u32)>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BufferHandle> {
    let input = ctx.ensure_on_device(array.packed().clone())?;
    let input_view = input.cuda_view::<T>()?;
    let patches = if let Some(p) = array.patches() {
        let mut device = load_device_patches(&p, ctx).await?;
        if let Some(range) = patch_range {
            slice_device_patches(range, &mut device);
        }
        Some(device)
    } else {
        None
    };
    let selection = match (&predicate, &mask) {
        (None, Some(mask)) => Some(selection::get(mask, ctx).await?),
        _ => None,
    };
    let stream = ctx.stream().clone();
    let mut reads = crate::CudaReadGuards::new();
    let gpu_patches = build_gpu_patches(patches.as_ref(), &stream, &mut reads)?;
    let len = u64::try_from(array.len())?;
    let offset = u64::from(array.offset());
    let BitWidthsView::Global(width) = array.bit_widths() else {
        return Err(vortex_err!("encoded selection requires a global bit width"));
    };
    let width = u32::from(width);
    let config = LaunchConfig {
        grid_dim: (
            u32::try_from((array.len() + usize::from(array.offset())).div_ceil(1024))?,
            1,
            1,
        ),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let result = if let Some((magnitude, negative, op)) = predicate {
        let (threshold, fold) = translated_predicate::<T>(magnitude, negative, op)?;
        let mut output = ctx.device_alloc::<u8>(array.len())?;
        let kernel =
            ctx.load_function_with_suffixes("encoded_bp", &["compare", &T::PTYPE.to_string()])?;
        if len > 0 {
            ctx.launch_kernel_config(&kernel, config, array.len(), |args| {
                args.arg(&input_view)
                    .arg(&mut output)
                    .arg(&len)
                    .arg(&offset)
                    .arg(&width)
                    .arg(&reference)
                    .arg(&gpu_patches)
                    .arg(&threshold)
                    .arg(&fold)
                    .arg(&op);
            })?;
        }
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(output)))
    } else {
        let mask = mask.ok_or_else(|| vortex_err!("missing selection"))?;
        let selection = selection.ok_or_else(|| vortex_err!("missing selection ranks"))?;
        let ranks_view = selection.ranks.cuda_view::<i64>()?;
        let mut output = ctx.device_alloc::<T>(mask.true_count())?;
        let kernel =
            ctx.load_function_with_suffixes("encoded_bp", &["select", &T::PTYPE.to_string()])?;
        let _readers = selection.begin_use(ctx)?;
        if len > 0 {
            ctx.launch_kernel_config(&kernel, config, mask.true_count(), |args| {
                args.arg(&input_view)
                    .arg(&mut output)
                    .arg(&ranks_view)
                    .arg(&len)
                    .arg(&offset)
                    .arg(&width)
                    .arg(&reference)
                    .arg(&gpu_patches);
            })?;
        }
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(output)))
    };
    reads.finish_after(Ok(result), "encoded filter patch buffers")
}

/// Resolve lazy filters and canonical validity in a selected projection without canonicalizing
/// unrelated encoded children. Dictionary values and carrier-compatible FoR children stay encoded.
pub(crate) fn materialize_filters(
    array: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> BoxFuture<'_, VortexResult<ArrayRef>> {
    async move {
        if let Some(filter) = array.as_opt::<Filter>() {
            let child = materialize_filters(filter.child().clone(), ctx).await?;
            return select(child, filter.data().filter_mask().clone(), ctx).await;
        }
        let mut result = array;
        for index in 0..result.slots().len() {
            let Some(child) = result.slots()[index].as_ref() else {
                continue;
            };
            if child.depth_first_traversal().any(|a| a.is::<Filter>()) {
                let selected = materialize_filters(child.clone(), ctx).await?;
                // SAFETY: materializing filters preserves the slot's values, dtype and length.
                result = unsafe { result.with_slot(index, selected)? };
            }
        }
        if result.is_canonical() {
            let canonical = result.execute::<Canonical>(ctx.execution_ctx())?;
            return Ok(execute_canonical_validity_cuda(canonical, ctx)
                .await?
                .into_array());
        }
        Ok(result)
    }
    .boxed()
}

/// Materialize selected rows without expanding the rejected payload. Dictionary values remain
/// shared and encoded so Arrow's existing selective dictionary handoff still sees the Dict.
pub(crate) fn select<'a>(
    array: ArrayRef,
    mask: Mask,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        let selected = select_rows(array, mask, ctx).await?;
        if selected.is_canonical() {
            let canonical = selected.execute::<Canonical>(ctx.execution_ctx())?;
            return Ok(execute_canonical_validity_cuda(canonical, ctx)
                .await?
                .into_array());
        }
        Ok(selected)
    }
    .boxed()
}

fn select_rows<'a>(
    array: ArrayRef,
    mask: Mask,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        vortex_ensure!(
            array.len() == mask.len(),
            "encoded selection length mismatch"
        );
        if let Some(filter) = array.as_opt::<Filter>() {
            let combined = filter.data().filter_mask().intersect_by_rank(&mask);
            return select(filter.child().clone(), combined, ctx).await;
        }
        if mask.all_true() {
            return materialize_filters(array, ctx).await;
        }
        if mask.all_false() {
            return Ok(Canonical::empty(array.dtype()).into_array());
        }
        if let Some(struct_array) = array.as_opt::<Struct>() {
            let validity = select_validity(array.validity()?, array.len(), &mask, ctx).await?;
            let StructDataParts {
                fields,
                struct_fields,
                ..
            } = struct_array.into_owned().into_data_parts();
            let mut selected = Vec::with_capacity(fields.len());
            for field in fields.iter() {
                selected.push(select(field.clone(), mask.clone(), ctx).await?);
            }
            return Ok(StructArray::try_new(
                struct_fields.names().clone(),
                selected,
                mask.true_count(),
                validity,
            )?
            .into_array());
        }
        if array.is::<Constant>() {
            return Ok(ConstantArray::new(
                array.as_::<Constant>().scalar().clone(),
                mask.true_count(),
            )
            .into_array());
        }
        if let Some(ext) = array.as_opt::<Extension>() {
            let dtype = ext.ext_dtype().clone();
            let storage = select(ext.storage_array().clone(), mask, ctx).await?;
            return Ok(ExtensionArray::try_new(dtype, storage)?.into_array());
        }
        if let Some(dict) = array.as_opt::<Dict>() {
            let values = dict.values().clone();
            let codes = select(dict.codes().clone(), mask, ctx).await?;
            return Ok(DictArray::try_new(codes, values)?.into_array());
        }
        if let Some(run) = array.as_opt::<RunEnd>() {
            let selection = selection::get(&mask, ctx).await?;
            let ends = run.ends().clone().execute_cuda(ctx).await?.into_primitive();
            vortex_ensure!(ends.len() == run.values().len(), "run end/value count");
            let input = ctx.ensure_on_device(ends.buffer_handle().clone())?;
            let indices = selection.indices.cuda_view::<u64>()?;
            let mut codes = ctx.device_alloc::<u64>(selection.count)?;
            let mut status = ctx.take_checked_output_flag()?;
            let rows = u64::try_from(selection.count)?;
            let input_len = u64::try_from(ends.len())?;
            let offset = u64::try_from(run.offset())?;
            let _readers = selection.begin_use(ctx)?;
            match_each_integer_ptype!(ends.ptype(), |I| {
                let ends_view = input.cuda_view::<I>()?;
                let kernel =
                    ctx.load_function_with_suffixes("selection_run", &[&I::PTYPE.to_string()])?;
                ctx.launch_kernel_config(
                    &kernel,
                    row_launch_config(selection.count.max(ends.len()))?,
                    selection.count,
                    |args| {
                        args.arg(&ends_view)
                            .arg(&indices)
                            .arg(&mut codes)
                            .arg(&mut status)
                            .arg(&rows)
                            .arg(&input_len)
                            .arg(&offset);
                    },
                )?;
                Ok::<_, vortex::error::VortexError>(())
            })?;
            ctx.put_checked_output_flag(status, "invalid selected run ends");
            let codes = PrimitiveArray::from_buffer_handle(
                selection::device(codes),
                PType::U64,
                Validity::NonNullable,
            )
            .into_array();
            return Ok(DictArray::try_new(codes, run.values().clone())?.into_array());
        }
        if let Some(decimal) = array.as_opt::<DecimalByteParts>()
            && decimal.lower_parts().is_empty()
        {
            let dtype = *array
                .dtype()
                .as_decimal_opt()
                .ok_or_else(|| vortex_err!("decimal dtype"))?;
            let msp = select(decimal.msp().clone(), mask, ctx).await?;
            return Ok(DecimalByteParts::try_new(msp, dtype)?.into_array());
        }
        if let Some(fsst) = array.as_opt::<FSST>() {
            return select_fsst(fsst.into_owned(), mask, ctx).await;
        }
        let (encoded, reference) = if let Some(for_array) = array.as_opt::<FoR>() {
            (
                for_array.encoded().clone(),
                global_reference(for_array.references()),
            )
        } else {
            (array.clone(), None)
        };
        if let Some((bp, patch_range)) = BitPackedExecutor::try_specialize(encoded.clone())?
            && bp.bit_widths().is_global()
            && (!array.is::<FoR>() || reference.is_some())
        {
            let validity = select_validity(array.validity()?, array.len(), &mask, ctx).await?;
            return match_each_integer_ptype!(bp.ptype(bp.dtype()), |T| {
                let reference = reference
                    .as_ref()
                    .map(|s| s.as_primitive().as_::<T>())
                    .unwrap_or_else(|| Some(T::default()))
                    .ok_or_else(|| vortex_err!("invalid FoR reference"))?;
                let output =
                    bitpacked::<T>(bp, reference, patch_range, Some(&mask), None, ctx).await?;
                Ok(PrimitiveArray::from_buffer_handle(output, T::PTYPE, validity).into_array())
            });
        }
        if array.is::<FoR>()
            && let Some(reference) = reference
        {
            let selected = select(encoded, mask, ctx).await?;
            return Ok(FoR::try_new(selected, reference)?.into_array());
        }
        // Canonical and unsupported compressed encodings retain the normal CUDA decoder plus
        // packed-mask compaction. This fallback is bounded by the original full-width admission.
        let canonical = array.execute_cuda(ctx).await?;
        Ok(crate::kernel::filter_canonical(canonical, mask, ctx)
            .await?
            .into_array())
    }
    .boxed()
}

async fn select_fsst(
    fsst: FSSTArray,
    mask: Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let selection = selection::get(&mask, ctx).await?;
    let offsets = fsst
        .codes_offsets()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    vortex_ensure!(offsets.len() == mask.len() + 1, "FSST offset count");
    let input_offsets = ctx.ensure_on_device(offsets.buffer_handle().clone())?;
    let indices = selection.indices.cuda_view::<u64>()?;
    let mut starts = ctx.device_alloc::<u64>(selection.count)?;
    let mut sizes = ctx.device_alloc::<i64>(selection.count + 1)?;
    let mut status = ctx.take_checked_output_flag()?;
    let rows = u64::try_from(mask.len())?;
    let selected = u64::try_from(selection.count)?;
    let bytes = i64::try_from(fsst.codes_bytes_handle().len())?;
    {
        let _readers = selection.begin_use(ctx)?;
        match_each_integer_ptype!(offsets.ptype(), |O| {
            let view = input_offsets.cuda_view::<O>()?;
            let kernel =
                ctx.load_function_with_suffixes("selection_fsst", &[&O::PTYPE.to_string()])?;
            ctx.launch_kernel_config(
                &kernel,
                row_launch_config(mask.len() + 1)?,
                selection.count,
                |args| {
                    args.arg(&view)
                        .arg(&indices)
                        .arg(&mut starts)
                        .arg(&mut sizes)
                        .arg(&mut status)
                        .arg(&rows)
                        .arg(&selected)
                        .arg(&bytes);
                },
            )?;
            Ok::<_, vortex::error::VortexError>(())
        })?;
    }
    ctx.put_checked_output_flag(status, "FSST offsets out of bounds");
    // Only monotone, bounded, disjoint input ranges may contribute to the byte sum.
    ctx.validate_selection().await?;
    let mut prefix = sizes;
    crate::onpair_offsets::exclusive_sum_i64_in_place(&mut prefix, ctx)?;
    drop(input_offsets);
    drop(offsets);
    let total = selection::device(
        ctx.stream()
            .clone_dtod::<i64, _>(&prefix.slice(selection.count..selection.count + 1))?,
    );
    // Check the scalar bound before allocating or writing compressed payload.
    let total = selection::readback(&total, ctx).await?;
    let total = i64::from_le_bytes(
        total
            .as_ref()
            .try_into()
            .map_err(|_| vortex_err!("FSST size readback"))?,
    );
    vortex_ensure!(total >= 0 && total <= bytes, "FSST selected byte bound");
    let bytes = usize::try_from(total)?;
    let validity = select_validity(fsst.codes().validity()?, mask.len(), &mask, ctx).await?;
    let input = ctx.ensure_on_device(fsst.codes_bytes_handle().clone())?;
    let starts = selection::device(starts);
    let d_offsets = selection::device(prefix);
    let input_view = input.cuda_view::<u8>()?;
    let starts_view = starts.cuda_view::<u64>()?;
    let offsets_view = d_offsets.cuda_view::<u64>()?;
    let mut output = ctx.device_alloc::<u8>(bytes)?;
    let kernel = ctx.load_function("encoded_bytes", &[])?;
    if bytes > 0 {
        ctx.launch_kernel_config(
            &kernel,
            LaunchConfig {
                grid_dim: (u32::try_from(selected)?, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            selection.count,
            |args| {
                args.arg(&input_view)
                    .arg(&mut output)
                    .arg(&starts_view)
                    .arg(&offsets_view)
                    .arg(&selected);
            },
        )?;
    }
    let offsets = PrimitiveArray::from_buffer_handle(d_offsets, PType::I64, Validity::NonNullable)
        .into_array();
    // SAFETY: CUDA validated original monotone bounded offsets. The exclusive scan of disjoint
    // selected ranges ends exactly at the checked allocation size; validity has selected length.
    let codes = unsafe {
        VarBinArray::new_unchecked_from_handle(
            offsets,
            selection::device(output),
            fsst.codes_dtype(),
            validity,
        )
    };
    let lengths = select(fsst.uncompressed_lengths().clone(), mask, ctx).await?;
    Ok(FSST::try_new_with_symbol_table(
        fsst.dtype().clone(),
        fsst.symbol_table(),
        codes,
        lengths,
        ctx.execution_ctx(),
    )?
    .into_array())
}

pub(crate) fn select_validity<'a>(
    validity: Validity,
    len: usize,
    mask: &'a Mask,
    ctx: &'a mut CudaExecutionCtx,
) -> BoxFuture<'a, VortexResult<Validity>> {
    async move {
        let validity = execute_validity_cuda(validity, len, ctx).await?;
        match validity {
            Validity::Array(bits) => {
                let bits = bits.execute_cuda(ctx).await?.into_bool();
                Ok(Validity::Array(
                    select_bool(bits, mask, ctx).await?.into_array(),
                ))
            }
            other => Ok(other),
        }
    }
    .boxed()
}

pub(crate) async fn select_bool(
    array: BoolArray,
    mask: &Mask,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<BoolArray> {
    let validity = select_validity(array.validity()?, array.len(), mask, ctx).await?;
    let len = array.len();
    let BoolDataParts { bits, meta } = array.into_data().into_parts(len);
    let bits = ctx.ensure_on_device(bits)?;
    let selection = selection::get(mask, ctx).await?;
    let bits = bits.cuda_view::<u8>()?;
    let indices = selection.indices.cuda_view::<u64>()?;
    let mut output = ctx
        .stream()
        .device_alloc_bitmap(selection.count.div_ceil(8))?;
    let rows = u64::try_from(selection.count)?;
    let offset = u64::try_from(meta.offset())?;
    let kernel = ctx.load_function_with_suffixes("selection", &["bits"])?;
    let _readers = selection.begin_use(ctx)?;
    ctx.launch_kernel_config(
        &kernel,
        row_launch_config(selection.count.div_ceil(8))?,
        selection.count,
        |args| {
            args.arg(&bits)
                .arg(&indices)
                .arg(&mut output)
                .arg(&rows)
                .arg(&offset);
        },
    )?;
    BoolArray::try_new_from_handle(selection::device(output), 0, selection.count, validity)
}

// Other wildcard patterns use the scalar LIKE implementation.
fn simple_like(pattern: &[u8]) -> Option<(Vec<u8>, u32)> {
    let contains = pattern.first() == Some(&b'%');
    let mut needle = Vec::new();
    let mut i = usize::from(contains);
    while i < pattern.len() {
        match pattern[i] {
            b'\\' => {
                i += 1;
                needle.push(*pattern.get(i)?);
            }
            b'_' => return None,
            b'%' if i + 1 == pattern.len() => return Some((needle, if contains { 7 } else { 6 })),
            b'%' => return None,
            byte => needle.push(byte),
        }
        i += 1;
    }
    None
}

async fn string_compare(
    array: ArrayRef,
    needle: &[u8],
    op: u32,
    validity: Validity,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    use vortex::array::arrays::varbinview::VarBinViewDataParts;
    let rows = array.len();
    let valid = validity_bytes(validity.clone(), rows, ctx).await?;
    let needle_len = u64::try_from(needle.len())?;
    let needle = ctx.copy_to_device(needle)?;
    let canonical = array.execute_cuda(ctx).await?.into_varbinview();
    let VarBinViewDataParts { views, buffers, .. } = canonical.into_data_parts();
    let views = ctx.ensure_on_device(views)?;
    let views = views.cuda_view::<i128>()?;
    let valid = valid.cuda_view::<u8>()?;
    let needle = needle.cuda_view::<u8>()?;
    let mut output = ctx.device_alloc::<u8>(rows)?;
    let mut status = ctx.take_checked_output_flag()?;
    let kernel = ctx.load_function("encoded_string", &[])?;
    let n_buffers = u32::try_from(buffers.len())?;
    let count = u64::try_from(rows)?;
    let empty = BufferHandle::new_host(Buffer::<u8>::empty().into_byte_buffer());
    for (index, buffer) in buffers
        .iter()
        .chain(buffers.is_empty().then_some(&empty))
        .enumerate()
    {
        let size = u64::try_from(buffer.len())?;
        let buffer = ctx.ensure_on_device(buffer.clone())?;
        let view = buffer.cuda_view::<u8>()?;
        let index = u32::try_from(index)?;
        if rows > 0 {
            ctx.launch_kernel_config(&kernel, row_launch_config(rows)?, rows, |args| {
                args.arg(&views)
                    .arg(&view)
                    .arg(&size)
                    .arg(&index)
                    .arg(&n_buffers)
                    .arg(&valid)
                    .arg(&needle)
                    .arg(&needle_len)
                    .arg(&mut output)
                    .arg(&mut status)
                    .arg(&count)
                    .arg(&op);
            })?;
        }
    }
    ctx.put_checked_output_flag(status, "invalid predicate string view");
    bool_result(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(output))),
        validity,
        rows,
        ctx,
    )
    .await
}

#[cfg(test)]
mod tests;
