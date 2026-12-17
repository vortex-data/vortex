// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Physical integer export. Child decoders keep their native types; only the final producer
//! writes the carrier. Never route an unsupported tree through a separate device cast here.

use std::ops::Range;
use std::sync::Arc;

use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Extension;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::bool::BoolDataParts;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::extension::ExtensionArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::slice::SliceReduce;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_integer_ptype;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::NativePType;
use vortex::dtype::PType;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArray;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::BitPackedDataParts;
use vortex::encodings::fastlanes::BitWidths;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArrayExt;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fastlanes::FoRReferences;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArrayExt;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::encodings::sequence::Sequence;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::scalar::Scalar;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::LaunchArgs;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::CudaExecutionCtx;
use crate::executor::CudaArrayExt;
use crate::executor::execute_validity_cuda;
use crate::kernel::execute_dict_validity;
use crate::kernel::patches::build_gpu_patches;
use crate::kernel::patches::types::load_device_patches;
use crate::kernel::patches::types::slice_device_patches;

/// Runtime sink for a range predicate, full output or compacted output.
#[derive(Clone, Copy)]
pub(crate) struct CarrierSink {
    pub(crate) words: [u64; 6],
    pub(crate) positional: bool,
}

fn load_carrier(
    ctx: &CudaExecutionCtx,
    suffixes: &[&str],
    sink: Option<CarrierSink>,
) -> VortexResult<vortex_cuda_driver::CudaFunction> {
    if let Some(sink) = sink
        && sink.words[5] == 2
    {
        let mut variants = suffixes.to_vec();
        variants.push(if sink.positional {
            "positional"
        } else {
            "full"
        });
        ctx.load_function_with_suffixes("narrow", &variants)
    } else {
        ctx.load_function_with_suffixes("narrow", suffixes)
    }
}

pub(crate) fn global_reference(references: FoRReferences<'_>) -> Option<Scalar> {
    match references {
        FoRReferences::Global(scalar) => Some(scalar.clone()),
        FoRReferences::Blocked(_) => None,
    }
}

fn global_width(widths: BitWidths) -> VortexResult<u8> {
    match widths {
        BitWidths::Global(width) => Ok(width),
        BitWidths::Blocked(_) => vortex_bail!("narrow decode requires a global bit width"),
    }
}

pub(crate) fn supports_integer_carrier(array: &ArrayRef) -> bool {
    array.is::<Primitive>()
        || array
            .as_opt::<BitPacked>()
            .is_some_and(|a| a.bit_widths().is_global())
        || array.is::<Dict>()
        || array
            .as_opt::<FoR>()
            .is_some_and(|array| array.references().is_global())
        || array.is::<Delta>()
        || array.is::<RunEnd>()
        || array.is::<Sequence>()
        || array.is::<Constant>()
        || array
            .as_opt::<Slice>()
            .is_some_and(|slice| supports_integer_carrier(slice.child()))
}

// Slice reductions on a parent can introduce another slice around an encoded child.
fn flatten_slices(mut array: ArrayRef) -> VortexResult<ArrayRef> {
    while let Some(outer) = array.as_opt::<Slice>()
        && let Some(inner) = outer.child().as_opt::<Slice>()
    {
        let start = inner.slice_range().start + outer.slice_range().start;
        array = inner.child().slice(start..start + outer.len())?;
    }
    Ok(array)
}

fn reduce_carrier_slice(array: ArrayRef) -> VortexResult<ArrayRef> {
    let array = flatten_slices(array)?;
    if let Some(slice) = array.as_opt::<Slice>() {
        let child = slice.child();
        let range = slice.slice_range().clone();
        let reduced = if let Some(primitive) = child.as_opt::<Primitive>() {
            <Primitive as SliceReduce>::slice(primitive, range)?
        } else if let Some(dict) = child.as_opt::<Dict>() {
            <Dict as SliceReduce>::slice(dict, range)?
        } else if let Some(delta) = child.as_opt::<Delta>() {
            <Delta as SliceReduce>::slice(delta, range)?
        } else if let Some(sequence) = child.as_opt::<Sequence>() {
            <Sequence as SliceReduce>::slice(sequence, range)?
        } else if let Some(constant) = child.as_opt::<Constant>() {
            <Constant as SliceReduce>::slice(constant, range)?
        } else {
            None
        };
        if let Some(reduced) = reduced {
            return Ok(reduced);
        }
    }
    Ok(array)
}

// Normalize a packed slice without decoding it, retaining the original patch window.
fn packed_view(array: &ArrayRef) -> VortexResult<Option<(BitPackedArray, Option<Range<usize>>)>> {
    let array = flatten_slices(array.clone())?;
    if let Some(bp) = array.as_opt::<BitPacked>() {
        return Ok(bp.bit_widths().is_global().then(|| (bp.into_owned(), None)));
    }
    if let Some(slice) = array.as_opt::<Slice>()
        && let Some(bp) = slice.child().as_opt::<BitPacked>()
        && bp.bit_widths().is_global()
    {
        let (packed, width, offset, range) =
            super::bitpacked_slice_view(bp, slice.slice_range().start, array.len())?;
        return Ok(Some((
            BitPacked::try_new(
                packed,
                bp.ptype(bp.dtype()),
                bp.validity()?.slice(range.clone())?,
                bp.patches(),
                width,
                array.len(),
                offset,
            )?,
            Some(range),
        )));
    }
    Ok(None)
}

// Random lookup keeps unpatched packed children encoded; patched/unfusable children
// still use their registered decoder. The owner is retained through the consuming launch.
async fn lookup_buffer(
    array: ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<(BufferHandle, u32, u64, u32)> {
    let width = u32::try_from(array.dtype().as_ptype().byte_width())?;
    if let Some((bp, _)) = packed_view(&array)?.filter(|(bp, _)| bp.patches().is_none()) {
        let parts = BitPacked::into_parts(bp);
        return Ok((
            ctx.ensure_on_device(parts.packed)?,
            u32::from(global_width(parts.bit_widths)?),
            u64::from(parts.offset),
            width,
        ));
    }
    let array = array.execute_cuda(ctx).await?.into_primitive();
    Ok((
        ctx.ensure_on_device(array.into_data_parts().buffer)?,
        u32::MAX,
        0,
        width,
    ))
}

fn dictionary_children(array: &ArrayRef) -> VortexResult<Option<(ArrayRef, ArrayRef)>> {
    Ok(if let Some(dict) = array.as_opt::<Dict>() {
        Some((dict.codes().clone(), dict.values().clone()))
    } else if let Some(slice) = array.as_opt::<Slice>() {
        slice
            .child()
            .as_opt::<Dict>()
            .map(|dict| -> VortexResult<_> {
                Ok((
                    dict.codes().slice(slice.slice_range().clone())?,
                    dict.values().clone(),
                ))
            })
            .transpose()?
    } else {
        None
    })
}

/// Validity arguments shared by all narrow carrier kernels.
struct CarrierValidity<'a> {
    mask: Option<CudaView<'a, u8>>,
    bit_offset: u64,
    all_invalid: bool,
}

impl CarrierValidity<'_> {
    fn push_args<'a>(&'a self, args: &mut LaunchArgs<'a>) {
        if let Some(mask) = &self.mask {
            args.arg(mask);
        } else {
            args.arg(&0u64);
        }
        args.arg(&self.bit_offset).arg(&self.all_invalid);
    }
}

async fn launch_packed_dictionary(
    array: &ArrayRef,
    target: PType,
    sink: Option<CarrierSink>,
    output: &mut crate::CudaAllocation<u8>,
    validity: &CarrierValidity<'_>,
    overflow: &mut crate::CudaAllocation<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<bool> {
    let dictionary = dictionary_children(array)?;
    let Some((codes, values)) = dictionary else {
        return Ok(false);
    };
    let Some((bp, patch_range)) = packed_view(&codes)? else {
        return Ok(false);
    };
    let code_type = bp.ptype(bp.dtype()).to_unsigned();
    let code_width = u32::try_from(code_type.byte_width())?;
    if code_width > 4 && sink.is_none() {
        return Ok(false);
    }
    let source = array.dtype().as_ptype();
    let count = values.len() as u64;
    let parts = BitPacked::into_parts(bp);
    let code_bw = u32::from(global_width(parts.bit_widths)?);
    let code_offset = u32::from(parts.offset);
    let codes = ctx.ensure_on_device(parts.packed)?;
    let patches = if let Some(patches) = parts.patches {
        let mut device = load_device_patches(&patches, ctx).await?;
        if let Some(range) = patch_range {
            slice_device_patches(range, &mut device);
        }
        Some(device)
    } else {
        None
    };
    let (values, values_bw, values_offset) =
        if let Some((bp, _)) = packed_view(&values)?.filter(|(bp, _)| bp.patches().is_none()) {
            let parts = BitPacked::into_parts(bp);
            (
                ctx.ensure_on_device(parts.packed)?,
                u32::from(global_width(parts.bit_widths)?),
                u64::from(parts.offset),
            )
        } else {
            let values = values.execute_cuda(ctx).await?.into_primitive();
            (
                ctx.ensure_on_device(values.into_data_parts().buffer)?,
                u32::MAX,
                0,
            )
        };
    let stream = ctx.stream().clone();
    let mut guards = crate::CudaReadGuards::new();
    let patches_arg = build_gpu_patches(patches.as_ref(), &stream, &mut guards)?;
    let codes = codes.cuda_view::<u8>()?;
    let len = array.len() as u64;
    let width = u32::try_from(target.byte_width())? | if sink.is_some() { 256 } else { 0 };
    let ss = source.is_signed_int();
    let ts = target.is_signed_int();
    let config = LaunchConfig {
        grid_dim: (u32::try_from(len.div_ceil(1024))?, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    match_each_unsigned_integer_ptype!(source.to_unsigned(), |U| {
        let values = values.cuda_view::<U>()?;
        let function = load_carrier(ctx, &["dict", &U::PTYPE.to_string()], sink)?;
        let submitted = ctx.launch_kernel_config(&function, config, array.len(), |args| {
            args.arg(&values)
                .arg(&values_bw)
                .arg(&values_offset)
                .arg(&count)
                .arg(&codes)
                .arg(&code_width)
                .arg(&code_bw)
                .arg(&code_offset)
                .arg(&patches_arg)
                .arg(&mut *output)
                .arg(&len)
                .arg(&width)
                .arg(&ss)
                .arg(&ts);
            validity.push_args(args);
            args.arg(&mut *overflow);
        });
        guards.finish_after(submitted, "narrow decode patches")?;
    });
    Ok(true)
}

#[expect(clippy::cast_sign_loss)]
#[expect(
    clippy::unnecessary_cast,
    reason = "only the u64 expansion already has the target type"
)]
fn scalar_bits(value: &Scalar) -> VortexResult<u64> {
    match_each_integer_ptype!(value.dtype().as_ptype(), |P| {
        Ok(value.as_primitive().as_::<P>().unwrap_or_default() as u64)
    })
}

pub(crate) async fn decode_integer_carrier(
    array: ArrayRef,
    target: PType,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    decode_carrier(array, target, None, ctx).await
}

pub(crate) async fn decode_carrier(
    array: ArrayRef,
    target: PType,
    sink: Option<CarrierSink>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    let mut flag = ctx.take_checked_output_flag()?;
    let result = decode_checked_carrier(array, target, sink, &mut flag, ctx).await;
    // Child decoders may have installed a separate flag while this producer held
    // the export flag. Check it before returning the outer flag to the context.
    let children = ctx.validate_selection().await;
    ctx.put_checked_output_flag(flag, "integer carrier overflow or invalid index");
    let output = result?;
    children?;
    ctx.validate_checked_output().await?;
    Ok(output)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cognitive_complexity,
    reason = "the kernel dispatch specializes over the encoding and integer widths"
)]
pub(crate) async fn decode_checked_carrier(
    mut array: ArrayRef,
    target: PType,
    sink: Option<CarrierSink>,
    overflow: &mut crate::CudaAllocation<u32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    // Extension carriers export the physical integer, preserving its SQL type in the schema.
    while let Some(extension) = array.as_opt::<Extension>() {
        array = extension.storage_array().clone();
    }
    array = reduce_carrier_slice(array)?;
    if let Some(slice) = array.as_opt::<Slice>()
        && let Some(for_array) = slice.child().as_opt::<FoR>()
    {
        let reference = global_reference(for_array.references())
            .ok_or_else(|| vortex_err!("integer carrier requires constant FoR reference"))?;
        array = FoR::try_new(
            for_array.encoded().slice(slice.slice_range().clone())?,
            reference,
        )?
        .into_array();
    }
    let mut patch_range = None;
    if let Some(slice) = array.as_opt::<Slice>()
        && let Some(bp) = slice.child().as_opt::<BitPacked>()
    {
        let range = slice.slice_range().clone();
        let (packed, width, offset, range) =
            super::bitpacked_slice_view(bp, range.start, array.len())?;
        let sliced = BitPacked::try_new(
            packed,
            bp.ptype(bp.dtype()),
            bp.validity()?.slice(range.clone())?,
            bp.patches(),
            width,
            array.len(),
            offset,
        )?;
        patch_range = Some(range);
        array = sliced.into_array();
    }
    let source = array.dtype().as_ptype();
    vortex_ensure!(
        source.is_int() && target.is_int(),
        "integer carrier requires integer storage"
    );
    let len = array.len();
    // The shared validity gather reads unsigned indices. Keep other code types on
    // their existing validity path.
    let validity = if let Some((codes, values)) =
        dictionary_children(&array)?.filter(|(codes, _)| codes.dtype().as_ptype().is_unsigned_int())
    {
        execute_dict_validity(codes, values, ctx).await?
    } else {
        execute_validity_cuda(array.validity()?, len, ctx).await?
    };
    let (bitmap, bit_offset) = if let Validity::Array(bits) = &validity {
        let bits = bits.clone().execute_cuda(ctx).await?.into_bool();
        let n = bits.len();
        let BoolDataParts { bits, meta } = bits.into_data().into_parts(n);
        (Some(ctx.ensure_on_device(bits)?), meta.offset() as u64)
    } else {
        (None, 0)
    };
    if len == 0 {
        return Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
            ctx.ensure_on_device(BufferHandle::new_host(
                Buffer::<u8>::empty().into_byte_buffer(),
            ))?,
            target,
            validity,
        )));
    }
    let mut output = if let Some(sink) = sink {
        // The descriptor consists solely of six initialized CUDA argument words; stage via
        // pooled page-locked memory so enqueueing it never synchronizes the CUDA stream.
        let bytes = sink.words.map(u64::to_le_bytes);
        ctx.clone_htod_pooled(bytes.as_flattened())?
    } else {
        ctx.device_alloc::<u8>(
            len.checked_mul(target.byte_width())
                .ok_or_else(|| vortex_err!("integer carrier size overflow"))?,
        )?
    };
    let kernel_validity = CarrierValidity {
        mask: bitmap
            .as_ref()
            .map(|bits| bits.cuda_view::<u8>())
            .transpose()?,
        bit_offset,
        all_invalid: matches!(validity, Validity::AllInvalid),
    };
    let null_ptr = 0u64;
    let output_len = len as u64;
    let width = u32::try_from(target.byte_width())? | if sink.is_some() { 256 } else { 0 };
    let source_signed = source.is_signed_int();
    let target_signed = target.is_signed_int();
    // A boundary from another projected field can split this RunEnd block.
    // Keep the sliced validity above, but reuse the original ends and values.
    let runend = if let Some(slice) = array.as_opt::<Slice>() {
        slice
            .child()
            .as_opt::<RunEnd>()
            .map(|runend| (runend.into_owned(), slice.slice_range().start))
    } else {
        array
            .as_opt::<RunEnd>()
            .map(|runend| (runend.into_owned(), 0))
    };

    // Fuse Delta values beneath RunEnd as well. The Delta kernel expands each visible run
    // from registers, using the outer validity and slice; no wide run-values buffer is needed.
    let delta_values = if let Some((runend, _)) = &runend
        && sink.is_none()
    {
        reduce_carrier_slice(runend.values().clone())?
    } else {
        array.clone()
    };
    let delta = delta_values
        .as_opt::<Delta>()
        .map(|delta| delta.into_owned());

    // FoR+BitPacked shares the generated unpack lanes with the ordinary decoder.
    let (bp, reference) = if let Some(for_array) = array.as_opt::<FoR>() {
        let reference = global_reference(for_array.references())
            .ok_or_else(|| vortex_err!("integer carrier requires constant FoR reference"))?;
        let packed = packed_view(for_array.encoded())?;
        if let Some((_, range)) = &packed {
            patch_range = range.clone();
        }
        (packed.map(|(bp, _)| bp), scalar_bits(&reference)?)
    } else {
        (array.as_opt::<BitPacked>().map(|bp| bp.into_owned()), 0)
    };
    if ctx.dispatch_mode() != crate::executor::CudaDispatchMode::StandaloneOnly
        && launch_packed_dictionary(
            &array,
            target,
            sink,
            &mut output,
            &kernel_validity,
            &mut *overflow,
            ctx,
        )
        .await?
    {
        // Large dictionaries use a global packed gather instead of a per-block smem table.
    } else if let Some(bp) = bp {
        let BitPackedDataParts {
            packed,
            patches,
            offset,
            bit_widths,
            ..
        } = BitPacked::into_parts(bp);
        let bit_width = global_width(bit_widths)?;
        let input = ctx.ensure_on_device(packed)?;
        let patches = if let Some(patches) = patches {
            let mut device = load_device_patches(&patches, ctx).await?;
            if let Some(range) = patch_range {
                slice_device_patches(range, &mut device);
            }
            Some(device)
        } else {
            None
        };
        let stream = ctx.stream().clone();
        let mut guards = crate::CudaReadGuards::new();
        let patches_arg = build_gpu_patches(patches.as_ref(), &stream, &mut guards)?;
        // Descriptor inputs join the direct arguments' launch completion and poisoning.
        // Patches uploaded on a reader stream must survive this decode stream.
        let offset = u64::from(offset);
        let bw = u32::from(bit_width);
        let config = LaunchConfig {
            grid_dim: (u32::try_from((offset + output_len).div_ceil(1024))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        match_each_unsigned_integer_ptype!(source.to_unsigned(), |U| {
            let input = input.cuda_view::<U>()?;
            let reference = reference as U;
            let suffix = U::PTYPE.to_string();
            let kind = "bitpacked_fast";
            let function = load_carrier(ctx, &[kind, &suffix], sink)?;
            let submitted = ctx.launch_kernel_config(&function, config, len, |args| {
                args.arg(&input)
                    .arg(&mut output)
                    .arg(&reference)
                    .arg(&patches_arg)
                    .arg(&bw)
                    .arg(&offset)
                    .arg(&output_len)
                    .arg(&width)
                    .arg(&source_signed)
                    .arg(&target_signed);
                kernel_validity.push_args(args);
                args.arg(&mut *overflow);
            });
            guards.finish_after(submitted, "narrow decode patches")?;
        });
    } else if let Some(delta) = delta {
        // BitPacked children can remain Slice<BitPacked> when patches defer slice reduction.
        // Normalize their packed bytes and patch window without decoding the child.
        let child = flatten_slices(delta.deltas().clone())?;
        let (bp, child_patch_range) = match packed_view(&child)? {
            Some((bp, range)) => (Some(bp), range),
            None => (None, None),
        };
        let chunks = child.len() / 1024;
        vortex_ensure!(
            child.len() % 1024 == 0 && delta.offset() + delta.len() <= child.len(),
            "invalid Delta carrier slice"
        );
        vortex_ensure!(
            child.dtype().as_ptype().byte_width() == source.byte_width(),
            "Delta carrier child width changed"
        );
        let bases = flatten_slices(delta.bases().clone())?;
        vortex_ensure!(
            bases.len() >= chunks * 1024 / (source.byte_width() * 8)
                && bases.dtype().as_ptype().byte_width() == source.byte_width(),
            "Delta carrier bases too short or wrong width"
        );
        let (bases, bases_reference) = if let Some(for_array) = bases.as_opt::<FoR>() {
            if let Some(reference) = global_reference(for_array.references()) {
                (for_array.encoded().clone(), scalar_bits(&reference)?)
            } else {
                (bases, 0)
            }
        } else if let Some(slice) = bases.as_opt::<Slice>() {
            if let Some(for_array) = slice.child().as_opt::<FoR>() {
                if let Some(reference) = global_reference(for_array.references()) {
                    (
                        for_array.encoded().slice(slice.slice_range().clone())?,
                        scalar_bits(&reference)?,
                    )
                } else {
                    (bases, 0)
                }
            } else {
                (bases, 0)
            }
        } else {
            (bases, 0)
        };
        let (bases, bases_bw, bases_offset, _) = lookup_buffer(bases, ctx).await?;
        let dictionary = if let Some(dict) = child.as_opt::<Dict>() {
            Some((dict.codes().clone(), dict.values().clone()))
        } else if let Some(slice) = child.as_opt::<Slice>() {
            slice
                .child()
                .as_opt::<Dict>()
                .map(|dict| -> VortexResult<_> {
                    Ok((
                        dict.codes().slice(slice.slice_range().clone())?,
                        dict.values().clone(),
                    ))
                })
                .transpose()?
        } else {
            None
        };
        let mut codes = None;
        let mut code_ends = None;
        let mut ends_bw = u32::MAX;
        let mut code_ends_width = 0u32;
        let mut code_ends_offset = 0u64;
        let mut num_code_runs = 0u64;
        let mut code_run_offset = 0u64;
        let mut code_patches = None;
        let mut codes_bw = u32::MAX;
        let mut codes_offset = 0u32;
        let mut code_width = 0u32;
        let mut codes_bitmap = None;
        let mut codes_bit_offset = 0u64;
        let mut codes_all_invalid = false;
        let mut dictionary_len = 0u64;
        let (input, patches, bw, packed_offset) = if let Some(bp) = bp {
            let BitPackedDataParts {
                packed,
                patches,
                offset,
                bit_widths,
                ..
            } = BitPacked::into_parts(bp);
            let bit_width = global_width(bit_widths)?;
            let input = ctx.ensure_on_device(packed)?;
            let patches = if let Some(patches) = patches {
                let mut device = load_device_patches(&patches, ctx).await?;
                if let Some(range) = child_patch_range {
                    slice_device_patches(range, &mut device);
                }
                Some(device)
            } else {
                None
            };
            (
                input,
                patches,
                Some(u32::from(bit_width)),
                u32::from(offset),
            )
        } else if let Some((indices, values)) = dictionary {
            vortex_ensure!(
                indices.len() == child.len(),
                "Delta dictionary codes length mismatch"
            );
            let codes_validity =
                execute_validity_cuda(indices.validity()?, indices.len(), ctx).await?;
            codes_all_invalid = matches!(codes_validity, Validity::AllInvalid);
            if let Validity::Array(bits) = codes_validity {
                let bits = bits.execute_cuda(ctx).await?.into_bool();
                let n = bits.len();
                let BoolDataParts { bits, meta } = bits.into_data().into_parts(n);
                codes_bit_offset = meta.offset() as u64;
                codes_bitmap = Some(ctx.ensure_on_device(bits)?);
            }
            let code_runend = if let Some(runend) = indices.as_opt::<RunEnd>() {
                Some((runend.into_owned(), 0))
            } else if let Some(slice) = indices.as_opt::<Slice>() {
                slice
                    .child()
                    .as_opt::<RunEnd>()
                    .map(|r| (r.into_owned(), slice.slice_range().start))
            } else {
                None
            };
            if let Some((runend, slice_offset)) = code_runend {
                vortex_ensure!(
                    runend.ends().dtype().as_ptype().is_unsigned_int(),
                    "unsigned code ends required"
                );
                num_code_runs = runend.ends().len() as u64;
                vortex_ensure!(num_code_runs > 0, "nonempty Delta requires code runs");
                code_run_offset = runend
                    .offset()
                    .checked_add(slice_offset)
                    .ok_or_else(|| vortex_err!("code run offset overflow"))?
                    as u64;
                let (buffer, bw, offset, width) = lookup_buffer(runend.ends().clone(), ctx).await?;
                code_ends = Some(buffer);
                ends_bw = bw;
                code_ends_offset = offset;
                code_ends_width = width;
                let (buffer, bw, offset, width) =
                    lookup_buffer(runend.values().clone(), ctx).await?;
                codes = Some(buffer);
                codes_bw = bw;
                codes_offset = u32::try_from(offset)?;
                code_width = width;
            } else {
                let mut patch_range = None;
                let packed = if let Some(bp) = indices.as_opt::<BitPacked>() {
                    Some(bp.into_owned())
                } else if let Some(slice) = indices.as_opt::<Slice>() {
                    if let Some(bp) = slice.child().as_opt::<BitPacked>() {
                        let (packed, width, offset, range) = super::bitpacked_slice_view(
                            bp,
                            slice.slice_range().start,
                            indices.len(),
                        )?;
                        let sliced = BitPacked::try_new(
                            packed,
                            bp.ptype(bp.dtype()),
                            bp.validity()?.slice(range.clone())?,
                            bp.patches(),
                            width,
                            indices.len(),
                            offset,
                        )?;
                        patch_range = Some(range);
                        Some(sliced)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(bp) = packed.filter(|bp| bp.ptype(bp.dtype()).byte_width() <= 4) {
                    code_width = bp.ptype(bp.dtype()).byte_width() as u32;
                    let parts = BitPacked::into_parts(bp);
                    codes_bw = u32::from(global_width(parts.bit_widths)?);
                    codes_offset = u32::from(parts.offset);
                    codes = Some(ctx.ensure_on_device(parts.packed)?);
                    if let Some(patches) = parts.patches {
                        let mut device = load_device_patches(&patches, ctx).await?;
                        if let Some(range) = patch_range {
                            slice_device_patches(range, &mut device);
                        }
                        code_patches = Some(device);
                    }
                } else {
                    let indices = indices.execute_cuda(ctx).await?.into_primitive();
                    code_width = indices.ptype().byte_width() as u32;
                    codes = Some(ctx.ensure_on_device(indices.into_data_parts().buffer)?);
                }
            }
            let values = values.execute_cuda(ctx).await?.into_primitive();
            vortex_ensure!(
                values.ptype().byte_width() == source.byte_width(),
                "Delta dictionary values width changed"
            );
            dictionary_len = values.len() as u64;
            (
                ctx.ensure_on_device(values.into_data_parts().buffer)?,
                None,
                None,
                0,
            )
        } else {
            let deltas = child.clone().execute_cuda(ctx).await?.into_primitive();
            (
                ctx.ensure_on_device(deltas.into_data_parts().buffer)?,
                None,
                None,
                0,
            )
        };
        // Descriptor inputs join the direct arguments' launch completion and poisoning.
        // Patches uploaded on a reader stream must survive this decode stream.
        let mut ends_width = 0u32;
        let mut run_offset = 0u64;
        let ends = if let Some((runend, slice_offset)) = &runend {
            let ends = reduce_carrier_slice(runend.ends().clone())?;
            let ends = if ends.is::<Delta>() {
                // Share the pending flag with the nested producer. The root exporter
                // still validates once, after both ends and values have been submitted.

                let ends_type = ends.dtype().as_ptype();
                // Run ends are an internal input of this producer: a fused sink describes the
                // root's rows, so the nested decode must write ordinary full-width ends.

                Box::pin(decode_checked_carrier(ends, ends_type, None, overflow, ctx))
                    .await?
                    .into_primitive()
            } else {
                ends.execute_cuda(ctx).await?.into_primitive()
            };
            vortex_ensure!(
                ends.len() == delta.len() && !ends.is_empty(),
                "Delta run-end length mismatch"
            );
            vortex_ensure!(
                ends.ptype().is_unsigned_int(),
                "run-end indices must be unsigned"
            );
            ends_width = ends.ptype().byte_width() as u32;
            run_offset = runend
                .offset()
                .checked_add(*slice_offset)
                .ok_or_else(|| vortex_err!("Delta run-end offset overflow"))?
                as u64;
            Some(ctx.ensure_on_device(ends.into_data_parts().buffer)?)
        } else {
            None
        };
        // Built after the last await: `GPUPatches` holds raw pointers and is not `Send`.
        let stream = ctx.stream().clone();
        let mut guards = crate::CudaReadGuards::new();
        let patches_arg = build_gpu_patches(patches.as_ref(), &stream, &mut guards)?;
        let code_patches_arg = build_gpu_patches(code_patches.as_ref(), &stream, &mut guards)?;
        let code_ends_view = code_ends
            .as_ref()
            .map(|b| b.cuda_view::<u8>())
            .transpose()?;
        let codes_mask = codes_bitmap
            .as_ref()
            .map(|buffer| buffer.cuda_view::<u8>())
            .transpose()?;
        let ends_view = ends
            .as_ref()
            .map(|buffer| buffer.cuda_view::<u8>())
            .transpose()?;
        let code_view = codes
            .as_ref()
            .map(|buffer| buffer.cuda_view::<u8>())
            .transpose()?;
        let values_len = delta.len() as u64;
        let offset = delta.offset() as u64;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(chunks)?, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        match_each_unsigned_integer_ptype!(source.to_unsigned(), |U| {
            let input = input.cuda_view::<U>()?;
            let bases = bases.cuda_view::<U>()?;
            let bases_reference = bases_reference as U;
            let suffix = U::PTYPE.to_string();
            let kind = match bw {
                Some(_) if packed_offset != 0 => "delta_bitpacked_shifted",
                Some(_) => "delta_bitpacked",
                None if codes.is_some() => "delta_dict",
                None => "delta",
            };
            let function = load_carrier(ctx, &[kind, &suffix], sink)?;
            let submitted = ctx.launch_kernel_config(&function, config, len, |args| {
                args.arg(&input)
                    .arg(&bases)
                    .arg(&bases_bw)
                    .arg(&bases_offset)
                    .arg(&bases_reference);
                if let Some(bw) = &bw {
                    args.arg(&patches_arg).arg(bw).arg(&packed_offset);
                }
                if let Some(codes) = &code_view {
                    args.arg(codes)
                        .arg(&code_width)
                        .arg(&dictionary_len)
                        .arg(&codes_bw)
                        .arg(&codes_offset)
                        .arg(&code_patches_arg);
                    if let Some(ends) = &code_ends_view {
                        args.arg(ends);
                    } else {
                        args.arg(&null_ptr);
                    }
                    args.arg(&ends_bw)
                        .arg(&code_ends_width)
                        .arg(&code_ends_offset)
                        .arg(&num_code_runs)
                        .arg(&code_run_offset);
                    if let Some(mask) = &codes_mask {
                        args.arg(mask);
                    } else {
                        args.arg(&null_ptr);
                    }
                    args.arg(&codes_bit_offset).arg(&codes_all_invalid);
                }
                args.arg(&mut output)
                    .arg(&offset)
                    .arg(&values_len)
                    .arg(&width)
                    .arg(&source_signed)
                    .arg(&target_signed);
                kernel_validity.push_args(args);
                args.arg(&mut *overflow);
                if let Some(ends) = &ends_view {
                    args.arg(ends);
                } else {
                    args.arg(&null_ptr);
                }
                args.arg(&ends_width).arg(&run_offset).arg(&output_len);
            });
            guards.finish_after(submitted, "narrow decode patches")?;
        });
    } else if let Some((runend, slice_offset)) = runend {
        // Internal run ends and values must never inherit the root's logical-row sink.
        // Retain checked errors across nested Delta carriers and restore the sink on error.

        let children = async {
            let ends = if supports_integer_carrier(runend.ends()) {
                Box::pin(decode_checked_carrier(
                    runend.ends().clone(),
                    runend.ends().dtype().as_ptype(),
                    None,
                    overflow,
                    ctx,
                ))
                .await?
            } else {
                runend.ends().clone().execute_cuda(ctx).await?
            };
            let values = if supports_integer_carrier(runend.values()) {
                Box::pin(decode_checked_carrier(
                    runend.values().clone(),
                    source,
                    None,
                    overflow,
                    ctx,
                ))
                .await?
            } else {
                runend.values().clone().execute_cuda(ctx).await?
            };
            Ok::<_, vortex::error::VortexError>((ends.into_primitive(), values.into_primitive()))
        }
        .await;

        let (ends, values) = children?;

        vortex_ensure!(
            !ends.is_empty() && ends.len() == values.len(),
            "run-end carrier child length mismatch"
        );
        vortex_ensure!(
            values.ptype().byte_width() == source.byte_width(),
            "run-end carrier child width changed"
        );
        let ends_type = ends.ptype();
        let num_runs = ends.len() as u64;
        let ends = ctx.ensure_on_device(ends.into_data_parts().buffer)?;
        let values = ctx.ensure_on_device(values.into_data_parts().buffer)?;
        let offset = runend
            .offset()
            .checked_add(slice_offset)
            .ok_or_else(|| vortex_err!("run-end carrier offset overflow"))?
            as u64;
        if sink.is_some() {
            let ends = ends.cuda_view::<u8>()?;
            let values = values.cuda_view::<u8>()?;
            let ends_width = ends_type.byte_width() as u32;
            let values_width = source.byte_width() as u32;
            let kind = "fused_runend";
            let function = load_carrier(ctx, &[kind], sink)?;
            let config = LaunchConfig {
                grid_dim: (len.div_ceil(1024) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            ctx.launch_kernel_config(&function, config, len, |args| {
                args.arg(&ends)
                    .arg(&ends_width)
                    .arg(&num_runs)
                    .arg(&values)
                    .arg(&values_width)
                    .arg(&offset)
                    .arg(&output_len)
                    .arg(&mut output)
                    .arg(&width)
                    .arg(&source_signed)
                    .arg(&target_signed);
                kernel_validity.push_args(args);
                args.arg(&mut *overflow);
            })?;
        } else {
            match_each_unsigned_integer_ptype!(source.to_unsigned(), |U| {
                match_each_unsigned_integer_ptype!(ends_type, |E| {
                    let ends = ends.cuda_view::<E>()?;
                    let values = values.cuda_view::<U>()?;
                    let function = ctx.load_function_with_suffixes(
                        "runend",
                        &["carrier", &U::PTYPE.to_string(), &E::PTYPE.to_string()],
                    )?;
                    ctx.launch_kernel(&function, len, |args| {
                        args.arg(&ends)
                            .arg(&num_runs)
                            .arg(&values)
                            .arg(&offset)
                            .arg(&output_len)
                            .arg(&mut output)
                            .arg(&width)
                            .arg(&source_signed)
                            .arg(&target_signed);
                        kernel_validity.push_args(args);
                        args.arg(&mut *overflow);
                    })?;
                })
            });
        }
    } else {
        let mut mode = 0u32;
        let mut base = 0u64;
        let mut multiplier = 0u64;
        let offset = 0u64;
        let mut count = output_len;
        let mut index_width = 1u32;
        let mut indices = None;
        let values = if let Some(for_array) = array.as_opt::<FoR>() {
            base =
                scalar_bits(&global_reference(for_array.references()).ok_or_else(|| {
                    vortex_err!("integer carrier requires constant FoR reference")
                })?)?;
            Some(for_array.encoded().clone())
        } else if let Some(dict) = array.as_opt::<Dict>() {
            mode = 3;
            let codes = dict
                .codes()
                .clone()
                .execute_cuda(ctx)
                .await?
                .into_primitive();
            index_width = codes.ptype().byte_width() as u32;
            count = dict.values().len() as u64;
            indices = Some(ctx.ensure_on_device(codes.into_data_parts().buffer)?);
            Some(dict.values().clone())
        } else if let Some(sequence) = array.as_opt::<Sequence>() {
            mode = 1;
            (base, multiplier) = sequence.wrapping_bits()?;
            None
        } else if let Some(constant) = array.as_opt::<Constant>() {
            mode = 1;
            base = scalar_bits(constant.scalar())?;
            None
        } else if array.as_opt::<Primitive>().is_some() {
            Some(array.clone())
        } else {
            vortex_bail!(
                "unsupported integer carrier encoding {}",
                array.encoding_id()
            );
        };
        let values = if let Some(values) = values {
            let primitive = values.execute_cuda(ctx).await?.into_primitive();
            vortex_ensure!(
                primitive.ptype().byte_width() == source.byte_width(),
                "integer carrier child width changed"
            );
            Some(ctx.ensure_on_device(primitive.into_data_parts().buffer)?)
        } else {
            None
        };
        let input = values
            .as_ref()
            .map(|values| values.cuda_view::<u8>())
            .transpose()?;
        let indices = indices
            .as_ref()
            .map(|indices| indices.cuda_view::<u8>())
            .transpose()?;
        // This producer is grid-stride in both full and compact modes. Record a
        // bounded grid so a later device-count run does not launch one CTA per
        // source-row tile just to find that most output ranks do not exist.
        let config = LaunchConfig {
            grid_dim: (
                (len.div_ceil(256).max(1) as u32)
                    .min(super::string::device_sms(ctx.stream().context())? * 4),
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        match_each_unsigned_integer_ptype!(source.to_unsigned(), |U| {
            let base = base as U;
            let multiplier = multiplier as U;
            let suffix = U::PTYPE.to_string();
            let function = load_carrier(ctx, &["values", &suffix], sink)?;
            ctx.launch_kernel_config(&function, config, len, |args| {
                if let Some(input) = &input {
                    args.arg(input);
                } else {
                    args.arg(&null_ptr);
                }
                if let Some(indices) = &indices {
                    args.arg(indices);
                } else {
                    args.arg(&null_ptr);
                }
                args.arg(&index_width)
                    .arg(&count)
                    .arg(&offset)
                    .arg(&output_len)
                    .arg(&base)
                    .arg(&multiplier)
                    .arg(&mode)
                    .arg(&mut output)
                    .arg(&width)
                    .arg(&source_signed)
                    .arg(&target_signed);
                kernel_validity.push_args(args);
                args.arg(&mut *overflow);
            })?;
        });
    }

    if sink.is_some() {
        return Ok(Canonical::empty(&vortex::dtype::DType::Primitive(
            target,
            vortex::dtype::Nullability::NonNullable,
        )));
    }
    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::from_allocation(output))),
        target,
        validity,
    )))
}

#[cfg(test)]
pub(crate) mod tests {
    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::builtins::ArrayBuiltins;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::session::VortexSession;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::CudaSession;

    pub(crate) fn fixture(
        kind: &str,
        source: PType,
        min: i64,
        max: i64,
        overflow: bool,
    ) -> VortexResult<ArrayRef> {
        let mut cpu = VortexSession::empty().create_execution_ctx();
        let high = max + i64::from(overflow);
        // Plain BitPacked accepts only nonnegative integers. FoR below retains
        // the negative reference and signed carrier-minimum coverage.
        let low = if kind == "bitpacked" { 0 } else { min };
        let primitive = PrimitiveArray::from_option_iter((0..2051).map(|i| match i % 4 {
            0 => Some(low),
            1 => None,
            _ => Some(high),
        }))
        .into_array()
        .cast(DType::Primitive(source, Nullability::Nullable))?
        .execute::<PrimitiveArray>(&mut cpu)?;
        Ok(match kind {
            "primitive" => primitive.into_array(),
            "bitpacked" => BitPacked::encode(&primitive.into_array(), 5, &mut cpu)?.into_array(),
            "for" | "for_bitpacked" => {
                let offsets = PrimitiveArray::from_option_iter((0..2051).map(|i| match i % 4 {
                    0 => Some(0i64),
                    1 => None,
                    _ => Some(high - min),
                }))
                .into_array()
                .cast(DType::Primitive(source, Nullability::Nullable))?
                .execute::<PrimitiveArray>(&mut cpu)?
                .into_array();
                let child = if kind == "for_bitpacked" {
                    BitPacked::encode(&offsets, 5, &mut cpu)?.into_array()
                } else {
                    offsets
                };
                FoR::try_new(
                    child,
                    Scalar::from(min).cast(&DType::Primitive(source, Nullability::NonNullable))?,
                )?
                .into_array()
            }
            "runend" => RunEnd::try_new(
                PrimitiveArray::from_iter([4u32, 7, 2051]).into_array(),
                PrimitiveArray::from_option_iter([Some(min), None, Some(high)])
                    .into_array()
                    .cast(DType::Primitive(source, Nullability::Nullable))?
                    .execute::<PrimitiveArray>(&mut cpu)?
                    .into_array(),
                &mut cpu,
            )?
            .into_array(),
            "dict" => DictArray::try_new(
                PrimitiveArray::from_iter((0u16..2051).map(|i| i % 3)).into_array(),
                // The unused, out-of-carrier key must not cause an overflow.
                PrimitiveArray::from_option_iter([Some(min), None, Some(high), Some(max + 1)])
                    .into_array()
                    .cast(DType::Primitive(source, Nullability::Nullable))?
                    .execute::<PrimitiveArray>(&mut cpu)?
                    .into_array(),
            )?
            .into_array(),
            "delta" => Delta::try_from_primitive_array(&primitive, &mut cpu)?.into_array(),
            "sequence" => match source {
                PType::I64 => {
                    Sequence::try_new_typed(min, high - min, Nullability::NonNullable, 2)?
                        .into_array()
                }
                _ => Sequence::try_new_typed(
                    i32::try_from(min)?,
                    i32::try_from(high - min)?,
                    Nullability::NonNullable,
                    2,
                )?
                .into_array(),
            },
            "constant" => ConstantArray::new(
                Scalar::from(high).cast(&DType::Primitive(source, Nullability::NonNullable))?,
                2051,
            )
            .into_array(),
            _ => unreachable!(),
        })
    }

    #[rstest]
    #[case::i64_i32(PType::I64, PType::I32, i64::from(i32::MIN), i64::from(i32::MAX))]
    #[case::i32_i16(PType::I32, PType::I16, i64::from(i16::MIN), i64::from(i16::MAX))]
    #[case::i32_i8(PType::I32, PType::I8, i64::from(i8::MIN), i64::from(i8::MAX))]
    #[crate::test]
    async fn test_integer_carrier_encodings(
        #[case] source: PType,
        #[case] target: PType,
        #[case] min: i64,
        #[case] max: i64,
        #[values(
            "primitive",
            "bitpacked",
            "for",
            "for_bitpacked",
            "runend",
            "delta",
            "sequence",
            "constant",
            "dict"
        )]
        kind: &str,
    ) -> VortexResult<()> {
        let mut cpu = VortexSession::empty().create_execution_ctx();
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?
            .with_require_gpu_decode(true);
        let input = fixture(kind, source, min, max, false)?;
        let expected = input
            .clone()
            .execute::<PrimitiveArray>(&mut cpu)?
            .into_array()
            .cast(DType::Primitive(target, input.dtype().nullability()))?;
        let actual = decode_integer_carrier(input.clone(), target, &mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(expected, actual, &mut cpu);
        // Slice offsets and padded tails must not enter checked output rows.
        if kind == "delta" || kind == "bitpacked" || kind == "runend" {
            let sliced = input.slice(1000..1050)?;
            let expected = sliced
                .clone()
                .execute::<PrimitiveArray>(&mut cpu)?
                .into_array()
                .cast(DType::Primitive(target, sliced.dtype().nullability()))?;
            let actual = decode_integer_carrier(sliced, target, &mut ctx)
                .await?
                .into_host(ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(expected, actual, &mut cpu);
        }
        let bad = fixture(kind, source, min, max, true)?;
        if kind == "runend" {
            // The overflowing final run is outside these visible rows.
            for range in [1..7, 3..3] {
                let sliced = bad.slice(range)?;
                let expected = sliced
                    .clone()
                    .execute::<PrimitiveArray>(&mut cpu)?
                    .into_array()
                    .cast(DType::Primitive(target, sliced.dtype().nullability()))?;
                let actual = decode_integer_carrier(sliced, target, &mut ctx)
                    .await?
                    .into_host(ctx.execution_ctx())
                    .await?
                    .into_array();
                assert_arrays_eq!(expected, actual, &mut cpu);
            }
        }
        let error = decode_integer_carrier(bad, target, &mut ctx)
            .await
            .expect_err("valid overflow must fail");
        assert!(error.to_string().contains("overflow"));
        Ok(())
    }

    #[crate::test]
    async fn test_integer_carrier_constant_nulls_and_empty() -> VortexResult<()> {
        let mut cpu = VortexSession::empty().create_execution_ctx();
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        for target in [PType::I8, PType::I16, PType::I32] {
            let input = ConstantArray::new(
                Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                2051,
            )
            .into_array();
            let expected = ConstantArray::new(
                Scalar::null(DType::Primitive(target, Nullability::Nullable)),
                2051,
            );
            let actual = decode_integer_carrier(input, target, &mut ctx)
                .await?
                .into_host(ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(expected, actual, &mut cpu);
            let input = PrimitiveArray::empty::<i64>(Nullability::NonNullable).into_array();
            let actual = decode_integer_carrier(input, target, &mut ctx).await?;
            assert_eq!(actual.len(), 0);
            assert_eq!(
                actual.dtype(),
                &DType::Primitive(target, Nullability::NonNullable)
            );
        }
        Ok(())
    }

    #[crate::test]
    async fn test_integer_carrier_unsigned_and_null_slots() -> VortexResult<()> {
        let mut cpu = VortexSession::empty().create_execution_ctx();
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        for (source, target) in [(PType::U64, PType::U16), (PType::I32, PType::U16)] {
            let input = PrimitiveArray::new(
                Buffer::from(vec![0i64, 65535, i64::MAX]),
                Validity::from_iter([true, true, false]),
            )
            .into_array()
            .cast(DType::Primitive(source, Nullability::Nullable))?
            .execute::<PrimitiveArray>(&mut cpu)?
            .into_array();
            let expected = PrimitiveArray::from_option_iter([Some(0u16), Some(65535), None]);
            let actual = decode_integer_carrier(input, target, &mut ctx)
                .await?
                .into_host(ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(expected, actual, &mut cpu);
        }
        let negative = PrimitiveArray::from_iter([-1i32]).into_array();
        assert!(
            decode_integer_carrier(negative, PType::U8, &mut ctx)
                .await
                .is_err()
        );
        Ok(())
    }
}
