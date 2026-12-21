// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Feeds the valid values of a batch into a [`HyperLogLog`] sketch.
//!
//! Every value is hashed through its little-endian (for primitives) or raw (for strings and
//! binary) bytes. A constant and the canonical array it expands to must hash to the same bytes,
//! or a column stored as constant in one chunk and canonical in another would be counted twice.

use std::ops::BitAnd;

use vortex_array::AnyColumnar;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::ToBytes;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_ptype_width;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use super::sketch::HyperLogLog;

const FALSE_BYTE: u8 = 0;
const TRUE_BYTE: u8 = 1;

pub(super) fn is_supported_dtype(dtype: &DType) -> bool {
    match dtype {
        DType::Extension(extension) => {
            dtype.holds(Claim::Eq) && is_supported_dtype(extension.storage_dtype())
        }
        DType::Null | DType::Bool(_) | DType::Primitive(..) | DType::Utf8(_) | DType::Binary(_) => {
            true
        }
        // A decimal's physical width can differ between chunks, so hashing its bytes would count
        // one value several times.
        _ => false,
    }
}

fn ensure_host(array: &ArrayRef) -> VortexResult<()> {
    vortex_ensure!(
        array.is_host(),
        "approx_distinct requires host buffers for {}",
        array.encoding_id()
    );
    Ok(())
}

/// Check encoded inputs before CPU execution. Columnar inputs handle their buffers directly.
pub(super) fn ensure_decodable(array: &ArrayRef) -> VortexResult<()> {
    if !array.is::<AnyColumnar>() {
        ensure_host(array)?;
    }
    Ok(())
}

pub(super) fn accumulate_canonical(
    canonical: &Canonical,
    sketch: &mut HyperLogLog,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    match canonical {
        Canonical::Null(_) => {}
        Canonical::Bool(array) => accumulate_bool(array, sketch, ctx)?,
        Canonical::Primitive(array) => accumulate_primitive(array, sketch, ctx)?,
        Canonical::VarBinView(array) => accumulate_varbinview(array, sketch, ctx)?,
        Canonical::Extension(array) => accumulate_extension(array, sketch, ctx)?,
        Canonical::Decimal(_)
        | Canonical::Struct(_)
        | Canonical::List(_)
        | Canonical::FixedSizeList(_)
        | Canonical::FixedSizeBinary(_)
        | Canonical::Variant(_)
        | Canonical::Union(_)
        | Canonical::Map(_) => {
            vortex_bail!(
                "approx_distinct does not support dtype {}",
                canonical.dtype()
            )
        }
    }
    Ok(())
}

pub(super) fn accumulate_constant(
    constant: &ConstantArray,
    sketch: &mut HyperLogLog,
) -> VortexResult<()> {
    // An empty constant array still carries a scalar.
    if constant.is_empty() {
        return Ok(());
    }
    insert_scalar(constant.scalar(), sketch)
}

/// Inserts `scalar` with the same bytes the canonical path hashes.
fn insert_scalar(scalar: &Scalar, sketch: &mut HyperLogLog) -> VortexResult<()> {
    if scalar.is_null() {
        return Ok(());
    }
    match scalar.dtype() {
        DType::Extension(_) => insert_scalar(&scalar.as_extension().to_storage_scalar(), sketch)?,
        DType::Bool(_) => {
            let value = scalar
                .as_bool()
                .value()
                .vortex_expect("non-null boolean scalar has a value");
            sketch.insert(&[if value { TRUE_BYTE } else { FALSE_BYTE }]);
        }
        DType::Primitive(ptype, _) => {
            match_each_native_ptype!(*ptype, |T| { insert_primitive_scalar::<T>(scalar, sketch) })
        }
        DType::Utf8(_) => {
            let value = scalar
                .as_utf8()
                .value()
                .vortex_expect("non-null utf8 scalar has a value");
            sketch.insert(value.as_bytes());
        }
        DType::Binary(_) => {
            let value = scalar
                .as_binary()
                .value()
                .vortex_expect("non-null binary scalar has a value");
            sketch.insert(value.as_slice());
        }
        other => vortex_bail!("approx_distinct does not support dtype {other}"),
    }
    Ok(())
}

fn insert_primitive_scalar<T>(scalar: &Scalar, sketch: &mut HyperLogLog)
where
    T: ToBytes + NativePType,
{
    let value = scalar
        .as_primitive()
        .typed_value::<T>()
        .vortex_expect("non-null primitive scalar has a value");
    sketch.insert(value.to_le_bytes());
}

fn accumulate_bool(
    array: &BoolArray,
    sketch: &mut HyperLogLog,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    ensure_host(array.as_ref())?;
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    let (true_count, valid_count) = match validity.bit_buffer() {
        AllOr::None => return Ok(()),
        AllOr::All => (array.bit_buffer_view().true_count(), array.len()),
        AllOr::Some(valid) => (
            array.to_bit_buffer().bitand(valid).true_count(),
            valid.true_count(),
        ),
    };
    if true_count > 0 {
        sketch.insert(&[TRUE_BYTE]);
    }
    if true_count < valid_count {
        sketch.insert(&[FALSE_BYTE]);
    }
    Ok(())
}

fn accumulate_primitive(
    array: &PrimitiveArray,
    sketch: &mut HyperLogLog,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let validity = array.validity()?;
    if let Validity::Array(bits) = &validity {
        ensure_host(bits)?;
    }
    let validity = validity.execute_mask(array.len(), ctx)?;
    if validity.all_false() {
        return Ok(());
    }
    let values = array.buffer_handle().try_to_host_sync()?;
    match_each_ptype_width!(
        array.ptype(),
        |W| { insert_fixed_width_values::<W>(values, &validity, sketch) },
        _ => { unreachable!("primitive widths are specialized") },
    );
    Ok(())
}

fn insert_fixed_width_values<const W: usize>(
    values: ByteBuffer,
    validity: &Mask,
    sketch: &mut HyperLogLog,
) {
    let records = Buffer::<[u8; W]>::from_byte_buffer_aligned(values, Alignment::new(W));
    // Floats hash their raw bits, so `-0.0` and `0.0` are distinct, matching `NativePType::is_eq`.
    for_each_valid(records.as_slice(), validity, |record| sketch.insert(record));
}

fn accumulate_varbinview(
    array: &VarBinViewArray,
    sketch: &mut HyperLogLog,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    ensure_host(array.as_ref())?;
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    if validity.all_false() {
        return Ok(());
    }
    let resolved = array.resolved_views();
    for_each_valid(resolved.views(), &validity, |view| {
        sketch.insert(resolved.view_bytes(view));
    });
    Ok(())
}

fn for_each_valid<'a, T>(values: &'a [T], validity: &Mask, mut visit: impl FnMut(&'a T)) {
    match validity.slices() {
        AllOr::All => values.iter().for_each(visit),
        AllOr::None => {}
        AllOr::Some(slices) => {
            for &(start, end) in slices {
                values[start..end].iter().for_each(&mut visit);
            }
        }
    }
}

fn accumulate_extension(
    array: &ExtensionArray,
    sketch: &mut HyperLogLog,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    ensure_decodable(array.storage_array())?;
    let storage = array.storage_array().clone().execute::<Canonical>(ctx)?;
    accumulate_canonical(&storage, sketch, ctx)
}
