// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execution logic for MaskedArray - applies a validity mask to canonical arrays.

use std::sync::Arc;

use vortex_error::VortexResult;

use crate::AnyCanonical;
use crate::ArrayRef;
use crate::ArrayView;
use crate::Canonical;
use crate::IntoArray;
use crate::arrays::BoolArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::ExtensionArray;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListView;
use crate::arrays::ListViewArray;
use crate::arrays::MapArray;
use crate::arrays::Masked;
use crate::arrays::MaskedArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::RunEnd;
use crate::arrays::Slice;
use crate::arrays::StructArray;
use crate::arrays::UnionArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::VariantArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::map::MapArrayExt;
use crate::arrays::map::MapArraySlotsExt;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::arrays::masked::MaskedSlots;
use crate::arrays::runend::RunEndArrayExt;
use crate::arrays::runend::RunEndArraySlotsExt;
use crate::arrays::slice::SliceArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
use crate::arrays::union::UnionArrayExt;
use crate::arrays::union::UnionArraySlotsExt;
use crate::arrays::variant::VariantArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::executor::ExecutionCtx;
use crate::kernel::ExecuteParentKernel;
use crate::matcher::Matcher;
use crate::validity::Validity;

#[derive(Debug)]
pub(super) struct MaskedConstantRuns;

struct EncodedValidity;

impl Matcher for EncodedValidity {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<RunEnd>() || array.is::<AnyCanonical>() || array.is::<Constant>())
            .then_some(array)
    }
}

impl ExecuteParentKernel<Constant> for MaskedConstantRuns {
    type Parent = Masked;

    fn execute_parent(
        &self,
        constant: ArrayView<'_, Constant>,
        parent: ArrayView<'_, Masked>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if child_idx != MaskedSlots::CHILD {
            return Ok(None);
        }
        let Some(validity) = parent.validity_child() else {
            return Ok(None);
        };
        let mut inner = validity;
        while let Some(slice) = inner.as_opt::<Slice>() {
            inner = slice.child();
        }
        if !inner.is::<RunEnd>() {
            return Ok(None);
        }
        let validity = validity.clone().execute_until::<EncodedValidity>(ctx)?;
        let Some(runs) = validity.as_opt::<RunEnd>() else {
            return Ok(None);
        };
        let values = ConstantArray::new(constant.scalar().clone(), runs.values().len())
            .into_array()
            .mask(runs.values().clone())?;
        // SAFETY: Ends, offset, length and physical value count are preserved from the validity runs.
        Ok(Some(
            unsafe {
                RunEnd::new_unchecked(runs.ends().clone(), values, runs.offset(), parent.len())
            }
            .into_array(),
        ))
    }
}

/// TODO: replace usage of compute fn.
/// Apply a validity mask to a canonical array, ANDing with existing validity.
///
/// This is the core operation for MaskedArray execution - it intersects the child's
/// validity with the provided mask, marking additional positions as invalid.
pub fn mask_validity_canonical(
    canonical: Canonical,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Canonical> {
    Ok(match canonical {
        n @ Canonical::Null(_) => n,
        Canonical::Bool(a) => Canonical::Bool(mask_validity_bool(a, validity)?),
        Canonical::Primitive(a) => Canonical::Primitive(mask_validity_primitive(a, validity)?),
        Canonical::Decimal(a) => Canonical::Decimal(mask_validity_decimal(a, validity)?),
        Canonical::VarBinView(a) => Canonical::VarBinView(mask_validity_varbinview(a, validity)?),
        Canonical::FixedSizeBinary(a) => {
            Canonical::FixedSizeBinary(mask_validity_fixed_size_binary(a, validity)?)
        }
        Canonical::List(a) => Canonical::List(mask_validity_listview(a, validity)?),
        Canonical::Map(a) => Canonical::Map(mask_validity_map(a, validity)?),
        Canonical::FixedSizeList(a) => {
            Canonical::FixedSizeList(mask_validity_fixed_size_list(a, validity)?)
        }
        Canonical::Struct(a) => Canonical::Struct(mask_validity_struct(a, validity)?),
        Canonical::Union(a) => Canonical::Union(mask_validity_union(a, validity)?),
        Canonical::Extension(a) => Canonical::Extension(mask_validity_extension(a, validity, ctx)?),
        Canonical::Variant(a) => Canonical::Variant(mask_validity_variant(a, validity, ctx)?),
    })
}

fn mask_validity_bool(array: BoolArray, mask: Validity) -> VortexResult<BoolArray> {
    let new_validity = Validity::and(array.validity()?, mask)?;
    Ok(BoolArray::new(array.to_bit_buffer(), new_validity))
}

fn mask_validity_primitive(
    array: PrimitiveArray,
    validity: Validity,
) -> VortexResult<PrimitiveArray> {
    let ptype = array.ptype();
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe {
        PrimitiveArray::new_unchecked_from_handle(
            array.buffer_handle().clone(),
            ptype,
            new_validity,
        )
    })
}

fn mask_validity_decimal(array: DecimalArray, validity: Validity) -> VortexResult<DecimalArray> {
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe {
        DecimalArray::new_unchecked_handle(
            array.buffer_handle().clone(),
            array.values_type(),
            array.decimal_dtype(),
            new_validity,
        )
    })
}

fn mask_validity_fixed_size_binary(
    array: FixedSizeBinaryArray,
    validity: Validity,
) -> VortexResult<FixedSizeBinaryArray> {
    let new_validity = Validity::and(array.validity()?, validity)?;
    FixedSizeBinaryArray::try_new_handle(
        array.buffer_handle().clone(),
        array.byte_width(),
        new_validity,
        array.len(),
    )
}

/// Mask validity for VarBinViewArray.
fn mask_validity_varbinview(
    array: VarBinViewArray,
    validity: Validity,
) -> VortexResult<VarBinViewArray> {
    let dtype = array.dtype().as_nullable();
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe {
        VarBinViewArray::new_handle_unchecked(
            array.views_handle().clone(),
            Arc::clone(array.data_buffers()),
            dtype,
            new_validity,
        )
    })
}

fn mask_validity_listview(array: ListViewArray, validity: Validity) -> VortexResult<ListViewArray> {
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    let is_zctl = array.is_zero_copy_to_list();
    Ok(unsafe {
        ListViewArray::new_unchecked(
            array.elements().clone(),
            array.offsets().clone(),
            array.sizes().clone(),
            new_validity,
        )
        .with_zero_copy_to_list(is_zctl)
    })
}

fn mask_validity_map(array: MapArray, validity: Validity) -> VortexResult<MapArray> {
    let entries = mask_validity_listview(array.entries().as_::<ListView>().into_owned(), validity)?;
    MapArray::try_new(array.map_dtype().clone(), entries)
}

fn mask_validity_fixed_size_list(
    array: FixedSizeListArray,
    validity: Validity,
) -> VortexResult<FixedSizeListArray> {
    let len = array.len();
    let list_size = array.list_size();
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe {
        FixedSizeListArray::new_unchecked(array.elements().clone(), list_size, new_validity, len)
    })
}

fn mask_validity_struct(array: StructArray, validity: Validity) -> VortexResult<StructArray> {
    let len = array.len();
    let new_validity = Validity::and(array.validity()?, validity)?;
    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe {
        StructArray::new_unchecked(
            array.iter_unmasked_fields().cloned(),
            array.struct_fields().clone(),
            len,
            new_validity,
        )
    })
}

fn mask_validity_union(array: UnionArray, validity: Validity) -> VortexResult<UnionArray> {
    let type_ids = array
        .type_ids()
        .clone()
        .mask(validity.to_array(array.len()))?;
    let variants = array.variants().clone();

    // SAFETY: We're only changing validity, not the data structure.
    Ok(unsafe { UnionArray::new_unchecked(type_ids, variants, array.iter_children().cloned()) })
}

fn mask_validity_extension(
    array: ExtensionArray,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ExtensionArray> {
    // For extension arrays, we need to mask the underlying storage.
    let storage = array.storage_array().clone().execute::<Canonical>(ctx)?;
    let masked_storage = mask_validity_canonical(storage, validity, ctx)?;
    let masked_storage = masked_storage.into_array();
    Ok(ExtensionArray::new(
        array
            .ext_dtype()
            .with_nullability(masked_storage.dtype().nullability()),
        masked_storage,
    ))
}

fn mask_validity_variant(
    array: VariantArray,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<VariantArray> {
    let core_storage = array.core_storage().clone();
    let len = core_storage.len();
    let core_validity = core_storage.validity()?;
    let shredded_validity = validity.clone();

    let masked_core_storage = match core_validity {
        Validity::NonNullable | Validity::AllValid => {
            // Core storage has no nulls, so wrap it in MaskedArray to apply the mask.
            MaskedArray::try_new(core_storage, validity, ctx)?.into_array()
        }
        Validity::AllInvalid => {
            // Already all-null, ANDing with any mask is still all-null.
            core_storage
        }
        Validity::Array(_) => {
            // Core storage already has nulls, but its physical validity layout depends on the
            // actual encoding. Use the mask operation instead of rewriting a presumed slot.
            core_storage.mask(validity.to_array(len))?
        }
    };
    let masked_shredded = if let Some(shredded) = array.shredded() {
        let canonical = shredded.clone().execute::<Canonical>(ctx)?;
        Some(mask_validity_canonical(canonical, shredded_validity, ctx)?.into_array())
    } else {
        None
    };

    VariantArray::try_new(masked_core_storage, masked_shredded)
}
