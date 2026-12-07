// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Recursive compression of structural arrays: lists, list views, and physical slots.

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::arrays::Bool;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListView;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::bool::BoolSlots;
use vortex_array::arrays::decimal::DecimalSlots;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinarySlots;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::primitive::PrimitiveSlots;
use vortex_array::arrays::varbinview::VarBinViewSlots;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::session::ArraySessionExt;
use vortex_array::stats::StatsSet;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::ROOT_SCHEME_ID;
use crate::CascadingCompressor;
use crate::scheme::CompressorContext;

/// Child indices for the compressor's list/listview compression.
pub(super) mod root_list_children {
    /// List/ListView offsets child.
    pub const OFFSETS: usize = 1;
    /// ListView sizes child.
    pub const SIZES: usize = 2;
}

/// The slot holding the validity of a bool, primitive, decimal or `VarBinView` leaf, or `None`
/// for any other array.
pub(crate) fn leaf_validity_slot(array: &ArrayRef) -> Option<usize> {
    if array.is::<Bool>() {
        Some(BoolSlots::VALIDITY_CHILD)
    } else if array.is::<Primitive>() {
        Some(PrimitiveSlots::VALIDITY_CHILD)
    } else if array.is::<Decimal>() {
        Some(DecimalSlots::VALIDITY_CHILD)
    } else if array.is::<VarBinView>() {
        Some(VarBinViewSlots::VALIDITY_CHILD)
    } else {
        None
    }
}

impl CascadingCompressor {
    /// Compresses a validity bitmap with the enabled boolean schemes, returning `None` when the
    /// result's buffers are no smaller than the bitmap's. The comparison is of buffer bytes, so it
    /// does not count the metadata a compressed bitmap adds when serialized.
    pub(super) fn compress_bitmap(
        &self,
        bitmap: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let compressed = self.compress(bitmap, exec_ctx)?;
        let must_replace = !self.allow_constant && bitmap.is::<Constant>();
        Ok((must_replace || compressed.nbytes() < bitmap.nbytes()).then_some(compressed))
    }

    /// Compresses an array-backed validity with the enabled boolean schemes, keeping the bitmap
    /// when it does not get smaller.
    ///
    /// A scheme that implements only the deprecated [`Scheme::compress`] and stores a validity it
    /// builds itself calls this before storing it. The compressor's [`ChildPolicy`] is asked about
    /// it with a root context.
    ///
    /// [`Scheme::compress`]: crate::scheme::Scheme::compress
    /// [`ChildPolicy`]: crate::scheme::ChildPolicy
    ///
    /// # Errors
    ///
    /// Returns an error if compression of the validity array fails.
    #[deprecated(
        note = "implement `Scheme::encode` and register the validity with `Encoded::with_validity`"
    )]
    pub fn compress_validity(
        &self,
        validity: Validity,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Validity> {
        self.resolve_validity(validity, &CompressorContext::new(), exec_ctx)
    }

    /// Returns `array` with its validity compressed, if it is a bool, primitive, decimal or
    /// string leaf with a validity bitmap; any other array is returned as it is.
    ///
    /// A scheme that implements only the deprecated [`Scheme::compress`] and stores its input's
    /// validity calls this on its input before encoding it, so that the encoding stores the
    /// compressed bitmap. The compressor's [`ChildPolicy`] is asked about it with a root context.
    ///
    /// [`Scheme::compress`]: crate::scheme::Scheme::compress
    /// [`ChildPolicy`]: crate::scheme::ChildPolicy
    ///
    /// # Errors
    ///
    /// Returns an error if compression of the validity array fails.
    #[deprecated(
        note = "implement `Scheme::encode` and build the encoding with `Encoded::of_leaf`"
    )]
    pub fn with_compressed_validity(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if !array.is_canonical() {
            return Ok(array.clone());
        }
        let canonical = array.clone().execute::<Canonical>(exec_ctx)?;
        Ok(self
            .compress_leaf_validity(canonical, None, &CompressorContext::new(), exec_ctx)?
            .into_array())
    }

    /// Compresses the validity bitmap of a bool, primitive, decimal, string, or fixed-size binary
    /// leaf in place.
    ///
    /// The compressor calls this for leaves that no scheme encoded, since no scheme registered
    /// their validity. The leaf is unchanged when the bitmap does not get smaller. A known
    /// `null_count` of zero skips compressing the bitmap, which is then all `true`.
    ///
    /// # Errors
    ///
    /// Returns an error if compression of the validity array fails.
    pub(super) fn compress_leaf_validity(
        &self,
        canonical: Canonical,
        null_count: Option<u32>,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Canonical> {
        let (slot, array): (usize, &ArrayRef) = match &canonical {
            Canonical::Bool(array) => (BoolSlots::VALIDITY_CHILD, array.as_ref()),
            Canonical::Primitive(array) => (PrimitiveSlots::VALIDITY_CHILD, array.as_ref()),
            Canonical::Decimal(array) => (DecimalSlots::VALIDITY_CHILD, array.as_ref()),
            Canonical::VarBinView(array) => (VarBinViewSlots::VALIDITY_CHILD, array.as_ref()),
            Canonical::FixedSizeBinary(array) => {
                (FixedSizeBinarySlots::VALIDITY_CHILD, array.as_ref())
            }
            _ => return Ok(canonical),
        };
        let Some(validity) = &array.slots()[slot] else {
            return Ok(canonical);
        };
        let compressed = match null_count {
            // The leaf's statistics already show every row is valid: the bitmap is a constant.
            Some(0) if self.allow_constant => {
                self.resolve_all_valid_bitmap(validity.clone(), compress_ctx)
            }
            _ => self.resolve_bitmap(validity.clone(), compress_ctx, exec_ctx)?,
        };
        if ArrayRef::ptr_eq(&compressed, validity) {
            return Ok(canonical);
        }
        let mut slots: ArraySlots = array.slots().iter().cloned().collect();
        slots[slot] = Some(compressed);
        // SAFETY: the validity slot is replaced with an equivalent non-nullable boolean array
        // of the same length. The leaf's values, dtype, and other slots are unchanged.
        unsafe { array.clone().with_slots(slots) }?.execute::<Canonical>(exec_ctx)
    }

    /// Compresses a [`ListArray`] by narrowing offsets and recursively compressing elements.
    pub(super) fn compress_list_array(
        &self,
        list_array: ListArray,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let list_array = list_array.reset_offsets(true, exec_ctx)?;

        let compressed_elems =
            self.compress_with_ctx(list_array.elements(), compress_ctx.fresh_root(), exec_ctx)?;

        // Start from a fresh root context (preserving sampling mode) so root exclusion rules
        // apply at index 0 and nested lists do not exhaust an ancestor's cascade budget.
        let offset_ctx = compress_ctx
            .fresh_root()
            .descend_with_scheme(ROOT_SCHEME_ID, root_list_children::OFFSETS);
        let list_offsets_primitive = list_array
            .offsets()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let compressed_offsets = self.compress_canonical(
            Canonical::Primitive(list_offsets_primitive),
            offset_ctx,
            exec_ctx,
        )?;

        Ok(ListArray::try_new(
            compressed_elems,
            compressed_offsets,
            self.resolve_validity_with_len(
                list_array.validity()?,
                list_array.len(),
                &compress_ctx,
                exec_ctx,
            )?,
            exec_ctx,
        )?
        .into_array())
    }

    /// Compresses a [`ListViewArray`] by narrowing offsets/sizes and recursively compressing
    /// elements.
    pub(super) fn compress_list_view_array(
        &self,
        list_view: ListViewArray,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compressed_elems =
            self.compress_with_ctx(list_view.elements(), compress_ctx.fresh_root(), exec_ctx)?;

        // Start from a fresh root context (preserving sampling mode) so root exclusion rules
        // apply at index 0 and nested lists do not exhaust an ancestor's cascade budget.
        let offset_ctx = compress_ctx
            .fresh_root()
            .descend_with_scheme(ROOT_SCHEME_ID, root_list_children::OFFSETS);
        let list_view_offsets_primitive = list_view
            .offsets()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let compressed_offsets = self.compress_canonical(
            Canonical::Primitive(list_view_offsets_primitive),
            offset_ctx,
            exec_ctx,
        )?;

        let sizes_ctx = compress_ctx
            .fresh_root()
            .descend_with_scheme(ROOT_SCHEME_ID, root_list_children::SIZES);
        let list_view_sizes_primitive = list_view
            .sizes()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let compressed_sizes = self.compress_canonical(
            Canonical::Primitive(list_view_sizes_primitive),
            sizes_ctx,
            exec_ctx,
        )?;

        Ok(ListViewArray::try_new(
            compressed_elems,
            compressed_offsets,
            compressed_sizes,
            self.resolve_validity_with_len(
                list_view.validity()?,
                list_view.len(),
                &compress_ctx,
                exec_ctx,
            )?,
            exec_ctx,
        )?
        .into_array())
    }

    /// Compresses a [`MapArray`] by recursively compressing its entries [`ListViewArray`].
    pub(super) fn compress_map_array(
        &self,
        map_array: MapArray,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let data_parts = map_array.into_data_parts();
        let entries = self.compress_list_view_array(data_parts.entries, compress_ctx, exec_ctx)?;
        let entries = entries
            .as_opt::<ListView>()
            .ok_or_else(|| vortex_err!("Compressed map entries became {}", entries.encoding_id()))?
            .into_owned();

        Ok(MapArray::try_new(data_parts.map_dtype, entries)?.into_array())
    }

    /// Compress every child slot of the array, then re-build it from them.
    pub(super) fn compress_physical_slots(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let slots = compressed_slots(array, |child| self.compress(child, exec_ctx))?;
        // SAFETY: Compression preserves the values in each slot and the parent statistics.
        unsafe { array.clone().with_slots(slots) }
    }
}

/// Prepare the child arrays of one nested row for a constant run.
/// With a compressor, keep small encodings that the context permits and compress the other leaves.
/// Without a compressor, use the canonical form of each leaf.
/// The result can share buffers with the input. The writer must make sure that it permits the IDs
/// that the serializers select.
///
/// # Errors
///
/// This function returns an error if the input has a different number of rows or a nonnested type.
/// It also returns an error if array execution or compression fails.
pub fn compress_constant_row(
    row: &ArrayRef,
    compressor: Option<&CascadingCompressor>,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        row.len() == 1 && row.dtype().is_nested(),
        "Constant row compression requires one nested row."
    );
    compress_row_node(row, compressor, ctx, array_ctx)
}

/// Compress the leaves of this array, or use their canonical form if there is no compressor.
fn compress_row_node(
    array: &ArrayRef,
    compressor: Option<&CascadingCompressor>,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<ArrayRef> {
    let array = array.optimize_ctx(ctx)?;
    if array.dtype().is_nested() {
        // Keep only the list elements that the rows reference before compression of the children.
        let parent = array.execute::<Canonical>(ctx)?.compact(ctx)?.into_array();
        let slots = compressed_slots(&parent, |child| {
            compress_row_node(child, compressor, ctx, array_ctx)
        })?;
        // SAFETY: Compression preserves the values in each slot.
        let parent = unsafe { parent.with_slots(slots)? };
        // A cached minimum or maximum can contain a copy of the entire row.
        parent
            .statistics()
            .with_mut_typed_stats_set(|stats| *stats.values = StatsSet::default());
        return Ok(parent);
    }
    match compressor {
        Some(_) if keep_encoded_leaf(&array, ctx, array_ctx) => Ok(array),
        Some(compressor) => compressor.compress(&array, ctx),
        None => Ok(array
            .execute::<RecursiveCanonical>(ctx)?
            .0
            .compact(ctx)?
            .into_array()),
    }
}

/// Return true if the writer can keep the compressed leaf without an increase in buffer length.
fn keep_encoded_leaf(array: &ArrayRef, ctx: &ExecutionCtx, array_ctx: &ArrayContext) -> bool {
    if array.is_canonical() || !array_ctx.permits(&array.encoding_id()) {
        return false;
    }
    if array.as_constant().is_some() {
        return true;
    }
    let Some(dense_bytes) = array
        .dtype()
        .element_size()
        .and_then(|width| width.checked_mul(array.len()))
    else {
        return false;
    };
    let arrays = ctx.session().arrays();
    array.depth_first_traversal().all(|node| {
        array_ctx.permits(&node.encoding_id())
            && arrays.has_serializer(&node.encoding_id())
            && node
                .as_constant()
                .is_none_or(|value| !value.dtype().is_nested())
    }) && array.nbytes() < dense_bytes as u64
}

/// Compress each child in its original slot. Keep each empty slot.
fn compressed_slots(
    array: &ArrayRef,
    mut compress: impl FnMut(&ArrayRef) -> VortexResult<ArrayRef>,
) -> VortexResult<ArraySlots> {
    array
        .slots()
        .iter()
        .map(|slot| slot.as_ref().map(&mut compress).transpose())
        .collect()
}
