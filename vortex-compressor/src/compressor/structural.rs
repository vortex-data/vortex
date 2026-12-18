// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compresses the children and validity of structural arrays.
//!
//! A struct owns its nulls. Its fields keep their declared dtypes even when the struct hides
//! some of their values.

use vortex_array::ArrayRef;
use vortex_array::ArraySlots;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::Bool;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::bool::BoolSlots;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::decimal::DecimalSlots;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinarySlots;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::DEFAULT_REBUILD_DENSITY_THRESHOLD;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::primitive::PrimitiveSlots;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::varbinview::VarBinViewSlots;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::ROOT_SCHEME_ID;
use crate::CascadingCompressor;
use crate::scheme::CompressorContext;

/// Evaluates a lazy leaf only where its ancestors expose the stored values.
///
/// A hidden value can fail a cast. Filling its slot with a default preserves the field's dtype
/// and length without evaluating the cast.
fn fill_undefined_leaf(
    field: &ArrayRef,
    defined: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    debug_assert!(!field.dtype().is_nested());
    debug_assert!(!defined.all_true());
    debug_assert_eq!(field.len(), defined.len());

    let mut builder = builder_with_capacity_in(field.dtype(), field.len(), ctx.allocator());

    if let Mask::Values(bits) = defined {
        for &(start, end) in bits.slices() {
            builder.append_defaults(start - builder.len());
            field
                .slice(start..end)?
                .append_to_builder(builder.as_mut(), ctx)?;
        }
    }

    builder.append_defaults(field.len() - builder.len());

    Ok(builder.finish())
}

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
    /// Passes ancestor masks through structs, lists, and maps to their lazy leaves.
    pub(super) fn compress_defined(
        &self,
        array: &ArrayRef,
        rows: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if rows.all_true() || array.is::<Constant>() {
            return self.compress_with_ctx(array, compress_ctx, exec_ctx);
        }

        // A canonical container can still have lazy children. Pass the masks down before
        // constant detection or scheme selection reads those children.
        match array.dtype() {
            DType::Struct(..) => {
                let nested = array.clone().execute::<StructArray>(exec_ctx)?;
                self.compress_struct(&nested, rows, compress_ctx, exec_ctx)
            }
            DType::FixedSizeList(..) => {
                let lists = array.clone().execute::<FixedSizeListArray>(exec_ctx)?;
                self.compress_fsl_dense(&lists, rows, &compress_ctx, exec_ctx)
            }
            DType::List(..) => {
                let views = array.clone().execute::<ListViewArray>(exec_ctx)?;
                self.compress_lists(views, rows, compress_ctx, exec_ctx)
            }
            DType::Map(..) => {
                let map = array.clone().execute::<MapArray>(exec_ctx)?;
                self.compress_map_array(map, rows, compress_ctx, exec_ctx)
            }
            dtype if !dtype.is_nested() && !array.is_canonical() => {
                // Sampling concatenates slices of a leaf. Replacing stored values under null
                // parents with defaults can make a constant leaf look nonconstant.
                if let Some(chunks) = array.as_opt::<Chunked>()
                    && chunks.iter_chunks().all(|chunk| chunk.is_canonical())
                {
                    return self.compress_with_ctx(array, compress_ctx, exec_ctx);
                }

                let visible = rows.present() & rows.defined();
                let leaf = fill_undefined_leaf(array, &visible, exec_ctx)?;

                self.compress_with_ctx(&leaf, compress_ctx, exec_ctx)
            }
            _ => self.compress_with_ctx(array, compress_ctx, exec_ctx),
        }
    }

    /// Compresses each field with its ancestors' nulls but stores only this struct's validity.
    pub(super) fn compress_struct(
        &self,
        array: &StructArray,
        parent: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let defined = parent.struct_fields(array, exec_ctx)?;

        let fields = array
            .iter_unmasked_fields()
            .map(|field| {
                self.compress_defined(field, &defined, compress_ctx.fresh_root(), exec_ctx)
            })
            .collect::<VortexResult<Vec<_>>>()?;

        let validity = self.resolve_validity_with_len(
            array.struct_validity(),
            array.len(),
            &compress_ctx,
            exec_ctx,
        )?;

        Ok(StructArray::try_new_with_dtype(
            fields,
            array.struct_fields().clone(),
            array.len(),
            validity,
        )?
        .into_array())
    }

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

    /// Keeps dense views when permitted so that overlapping lists can share elements.
    pub(super) fn compress_lists(
        &self,
        views: ListViewArray,
        rows: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if !self.allow_list_view
            || views.len() == 1
            || views.is_zero_copy_to_list()
            || views.elements().is_empty()
            || views.upper_bound_density(exec_ctx)? < DEFAULT_REBUILD_DENSITY_THRESHOLD
        {
            let lists = list_from_list_view(views, exec_ctx)?;
            return self.compress_list_array(lists, rows, compress_ctx, exec_ctx);
        }

        Ok(self
            .compress_list_view_array(views, rows, compress_ctx, exec_ctx)?
            .into_array())
    }

    /// Compresses a [`ListArray`] by narrowing offsets and recursively compressing elements.
    fn compress_list_array(
        &self,
        list_array: ListArray,
        rows: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let list_array = list_array.reset_offsets(true, exec_ctx)?;

        let elements = list_array.elements();
        let child_ctx = compress_ctx.fresh_root();
        let compressed_elems = if rows.all_true() && list_array.validity()?.definitely_no_nulls() {
            self.compress_with_ctx(elements, child_ctx, exec_ctx)?
        } else {
            let visible = rows.list_elements(&list_array, exec_ctx)?;
            self.compress_defined(elements, &visible, child_ctx, exec_ctx)?
        };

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
    fn compress_list_view_array(
        &self,
        list_view: ListViewArray,
        rows: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ListViewArray> {
        let elements = list_view.elements();
        let child_ctx = compress_ctx.fresh_root();
        let compressed_elems = if elements.is_canonical() && !elements.dtype().is_nested() {
            self.compress_with_ctx(elements, child_ctx, exec_ctx)?
        } else {
            // Even valid views can leave gaps in the elements array.
            let visible = rows.list_view_elements(&list_view, exec_ctx)?;
            self.compress_defined(elements, &visible, child_ctx, exec_ctx)?
        };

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

        ListViewArray::try_new(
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
        )
    }

    /// Map entries must remain a list view of key-value structs.
    pub(super) fn compress_map_array(
        &self,
        map_array: MapArray,
        rows: &Definedness,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let data_parts = map_array.into_data_parts();
        let entries =
            self.compress_list_view_array(data_parts.entries, rows, compress_ctx, exec_ctx)?;

        Ok(MapArray::try_new(data_parts.map_dtype, entries)?.into_array())
    }

    /// Compress every child slot of the array, then re-build it from them.
    pub(super) fn compress_physical_slots(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let slots = array
            .slots()
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map(|child| self.compress(child, exec_ctx))
                    .transpose()
            })
            .collect::<VortexResult<ArraySlots>>()?;

        // SAFETY: compression rewrites each child slot to an equivalent physical representation,
        // preserving the parent array's logical values and statistics.
        unsafe { array.clone().with_slots(slots) }
    }
}
