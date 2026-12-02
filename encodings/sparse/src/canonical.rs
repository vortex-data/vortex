// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use itertools::Itertools;
use num_traits::AsPrimitive;
use num_traits::NumCast;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListView;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::varbinview::build_views::BinaryView;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::FixedSizeListBuilder;
use vortex_array::builders::ListViewBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::IntegerPType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::OffsetBuilderPType;
use vortex_array::dtype::StructFields;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::match_smallest_list_offset_type;
use vortex_array::patches::Patches;
use vortex_array::scalar::ListScalar;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::StructScalar;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::BufferString;
use vortex_buffer::ByteBuffer;
use vortex_buffer::buffer_mut;
use vortex_compute::lane_kernels::collect_sparse_bits;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::ConstantArray;
use crate::Sparse;
use crate::SparseExt;
use crate::SparseParts;

mod lists;

/// The pieces every string decode of a sparse array starts from: the offset-resolved patch
/// indices and canonical patch values, plus the fill value's bytes (`None` for a null fill).
struct SparseStringParts {
    len: usize,
    patches: Patches,
    indices: PrimitiveArray,
    values: VarBinViewArray,
    fill: Option<ByteBuffer>,
}

impl SparseStringParts {
    fn new(array: ArrayView<'_, Sparse>, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let patches = array.resolved_patches()?;
        let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let values = patches
            .values()
            .clone()
            .execute::<Canonical>(ctx)?
            .into_varbinview();
        let fill_scalar = array.data().fill_scalar();
        let fill = match array.dtype() {
            DType::Utf8(_) => fill_scalar
                .as_utf8()
                .value()
                .cloned()
                .map(BufferString::into_inner),
            DType::Binary(_) => fill_scalar.as_binary().value().cloned(),
            dtype => {
                vortex_bail!("Sparse string decode of non-string dtype {dtype}")
            }
        };
        Ok(Self {
            len: array.len(),
            patches,
            indices,
            values,
            fill,
        })
    }
}

/// Scatters the patch views over the fill value straight into `builder`.
///
/// The canonical route materializes the same scattered views buffer, wraps it in an array, and
/// then `append_varbinview_array` walks all `len` views a second time to rebase their buffer
/// indices onto the builder's. Scattering into the builder instead adopts the patch buffers once
/// and costs one bulk view fill plus one view write per patch, with no byte copy.
pub(super) fn append_sparse_to_varbinview(
    array: ArrayView<'_, Sparse>,
    builder: &mut VarBinViewBuilder,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let parts = SparseStringParts::new(array, ctx)?;
    let validity = sparse_validity(
        &parts.patches,
        array.data().fill_scalar(),
        array.dtype().nullability(),
        parts.len,
        ctx,
    )?
    .execute_mask(parts.len, ctx)?;

    let mut buffers = parts
        .values
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().clone())
        .collect::<Vec<_>>();
    // A fill value short enough to inline lives in its view; only a longer one needs its bytes
    // adopted as a (tiny) data buffer.
    let fill_view = match &parts.fill {
        Some(bytes) if bytes.len() > BinaryView::MAX_INLINED_SIZE => {
            buffers.push(bytes.clone());
            BinaryView::make_view(
                bytes.as_slice(),
                u32::try_from(buffers.len() - 1).vortex_expect("too many buffers"),
                0,
            )
        }
        Some(bytes) => BinaryView::make_view(bytes.as_slice(), 0, 0),
        None => BinaryView::make_view(&[], 0, 0),
    };

    let views = parts.values.views();
    match_each_integer_ptype!(parts.indices.ptype(), |I| {
        let indices = parts.indices.as_slice::<I>();
        builder.append_views_scattered(
            buffers,
            parts.len,
            fill_view,
            indices
                .iter()
                .zip(views.iter())
                .map(|(row, view)| (AsPrimitive::<usize>::as_(*row), *view)),
            &validity,
        );
    });
    Ok(())
}

/// Walks the rows in order, appending fill runs between the patches, straight into `builder`.
///
/// The canonical route materializes the scattered views array first; the fill-value copies per
/// row are inherent to the offsets layout either way, so appending directly just skips that
/// intermediate.
pub(super) fn append_sparse_to_varbin<O: OffsetBuilderPType>(
    array: ArrayView<'_, Sparse>,
    builder: &mut VarBinBuilder<O>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let parts = SparseStringParts::new(array, ctx)?;
    let patch_validity = parts
        .values
        .validity()?
        .execute_mask(parts.values.len(), ctx)?;

    let views = parts.values.views();
    let buffers = parts
        .values
        .data_buffers()
        .iter()
        .map(|buffer| buffer.as_host().as_slice())
        .collect::<Vec<_>>();

    match_each_integer_ptype!(parts.indices.ptype(), |I| {
        append_patch_walk_to_varbin(
            builder,
            parts.indices.as_slice::<I>(),
            parts.len,
            views,
            &buffers,
            &patch_validity,
            parts.fill.as_ref(),
        )
    })
}

/// The typed patch walk behind [`append_sparse_to_varbin`].
fn append_patch_walk_to_varbin<O: OffsetBuilderPType, I: NativePType + AsPrimitive<usize>>(
    builder: &mut VarBinBuilder<O>,
    indices: &[I],
    len: usize,
    views: &[BinaryView],
    buffers: &[&[u8]],
    patch_validity: &Mask,
    fill: Option<&ByteBuffer>,
) -> VortexResult<()>
where
    usize: AsPrimitive<O>,
{
    let fill_run = |builder: &mut VarBinBuilder<O>, n: usize| -> VortexResult<()> {
        match fill {
            Some(bytes) => builder.append_n_values(bytes, n),
            None => {
                builder.push_nulls(n);
                Ok(())
            }
        }
    };

    let mut previous = 0usize;
    for (patch, row) in indices.iter().enumerate() {
        let row = AsPrimitive::<usize>::as_(*row);
        vortex_ensure!(
            previous <= row && row < len,
            "Sparse patch indices must be ascending within the array length {len}"
        );
        fill_run(builder, row - previous)?;
        if patch_validity.value(patch) {
            builder.append_value(views[patch].bytes(buffers));
        } else {
            builder.push_null();
        }
        previous = row + 1;
    }
    fill_run(builder, len - previous)
}

fn sparse_validity(
    patches: &Patches,
    fill_value: &Scalar,
    nullability: Nullability,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Validity> {
    if nullability == Nullability::NonNullable {
        return Ok(Validity::NonNullable);
    }

    let fill_validity = if fill_value.is_valid() {
        Validity::AllValid
    } else {
        Validity::AllInvalid
    };
    let patch_validity = patches.values().validity()?.into_nullable();

    fill_validity.patch(
        len,
        patches.offset(),
        patches.indices(),
        &patch_validity,
        ctx,
    )
}

pub(super) fn execute_sparse(parts: SparseParts, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let SparseParts {
        patches,
        fill_value,
        dtype,
        len,
    } = parts;

    if patches.num_patches() == 0 {
        return Ok(ConstantArray::new(fill_value, len).into_array());
    }

    // The primitive decoder subtracts the logical offset as it writes. Other decoders receive slice-relative indices.
    Ok(match &dtype {
        DType::Null => {
            assert!(fill_value.is_null());
            NullArray::new(len).into_array()
        }
        DType::Bool(..) => execute_sparse_bools(&patches, &fill_value, ctx)?,
        DType::Primitive(ptype, ..) => {
            match_each_native_ptype!(ptype, |P| {
                execute_sparse_primitives::<P>(&patches, &fill_value, ctx)?
            })
        }
        DType::Decimal(..) | DType::FixedSizeBinary(..) => {
            // TODO(connor): Reuse PatchedArray for sparse decoding once it supports Decimal
            // and FixedSizeBinary.
            ConstantArray::new(fill_value, len)
                .into_array()
                .execute::<Canonical>(ctx)?
                .patch_fixed_width(&patches, ctx)?
                .into_array()
        }
        dtype @ DType::Utf8(..) => {
            let fill = fill_value.as_utf8().value().cloned();
            let fill = fill.map(BufferString::into_inner);
            execute_varbin(&patches, &fill_value, dtype.clone(), fill, len, ctx)?
        }
        dtype @ DType::Binary(..) => {
            let fill = fill_value.as_binary().value().cloned();
            execute_varbin(&patches, &fill_value, dtype.clone(), fill, len, ctx)?
        }
        DType::List(values_dtype, nullability) => execute_sparse_lists(
            &patches,
            &fill_value,
            Arc::clone(values_dtype),
            len,
            *nullability,
            ctx,
        )?,
        DType::FixedSizeList(.., nullability) => {
            execute_sparse_fixed_size_list(&patches, &fill_value, len, *nullability, ctx)?
        }
        DType::Map(..) => {
            vortex_bail!("Sparse canonicalization does not support Map arrays yet")
        }
        DType::Struct(struct_fields, ..) => execute_sparse_struct(
            struct_fields,
            fill_value.as_struct(),
            dtype.nullability(),
            &patches,
            len,
            ctx,
        )?,
        DType::Union(..) => vortex_bail!("TODO(connor)[Union]: unimplemented"),
        DType::Variant(_) => {
            vortex_bail!("Sparse canonicalization does not support Variant")
        }
        DType::Extension(..) => execute_sparse_extension(patches, &fill_value, len, ctx)?,
    })
}

/// Executes a sparse extension array into an extension array over flat, canonical storage.
///
/// The patch values and fill scalar are unwrapped to their storage, the storage is executed as a
/// sparse array of the storage dtype, and the extension dtype is restored around the result.
fn execute_sparse_extension(
    patches: Patches,
    fill_value: &Scalar,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let fill = fill_value.as_extension();
    let ext_dtype = fill.ext_dtype().clone();
    let storage_fill = fill.to_storage_scalar();
    // The storage sparse decoders expect canonical patch values, but a canonical extension array
    // may still hold non-canonical storage.
    let patches = patches.map_values(|values| {
        Ok(values
            .execute::<ExtensionArray>(ctx)?
            .storage_array()
            .clone()
            .execute::<Canonical>(ctx)?
            .into_array())
    })?;
    let storage = execute_sparse(
        SparseParts {
            patches,
            dtype: storage_fill.dtype().clone(),
            fill_value: storage_fill,
            len,
        },
        ctx,
    )?;
    Ok(ExtensionArray::try_new(ext_dtype, storage)?.into_array())
}

fn execute_sparse_lists(
    resolved: &Patches,
    fill_value: &Scalar,
    values_dtype: Arc<DType>,
    len: usize,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // Patch indices are non-negative; reinterpret to unsigned so this dispatches over 4 widths
    // instead of 8. `O` is already unsigned (from `match_smallest_list_offset_type`).
    let indices = resolved.indices().as_::<Primitive>().into_owned();
    let indices = indices.reinterpret_cast(indices.ptype().to_unsigned());
    let fill_list = fill_value.as_list();

    let values = resolved.values().clone().downcast::<ListView>();

    // Keep the builder for at most one valid list: there is no repeated element gather to
    // avoid, and constructing run-end offsets would add setup work.
    let patch_validity = values.listview_validity().execute_mask(values.len(), ctx)?;
    let use_shared_elements = patch_validity.true_count() > 1;

    // Null lists also have no elements, so null and empty fills take the same path. Its output
    // shares the patch elements, so drop the ones only null lists hold: exports and element-wise
    // functions would otherwise read elements that no valid row shows.
    if fill_list.is_empty() && use_shared_elements {
        let values = values.rebuild(ListViewRebuildMode::MakeExactWithEmptyNulls, ctx)?;
        return lists::empty_fill(resolved, values, fill_value, len, nullability, ctx);
    }

    // Trim the patch elements to those the views reference, so the element count below is what
    // the builder will hold rather than an over-estimate.
    let values = values.rebuild(ListViewRebuildMode::MakeExact, ctx)?;

    // Each gap between patches is appended as one constant array, whose canonical form points
    // every view at a single copy of the fill value, so a gap costs the fill value's elements once
    // however many rows it covers. Bound the number of gaps: there is at most one on either side of
    // each patch, and each one covers at least one row.
    let n_filled = len - resolved.num_patches();
    let n_fill_runs = (resolved.num_patches() + 1).min(n_filled);
    let total_canonical_values = values.elements().len() + fill_list.len() * n_fill_runs;

    Ok(match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
        match_smallest_list_offset_type!(total_canonical_values, |O| {
            execute_sparse_lists_inner::<I, O>(
                indices.as_slice(),
                values,
                &patch_validity,
                fill_value,
                values_dtype,
                len,
                nullability,
                ctx,
            )
        })
    }))
}

#[expect(clippy::too_many_arguments)]
fn execute_sparse_lists_inner<I: IntegerPType, O: OffsetBuilderPType>(
    patch_indices: &[I],
    patch_values: ListViewArray,
    patch_validity: &Mask,
    fill_value: &Scalar,
    values_dtype: Arc<DType>,
    len: usize,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    // Create the builder with appropriate types. It is easy to just use the same type for both
    // `offsets` and `sizes` since we have no other constraints.
    let mut builder =
        ListViewBuilder::<O, O>::with_capacity_in(values_dtype, nullability, len, ctx.allocator());
    // The fill's elements become an array once, up front. Every gap then appends that same array,
    // so the fill's elements are stored once for the whole result however many gaps reference them.
    let fill_elements = list_scalar_elements_array(fill_value.as_list(), ctx.allocator());

    let mut next_index = 0;

    for ((patch_idx, sparse_idx), patch_valid) in
        patch_indices.iter().enumerate().zip(patch_validity.iter())
    {
        let sparse_idx = sparse_idx
            .to_usize()
            .vortex_expect("patch index must fit in usize");

        append_list_fill(
            &mut builder,
            fill_elements.as_ref(),
            sparse_idx - next_index,
            ctx,
        );

        // Take each patch's elements rather than slicing the patch array itself: slicing a
        // `ListView` slices its offsets, its sizes and its elements, and every one of those slices
        // pays an optimizer pass, where this pays one for the elements alone.
        if patch_valid {
            let patch_list = patch_values
                .list_elements_at(patch_idx, ctx)
                .vortex_expect("list_elements_at");
            builder
                .append_array_as_list(&patch_list, ctx)
                .vortex_expect("Failed to append sparse value");
        } else {
            builder.append_null();
        }

        next_index = sparse_idx + 1;
    }

    append_list_fill(&mut builder, fill_elements.as_ref(), len - next_index, ctx);

    builder.finish()
}

/// Materializes a list scalar's elements into an array, or `None` if the scalar is null.
fn list_scalar_elements_array(
    list: ListScalar,
    allocator: &vortex_buffer::BufferAllocatorRef,
) -> Option<ArrayRef> {
    list.elements().map(|elements| {
        let mut builder = builder_with_capacity_in(list.element_dtype(), elements.len(), allocator);
        for element in elements {
            builder
                .append_scalar(&element)
                .vortex_expect("list element scalar was invalid");
        }
        builder.finish()
    })
}

/// Appends the run of `count` fill lists that covers the gap before the next patch.
///
/// The whole run goes in as one append that points `count` views at a single copy of
/// `fill_elements`, so a gap costs nothing per row it covers.
fn append_list_fill<O: OffsetBuilderPType, S: OffsetBuilderPType>(
    builder: &mut ListViewBuilder<O, S>,
    fill_elements: Option<&ArrayRef>,
    count: usize,
    ctx: &mut ExecutionCtx,
) {
    if count == 0 {
        return;
    }

    match fill_elements {
        Some(fill_elements) => builder
            .append_array_as_repeated_list(fill_elements, count, ctx)
            .vortex_expect("Failed to append sparse fill value"),
        // A null fill has no elements to share, and the builder can record the nulls without
        // going through an array at all.
        None => builder.append_nulls(count),
    }
}

/// Canonicalize a sparse [`FixedSizeListArray`] by expanding it into a dense representation.
fn execute_sparse_fixed_size_list(
    resolved: &Patches,
    fill_value: &Scalar,
    len: usize,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let indices = resolved.indices().as_::<Primitive>().into_owned();
    let values = resolved.values().as_::<FixedSizeList>().into_owned();

    Ok(match_each_integer_ptype!(indices.ptype(), |I| {
        execute_sparse_fixed_size_list_inner::<I>(
            indices.as_slice(),
            values,
            fill_value,
            len,
            nullability,
            ctx,
        )
        .into_array()
    }))
}

/// Build a canonical [`FixedSizeListArray`] from sparse patches by interleaving patch values with
/// fill values.
///
/// This algorithm walks through the sparse indices sequentially, filling gaps with the fill value's
/// elements (or defaults if null). Since all lists have the same size, we can directly append
/// elements without tracking offsets.
fn execute_sparse_fixed_size_list_inner<I: IntegerPType>(
    patch_indices: &[I],
    values: FixedSizeListArray,
    fill_value: &Scalar,
    array_len: usize,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> FixedSizeListArray {
    let list_size = values.list_size();
    let element_dtype = values
        .dtype()
        .as_fixed_size_list_element_opt()
        .vortex_expect("sparse fixed-size-list values must have fixed-size-list dtype");
    let mut builder = FixedSizeListBuilder::with_capacity_in(
        Arc::clone(element_dtype),
        list_size,
        nullability,
        array_len,
        ctx.allocator(),
    );
    // The fill's elements become an array once, up front, so that a gap does not rebuild them.
    // They are tiled per row rather than shared - a fixed-size list holds its elements back to
    // back - unless they are all the same scalar, in which case the tile stays constant-encoded
    // and the tiling costs nothing.
    let fill_elements = fixed_size_list_fill_tile(fill_value.as_list(), list_size, ctx.allocator());

    // One mask for the whole patch array rather than a validity lookup per patch.
    let patch_validity = values
        .validity()
        .vortex_expect("sparse fixed-size-list validity should be derivable")
        .execute_mask(values.len(), ctx)
        .vortex_expect("sparse fixed-size-list validity mask failed to execute");

    let mut next_index = 0;

    for ((patch_idx, sparse_idx), patch_valid) in
        patch_indices.iter().enumerate().zip(patch_validity.iter())
    {
        // Fill gap before this patch with fill values.
        let sparse_idx = sparse_idx
            .to_usize()
            .vortex_expect("patch index must fit in usize");
        append_fixed_size_list_fill(
            &mut builder,
            fill_elements.as_ref(),
            sparse_idx - next_index,
            ctx,
        );

        // Take each patch's elements rather than slicing the patch array itself: slicing a
        // `FixedSizeList` slices its elements and its validity, and every one of those slices pays
        // an optimizer pass, where this pays one for the elements alone.
        if patch_valid {
            let patch_list = values
                .fixed_size_list_elements_at(patch_idx)
                .vortex_expect("fixed_size_list_elements_at");
            builder
                .append_array_as_list(&patch_list, ctx)
                .vortex_expect("Failed to append sparse fixed-size-list value");
        } else {
            builder.append_null();
        }

        next_index = sparse_idx + 1;
    }

    // Fill remaining positions after last patch.
    append_fixed_size_list_fill(
        &mut builder,
        fill_elements.as_ref(),
        array_len - next_index,
        ctx,
    );

    builder.finish_into_fixed_size_list()
}

/// Materializes the elements a fixed-size-list fill value covers each of its rows with, or `None`
/// if the fill is null.
///
/// Elements that are all the same scalar stay a constant array, so tiling them over a gap costs
/// nothing however many rows it covers.
fn fixed_size_list_fill_tile(
    fill: ListScalar,
    list_size: u32,
    allocator: &vortex_buffer::BufferAllocatorRef,
) -> Option<ArrayRef> {
    let elements = fill.elements()?;

    Some(match elements.iter().all_equal_value() {
        Ok(uniform) => ConstantArray::new(uniform.clone(), list_size as usize).into_array(),
        Err(_) => {
            let mut builder =
                builder_with_capacity_in(fill.element_dtype(), elements.len(), allocator);
            for element in &elements {
                builder
                    .append_scalar(element)
                    .vortex_expect("fixed-size-list element scalar was invalid");
            }
            builder.finish()
        }
    })
}

/// Appends the run of `count` fill lists that covers the gap before the next patch.
fn append_fixed_size_list_fill(
    builder: &mut FixedSizeListBuilder,
    fill_elements: Option<&ArrayRef>,
    count: usize,
    ctx: &mut ExecutionCtx,
) {
    if count == 0 {
        return;
    }

    match fill_elements {
        Some(fill_elements) => builder
            .append_array_as_repeated_list(fill_elements, count, ctx)
            .vortex_expect("Failed to append sparse fixed-size-list fill value"),
        // A null fill has no elements of its own, only the placeholders the builder writes.
        None => builder.append_nulls(count),
    }
}

fn execute_sparse_bools(
    patches: &Patches,
    fill_value: &Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let (fill_bool, validity) = if fill_value.is_null() {
        (false, Validity::AllInvalid)
    } else {
        (
            fill_value
                .try_into()
                .vortex_expect("Fill value must convert to bool"),
            if patches.dtype().nullability() == Nullability::NonNullable {
                Validity::NonNullable
            } else {
                Validity::AllValid
            },
        )
    };

    let bools = BoolArray::new(BitBuffer::full(fill_bool, patches.array_len()), validity);

    Ok(bools.patch(patches, ctx)?.into_array())
}

fn execute_sparse_primitives<T: NativePType>(
    patches: &Patches,
    fill_value: &Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let indices = patches.indices().as_::<Primitive>();
    let values = patches.values().as_::<Primitive>();
    let mask = values.validity()?.execute_mask(values.len(), ctx)?;
    let fill = fill_value.as_primitive().typed_value::<T>();
    let len = patches.array_len();
    let valid_count = mask.true_count()
        + if fill.is_some() {
            len - values.len()
        } else {
            0
        };
    let allocator = ctx.allocator().clone();
    let mut output = BufferMut::full_in(fill.unwrap_or_default(), len, allocator);
    let source = values.as_slice::<T>();
    let offset = patches.offset();
    let validity = match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
        let indices = indices.as_slice::<I>();
        let dst = &mut output.as_mut_slice()[..len];
        let rows = indices.iter().zip(source).map(|(&index, &value)| {
            let index: usize = index.as_();
            let row = index - offset;
            dst[row] = value;
            row
        });
        if valid_count == len || valid_count == 0 {
            rows.for_each(|_| ());
            if valid_count == len {
                Validity::from(fill_value.dtype().nullability())
            } else {
                Validity::AllInvalid
            }
        } else {
            let fill_valid = fill.is_some();
            let bits = if mask.all_true() || mask.all_false() {
                // A uniform patch mask can produce mixed output only if every patch differs from the fill.
                collect_sparse_bits(len, fill_valid, rows, ctx.allocator())
            } else {
                let exceptions = rows
                    .zip(mask.iter())
                    .filter_map(|(row, valid)| (valid != fill_valid).then_some(row));
                collect_sparse_bits(len, fill_valid, exceptions, ctx.allocator())
            };
            Validity::Array(BoolArray::from(bits).into_array())
        }
    });
    Ok(PrimitiveArray::new(output.freeze(), validity).into_array())
}

fn execute_sparse_struct(
    struct_fields: &StructFields,
    fill_struct: StructScalar,
    nullability: Nullability,
    // Resolution is unnecessary b/c we're just pushing the patches into the fields.
    unresolved_patches: &Patches,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let (fill_values, top_level_fill_validity) = match fill_struct.fields_iter() {
        Some(fill_values) => (fill_values.collect::<Vec<_>>(), Validity::from(nullability)),
        None => (
            struct_fields
                .fields()
                .map(|f| Scalar::default_value(&f))
                .collect::<Vec<_>>(),
            Validity::AllInvalid,
        ),
    };
    let patch_values_as_struct = unresolved_patches.values().as_::<Struct>().into_owned();
    let names = patch_values_as_struct.names();
    let validity = top_level_fill_validity.patch(
        len,
        unresolved_patches.offset(),
        unresolved_patches.indices(),
        &Validity::from_mask(
            patch_values_as_struct
                .validity()
                .vortex_expect("validity_mask")
                .execute_mask(patch_values_as_struct.len(), ctx)
                .vortex_expect("Failed to compute validity mask"),
            nullability,
        ),
        ctx,
    )?;

    let fields = patch_values_as_struct
        .iter_unmasked_fields()
        .cloned()
        .zip_eq(fill_values)
        .map(|(patch_values, fill_value)| {
            sparse_field(unresolved_patches, patch_values, fill_value)
        })
        .collect::<Vec<_>>();

    Ok(StructArray::try_new(names.clone(), fields, len, validity)?.into_array())
}

fn sparse_field(patches: &Patches, values: ArrayRef, fill_value: Scalar) -> ArrayRef {
    let patches = patches
        .clone()
        .map_values(|_| Ok(values))
        .vortex_expect("Replacing patch values");
    unsafe { Sparse::new_unchecked(patches, fill_value) }.into_array()
}

fn execute_varbin(
    resolved: &Patches,
    fill_scalar: &Scalar,
    dtype: DType,
    fill_value: Option<ByteBuffer>,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let indices = resolved.indices().as_::<Primitive>().into_owned();
    let values = resolved.values().as_::<VarBinView>().into_owned();
    let validity = sparse_validity(resolved, fill_scalar, dtype.nullability(), len, ctx)?;

    Ok(match_each_integer_ptype!(indices.ptype(), |I| {
        let indices = indices.to_buffer::<I>();
        execute_varbin_inner::<I>(fill_value, indices, values, dtype, validity, len).into_array()
    }))
}

fn execute_varbin_inner<I: IntegerPType>(
    fill_value: Option<ByteBuffer>,
    indices: Buffer<I>,
    values: VarBinViewArray,
    dtype: DType,
    validity: Validity,
    len: usize,
) -> VarBinViewArray {
    assert_eq!(dtype.nullability(), validity.nullability());

    let n_patch_buffers = values.data_buffers().len();
    let mut buffers = values.data_buffers().to_vec();

    let fill = match &fill_value {
        // A fill value short enough to inline lives in its view; pushing its buffer would leave
        // that buffer entirely unreferenced.
        Some(buffer) if buffer.len() > BinaryView::MAX_INLINED_SIZE => {
            buffers.push(BufferHandle::new_host(buffer.clone()));
            BinaryView::make_view(
                buffer.as_ref(),
                u32::try_from(n_patch_buffers).vortex_expect("too many buffers"),
                0,
            )
        }
        Some(buffer) => BinaryView::make_view(buffer.as_ref(), 0, 0),
        // any <=12 character value will do
        None => BinaryView::make_view(&[], 0, 0),
    };

    let mut views = buffer_mut![fill; len];
    for (patch_index, &patch) in indices.into_iter().zip_eq(values.views().iter()) {
        let patch_index_usize = <usize as NumCast>::from(patch_index)
            .vortex_expect("var bin view indices must fit in usize");
        views[patch_index_usize] = patch;
    }

    let views = BufferHandle::new_host(views.freeze().into_byte_buffer());

    // SAFETY: views are constructed to maintain the invariants
    unsafe { VarBinViewArray::new_handle_unchecked(views, Arc::from(buffers), dtype, validity) }
}

/// Returns whether a sparse array of `dtype` can be decoded. Map, union and variant arrays, and
/// dtypes that contain one, cannot.
pub(crate) fn sparse_decodes(dtype: &DType) -> bool {
    match dtype {
        DType::Map(..) | DType::Union(..) | DType::Variant(_) => false,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => sparse_decodes(element),
        DType::Struct(fields, _) => fields.fields().all(|field| sparse_decodes(&field)),
        DType::Extension(ext) => sparse_decodes(ext.storage_dtype()),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::FixedSizeBinary(..)
        | DType::Utf8(_)
        | DType::Binary(_) => true,
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Chunked;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::chunked::ChunkedArrayExt;
    use vortex_array::arrays::extension::ExtensionArrayExt;
    use vortex_array::arrays::listview::ListViewArrayExt;
    use vortex_array::arrays::listview::ListViewArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::VarBinBuilder;
    use vortex_array::builders::VarBinViewBuilder;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::extension::datetime::TimeUnit;
    use vortex_array::extension::datetime::Timestamp;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_arrow::ArrowSessionExt;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_buffer::buffer_mut;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::Sparse;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case(Some(true))]
    #[case(Some(false))]
    #[case(None)]
    fn test_sparse_bool(#[case] fill_value: Option<bool>) {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![0u64, 1, 7].into_array();
        let values = BoolArray::from_iter([Some(true), None, Some(false)]).into_array();
        let sparse_bools =
            Sparse::try_new(indices, values, 10, Scalar::from(fill_value), &mut ctx).unwrap();

        let expected = BoolArray::from_iter([
            Some(true),
            None,
            fill_value,
            fill_value,
            fill_value,
            fill_value,
            fill_value,
            Some(false),
            fill_value,
            fill_value,
        ]);

        assert_arrays_eq!(sparse_bools, expected, &mut ctx);
    }

    #[rstest]
    #[case(Some(0i32))]
    #[case(Some(-1i32))]
    #[case(None)]
    fn test_sparse_primitive(#[case] fill_value: Option<i32>) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![0u64, 1, 7].into_array();
        let values = PrimitiveArray::from_option_iter([Some(0i32), None, Some(1)]).into_array();
        let sparse_ints = Sparse::try_new(indices, values, 10, Scalar::from(fill_value), &mut ctx)?;
        assert_eq!(*sparse_ints.dtype(), DType::Primitive(PType::I32, Nullable));

        let expected = PrimitiveArray::from_option_iter([
            Some(0i32),
            None,
            fill_value,
            fill_value,
            fill_value,
            fill_value,
            fill_value,
            Some(1),
            fill_value,
            fill_value,
        ]);

        assert_arrays_eq!(&sparse_ints, &expected, &mut ctx);
        let sliced = sparse_ints
            .slice(1..9)?
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert_arrays_eq!(sliced, expected.slice(1..9)?, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case(None)]
    #[case(Some(42))]
    fn test_sparse_extension(#[case] fill: Option<i64>) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let ext = Timestamp::new(TimeUnit::Milliseconds, Nullable).erased();
        let patch_indices = buffer![0u64, 2, 3, 5].into_array();
        let storage = PrimitiveArray::from_option_iter([Some(1i64), Some(-7), None, Some(9)]);
        let patches = ExtensionArray::try_new(ext.clone(), storage.into_array())?.into_array();
        let fill_value = Scalar::try_new(
            DType::Extension(ext.clone()),
            Scalar::from(fill).into_value(),
        )?;
        let sparse = Sparse::try_new(patch_indices, patches, 7, fill_value, &mut ctx)?;

        let expected_storage =
            PrimitiveArray::from_option_iter([fill, Some(-7), None, fill, Some(9)]);
        let expected = ExtensionArray::try_new(ext, expected_storage.into_array())?;
        let sliced = sparse.slice(1..6)?;
        let canonical = sliced.clone().execute::<ExtensionArray>(&mut ctx)?;
        assert!(canonical.storage_array().is_canonical());
        assert_arrays_eq!(sliced, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_struct_valid_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let field_names = FieldNames::from_iter(["a", "b"]);
        let field_types = vec![
            DType::Primitive(PType::I32, Nullable),
            DType::Primitive(PType::I32, Nullable),
        ];
        let struct_fields = StructFields::new(field_names, field_types);
        let struct_dtype = DType::Struct(struct_fields.clone(), Nullable);

        let indices = buffer![0u64, 1, 7, 8].into_array();
        let patch_values_a =
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(30)]).into_array();
        let patch_values_b =
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), None, Some(3)]).into_array();
        let patch_values = StructArray::try_new_with_dtype(
            vec![patch_values_a, patch_values_b],
            struct_fields.clone(),
            4,
            Validity::Array(
                BoolArray::from_indices(4, vec![0, 1, 2], Validity::NonNullable).into_array(),
            ),
        )
        .unwrap()
        .into_array();

        let fill_scalar = Scalar::struct_(
            struct_dtype,
            vec![Scalar::from(Some(-10i32)), Scalar::from(Some(-1i32))],
        );
        let len = 10;
        let sparse_struct =
            Sparse::try_new(indices, patch_values, len, fill_scalar, &mut ctx).unwrap();

        let expected_a = PrimitiveArray::from_option_iter((0..len).map(|i| {
            if i == 0 {
                Some(10)
            } else if i == 1 {
                None
            } else if i == 7 {
                Some(20)
            } else {
                Some(-10)
            }
        }));
        let expected_b = PrimitiveArray::from_option_iter((0..len).map(|i| {
            if i == 0 {
                Some(1i32)
            } else if i == 1 {
                Some(2)
            } else if i == 7 {
                None
            } else {
                Some(-1)
            }
        }));

        let expected = StructArray::try_new_with_dtype(
            vec![expected_a.into_array(), expected_b.into_array()],
            struct_fields,
            len,
            // NB: patch indices: [0, 1, 7, 8]; patch validity: [Valid, Valid, Valid, Invalid]; ergo 8 is Invalid.
            Validity::from_mask(Mask::from_excluded_indices(10, vec![8]), Nullable),
        )
        .unwrap()
        .into_array();

        assert_arrays_eq!(sparse_struct, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_struct_non_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let patch_values = StructArray::from_fields(&[("a", buffer![10i32].into_array())])?;
        let fill_scalar = Scalar::default_value(patch_values.dtype());
        let sparse_struct = Sparse::try_new(
            buffer![0u64].into_array(),
            patch_values.into_array(),
            3,
            fill_scalar,
            &mut ctx,
        )?;

        let expected = StructArray::from_fields(&[("a", buffer![10i32, 0, 0].into_array())])?;
        assert_arrays_eq!(sparse_struct, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_struct_invalid_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let field_names = FieldNames::from_iter(["a", "b"]);
        let field_types = vec![
            DType::Primitive(PType::I32, Nullable),
            DType::Primitive(PType::I32, Nullable),
        ];
        let struct_fields = StructFields::new(field_names, field_types);
        let struct_dtype = DType::Struct(struct_fields.clone(), Nullable);

        let indices = buffer![0u64, 1, 7, 8].into_array();
        let patch_values_a =
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(30)]).into_array();
        let patch_values_b =
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), None, Some(3)]).into_array();
        let patch_values = StructArray::try_new_with_dtype(
            vec![patch_values_a, patch_values_b],
            struct_fields.clone(),
            4,
            Validity::Array(
                BoolArray::from_indices(4, vec![0, 1, 2], Validity::NonNullable).into_array(),
            ),
        )
        .unwrap()
        .into_array();

        let fill_scalar = Scalar::null(struct_dtype);
        let len = 10;
        let sparse_struct =
            Sparse::try_new(indices, patch_values, len, fill_scalar, &mut ctx).unwrap();

        let expected_a = PrimitiveArray::from_option_iter((0..len).map(|i| {
            if i == 0 {
                Some(10)
            } else if i == 1 {
                None
            } else if i == 7 {
                Some(20)
            } else {
                Some(-10)
            }
        }));
        let expected_b = PrimitiveArray::from_option_iter((0..len).map(|i| {
            if i == 0 {
                Some(1i32)
            } else if i == 1 {
                Some(2)
            } else if i == 7 {
                None
            } else {
                Some(-1)
            }
        }));

        let expected = StructArray::try_new_with_dtype(
            vec![expected_a.into_array(), expected_b.into_array()],
            struct_fields,
            len,
            // NB: patch indices: [0, 1, 7, 8]; patch validity: [Valid, Valid, Valid, Invalid]; ergo 0, 1, 7 are valid.
            Validity::from_mask(Mask::from_indices(10, vec![0, 1, 7]), Nullable),
        )
        .unwrap()
        .into_array();

        assert_arrays_eq!(sparse_struct, expected, &mut ctx);
    }

    // Regression test for https://github.com/vortex-data/vortex/issues/12035.
    #[rstest]
    #[case::valid_fill(true)]
    #[case::null_fill(false)]
    fn test_sparse_struct_no_fields(#[case] fill_valid: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let struct_fields = StructFields::empty();
        let struct_dtype = DType::Struct(struct_fields.clone(), Nullable);

        let indices = buffer![0u64, 1, 7].into_array();
        let patch_values = StructArray::try_new_with_dtype(
            Vec::new(),
            struct_fields.clone(),
            3,
            Validity::from_iter([true, false, true]),
        )?
        .into_array();

        let fill_scalar = if fill_valid {
            Scalar::struct_(struct_dtype, Vec::new())
        } else {
            Scalar::null(struct_dtype)
        };
        let len = 10;
        let sparse_struct = Sparse::try_new(indices, patch_values, len, fill_scalar, &mut ctx)?;

        let valid = (0..len).map(|i| match i {
            0 | 7 => true,
            1 => false,
            _ => fill_valid,
        });
        let expected = StructArray::try_new_with_dtype(
            Vec::new(),
            struct_fields,
            len,
            Validity::from_iter(valid),
        )?;

        assert_arrays_eq!(sparse_struct, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_decimal() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![0u32, 1, 7, 8].into_array();
        let decimal_dtype = DecimalDType::new(3, 2);
        let patch_values = DecimalArray::new(
            buffer![100i16, 200, 300, 4000],
            decimal_dtype,
            Validity::from_iter([true, true, true, false]),
            &mut ctx,
        )
        .into_array();
        let fill_scalar = Scalar::decimal(DecimalValue::I32(123), decimal_dtype, Nullable);
        let sparse = Sparse::try_new(indices, patch_values, 10, fill_scalar, &mut ctx)?;
        let expected = DecimalArray::new(
            buffer![100i16, 200, 123, 123, 123, 123, 123, 300, 0, 123],
            decimal_dtype,
            Validity::from_mask(Mask::from_excluded_indices(10, vec![8]), Nullable),
            &mut ctx,
        );
        assert_arrays_eq!(sparse, expected, &mut ctx);

        Ok(())
    }

    #[rstest]
    #[case::value_fill(
        Scalar::fixed_size_binary(b"ff".to_vec(), Nullable),
        [Some(b"ab"), Some(b"ff"), None, Some(b"ff"), Some(b"cd")],
    )]
    #[case::null_fill(
        Scalar::null(DType::FixedSizeBinary(2, Nullable)),
        [Some(b"ab"), None, None, None, Some(b"cd")],
    )]
    fn test_sparse_fixed_size_binary(
        #[case] fill_scalar: Scalar,
        #[case] expected: [Option<&[u8; 2]>; 5],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let indices = buffer![0u32, 2, 4].into_array();
        let patch_values =
            FixedSizeBinaryArray::from_option_iter([Some(b"ab"), None, Some(b"cd")], 2)
                .into_array();
        let sparse = Sparse::try_new(indices, patch_values, 5, fill_scalar, &mut ctx)?;
        let expected = FixedSizeBinaryArray::from_option_iter(expected, 2);
        assert_arrays_eq!(sparse, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_utf8_varbinview_non_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("hello"),
            Some("goodbye"),
            Some("hello"),
            None,
            Some("bonjour"),
            Some("你好"),
            None,
        ])
        .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 7, 9, 10].into_array(),
            strings,
            12,
            Scalar::from(Some("123".to_owned())),
            &mut ctx,
        )
        .unwrap();

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("hello"),
            Some("123"),
            Some("123"),
            Some("goodbye"),
            Some("hello"),
            None,
            Some("123"),
            Some("bonjour"),
            Some("123"),
            Some("你好"),
            None,
            Some("123"),
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_utf8_varbinview_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("hello"),
            Some("goodbye"),
            Some("hello"),
            None,
            Some("bonjour"),
            Some("你好"),
            None,
        ])
        .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 7, 9, 10].into_array(),
            strings,
            12,
            Scalar::null(DType::Utf8(Nullable)),
            &mut ctx,
        )
        .unwrap();

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("hello"),
            None,
            None,
            Some("goodbye"),
            Some("hello"),
            None,
            None,
            Some("bonjour"),
            None,
            Some("你好"),
            None,
            None,
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_utf8_varbinview_non_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings =
            VarBinViewArray::from_iter_str(["hello", "goodbye", "hello", "bonjour", "你好"])
                .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 8].into_array(),
            strings,
            9,
            Scalar::from("123".to_owned()),
            &mut ctx,
        )
        .unwrap();

        let expected = VarBinViewArray::from_iter_str([
            "hello", "123", "123", "goodbye", "hello", "bonjour", "123", "123", "你好",
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_utf8_varbin_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = <VarBinArray as FromIterator<_>>::from_iter([
            Some("hello"),
            Some("goodbye"),
            Some("hello"),
            None,
            Some("bonjour"),
            Some("你好"),
            None,
        ])
        .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 7, 9, 10].into_array(),
            strings,
            12,
            Scalar::null(DType::Utf8(Nullable)),
            &mut ctx,
        )
        .unwrap();

        let expected = <VarBinViewArray as FromIterator<_>>::from_iter([
            Some("hello"),
            None,
            None,
            Some("goodbye"),
            Some("hello"),
            None,
            None,
            Some("bonjour"),
            None,
            Some("你好"),
            None,
            None,
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_binary_varbinview_non_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let binaries = VarBinViewArray::from_iter_nullable_bin([
            Some(b"hello" as &[u8]),
            Some(b"goodbye"),
            Some(b"hello"),
            None,
            Some(b"\x00"),
            Some(b"\xE4\xBD\xA0\xE5\xA5\xBD"),
            None,
        ])
        .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 7, 9, 10].into_array(),
            binaries,
            12,
            Scalar::from(Some(ByteBuffer::from(b"123".to_vec()))),
            &mut ctx,
        )
        .unwrap();

        let expected = VarBinViewArray::from_iter_nullable_bin([
            Some(b"hello" as &[u8]),
            Some(b"123"),
            Some(b"123"),
            Some(b"goodbye"),
            Some(b"hello"),
            None,
            Some(b"123"),
            Some(b"\x00"),
            Some(b"123"),
            Some(b"\xE4\xBD\xA0\xE5\xA5\xBD"),
            None,
            Some(b"123"),
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_list_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Use ListViewArray consistently
        let elements = buffer![1i32, 2, 1, 2].into_array();
        // Create ListView with offsets and sizes
        // List 0: [1] at offset 0, size 1
        // List 1: [2] at offset 1, size 1
        // List 2: [1] at offset 2, size 1
        // List 3: [2] at offset 3, size 1
        let offsets = buffer![0u32, 1, 2, 3].into_array();
        let sizes = buffer![1u32, 1, 1, 1].into_array();
        let lists = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::AllValid)
                .with_zero_copy_to_list(true)
        }
        .into_array();

        let indices = buffer![0u8, 3u8, 4u8, 5u8].into_array();
        let fill_value = Scalar::null(lists.dtype().clone());
        let sparse = Sparse::try_new(indices, lists, 6, fill_value, &mut ctx)?.into_array();

        let expected = ListArray::from_iter_opt_slow::<u32, _, _>(
            [
                Some(vec![1i32]),
                None,
                None,
                Some(vec![2]),
                Some(vec![1]),
                Some(vec![2]),
            ],
            Arc::new(PType::I32.into()),
        )?;
        assert_arrays_eq!(sparse, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_sparse_list_null_fill_sliced_sparse_values() {
        let mut ctx = SESSION.create_execution_ctx();
        // Create ListViewArray with 8 elements forming 8 single-element lists
        let elements = buffer![1i32, 2, 1, 2, 1, 2, 1, 2].into_array();
        let offsets = buffer![0u32, 1, 2, 3, 4, 5, 6, 7].into_array();
        let sizes = buffer![1u32, 1, 1, 1, 1, 1, 1, 1].into_array();
        let lists = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::AllValid)
                .with_zero_copy_to_list(true)
        }
        .into_array();

        // Slice to get lists 2..6, which are: [1], [2], [1], [2]
        let lists = lists.slice(2..6).unwrap();

        let indices = buffer![0u8, 3u8, 4u8, 5u8].into_array();
        let fill_value = Scalar::null(lists.dtype().clone());
        let sparse = Sparse::try_new(indices, lists, 6, fill_value, &mut ctx)
            .unwrap()
            .into_array();

        let expected = ListArray::from_iter_opt_slow::<u32, _, _>(
            [
                Some(vec![1i32]),
                None,
                None,
                Some(vec![2]),
                Some(vec![1]),
                Some(vec![2]),
            ],
            Arc::new(PType::I32.into()),
        )
        .unwrap();
        assert_arrays_eq!(sparse, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_list_non_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create ListViewArray with 4 single-element lists
        let elements = buffer![1i32, 2, 1, 2].into_array();
        let offsets = buffer![0u32, 1, 2, 3].into_array();
        let sizes = buffer![1u32, 1, 1, 1].into_array();
        let lists = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::AllValid)
                .with_zero_copy_to_list(true)
        }
        .into_array();

        let indices = buffer![0u8, 3u8, 4u8, 5u8].into_array();
        let fill_value = Scalar::from(Some(vec![5i32, 6, 7, 8]));
        let sparse = Sparse::try_new(indices, lists, 6, fill_value, &mut ctx)?.into_array();

        let actual = sparse.execute::<Canonical>(&mut ctx)?.into_array();
        let result_listview = actual.execute::<ListViewArray>(&mut ctx)?;

        // Check the structure
        assert_eq!(result_listview.len(), 6);

        // Verify sizes: positions 0,3,4,5 have sparse data, positions 1,2 have fill values
        assert_eq!(result_listview.size_at(0, &mut ctx), 1); // [1] from sparse
        assert_eq!(result_listview.size_at(1, &mut ctx), 4); // [5,6,7,8] fill value
        assert_eq!(result_listview.size_at(2, &mut ctx), 4); // [5,6,7,8] fill value
        assert_eq!(result_listview.size_at(3, &mut ctx), 1); // [2] from sparse
        assert_eq!(result_listview.size_at(4, &mut ctx), 1); // [1] from sparse
        assert_eq!(result_listview.size_at(5, &mut ctx), 1); // [2] from sparse

        // Verify actual values
        let elements_array = result_listview
            .elements()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let elements_slice = elements_array.as_slice::<i32>();

        // List 0: [1]
        let list0_offset = result_listview.offset_at(0, &mut ctx) as usize;
        assert_eq!(elements_slice[list0_offset], 1);

        // List 1: [5,6,7,8]
        let list1_offset = result_listview.offset_at(1, &mut ctx) as usize;
        let list1_size = result_listview.size_at(1, &mut ctx) as usize;
        assert_eq!(
            &elements_slice[list1_offset..list1_offset + list1_size],
            &[5, 6, 7, 8]
        );

        // List 2: [5,6,7,8]
        let list2_offset = result_listview.offset_at(2, &mut ctx) as usize;
        let list2_size = result_listview.size_at(2, &mut ctx) as usize;
        assert_eq!(
            &elements_slice[list2_offset..list2_offset + list2_size],
            &[5, 6, 7, 8]
        );

        // List 3: [2]
        let list3_offset = result_listview.offset_at(3, &mut ctx) as usize;
        assert_eq!(elements_slice[list3_offset], 2);

        // List 4: [1]
        let list4_offset = result_listview.offset_at(4, &mut ctx) as usize;
        assert_eq!(elements_slice[list4_offset], 1);

        // List 5: [2]
        let list5_offset = result_listview.offset_at(5, &mut ctx) as usize;
        assert_eq!(elements_slice[list5_offset], 2);
        Ok(())
    }

    /// Each gap between patches is appended as a single constant array, so the fill value's
    /// elements are stored once per gap however many rows the gap covers.
    #[test]
    fn test_sparse_list_fill_stores_one_copy_per_gap() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Two single-element patch lists: [1] and [2].
        let lists = unsafe {
            ListViewArray::new_unchecked(
                buffer![1i32, 2].into_array(),
                buffer![0u32, 1].into_array(),
                buffer![1u32, 1].into_array(),
                Validity::AllValid,
            )
            .with_zero_copy_to_list(true)
        }
        .into_array();

        // Patches at 10 and 20 of 10,000 rows, so the fill covers three gaps.
        let indices = buffer![10u32, 20].into_array();
        let fill = vec![7i32, 8, 9];
        let sparse = Sparse::try_new(
            indices,
            lists,
            10_000,
            Scalar::from(Some(fill.clone())),
            &mut ctx,
        )?
        .into_array();

        let actual = sparse.execute::<ListViewArray>(&mut ctx)?;
        assert_eq!(actual.len(), 10_000);
        assert_eq!(
            actual.elements().len(),
            2 + 3 * fill.len(),
            "the fill value should be stored once per gap, not once per row",
        );

        let fill_elements = PrimitiveArray::from_iter(fill);
        for index in [0, 9, 11, 19, 21, 9_999] {
            assert_arrays_eq!(
                actual
                    .list_elements_at(index, &mut ctx)
                    .vortex_expect("fill list"),
                fill_elements,
                &mut ctx
            );
        }
        assert_arrays_eq!(
            actual
                .list_elements_at(10, &mut ctx)
                .vortex_expect("patch list"),
            PrimitiveArray::from_iter([1i32]),
            &mut ctx
        );
        assert_arrays_eq!(
            actual
                .list_elements_at(20, &mut ctx)
                .vortex_expect("patch list"),
            PrimitiveArray::from_iter([2i32]),
            &mut ctx
        );

        Ok(())
    }

    /// Nested builders chunk a child on the boundaries it is appended on, so the number of appends
    /// canonicalization makes is visible in the elements child. Patches go in one at a time, so
    /// they cost a chunk each; a gap covers all its rows with a single append, so it costs one
    /// chunk however many rows it fills.
    #[test]
    fn test_sparse_list_bounds_element_chunks() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        const PATCHES: usize = 100;
        let patches_u32 = u32::try_from(PATCHES).vortex_expect("fits in u32");
        let patches_i32 = i32::try_from(PATCHES).vortex_expect("fits in i32");

        // `PATCHES` single-element lists, patched onto rows 0..PATCHES of a 2 * PATCHES-row array,
        // so there is exactly one patch run followed by exactly one gap.
        let patch_values = ListViewArray::new(
            PrimitiveArray::from_iter(0..patches_i32).into_array(),
            PrimitiveArray::from_iter(0..patches_u32).into_array(),
            PrimitiveArray::from_iter(std::iter::repeat_n(1u32, PATCHES)).into_array(),
            Validity::AllValid,
            &mut ctx,
        )
        .into_array();

        let indices = PrimitiveArray::from_iter(0..patches_u32).into_array();
        let fill = Scalar::from(Some(vec![-1i32]));
        let sparse =
            Sparse::try_new(indices, patch_values, 2 * PATCHES, fill, &mut ctx)?.into_array();

        let actual = sparse.execute::<ListViewArray>(&mut ctx)?;
        let chunks = actual
            .elements()
            .as_opt::<Chunked>()
            .map_or(1, |array| array.nchunks());
        assert!(
            chunks <= PATCHES + 1,
            "fill rows must not each add an element chunk"
        );

        let expected_lists = (0..patches_i32)
            .map(|i| Some(vec![i]))
            .chain(std::iter::repeat_n(Some(vec![-1i32]), PATCHES));
        let expected = ListArray::from_iter_opt_slow::<u32, _, _>(
            expected_lists,
            Arc::new(PType::I32.into()),
        )?;
        assert_arrays_eq!(actual, expected, &mut ctx);

        Ok(())
    }

    /// Patches on consecutive rows are appended as one slice of the patch array, so this covers the
    /// run arithmetic together with everything that has to survive it: a null patch inside a run,
    /// patch views that overlap and are out of order, runs separated by gaps, and a trailing gap.
    #[test]
    fn test_sparse_list_appends_consecutive_patches_as_one_run() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Overlapping, out-of-order patch views over three elements:
        // - patch 0: [20, 30]
        // - patch 1: [10]      (null, so its elements are never read)
        // - patch 2: [10, 20, 30]
        // - patch 3: [10, 20]
        let patches = unsafe {
            ListViewArray::new_unchecked(
                buffer![10i32, 20, 30].into_array(),
                buffer![1u32, 0, 0, 0].into_array(),
                buffer![2u32, 1, 3, 2].into_array(),
                Validity::from_iter([true, false, true, true]),
            )
        };
        assert!(!patches.is_zero_copy_to_list());

        // Rows 0..3 are one run of patches, row 5 is another, and rows 3-4 and 6 are gaps.
        let indices = buffer![0u8, 1, 2, 5].into_array();
        let fill = Scalar::from(Some(vec![7i32, 8]));
        let sparse =
            Sparse::try_new(indices, patches.into_array(), 7, fill, &mut ctx)?.into_array();

        let actual = sparse.execute::<ListViewArray>(&mut ctx)?;

        // The seven elements the patches reference, plus one copy of the two-element fill for each
        // of the two gaps. The run of patches on rows 0..3 has no gap inside it to pay for.
        assert_eq!(actual.elements().len(), 7 + 2 * 2);

        let expected = ListViewArray::new(
            buffer![20i32, 30, 10, 20, 30, 7, 8, 7, 8, 10, 20, 7, 8].into_array(),
            buffer![0u8, 2, 2, 5, 7, 9, 11].into_array(),
            buffer![2u8, 0, 3, 2, 2, 2, 2].into_array(),
            Validity::from_iter([true, false, true, true, true, true, true]),
            &mut ctx,
        );
        assert_arrays_eq!(actual, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_sparse_binary_varbin_null_fill() {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = <VarBinArray as FromIterator<_>>::from_iter([
            Some(b"hello" as &[u8]),
            Some(b"goodbye"),
            Some(b"hello"),
            None,
            Some(b"\x00"),
            Some(b"\xE4\xBD\xA0\xE5\xA5\xBD"),
            None,
        ])
        .into_array();

        let array = Sparse::try_new(
            buffer![0u16, 3, 4, 5, 7, 9, 10].into_array(),
            strings,
            12,
            Scalar::null(DType::Binary(Nullable)),
            &mut ctx,
        )
        .unwrap();

        let expected = VarBinViewArray::from_iter_nullable_bin([
            Some(b"hello" as &[u8]),
            None,
            None,
            Some(b"goodbye"),
            Some(b"hello"),
            None,
            None,
            Some(b"\x00"),
            None,
            Some(b"\xE4\xBD\xA0\xE5\xA5\xBD"),
            None,
            None,
        ])
        .into_array();

        assert_arrays_eq!(array, expected, &mut ctx);
    }

    #[test]
    fn test_sparse_fixed_size_list_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a FixedSizeListArray with 3 lists of size 3.
        let elements = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
        let fsl = FixedSizeListArray::try_new(elements, 3, Validity::AllValid, 3)?.into_array();

        let indices = buffer![0u8, 2u8, 3u8].into_array();
        let fill_value = Scalar::null(DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::I32, NonNullable)),
            3,
            Nullable,
        ));
        let sparse = Sparse::try_new(indices, fsl, 5, fill_value, &mut ctx)?.into_array();

        // Expected: [1,2,3], null, [4,5,6], [7,8,9], null.
        let expected_elements =
            buffer![1i32, 2, 3, 0, 0, 0, 4, 5, 6, 7, 8, 9, 0, 0, 0].into_array();
        let expected = FixedSizeListArray::try_new(
            expected_elements,
            3,
            Validity::Array(BoolArray::from_iter([true, false, true, true, false]).into_array()),
            5,
        )?
        .into_array();

        assert_arrays_eq!(sparse, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_sparse_fixed_size_list_non_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![1i32, 2, 3, 4, 5, 6].into_array();
        // Non-nullable values to match the non-nullable fill below.
        let fsl = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, 3)?.into_array();

        let indices = buffer![0u8, 2u8, 4u8].into_array();
        let fill_value = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, NonNullable)),
            vec![
                Scalar::primitive(99i32, NonNullable),
                Scalar::primitive(88i32, NonNullable),
            ],
            NonNullable,
        );
        let sparse = Sparse::try_new(indices, fsl, 6, fill_value, &mut ctx)?.into_array();

        // Expected: [1,2], [99,88], [3,4], [99,88], [5,6], [99,88].
        let expected_elements = buffer![1i32, 2, 99, 88, 3, 4, 99, 88, 5, 6, 99, 88].into_array();
        let expected = FixedSizeListArray::try_new(expected_elements, 2, Validity::NonNullable, 6)?
            .into_array();

        assert_arrays_eq!(sparse, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_sparse_fixed_size_list_with_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create FSL values with some nulls.
        let elements = buffer![10i32, 20, 30, 40, 50, 60].into_array();
        let fsl = FixedSizeListArray::try_new(
            elements,
            2,
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
            3,
        )?
        .into_array();

        let indices = buffer![1u16, 3u16, 4u16].into_array();
        let fill_value = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, NonNullable)),
            vec![
                Scalar::primitive(7i32, NonNullable),
                Scalar::primitive(8i32, NonNullable),
            ],
            Nullable,
        );
        let sparse = Sparse::try_new(indices, fsl, 6, fill_value, &mut ctx)?.into_array();

        // Expected validity: [true, true, true, false, true, true].
        // Expected elements: [7,8], [10,20], [7,8], [30,40], [50,60], [7,8].
        let expected_elements = buffer![7i32, 8, 10, 20, 7, 8, 30, 40, 50, 60, 7, 8].into_array();
        let expected = FixedSizeListArray::try_new(
            expected_elements,
            2,
            Validity::Array(
                BoolArray::from_iter([true, true, true, false, true, true]).into_array(),
            ),
            6,
        )?
        .into_array();

        assert_arrays_eq!(sparse, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_sparse_fixed_size_list_truly_sparse() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Test with a truly sparse array where most values are the fill value.
        // This demonstrates the compression benefit of sparse encoding.

        // Create patch values: only 3 distinct lists out of 100 total positions.
        let elements = buffer![10i32, 11, 20, 21, 30, 31].into_array();
        // Non-nullable values to match the non-nullable fill below.
        let fsl = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, 3)?.into_array();

        // Patches at positions 5, 50, and 95 out of 100.
        let indices = buffer![5u32, 50, 95].into_array();

        // Fill value [99, 99] will appear 97 times but stored only once.
        let fill_value = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, NonNullable)),
            vec![
                Scalar::primitive(99i32, NonNullable),
                Scalar::primitive(99i32, NonNullable),
            ],
            NonNullable,
        );

        let sparse = Sparse::try_new(indices, fsl, 100, fill_value, &mut ctx)?.into_array();

        // Build expected: 97 copies of [99,99] with patches at positions 5, 50, 95.
        let mut expected_elements_vec = Vec::with_capacity(200);
        // Positions 0-4: fill values
        for _ in 0..5 {
            expected_elements_vec.extend([99i32, 99]);
        }
        // Position 5: first patch [10, 11]
        expected_elements_vec.extend([10, 11]);
        // Positions 6-49: fill values
        for _ in 6..50 {
            expected_elements_vec.extend([99, 99]);
        }
        // Position 50: second patch [20, 21]
        expected_elements_vec.extend([20, 21]);
        // Positions 51-94: fill values
        for _ in 51..95 {
            expected_elements_vec.extend([99, 99]);
        }
        // Position 95: third patch [30, 31]
        expected_elements_vec.extend([30, 31]);
        // Positions 96-99: fill values
        for _ in 96..100 {
            expected_elements_vec.extend([99, 99]);
        }
        let expected_elements = PrimitiveArray::from_iter(expected_elements_vec).into_array();
        let expected =
            FixedSizeListArray::try_new(expected_elements, 2, Validity::NonNullable, 100)?
                .into_array();

        assert_arrays_eq!(sparse, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_sparse_fixed_size_list_single_element() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Test with a single element FSL array.
        let elements = buffer![42i32, 43].into_array();
        // Non-nullable values to match the non-nullable fill below.
        let fsl = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, 1)?.into_array();

        let indices = buffer![0u32].into_array();
        let fill_value = Scalar::fixed_size_list(
            Arc::new(DType::Primitive(PType::I32, NonNullable)),
            vec![
                Scalar::primitive(1i32, NonNullable),
                Scalar::primitive(2i32, NonNullable),
            ],
            NonNullable,
        );
        let sparse = Sparse::try_new(indices, fsl, 1, fill_value, &mut ctx)?.into_array();

        // Expected: just [42, 43].
        let expected_elements = buffer![42i32, 43].into_array();
        let expected = FixedSizeListArray::try_new(expected_elements, 2, Validity::NonNullable, 1)?
            .into_array();

        assert_arrays_eq!(sparse, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[test]
    fn test_sparse_list_grows_offset_type() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = buffer![1i32, 2, 1, 2].into_array();
        let offsets = buffer![0u8, 1, 2, 3, 4].into_array();
        let lists =
            ListArray::try_new(elements, offsets, Validity::AllValid, &mut ctx)?.into_array();

        let indices = buffer![0u8, 1u8, 2u8, 3u8].into_array();
        let fill_value = Scalar::from(Some(vec![42i32; 252])); // 252 + 4 elements = 256 > u8::MAX
        let sparse = Sparse::try_new(indices, lists, 5, fill_value, &mut ctx)?.into_array();

        let actual = sparse.execute::<Canonical>(&mut ctx)?.into_array();
        let mut expected_elements = buffer_mut![1, 2, 1, 2];
        expected_elements.extend(buffer![42i32; 252]);
        let expected = ListArray::try_new(
            expected_elements.freeze().into_array(),
            buffer![0u32, 1, 2, 3, 4, 256].into_array(),
            Validity::AllValid,
            &mut ctx,
        )?
        .into_array();

        // The canonical offsets outgrow the source's u8 offsets; u32 is the smallest offset type
        // a list builder can produce (see `OffsetBuilderPType`).
        let actual_listview = actual.clone().execute::<ListViewArray>(&mut ctx)?;
        assert_eq!(
            actual_listview.offsets().dtype(),
            &DType::Primitive(PType::U32, NonNullable)
        );
        assert_arrays_eq!(&actual, &expected, &mut ctx);

        // Note that the preferred arrow list representation is `List` (not `ListView`).
        let arrow_dtype = SESSION.arrow().to_arrow_field("", expected.dtype())?;
        let actual = actual.execute_arrow(Some(&arrow_dtype), &mut ctx)?;
        let expected = expected.execute_arrow(Some(&arrow_dtype), &mut ctx)?;

        assert_eq!(actual.data_type(), expected.data_type());
        Ok(())
    }

    #[test]
    fn test_sparse_listview_null_fill_with_gaps() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // This test specifically catches the bug where the old implementation
        // incorrectly tracked `last_valid_offset` as the START of the last list
        // instead of properly handling ListView's offset/size pairs.

        // Create a ListViewArray with non-trivial offsets and sizes.
        // Elements: [10, 11, 12, 20, 21, 30, 31, 32, 33]
        // List 0: elements[0..3] = [10, 11, 12]
        // List 1: elements[3..5] = [20, 21]
        // List 2: elements[5..9] = [30, 31, 32, 33]
        let elements = buffer![10i32, 11, 12, 20, 21, 30, 31, 32, 33].into_array();
        let offsets = buffer![0u32, 3, 5].into_array();
        let sizes = buffer![3u32, 2, 4].into_array();

        let list_view = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::AllValid)
                .with_zero_copy_to_list(true)
        };

        let list_dtype = list_view.dtype().clone();

        // Create sparse array with indices [1, 4, 7] and length 10
        // This means we have:
        // - Index 0: null
        // - Index 1: List 0 [10, 11, 12]
        // - Index 2-3: null
        // - Index 4: List 1 [20, 21]
        // - Index 5-6: null
        // - Index 7: List 2 [30, 31, 32, 33]
        // - Index 8-9: null
        let indices = buffer![1u8, 4, 7].into_array();
        let sparse = Sparse::try_new(
            indices,
            list_view.into_array(),
            10,
            Scalar::null(list_dtype),
            &mut ctx,
        )?;

        let expected = ListArray::from_iter_opt_slow::<u32, _, _>(
            [
                None,
                Some(vec![10i32, 11, 12]),
                None,
                None,
                Some(vec![20, 21]),
                None,
                None,
                Some(vec![30, 31, 32, 33]),
                None,
                None,
            ],
            Arc::new(PType::I32.into()),
        )?;
        assert_arrays_eq!(sparse, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_sparse_listview_sliced_values_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // This test uses sliced ListView values to ensure proper handling
        // of non-zero starting offsets in the source data.

        // Create a larger ListViewArray and then slice it
        // Original elements: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        let elements = buffer![0i32, 1, 2, 3, 4, 5, 6, 7, 8, 9].into_array();

        // Create 5 lists with different offsets and sizes
        // List 0: [0, 1] at offset 0
        // List 1: [2, 3, 4] at offset 2
        // List 2: [5] at offset 5
        // List 3: [6, 7] at offset 6
        // List 4: [8, 9] at offset 8
        let offsets = buffer![0u32, 2, 5, 6, 8].into_array();
        let sizes = buffer![2u32, 3, 1, 2, 2].into_array();

        let full_listview = unsafe {
            ListViewArray::new_unchecked(elements, offsets, sizes, Validity::AllValid)
                .with_zero_copy_to_list(true)
        }
        .into_array();

        // Slice to get lists 1, 2, 3 (indices 1..4)
        // This gives us lists with elements:
        // - Index 0: [2, 3, 4] (original list 1)
        // - Index 1: [5] (original list 2)
        // - Index 2: [6, 7] (original list 3)
        let sliced = full_listview.slice(1..4)?;

        // Create sparse array with indices [0, 1] and length 5
        // Expected result:
        // - Index 0: [2, 3, 4] (from sliced[0])
        // - Index 1: [5] (from sliced[1])
        // - Index 2: null
        // - Index 3: null
        // - Index 4: null
        let indices = buffer![0u8, 1].into_array();
        // Extract only the values we need from the sliced array
        let values = sliced.slice(0..2)?;
        let sparse = Sparse::try_new(
            indices,
            values,
            5,
            Scalar::null(sliced.dtype().clone()),
            &mut ctx,
        )?;

        let expected = ListArray::from_iter_opt_slow::<u32, _, _>(
            [Some(vec![2i32, 3, 4]), Some(vec![5]), None, None, None],
            Arc::new(PType::I32.into()),
        )?;
        assert_arrays_eq!(sparse, expected, &mut ctx);

        Ok(())
    }

    /// Appending a sparse string array to either variable-binary builder must match its
    /// canonical decode exactly — across long, short (inlinable), and null fill values, null
    /// patch values, and a sliced array whose patch indices carry an offset.
    #[rstest]
    #[case::long_fill(Some("a fill value that is too long to inline"))]
    #[case::short_fill(Some("123"))]
    #[case::null_fill(None)]
    fn test_sparse_append_to_string_builders(#[case] fill: Option<&str>) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let long = "a patch value that is far too long to inline";
        let strings =
            <VarBinViewArray as FromIterator<_>>::from_iter([Some(long), None, Some("tiny")])
                .into_array();
        let fill_scalar = match fill {
            Some(value) => Scalar::from(value.to_owned()).into_nullable(),
            None => Scalar::null(DType::Utf8(Nullable)),
        };
        let array = Sparse::try_new(
            buffer![1u16, 4, 8].into_array(),
            strings,
            10,
            fill_scalar,
            &mut ctx,
        )?
        .into_array();

        let expected_values = [
            fill,
            Some(long),
            fill,
            fill,
            None,
            fill,
            fill,
            fill,
            Some("tiny"),
            fill,
        ];
        for (candidate, range) in [(array.clone(), 0..10), (array.slice(1..9)?, 1..9)] {
            let expected =
                VarBinViewArray::from_iter_nullable_str(expected_values[range].iter().copied());
            assert_arrays_eq!(candidate, expected, &mut ctx);

            let mut view_builder = VarBinViewBuilder::with_capacity_in(
                candidate.dtype().clone(),
                4,
                vortex_buffer::BufferAllocatorRef::statically_allocated(),
            );
            candidate.append_to_builder(&mut view_builder, &mut ctx)?;
            assert_arrays_eq!(view_builder.finish_into_varbinview(), expected, &mut ctx);

            let mut varbin_builder = VarBinBuilder::<i32>::new_in(
                candidate.dtype().clone(),
                vortex_buffer::BufferAllocatorRef::static_ref(),
            );
            candidate.append_to_builder(&mut varbin_builder, &mut ctx)?;
            assert_arrays_eq!(varbin_builder.finish_into_varbin(), expected, &mut ctx);
        }
        Ok(())
    }

    /// A fill value short enough to inline lives in its views; the canonical decode must not
    /// retain a data buffer nothing references.
    #[test]
    fn test_sparse_short_fill_pushes_no_buffer() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let strings = VarBinViewArray::from_iter_str(["hello", "goodbye"]);
        assert!(strings.data_buffers().is_empty());

        let array = Sparse::try_new(
            buffer![1u16, 3].into_array(),
            strings.into_array(),
            6,
            Scalar::from("123".to_owned()),
            &mut ctx,
        )?;

        let actual = array
            .as_array()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert!(
            actual.data_buffers().is_empty(),
            "an inlinable fill value must not push an unreferenced buffer"
        );

        let expected =
            VarBinViewArray::from_iter_str(["123", "hello", "123", "goodbye", "123", "123"]);
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }
}
