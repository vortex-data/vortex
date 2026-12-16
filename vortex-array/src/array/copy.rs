// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Copy one row independently of the batch that contains it.
//!
//! A slice shares its buffers, and a nested builder keeps the children it receives.
//! Descend into the visible ranges before appending them so that a retained row owns
//! its data and a lazy child only executes where its parent is valid.

use std::ops::Range;

use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::ExtensionArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListViewArray;
use crate::arrays::MapArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::StructArray;
use crate::arrays::VarBinViewArray;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
use crate::builders::ArrayBuilder;
use crate::builders::VarBinViewBuilder;
use crate::builders::builder_with_capacity_in;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::scalar_fn::builtin::compare::comparable;
use crate::validity::Validity;

impl ArrayRef {
    /// Copies the row at `index` into an independent one-row array. Null parents
    /// hide their children, so hidden fixed-width slots receive default values.
    ///
    /// Returns an error for an out-of-bounds index, a dtype containing unions or
    /// variants, or a failure to evaluate visible data.
    pub fn copy_row(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        vortex_ensure!(
            index < self.len(),
            "expected a row index below {}, got {index}",
            self.len()
        );
        vortex_ensure!(
            comparable(self.dtype()),
            "cannot copy rows of {}",
            self.dtype()
        );

        copy_visible(&self.slice(index..index + 1)?, ctx)
    }
}

fn copy_visible(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    if !array.dtype().is_nested() && !matches!(array.dtype(), DType::Extension(_)) {
        return copy_ranges(array, array.len(), [(0, 0..array.len())], ctx);
    }

    match array.clone().execute::<Canonical>(ctx)? {
        Canonical::Struct(rows) => {
            let valid = rows.validity()?.execute_mask(rows.len(), ctx)?;
            let fields = rows
                .iter_unmasked_fields()
                .map(|field| copy_child(field, &valid, 1, ctx))
                .collect::<VortexResult<Vec<_>>>()?;

            Ok(StructArray::try_new(
                rows.names().clone(),
                fields,
                rows.len(),
                copy_validity(&valid, rows.dtype().nullability()),
            )?
            .into_array())
        }
        Canonical::FixedSizeList(lists) => {
            let valid = lists.validity()?.execute_mask(lists.len(), ctx)?;
            let elements = copy_child(lists.elements(), &valid, lists.list_size() as usize, ctx)?;

            Ok(FixedSizeListArray::try_new(
                elements,
                lists.list_size(),
                copy_validity(&valid, lists.dtype().nullability()),
                lists.len(),
            )?
            .into_array())
        }
        Canonical::List(lists) => Ok(copy_lists(lists, ctx)?.into_array()),
        Canonical::Map(map) => {
            let parts = map.into_data_parts();
            Ok(MapArray::try_new(parts.map_dtype, copy_lists(parts.entries, ctx)?)?.into_array())
        }
        Canonical::Extension(ext) => Ok(ExtensionArray::try_new(
            ext.ext_dtype().clone(),
            copy_visible(ext.storage_array(), ctx)?,
        )?
        .into_array()),
        other => vortex_bail!(
            "expected a nested array or extension, got {}",
            other.dtype()
        ),
    }
}

fn copy_validity(mask: &Mask, nullability: Nullability) -> Validity {
    match mask {
        Mask::Values(bits) => Validity::from(BitBufferMut::copy_from(bits.bit_buffer()).freeze()),
        _ => Validity::from_mask(mask.clone(), nullability),
    }
}

fn copy_child(
    child: &ArrayRef,
    valid: &Mask,
    width: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match valid {
        Mask::AllTrue(_) => copy_visible(child, ctx),
        Mask::AllFalse(_) => copy_ranges(child, child.len(), [], ctx),
        Mask::Values(bits) => {
            let runs = bits.slices().iter().map(|&(start, end)| {
                let start = start * width;
                (start, start..end * width)
            });

            copy_ranges(child, child.len(), runs, ctx)
        }
    }
}

/// Copies source ranges in destination order. Gaps in the destination correspond
/// to fixed-width slots hidden by a null parent.
fn copy_ranges(
    source: &ArrayRef,
    len: usize,
    ranges: impl IntoIterator<Item = (usize, Range<usize>)>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let mut builder = builder_with_capacity_in(source.dtype(), len, ctx.allocator());

    for (dest, range) in ranges {
        if range.is_empty() {
            continue;
        }

        if dest > builder.len() {
            builder.append_defaults(dest - builder.len());
        }

        let slice = source.slice(range)?;
        if let Some(binary) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>() {
            // Appending views would keep the source's entire byte heap alive.
            let array = slice.execute::<VarBinViewArray>(ctx)?;
            let valid = array.validity()?.execute_mask(array.len(), ctx)?;
            let views = array.resolved_views();
            for (i, valid) in valid.iter().enumerate() {
                if valid {
                    binary.append_value(views.bytes(i));
                } else {
                    binary.append_null();
                }
            }
        } else if slice.dtype().is_nested() || matches!(slice.dtype(), DType::Extension(_)) {
            copy_visible(&slice, ctx)?.append_to_builder(builder.as_mut(), ctx)?;
        } else {
            slice.append_to_builder(builder.as_mut(), ctx)?;
        }
    }

    if builder.len() < len {
        builder.append_defaults(len - builder.len());
    }

    Ok(builder.finish())
}

fn copy_lists(lists: ListViewArray, ctx: &mut ExecutionCtx) -> VortexResult<ListViewArray> {
    let valid = lists.validity()?.execute_mask(lists.len(), ctx)?;
    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let starts = lists
        .offsets()
        .cast(dtype.clone())?
        .execute::<PrimitiveArray>(ctx)?;
    let lengths = lists.sizes().cast(dtype)?.execute::<PrimitiveArray>(ctx)?;
    let mut offsets = vec![0u64; lists.len()];
    let mut sizes = vec![0u64; lists.len()];
    let mut views = Vec::new();

    for (i, (&start, &size)) in starts
        .as_slice::<u64>()
        .iter()
        .zip(lengths.as_slice::<u64>())
        .enumerate()
    {
        if valid.value(i) && size != 0 {
            let end = start
                .checked_add(size)
                .ok_or_else(|| vortex_err!("list end overflow"))?;
            vortex_ensure!(
                end <= lists.elements().len() as u64,
                "list end out of bounds"
            );
            views.push((usize::try_from(start)?, usize::try_from(end)?, i));
            sizes[i] = size;
        }
    }

    // Pack the union of the ranges. A repeated or overlapping view shares the
    // same elements in the copy, and interior gaps disappear.
    views.sort_unstable();
    let mut ranges: Vec<(usize, Range<usize>)> = Vec::new();
    let mut len = 0;
    for (start, end, i) in views {
        if let Some((dest, last)) = ranges.last_mut()
            && start <= last.end
        {
            offsets[i] = (*dest + (start - last.start)) as u64;
            if end > last.end {
                len += end - last.end;
                last.end = end;
            }
        } else {
            offsets[i] = len as u64;
            ranges.push((len, start..end));
            len += end - start;
        }
    }

    ListViewArray::try_new(
        copy_ranges(lists.elements(), len, ranges, ctx)?,
        PrimitiveArray::from_iter(offsets).into_array(),
        PrimitiveArray::from_iter(sizes).into_array(),
        copy_validity(&valid, lists.dtype().nullability()),
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::*;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeList;
    use crate::arrays::ListView;
    use crate::arrays::Struct;
    use crate::assert_arrays_eq;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn copy_skips_invalid_casts_under_null_structs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let field = buffer![1i32, -1, 3]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let structs = StructArray::try_new(
            ["a"].into(),
            vec![field],
            3,
            Validity::from_iter([true, false, true]),
        )?;
        let array = FixedSizeListArray::try_new(structs.into_array(), 3, Validity::NonNullable, 1)?
            .into_array();

        let row = array.copy_row(0, &mut ctx)?;
        let elements = row.as_::<FixedSizeList>().elements().as_::<Struct>();
        assert_arrays_eq!(
            elements.unmasked_field(0),
            buffer![1u8, 0, 3].into_array(),
            &mut ctx
        );
        assert!(elements.as_ref().is_invalid(1, &mut ctx)?);
        Ok(())
    }

    #[test]
    fn copy_reads_only_visible_children() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let field = buffer![-1i32, -2]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let array = StructArray::try_new(
            ["a"].into(),
            vec![field],
            2,
            Validity::from_iter([false, true]),
        )?
        .into_array();

        assert!(array.copy_row(0, &mut ctx)?.all_invalid(&mut ctx)?);
        assert!(array.copy_row(1, &mut ctx).is_err());
        assert!(array.copy_row(2, &mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn copy_packs_overlapping_views_and_releases_elements() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = buffer![1u32, 2, 3, 4, 5, 6, 7];
        let lists = ListViewArray::try_new(
            values.clone().into_array(),
            buffer![5u32, 0, 1].into_array(),
            buffer![2u32, 2, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let array = FixedSizeListArray::try_new(lists.into_array(), 3, Validity::NonNullable, 1)?
            .into_array();

        let row = array.copy_row(0, &mut ctx)?;
        assert_arrays_eq!(&row, &array, &mut ctx);
        drop(array);
        assert!(values.try_into_mut().is_ok());
        let lists = row.as_::<FixedSizeList>().elements().as_::<ListView>();
        assert_arrays_eq!(
            lists.elements(),
            buffer![1u32, 2, 3, 6, 7].into_array(),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn copy_releases_out_of_line_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            VarBinViewArray::from_iter_str(["a long string for the heap", &"x".repeat(8192)]);
        let bytes = array.buffer(0).clone();
        let row = array.into_array().copy_row(0, &mut ctx)?;

        assert!(bytes.try_into_mut().is_ok());
        assert_eq!(
            row.execute_scalar(0, &mut ctx)?,
            "a long string for the heap".into()
        );
        Ok(())
    }
}
