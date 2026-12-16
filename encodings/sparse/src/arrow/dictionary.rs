// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export [`Sparse`] arrays to Arrow dictionary types without expanding or hashing the fill value.

use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ArrowTypeKind;
use vortex_arrow::ExecuteArrowExt;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::Sparse;
use crate::SparseExt;

/// Register the Sparse dictionary exporter with `session`.
pub(super) fn register(session: &VortexSession) {
    let kind = ArrowTypeKind::of(&DataType::Dictionary(
        Box::new(DataType::Int32),
        Box::new(DataType::Null),
    ));
    session
        .arrow()
        .register_encoding_exporter(kind, Sparse.id(), export_sparse_dictionary);
}

/// Export a [`Sparse`] array to the dictionary `data_type` by rewriting it to a [`DictArray`].
/// Hands back any other array.
fn export_sparse_dictionary(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let dict = match array.as_opt::<Sparse>() {
        Some(sparse) => sparse_to_dict(sparse, ctx)?,
        None => None,
    };
    let Some(dict) = dict else {
        return Ok(ArrowExport::Unsupported(array));
    };
    let field = Field::new("", data_type.clone(), array.dtype().is_nullable());
    dict.execute_arrow_with_options(Some(&field), options, ctx)
        .map(ArrowExport::Exported)
}

/// Rewrite a [`Sparse`] array to a [`DictArray`] whose values are the fill value (unless null)
/// followed by the patch values. Returns `None` when the codes would not fit `u32`.
fn sparse_to_dict(
    array: ArrayView<'_, Sparse>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let patches = array.patches();
    let k = patches.values().len();
    let Some(k_u32) = u32::try_from(k).ok().filter(|&k| k < u32::MAX) else {
        return Ok(None);
    };
    let fill = array.fill_scalar();
    let (codes, values) = if fill.is_null() {
        let code_patches = patches.clone().map_values(|_| {
            Ok(
                PrimitiveArray::new((0..k_u32).collect::<Buffer<u32>>(), Validity::AllValid)
                    .into_array(),
            )
        })?;
        let codes = Sparse::try_new_from_patches(
            code_patches,
            Scalar::null(DType::Primitive(PType::U32, Nullability::Nullable)),
        )?;
        (codes, patches.values().clone())
    } else {
        let code_patches = patches
            .clone()
            .map_values(|_| Ok(PrimitiveArray::from_iter(1..=k_u32).into_array()))?;
        let codes = Sparse::try_new_from_patches(code_patches, Scalar::from(0u32))?;
        let values = ChunkedArray::try_new(
            vec![
                ConstantArray::new(fill.clone(), 1).into_array(),
                patches.values().clone(),
            ],
            array.dtype().clone(),
        )?
        .into_array();
        (codes, values)
    };
    // Materialize the codes, or the SparseCodes parent-reduce rule rewrites the Dict back into a
    // Sparse.
    let codes = codes.into_array().execute::<PrimitiveArray>(ctx)?;
    Ok(Some(
        DictArray::try_new(codes.into_array(), values)?.into_array(),
    ))
}

#[cfg(test)]
mod tests {
    use arrow_array::Array as _;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::DictionaryArray;
    use arrow_array::types::Int32Type;
    use arrow_cast::cast;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::VortexSessionExecute;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::super::tests::session;
    use super::super::tests::sparse_utf8;

    fn dict_utf8() -> DataType {
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    }

    /// Export `array` to the dictionary target, check it against the flat export, and return it.
    fn export_checked(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrowArrayRef> {
        let nullable = array.dtype().is_nullable();
        let exported = array
            .clone()
            .execute_arrow(Some(&Field::new("", dict_utf8(), nullable)), ctx)?;
        assert_eq!(exported.data_type(), &dict_utf8());
        let flat = array
            .clone()
            .execute_arrow(Some(&Field::new("", DataType::Utf8, nullable)), ctx)?;
        assert_eq!(&cast(&exported, &DataType::Utf8)?, &flat);
        Ok(exported)
    }

    fn as_dict(arrow: &ArrowArrayRef) -> VortexResult<&DictionaryArray<Int32Type>> {
        arrow
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .ok_or_else(|| vortex_err!("expected a DictionaryArray"))
    }

    #[test]
    fn sparse_exports_dictionary() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, _) = sparse_utf8(Some("fill"), 0, &session)?;
        let exported = export_checked(&array, &mut ctx)?;
        let dict = as_dict(&exported)?;
        assert_eq!(dict.values().len(), 5);
        assert_eq!(dict.keys().null_count(), 0);
        Ok(())
    }

    #[test]
    fn sparse_exports_dictionary_null_fill() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, _) = sparse_utf8(None, 0, &session)?;
        let exported = export_checked(&array, &mut ctx)?;
        let dict = as_dict(&exported)?;
        assert_eq!(dict.values().len(), 4);
        assert_eq!(dict.keys().null_count(), 5);
        Ok(())
    }

    #[test]
    fn sparse_exports_dictionary_offset_patches() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, _) = sparse_utf8(Some("fill"), 1_000_000, &session)?;
        export_checked(&array, &mut ctx)?;
        Ok(())
    }

    #[test]
    fn sparse_exports_dictionary_all_slices() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        for (fill, offset) in [(None, 0), (Some("fill"), 0), (Some("fill"), 1_000_000)] {
            let (array, _) = sparse_utf8(fill, offset, &session)?;
            for start in 0..=9 {
                for end in start..=9 {
                    if start == end {
                        continue;
                    }
                    export_checked(&array.slice(start..end)?, &mut ctx)?;
                }
            }
        }
        Ok(())
    }
}
