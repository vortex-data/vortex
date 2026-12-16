// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export [`Sparse`] arrays to Arrow run-end encoded types without expanding the fill value.

use arrow_schema::DataType;
use arrow_schema::Field;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ArrowTypeKind;
use vortex_arrow::ExecuteArrowExt;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::Sparse;
use crate::SparseExt;

mod dictionary;

/// Register the Sparse Arrow exporters with `session`.
pub(crate) fn register_arrow_exporters(session: &VortexSession) {
    session.arrow().register_encoding_exporter(
        ArrowTypeKind::run_end_encoded(),
        Sparse.id(),
        export_sparse_runs,
    );
    dictionary::register(session);
}

/// Export a [`Sparse`] array to the run-end `data_type`, with one run per gap between patches
/// and one per patch. Hands back any other array.
fn export_sparse_runs(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let Some(sparse) = array.as_opt::<Sparse>() else {
        return Ok(ArrowExport::Unsupported(array));
    };
    let runs = sparse_runs(sparse, ctx)?;
    let field = Field::new("", data_type.clone(), array.dtype().is_nullable());
    runs.execute_arrow_with_options(Some(&field), options, ctx)
        .map(ArrowExport::Exported)
}

/// Build a [`RunEnd`] array whose values are the fill value for gaps and the patch values.
fn sparse_runs(array: ArrayView<'_, Sparse>, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let patches = array.patches();
    let indices = patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let (ends, selectors) = match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
        patch_runs(indices.as_slice::<I>(), patches.offset(), array.len())?
    });
    let values = ChunkedArray::try_new(
        [
            ConstantArray::new(array.fill_scalar().clone(), 1).into_array(),
            patches.values().clone(),
        ],
        array.dtype().clone(),
    )?
    .into_array()
    .take(selectors.into_array())?;
    // SAFETY: patch_runs emits strictly increasing ends through len, with one selector per end.
    Ok(unsafe { RunEnd::new_unchecked(ends.into_array(), values, 0, array.len()) }.into_array())
}

/// Run ends and selectors into `[fill, patch values...]`: gaps select 0, patch `i` selects `i + 1`.
fn patch_runs<I: UnsignedPType>(
    indices: &[I],
    offset: usize,
    len: usize,
) -> VortexResult<(BufferMut<u64>, BufferMut<u64>)> {
    let capacity = indices.len().saturating_mul(2).saturating_add(1).min(len);
    let mut ends = BufferMut::with_capacity(capacity);
    let mut selectors = BufferMut::with_capacity(capacity);
    let mut previous_end = 0;
    for (patch, &index) in indices.iter().enumerate() {
        let index = index
            .to_usize()
            .and_then(|index| index.checked_sub(offset))
            .ok_or_else(|| vortex_err!("Patch index is outside the logical array"))?;
        vortex_ensure!(
            index >= previous_end && index < len,
            "Patch indices must increase within the logical array"
        );
        if index > previous_end {
            ends.push(index as u64);
            selectors.push(0);
        }
        previous_end = index + 1;
        ends.push(previous_end as u64);
        selectors.push(patch as u64 + 1);
    }
    if previous_end < len {
        ends.push(len as u64);
        selectors.push(0);
    }
    Ok((ends, selectors))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Array as _;
    use arrow_array::ArrayRef as ArrowArrayRef;
    use arrow_array::RunArray;
    use arrow_array::StringArray;
    use arrow_array::types::Int32Type;
    use arrow_cast::cast;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::Scalar;
    use vortex_arrow::ExecuteArrowExt;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;

    use crate::Sparse;

    pub(super) fn session() -> VortexSession {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    }

    fn ree_utf8() -> DataType {
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Utf8, true)),
        )
    }

    /// A 9-row Utf8 sparse array with patches at 0, 2, 3 and 8 (the one at 2 is null), and its
    /// expected values.
    pub(super) fn sparse_utf8(
        fill: Option<&'static str>,
        offset: u64,
        session: &VortexSession,
    ) -> VortexResult<(ArrayRef, Vec<Option<&'static str>>)> {
        let mut ctx = session.create_execution_ctx();
        let patches = Patches::new(
            9,
            usize::try_from(offset)?,
            buffer![offset, offset + 2, offset + 3, offset + 8].into_array(),
            VarBinViewArray::from_iter_nullable_str([
                Some("edge"),
                None,
                Some("fill"),
                Some("tail"),
            ])
            .into_array(),
            None,
            &mut ctx,
        )?;
        let fill_scalar = fill.map_or_else(
            || Scalar::null(DType::Utf8(Nullable)),
            |value| Scalar::utf8(value, Nullable),
        );
        let array = Sparse::try_new_from_patches(patches, fill_scalar)?.into_array();
        let expected = vec![
            Some("edge"),
            fill,
            None,
            Some("fill"),
            fill,
            fill,
            fill,
            fill,
            Some("tail"),
        ];
        Ok((array, expected))
    }

    fn assert_utf8_values(arrow: &ArrowArrayRef, expected: &[Option<&str>]) -> VortexResult<()> {
        let flat = cast(arrow, &DataType::Utf8)?;
        let expected: ArrowArrayRef = Arc::new(StringArray::from(expected.to_vec()));
        assert_eq!(&flat, &expected);
        Ok(())
    }

    #[test]
    fn sparse_exports_runs() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, expected) = sparse_utf8(Some("fill"), 0, &session)?;
        let field = Field::new("", ree_utf8(), true);
        let arrow = array.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(arrow.data_type(), &ree_utf8());
        // Runs: [edge], [fill], [null], [fill], [fill x4], [tail].
        let runs = arrow
            .as_any()
            .downcast_ref::<RunArray<Int32Type>>()
            .ok_or_else(|| vortex_err!("expected a RunArray"))?;
        assert_eq!(runs.run_ends().values().len(), 6);
        assert_utf8_values(&arrow, &expected)
    }

    #[test]
    fn sparse_exports_null_fill() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, expected) = sparse_utf8(None, 0, &session)?;
        let field = Field::new("", ree_utf8(), true);
        let arrow = array.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(arrow.data_type(), &ree_utf8());
        assert_utf8_values(&arrow, &expected)
    }

    #[test]
    fn sparse_exports_offset_patches() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let (array, expected) = sparse_utf8(Some("fill"), 1_000_000, &session)?;
        let field = Field::new("", ree_utf8(), true);
        let arrow = array.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(arrow.data_type(), &ree_utf8());
        assert_utf8_values(&arrow, &expected)
    }

    #[test]
    fn sparse_exports_all_slices() -> VortexResult<()> {
        let session = session();
        let mut ctx = session.create_execution_ctx();
        let field = Field::new("", ree_utf8(), true);
        for (fill, offset) in [(None, 0), (Some("fill"), 0), (Some("fill"), 1_000_000)] {
            let (array, expected) = sparse_utf8(fill, offset, &session)?;
            for start in 0..=9 {
                for end in start..=9 {
                    let arrow = array
                        .slice(start..end)?
                        .execute_arrow(Some(&field), &mut ctx)?;
                    assert_eq!(arrow.data_type(), &ree_utf8());
                    assert_utf8_values(&arrow, &expected[start..end])?;
                }
            }
        }
        Ok(())
    }
}
