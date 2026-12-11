// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_array::RecordBatchReader;
use arrow_array::ffi_stream::RecordBatchStreamReader;
use arrow_array::make_array;
use arrow_data::ArrayData as ArrowArrayData;
use arrow_schema::DataType;
use arrow_schema::Field;
use itertools::Itertools;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use vortex::array::IntoArray;
use vortex::array::arrays::ChunkedArray;
use vortex::error::VortexError;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::PyArrayRef;
use crate::arrow::FromPyArrow;
use crate::classes::array_class;
use crate::classes::chunked_array_class;
use crate::classes::table_class;
use crate::dtype::check_arrow_import_dtype;
use crate::error::PyVortexError;
use crate::error::PyVortexResult;
use crate::session::session;

/// Convert an Arrow object to a Vortex array.
pub(super) fn from_arrow(obj: &Borrowed<'_, '_, PyAny>) -> PyVortexResult<PyArrayRef> {
    let py = obj.py();
    let pa_array = array_class(py)?;
    let chunked_array = chunked_array_class(py)?;
    let table = table_class(py)?;

    if obj.is_instance(pa_array)? {
        let arrow_array = ArrowArrayData::from_pyarrow(&obj.as_borrowed()).map(make_array)?;
        let is_nullable = arrow_array.is_nullable();
        let enc_array = session()
            .arrow()
            .from_arrow_array(arrow_array, is_nullable)?;
        check_arrow_import_dtype(enc_array.dtype())?;

        Ok(PyArrayRef::from(enc_array))
    } else if obj.is_instance(chunked_array)? {
        let chunks: Vec<Bound<PyAny>> = obj.getattr(intern!(py, "chunks"))?.extract()?;
        let arrow_chunks = chunks
            .iter()
            .map(|a| {
                ArrowArrayData::from_pyarrow(&a.as_borrowed())
                    .map(make_array)
                    .map_err(PyVortexError::from)
            })
            .collect::<PyVortexResult<Vec<_>>>()?;
        // One nullability for the whole array so every chunk shares a dtype.
        let is_nullable = arrow_chunks.iter().any(|a| a.is_nullable());
        let arrow_dtype = obj
            .getattr(intern!(py, "type"))
            .and_then(|v| DataType::from_pyarrow(&v.as_borrowed()))?;
        let dtype = session()
            .arrow()
            .from_arrow_field(&Field::new("_", arrow_dtype, is_nullable))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        check_arrow_import_dtype(&dtype)?;

        let encoded_chunks = arrow_chunks
            .into_iter()
            .map(|arrow_array| -> PyVortexResult<_> {
                let encoded = session()
                    .arrow()
                    .from_arrow_array(arrow_array, is_nullable)
                    .map_err(PyVortexError::from)?;
                if encoded.dtype() != &dtype {
                    return Err(vortex_err!(
                        "expected type: {} but instead got {}",
                        &dtype,
                        encoded.dtype()
                    )
                    .into());
                }
                Ok(encoded)
            });
        let expected_nchunks = encoded_chunks.size_hint().0;
        let array = encoded_chunks.process_results(|chunks| {
            // SAFETY: the iterator validates each converted chunk against the declared dtype.
            unsafe { ChunkedArray::new_unchecked_sized(chunks, dtype.clone(), expected_nchunks) }
        })?;
        Ok(PyArrayRef::from(array.into_array()))
    } else if obj.is_instance(table)? {
        let array_stream = RecordBatchStreamReader::from_pyarrow(&obj.as_borrowed())?;
        let dtype = session()
            .arrow()
            .from_arrow_schema(array_stream.schema().as_ref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        check_arrow_import_dtype(&dtype)?;

        let encoded_chunks = array_stream.into_iter().map(|b| {
            b.map_err(VortexError::from).and_then(|b| {
                let schema = b.schema();
                let encoded = session().arrow().from_arrow_record_batch(b, &schema)?;
                vortex_ensure_eq!(encoded.dtype(), &dtype);
                Ok(encoded)
            })
        });
        let expected_nchunks = encoded_chunks.size_hint().0;
        let array = encoded_chunks.process_results(|chunks| {
            // SAFETY: the iterator validates each converted batch against the stream's dtype.
            unsafe { ChunkedArray::new_unchecked_sized(chunks, dtype.clone(), expected_nchunks) }
        })?;
        Ok(PyArrayRef::from(array.into_array()))
    } else {
        Err(PyValueError::new_err("Cannot convert object to Vortex array").into())
    }
}
