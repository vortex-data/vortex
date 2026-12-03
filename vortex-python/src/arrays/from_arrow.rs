// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_array::RecordBatchReader;
use arrow_array::ffi_stream::RecordBatchStreamReader;
use arrow_array::make_array;
use arrow_data::ArrayData as ArrowArrayData;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use itertools::Itertools;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::ChunkedArray;
use vortex::dtype::DType;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure_eq;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::PyArrayRef;
use crate::arrow::FromPyArrow;
use crate::classes::array_class;
use crate::classes::chunked_array_class;
use crate::classes::table_class;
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
        let field = arrow_field(obj, arrow_array.is_nullable())?;
        let enc_array = session().arrow().from_arrow_array(arrow_array, &field)?;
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
        let field = arrow_field(obj, is_nullable)?;
        let declared = (!has_ordered_dictionary(&field))
            .then(|| session().arrow().from_arrow_field(&field))
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (dtype, encoded_chunks) = with_chunk_dtype(
            declared,
            arrow_chunks
                .into_iter()
                .map(|arrow_array| session().arrow().from_arrow_array(arrow_array, &field)),
        )?;
        let encoded_chunks = encoded_chunks.map(|chunk| chunk.map_err(PyVortexError::from));
        let expected_nchunks = encoded_chunks.size_hint().0;
        let array = encoded_chunks.process_results(|chunks| {
            // SAFETY: the iterator validates each converted chunk against the declared dtype.
            unsafe { ChunkedArray::new_unchecked_sized(chunks, dtype.clone(), expected_nchunks) }
        })?;
        Ok(PyArrayRef::from(array.into_array()))
    } else if obj.is_instance(table)? {
        let array_stream = RecordBatchStreamReader::from_pyarrow(&obj.as_borrowed())?;
        let (dtype, encoded_chunks) = import_record_batches(array_stream)?;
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

/// Returns the root field of the pyarrow array or chunked array `obj`.
///
/// The imported Arrow data type does not say whether a root dictionary is ordered, so the field
/// takes that from `obj.type`.
fn arrow_field(obj: &Borrowed<'_, '_, PyAny>, nullable: bool) -> PyResult<Field> {
    let arrow_type = obj.getattr(intern!(obj.py(), "type"))?;
    let field = Field::from_pyarrow(&arrow_type.as_borrowed())?;
    Ok(Field::new("", field.data_type().clone(), nullable)
        .with_dict_is_ordered(field.dict_is_ordered() == Some(true)))
}

/// Imports a stream of Arrow record batches, returning the dtype of the imported batches.
///
/// See [`with_chunk_dtype`] for streams whose schema has an ordered dictionary.
pub(crate) fn import_record_batches(
    stream: RecordBatchStreamReader,
) -> PyVortexResult<(
    DType,
    impl Iterator<Item = VortexResult<ArrayRef>> + Send + 'static,
)> {
    let schema = stream.schema();
    let declared = (!schema_has_ordered_dictionary(&schema))
        .then(|| session().arrow().from_arrow_schema(&schema))
        .transpose()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let batches = stream.map(|batch| {
        let batch = batch.map_err(VortexError::from)?;
        let schema = batch.schema();
        session().arrow().from_arrow_record_batch(batch, &schema)
    });

    with_chunk_dtype(declared, batches)
}

/// Returns whether any field of `schema` is or holds an ordered dictionary.
pub(crate) fn schema_has_ordered_dictionary(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|field| has_ordered_dictionary(field))
}

/// Returns whether `field` is an ordered dictionary or holds one at any depth.
fn has_ordered_dictionary(field: &Field) -> bool {
    field.dict_is_ordered() == Some(true) || child_has_ordered_dictionary(field.data_type())
}

fn child_has_ordered_dictionary(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields.iter().any(|field| has_ordered_dictionary(field)),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| has_ordered_dictionary(field)),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _)
        | DataType::RunEndEncoded(_, field) => has_ordered_dictionary(field),
        DataType::Dictionary(_, values) => child_has_ordered_dictionary(values),
        _ => false,
    }
}

/// Returns the dtype of the imported `chunks`, and the chunks, each checked to have that dtype.
///
/// The dtype is `declared` if the Arrow type gives it. An ordered dictionary of strings, such as
/// a Polars `Enum`, imports as `vortex.enum`, whose variants only the dictionary values of the
/// data hold. So with no `declared` dtype, the dtype is that of the first chunk, and a later chunk
/// whose dictionary values differ fails.
fn with_chunk_dtype(
    declared: Option<DType>,
    mut chunks: impl Iterator<Item = VortexResult<ArrayRef>>,
) -> PyVortexResult<(DType, impl Iterator<Item = VortexResult<ArrayRef>>)> {
    let (dtype, first) = match declared {
        Some(dtype) => (dtype, None),
        None => {
            let first = chunks.next().transpose()?.ok_or_else(|| {
                PyValueError::new_err(
                    "Cannot import Arrow data with no batches that has an ordered dictionary: \
                     its variants are only known from the dictionary values of a batch",
                )
            })?;
            (first.dtype().clone(), Some(first))
        }
    };

    let expected = dtype.clone();
    let chunks = first.map(Ok).into_iter().chain(chunks).map(move |chunk| {
        let chunk = chunk?;
        vortex_ensure_eq!(
            chunk.dtype(),
            &expected,
            "Every Arrow batch must import with the same dtype, so an ordered dictionary must \
             have the same dictionary values in every batch"
        );
        Ok(chunk)
    });

    Ok((dtype, chunks))
}
