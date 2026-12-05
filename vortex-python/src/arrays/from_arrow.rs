// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::LargeStringArray;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchReader;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::ffi_stream::RecordBatchStreamReader;
use arrow_array::make_array;
use arrow_data::ArrayData as ArrowArrayData;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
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
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::PyArrayRef;
use crate::arrow::FromPyArrow;
use crate::arrow::array_data_and_field_from_pyarrow;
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
        let (data, field) = array_data_and_field_from_pyarrow(obj)?;
        let arrow_array = make_array(data);
        let field = field.with_nullable(arrow_array.is_nullable());
        let enc_array = session().arrow().from_arrow_array(arrow_array, &field)?;
        Ok(PyArrayRef::from(enc_array))
    } else if obj.is_instance(chunked_array)? {
        let chunks: Vec<Bound<PyAny>> = obj.getattr(intern!(py, "chunks"))?.extract()?;
        let arrow_chunks = chunks
            .iter()
            .map(|a| {
                array_data_and_field_from_pyarrow(&a.as_borrowed())
                    .map(|(data, _)| make_array(data))
                    .map_err(PyVortexError::from)
            })
            .collect::<PyVortexResult<Vec<_>>>()?;
        // One nullability for the whole array so every chunk shares a dtype.
        let is_nullable = arrow_chunks.iter().any(|a| a.is_nullable());
        let arrow_type = obj.getattr(intern!(py, "type"))?;
        let field = Field::from_pyarrow(&arrow_type.as_borrowed())?.with_nullable(is_nullable);
        let declared = (!has_ordered_dictionary(&field))
            .then(|| session().arrow().from_arrow_field(&field))
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (dtype, encoded_chunks) = with_chunk_dtype(
            declared,
            arrow_chunks
                .into_iter()
                .map(|arrow_array| session().arrow().from_arrow_array(arrow_array, &field)),
            || {
                Err(
                    PyValueError::new_err("Cannot import an ordered dictionary without any chunks")
                        .into(),
                )
            },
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

    with_chunk_dtype(declared, batches, move || {
        dtype_from_empty_polars_stream(&schema)
    })
}

/// Recovers the dtype of a zero-batch stream using Polars metadata in place of dictionary values.
fn dtype_from_empty_polars_stream(schema: &SchemaRef) -> PyVortexResult<DType> {
    let columns = schema
        .fields()
        .iter()
        .map(|field| empty_array_with_enum_values(field).map(make_array))
        .collect::<VortexResult<Vec<_>>>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let batch = RecordBatch::try_new(Arc::clone(schema), columns).map_err(VortexError::from)?;
    let empty = session().arrow().from_arrow_record_batch(batch, schema)?;
    Ok(empty.dtype().clone())
}

/// Synthesizes the missing dictionary values so the normal Arrow importer can recover the dtype.
fn empty_array_with_enum_values(field: &Field) -> VortexResult<ArrowArrayData> {
    let data = ArrowArrayData::new_empty(field.data_type());
    let children = match field.data_type() {
        DataType::Dictionary(_, values_type) if field.dict_is_ordered() == Some(true) => {
            vec![polars_dictionary_values(field, values_type)?]
        }
        DataType::Dictionary(_, values_type) => {
            let values = Field::new("", values_type.as_ref().clone(), true);
            vec![empty_array_with_enum_values(&values)?]
        }
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| empty_array_with_enum_values(field))
            .collect::<VortexResult<Vec<_>>>()?,
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _) => vec![empty_array_with_enum_values(child)?],
        DataType::RunEndEncoded(ends, values) => vec![
            ArrowArrayData::new_empty(ends.data_type()),
            empty_array_with_enum_values(values)?,
        ],
        _ => return Ok(data),
    };
    Ok(data.into_builder().child_data(children).build()?)
}

fn polars_dictionary_values(field: &Field, values_type: &DataType) -> VortexResult<ArrowArrayData> {
    let mut encoded = field
        .metadata()
        .get("_PL_ENUM_VALUES2")
        .map(String::as_str)
        .ok_or_else(|| {
            vortex_err!(
                "Cannot import ordered dictionary '{}' without batches or _PL_ENUM_VALUES2 metadata",
                field.name()
            )
        })?;
    // Polars prefixes each variant with its UTF-8 byte length followed by a semicolon.
    let invalid_metadata =
        || vortex_err!("Invalid _PL_ENUM_VALUES2 metadata for '{}'", field.name());
    let mut variants = Vec::new();
    while !encoded.is_empty() {
        let (len, values) = encoded.split_once(';').ok_or_else(invalid_metadata)?;
        let len = len.parse::<usize>().map_err(|_| invalid_metadata())?;
        let (variant, rest) = values.split_at_checked(len).ok_or_else(invalid_metadata)?;
        variants.push(variant);
        encoded = rest;
    }

    let data = match values_type {
        DataType::Utf8 => StringArray::from(variants).into_data(),
        DataType::LargeUtf8 => LargeStringArray::from(variants).into_data(),
        DataType::Utf8View => StringViewArray::from(variants).into_data(),
        _ => vortex_bail!("_PL_ENUM_VALUES2 requires string dictionary values, got {values_type}"),
    };
    Ok(data)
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
/// a Polars `Enum`, imports as `vortex.enum`. With no `declared` dtype, take it from the first
/// chunk's dictionary values. Only call `empty_dtype` if there are no chunks.
fn with_chunk_dtype(
    declared: Option<DType>,
    mut chunks: impl Iterator<Item = VortexResult<ArrayRef>>,
    empty_dtype: impl FnOnce() -> PyVortexResult<DType>,
) -> PyVortexResult<(DType, impl Iterator<Item = VortexResult<ArrayRef>>)> {
    let (dtype, first) = match declared {
        Some(dtype) => (dtype, None),
        None => match chunks.next().transpose()? {
            Some(first) => (first.dtype().clone(), Some(first)),
            None => (empty_dtype()?, None),
        },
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
