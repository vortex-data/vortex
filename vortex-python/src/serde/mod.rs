// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(crate) mod context;
mod ipc;
pub(crate) mod parts;

use bytes::Bytes;
use pyo3::Bound;
use pyo3::Python;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::types::PyDict;
use vortex::array::ArrayRef;
use vortex::dtype::DType;
use vortex::ipc::messages::CustomMetadata;
use vortex::ipc::messages::DecoderMessage;
use vortex::ipc::messages::EncoderMessage;
use vortex::ipc::messages::MessageDecoder;
use vortex::ipc::messages::MessageEncoder;
use vortex::ipc::messages::PollRead;
use vortex::session::VortexSession;

use crate::arrays::PyArrayRef;
use crate::error::PyVortexResult;
use crate::install_module;
use crate::serde::context::PyArrayContext;
use crate::serde::context::PyReadContext;
use crate::serde::parts::PySerializedArray;
use crate::session::session;

type PyIpcArrayBuffers = (Vec<Vec<u8>>, Vec<Vec<u8>>);
type DecodedArray = (ArrayRef, Option<CustomMetadata>, Option<CustomMetadata>);
type PyMetadata<'py> = Option<Bound<'py, PyDict>>;

fn extract_metadata(mapping: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CustomMetadata>> {
    let Some(mapping) = mapping else {
        return Ok(None);
    };
    let mut metadata = Vec::new();
    for item in mapping.call_method0("items")?.try_iter()? {
        let (key, value) = item?.extract::<(Bound<PyBytes>, Bound<PyBytes>)>()?;
        metadata.push((
            Bytes::copy_from_slice(key.as_bytes()),
            Bytes::copy_from_slice(value.as_bytes()),
        ));
    }
    Ok(Some(metadata))
}

fn metadata_dict<'py>(
    py: Python<'py>,
    metadata: Option<&CustomMetadata>,
) -> PyResult<PyMetadata<'py>> {
    let Some(entries) = metadata else {
        return Ok(None);
    };
    let dict = PyDict::new(py);
    for (key, value) in entries {
        // Match pyarrow.KeyValueMetadata.to_dict() for repeated keys.
        dict.set_default(key.as_ref(), value.as_ref())?;
    }
    Ok(Some(dict))
}

/// Register serde functions and classes.
pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "serde")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.serde", &m)?;

    m.add_class::<PySerializedArray>()?;
    m.add_class::<PyArrayContext>()?;
    m.add_class::<PyReadContext>()?;
    m.add_class::<ipc::StreamReader>()?;
    m.add_class::<ipc::StreamWriter>()?;
    m.add_function(wrap_pyfunction!(encode_ipc_array_buffers, &m)?)?;
    m.add_function(wrap_pyfunction!(decode_ipc_array, &m)?)?;
    m.add_function(wrap_pyfunction!(decode_ipc_array_buffers, &m)?)?;
    m.add_function(wrap_pyfunction!(
        decode_ipc_array_buffers_with_metadata,
        &m
    )?)?;

    Ok(())
}

/// Encode array and dtype buffers with optional byte-to-byte metadata on each message.
#[pyfunction]
#[pyo3(signature = (array, *, array_metadata=None, stream_metadata=None))]
fn encode_ipc_array_buffers(
    py: Python,
    array: PyArrayRef,
    array_metadata: Option<&Bound<'_, PyAny>>,
    stream_metadata: Option<&Bound<'_, PyAny>>,
) -> PyVortexResult<PyIpcArrayBuffers> {
    let array_metadata = extract_metadata(array_metadata)?;
    let stream_metadata = extract_metadata(stream_metadata)?;
    let session = session();
    let array = array.into_inner();
    py.detach(move || {
        let mut encoder = MessageEncoder::new(session.clone());
        let array_buffers = encoder
            .encode_with_metadata(EncoderMessage::Array(&array), array_metadata.as_ref())?
            .iter()
            .map(|buffer| buffer.to_vec())
            .collect();
        let dtype_buffers = encoder
            .encode_with_metadata(
                EncoderMessage::DType(array.dtype()),
                stream_metadata.as_ref(),
            )?
            .iter()
            .map(|buffer| buffer.to_vec())
            .collect();
        Ok((array_buffers, dtype_buffers))
    })
}

/// Decode a Vortex array from IPC-encoded bytes.
///
/// This function decodes both the dtype and array messages from IPC format
/// and returns the reconstructed array.
///
/// Parameters
/// ----------
/// array_bytes : bytes
///     The IPC-encoded array message
/// dtype_bytes : bytes
///     The IPC-encoded dtype message
///
/// Returns
/// -------
/// Array
///     The decoded Vortex array
#[pyfunction]
#[pyo3(signature = (array_bytes, dtype_bytes))]
fn decode_ipc_array(
    py: Python,
    array_bytes: Vec<u8>,
    dtype_bytes: Vec<u8>,
) -> PyVortexResult<PyArrayRef> {
    let session = session();
    let (array, ..) =
        py.detach(move || decode_ipc_array_from_bytes(array_bytes, dtype_bytes, session))?;
    Ok(PyArrayRef::from(array))
}

fn decode_ipc_array_from_bytes(
    array_bytes: Vec<u8>,
    dtype_bytes: Vec<u8>,
    session: &VortexSession,
) -> PyVortexResult<DecodedArray> {
    let mut decoder = MessageDecoder::default();

    let mut dtype_buf = Bytes::from(dtype_bytes);
    let dtype = match decoder.read_next(&mut dtype_buf)? {
        PollRead::Some(DecoderMessage::DType(dtype)) => dtype,
        PollRead::Some(_) => {
            return Err(PyValueError::new_err("Expected DType message").into());
        }
        PollRead::NeedMore(_) => {
            return Err(PyValueError::new_err("Incomplete DType message").into());
        }
    };
    let dtype = DType::from_flatbuffer(dtype, session)?;
    let stream_metadata = decoder.take_custom_metadata();

    let mut array_buf = Bytes::from(array_bytes);
    let array = match decoder.read_next(&mut array_buf)? {
        PollRead::Some(DecoderMessage::Array((parts, ctx, row_count))) => {
            parts.decode(&dtype, row_count, &ctx, session)?
        }
        PollRead::Some(_) => {
            return Err(PyValueError::new_err("Expected Array message").into());
        }
        PollRead::NeedMore(_) => {
            return Err(PyValueError::new_err("Incomplete Array message").into());
        }
    };

    Ok((array, decoder.take_custom_metadata(), stream_metadata))
}

/// Decode a Vortex array from IPC-encoded buffer protocol objects
///
/// This function accepts lists of buffer protocol objects (memoryviews) and decodes
/// them without copying by using PyO3's buffer protocol support.
///
/// Parameters
/// ----------
/// array_buffers : list of buffer protocol objects
///     List of IPC-encoded array message buffers
/// dtype_buffers : list of buffer protocol objects
///     List of IPC-encoded dtype message buffers
///
/// Returns
/// -------
/// Array
///     The decoded Vortex array
#[pyfunction]
#[pyo3(signature = (array_buffers, dtype_buffers))]
fn decode_ipc_array_buffers<'py>(
    py: Python<'py>,
    array_buffers: Vec<Bound<'py, PyAny>>,
    dtype_buffers: Vec<Bound<'py, PyAny>>,
) -> PyVortexResult<PyArrayRef> {
    let dtype_bytes = concat_buffers(py, &dtype_buffers)?;
    let array_bytes = concat_buffers(py, &array_buffers)?;
    decode_ipc_array(py, array_bytes, dtype_bytes)
}

/// Return the decoded array, its metadata and the stream metadata, in that order.
#[pyfunction]
fn decode_ipc_array_buffers_with_metadata<'py>(
    py: Python<'py>,
    array_buffers: Vec<Bound<'py, PyAny>>,
    dtype_buffers: Vec<Bound<'py, PyAny>>,
) -> PyVortexResult<(PyArrayRef, PyMetadata<'py>, PyMetadata<'py>)> {
    let dtype_bytes = concat_buffers(py, &dtype_buffers)?;
    let array_bytes = concat_buffers(py, &array_buffers)?;
    let session = session();
    let (array, array_metadata, stream_metadata) =
        py.detach(move || decode_ipc_array_from_bytes(array_bytes, dtype_bytes, session))?;
    Ok((
        PyArrayRef::from(array),
        metadata_dict(py, array_metadata.as_ref())?,
        metadata_dict(py, stream_metadata.as_ref())?,
    ))
}

/// Concatenate buffer protocol objects into one contiguous byte vector.
fn concat_buffers(py: Python, objs: &[Bound<PyAny>]) -> PyResult<Vec<u8>> {
    let buffers = objs
        .iter()
        .map(PyBuffer::<u8>::get)
        .collect::<PyResult<Vec<_>>>()?;
    let mut bytes = vec![0u8; buffers.iter().map(|b| b.item_count()).sum()];
    let mut offset = 0;
    for buffer in &buffers {
        if !buffer.is_c_contiguous() {
            return Err(PyValueError::new_err("Buffer is not contiguous"));
        }
        let end = offset + buffer.item_count();
        // A single memcpy per buffer, rather than reading it cell by cell.
        buffer.copy_to_slice(py, &mut bytes[offset..end])?;
        offset = end;
    }
    Ok(bytes)
}
