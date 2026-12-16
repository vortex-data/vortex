// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sequential IPC over caller-owned Python binary streams.

use std::error::Error;
use std::io;
use std::io::Read;

use pyo3::exceptions::PyBlockingIOError;
use pyo3::exceptions::PyOSError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use vortex::array::iter::ArrayIterator;
use vortex::dtype::DType;
use vortex::error::VortexError;
use vortex::ipc::iterator::SyncIPCReader;
use vortex::ipc::messages::EncoderMessage;
use vortex::ipc::messages::SyncMessageWriter;

use super::PyMetadata;
use super::extract_metadata;
use super::metadata_dict;
use crate::arrays::PyArrayRef;
use crate::dtype::PyDType;
use crate::error::PyVortexError;
use crate::error::PyVortexResult;
use crate::session::session;
use crate::writable::PyWritable;

struct StreamInput(Py<PyAny>);

impl Read for StreamInput {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        Python::attach(|py| {
            let result = self.0.bind(py).call1((buf.len(),))?;
            // Nonblocking RawIOBase.read() can return None when no data is available.
            if result.is_none() {
                return Err(PyBlockingIOError::new_err("read() would block"));
            }
            let bytes = result.cast::<PyBytes>()?.as_bytes();
            if bytes.len() > buf.len() {
                return Err(PyValueError::new_err(
                    "read() returned more bytes than requested",
                ));
            }
            buf[..bytes.len()].copy_from_slice(bytes);
            Ok(bytes.len())
        })
        .map_err(io::Error::from)
    }
}

// io::Error::source() skips the wrapped exception. Recover it so callers can retry a read.
fn read_error(py: Python, err: VortexError) -> PyVortexError {
    if let Some(io_err) = err.source().and_then(|e| e.downcast_ref::<io::Error>())
        && let Some(cause) = io_err.get_ref().and_then(|e| e.downcast_ref::<PyErr>())
        && cause.is_instance_of::<PyOSError>(py)
    {
        return cause.clone_ref(py).into();
    }
    err.into()
}

/// Read a binary IPC stream as (array, metadata) pairs until EOF.
///
/// During iteration, retry next() after BlockingIOError or TimeoutError to resume a partial batch.
#[pyclass(module = "vortex.ipc")]
pub(super) struct StreamReader(SyncIPCReader<StreamInput>);

#[pymethods]
impl StreamReader {
    #[new]
    fn new(py: Python, source: &Bound<'_, PyAny>) -> PyVortexResult<Self> {
        let input = StreamInput(source.getattr("read")?.unbind());
        let session = session();
        py.detach(|| SyncIPCReader::try_new(input, session))
            .map(Self)
            .map_err(|err| read_error(py, err))
    }

    /// The data type shared by all arrays in this stream.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDType>> {
        PyDType::init(py, self.0.dtype().clone())
    }

    /// Metadata on the initial dtype message, or None if absent.
    #[getter]
    fn stream_metadata<'py>(&self, py: Python<'py>) -> PyResult<PyMetadata<'py>> {
        metadata_dict(py, self.0.stream_metadata())
    }

    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyVortexResult<Option<(PyArrayRef, PyMetadata<'py>)>> {
        let Some(array) = py
            .detach(|| self.0.next())
            .transpose()
            .map_err(|err| read_error(py, err))?
        else {
            return Ok(None);
        };
        let metadata = metadata_dict(py, self.0.array_metadata())?;
        Ok(Some((PyArrayRef::from(array), metadata)))
    }
}

/// Write a dtype message followed by arrays to a binary sink owned by the caller.
#[pyclass(module = "vortex.ipc")]
pub(super) struct StreamWriter {
    writer: SyncMessageWriter<PyWritable>,
    dtype: DType,
}

#[pymethods]
impl StreamWriter {
    #[new]
    #[pyo3(signature = (sink, dtype, *, stream_metadata=None))]
    fn new(
        py: Python,
        sink: &Bound<'_, PyAny>,
        dtype: PyDType,
        stream_metadata: Option<&Bound<'_, PyAny>>,
    ) -> PyVortexResult<Self> {
        let mut writer = SyncMessageWriter::new(PyWritable::try_new(sink)?, session());
        let dtype = dtype.into_inner();
        let metadata = extract_metadata(stream_metadata)?;
        py.detach(|| {
            writer.write_message_with_metadata(EncoderMessage::DType(&dtype), metadata.as_ref())
        })?;
        Ok(Self { writer, dtype })
    }

    /// Write one array, including zero-row arrays, with optional byte-to-byte metadata.
    #[pyo3(signature = (array, *, metadata=None))]
    fn write(
        &mut self,
        py: Python,
        array: PyArrayRef,
        metadata: Option<&Bound<'_, PyAny>>,
    ) -> PyVortexResult<()> {
        let array = array.into_inner();
        if array.dtype() != &self.dtype {
            return Err(PyValueError::new_err("Array dtype differs from stream dtype").into());
        }
        let metadata = extract_metadata(metadata)?;
        py.detach(|| {
            self.writer
                .write_message_with_metadata(EncoderMessage::Array(&array), metadata.as_ref())
        })?;
        Ok(())
    }

    /// Flush the sink without closing it.
    fn flush(&mut self, py: Python) -> PyVortexResult<()> {
        py.detach(|| self.writer.flush())?;
        Ok(())
    }
}
