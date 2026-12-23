// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod python;

use std::error::Error;
use std::iter;
use std::sync::Arc;
use std::thread;
use std::thread::ThreadId;

use arrow_array::RecordBatch;
use arrow_array::RecordBatchIterator;
use arrow_array::RecordBatchReader;
use arrow_schema::ArrowError;
use arrow_schema::Field;
use parking_lot::Mutex;
use parking_lot::MutexGuard;
use pyo3::Bound;
use pyo3::PyResult;
use pyo3::Python;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyStopIteration;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyIterator;
use pyo3::types::PyList;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::iter::ArrayIterator;
use vortex::array::iter::ArrayIteratorAdapter;
use vortex::array::iter::ArrayIteratorExt;
use vortex::dtype::DType;
use vortex::layout::scan::arrow::to_record_batch;
use vortex::layout::scan::arrow::vortex_err_to_arrow;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::ArrowExport;
use crate::arrays::PyArrayRef;
use crate::arrays::arrow_target_field;
use crate::arrow::IntoPyArrow;
use crate::arrow::ToPyArrow;
use crate::classes::table_class;
use crate::dtype::PyDType;
use crate::error::PyVortexError;
use crate::error::PyVortexResult;
use crate::install_module;
use crate::iter::python::PythonArrayIterator;
use crate::session::session;

pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "iter")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.iter", &m)?;

    m.add_class::<PyArrayIterator>()?;

    Ok(())
}

struct IterGuard<'a> {
    owner: &'a Mutex<Option<ThreadId>>,
    guard: MutexGuard<'a, Option<Box<dyn ArrayIterator + Send>>>,
}

impl Drop for IterGuard<'_> {
    fn drop(&mut self) {
        *self.owner.lock() = None;
    }
}

#[pyclass(name = "ArrayIterator", module = "vortex", frozen)]
pub struct PyArrayIterator {
    iter: Mutex<Option<Box<dyn ArrayIterator + Send>>>,
    owner: Mutex<Option<ThreadId>>,
    dtype: DType,
}

impl PyArrayIterator {
    pub fn new(iter: Box<dyn ArrayIterator + Send>) -> Self {
        let dtype = iter.dtype().clone();
        Self {
            iter: Mutex::new(Some(iter)),
            owner: Mutex::new(None),
            dtype,
        }
    }

    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    pub(crate) fn check_not_reentrant(&self) -> PyResult<()> {
        if *self.owner.lock() == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "ArrayIterator is already being advanced",
            ));
        }
        Ok(())
    }

    fn lock_iter(&self) -> PyResult<IterGuard<'_>> {
        self.check_not_reentrant()?;
        let guard = self.iter.lock();
        *self.owner.lock() = Some(thread::current().id());
        Ok(IterGuard {
            owner: &self.owner,
            guard,
        })
    }

    pub fn take(&self) -> PyResult<Option<Box<dyn ArrayIterator + Send>>> {
        Ok(self.lock_iter()?.guard.take())
    }

    /// Read the chunks that are left into one array; this does the IO, so call it detached.
    fn read_remaining(&self) -> PyVortexResult<ArrayRef> {
        if let Some(iter) = self.take()? {
            Ok(iter.read_all()?)
        } else {
            // Otherwise, we continue to return an empty array.
            Ok(Canonical::empty(&self.dtype).into_array())
        }
    }
}

#[pymethods]
impl PyArrayIterator {
    /// Return the :class:`vortex.DType` for all chunks of this iterator.
    #[getter]
    #[pyo3(name = "dtype")]
    fn dtype_(slf: PyRef<Self>) -> PyResult<Bound<PyDType>> {
        PyDType::init(slf.py(), slf.dtype.clone())
    }

    /// Supports iteration.
    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    /// Returns the next chunk from the iterator.
    fn __next__(&self, py: Python) -> PyResult<Option<PyArrayRef>> {
        let result: PyVortexResult<Option<PyArrayRef>> = py.detach(|| {
            let mut guard = self.lock_iter()?;
            Ok(guard
                .guard
                .as_mut()
                .and_then(|iter| iter.next())
                .transpose()?
                .map(PyArrayRef::from))
        });
        result.map_err(|err| {
            let py_err = PyErr::from(err);
            if py_err.is_instance_of::<PyStopIteration>(py) {
                let wrapped = PyRuntimeError::new_err(format!(
                    "ArrayIterator callback raised StopIteration: {py_err}"
                ));
                wrapped.set_cause(py, Some(py_err));
                wrapped
            } else {
                py_err
            }
        })
    }

    /// Read all chunks into a single :class:`vortex.Array`. If there are multiple chunks,
    /// this will be a :class:`vortex.ChunkedArray`, otherwise it will be a single array.
    fn read_all(&self, py: Python) -> PyVortexResult<PyArrayRef> {
        let array = py.detach(|| self.read_remaining())?;
        Ok(PyArrayRef::from(array))
    }

    /// Read all chunks and export them as one Arrow array, as
    /// :meth:`vortex.Array.to_arrow_array` does.
    ///
    /// The result is the same as ``read_all().to_arrow_array(...)``. This releases the GIL once
    /// for the read and the export together, rather than once for each. When other threads hold
    /// the GIL, each release costs a wait to take it back.
    ///
    /// Parameters
    /// ----------
    /// arrow_type : :class:`pyarrow.DataType` | None
    ///     The Arrow type to export into. By default, the type is inferred from the dtype.
    /// combine_chunks : :class:`bool`
    ///     Export chunks as one contiguous array rather than a :class:`pyarrow.ChunkedArray`.
    ///
    /// Returns
    /// -------
    /// :class:`pyarrow.Array` | :class:`pyarrow.ChunkedArray`
    #[pyo3(signature = (*, arrow_type = None, combine_chunks = false))]
    fn to_arrow_array<'py>(
        &self,
        py: Python<'py>,
        arrow_type: Option<&Bound<'py, PyAny>>,
        combine_chunks: bool,
    ) -> PyVortexResult<Bound<'py, PyAny>> {
        let target_field = arrow_target_field(arrow_type, &self.dtype)?;

        let export = py.detach(|| -> PyVortexResult<_> {
            let array = self.read_remaining()?;
            Ok(ArrowExport::execute(array, target_field, combine_chunks)?)
        })?;

        Ok(export.into_pyarrow(py)?)
    }

    /// Convert the :class:`vortex.ArrayIterator` into a :class:`pyarrow.RecordBatchReader`.
    ///
    /// Note that this performs the conversion on the current thread.
    #[allow(clippy::disallowed_methods)]
    fn to_arrow(slf: Bound<Self>) -> PyVortexResult<Py<PyAny>> {
        let schema = Arc::new(session().arrow().to_arrow_schema(slf.get().dtype())?);
        let target = Field::new_struct("", schema.fields().clone(), false);

        let py_iter = slf.get();
        let iter = slf.py().detach(|| py_iter.take())?.unwrap_or_else(|| {
            Box::new(ArrayIteratorAdapter::new(
                py_iter.dtype().clone(),
                iter::empty(),
            ))
        });

        let record_batch_reader: Box<dyn RecordBatchReader + Send> =
            Box::new(RecordBatchIterator::new(
                iter.map(move |chunk| {
                    to_record_batch(chunk?, &target, &mut session().create_execution_ctx())
                })
                .map(|batch| batch.map_err(vortex_err_to_arrow)),
                schema,
            ));

        Ok(record_batch_reader.into_pyarrow(slf.py())?)
    }

    /// Read all chunks and return them as a :class:`pyarrow.Table`.
    ///
    /// Only struct-typed iterators can be converted to Arrow tables.
    ///
    /// Parameters
    /// ----------
    /// combine_chunks : :class:`bool`, optional
    ///     If ``True``, chunks are concatenated natively during export so that every column of
    ///     the resulting table has a single chunk. Defaults to ``False``.
    ///
    /// Returns
    /// -------
    /// :class:`pyarrow.Table`
    #[pyo3(signature = (*, combine_chunks = false))]
    fn to_arrow_table<'py>(
        &self,
        py: Python<'py>,
        combine_chunks: bool,
    ) -> PyVortexResult<Bound<'py, PyAny>> {
        if !self.dtype.is_struct() {
            return Err(PyValueError::new_err(format!(
                "Only struct-typed arrays can be converted to Arrow tables, got {}",
                self.dtype
            ))
            .into());
        }

        let schema = Arc::new(session().arrow().to_arrow_schema(&self.dtype)?);
        let target = Field::new_struct("", schema.fields().clone(), false);

        let batches = py
            .detach(|| -> PyVortexResult<Vec<RecordBatch>> {
                let mut ctx = session().create_execution_ctx();
                if combine_chunks {
                    let array = self.read_remaining()?;
                    let batch = to_record_batch(array, &target, &mut ctx)?;
                    Ok(vec![batch])
                } else if let Some(iter) = self.take()? {
                    let mut out = Vec::new();
                    for chunk in iter {
                        out.push(to_record_batch(chunk?, &target, &mut ctx)?);
                    }
                    Ok(out)
                } else {
                    Ok(Vec::new())
                }
            })
            .map_err(|err| match &err {
                PyVortexError::Vortex(vx) => {
                    if let Some(ArrowError::InvalidArgumentError(msg)) =
                        vx.source().and_then(|e| e.downcast_ref::<ArrowError>())
                    {
                        PyValueError::new_err(msg.clone()).into()
                    } else {
                        err
                    }
                }
                PyVortexError::Py(_) => err,
            })?;

        let py_schema = schema.to_pyarrow(py)?;
        let py_batches = batches
            .iter()
            .map(|batch| batch.to_pyarrow(py))
            .collect::<PyResult<Vec<_>>>()?;
        let py_batches = PyList::new(py, py_batches)?;
        Ok(table_class(py)?.call_method1(intern!(py, "from_batches"), (py_batches, py_schema))?)
    }

    /// Create a :class:`vortex.ArrayIterator` from an iterator of :class:`vortex.Array`.
    #[staticmethod]
    fn from_iter(dtype: PyDType, iter: Py<PyIterator>) -> PyResult<PyArrayIterator> {
        Ok(PyArrayIterator::new(Box::new(
            PythonArrayIterator::try_new(dtype.into_inner(), iter)?,
        )))
    }
}
