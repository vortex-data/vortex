// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(crate) mod builtins;
pub(crate) mod compressed;
pub(crate) mod fastlanes;
pub(crate) mod from_arrow;
mod native;
pub(crate) mod py;
mod range_to_sequence;

use std::ffi::c_void;
use std::ptr;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_schema::Field;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future;
use futures::stream;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyIndexError;
use pyo3::exceptions::PyNotImplementedError;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::IntoPyDict;
use pyo3::types::PyBytes;
use pyo3::types::PyCapsule;
use pyo3::types::PyList;
use pyo3::types::PyRange;
use pyo3::types::PyRangeMethods;
use pyo3::types::PyTuple;
use pyo3_bytes::PyBytes as PyBufferBytes;
use vortex::array::ArrayRef;
use vortex::array::ArrayView;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::bool::BoolArrayExt;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::match_each_integer_ptype;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::array::session::ArraySessionExt;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::expr::ArrayExprExt;
use vortex::flatbuffers::WriteFlatBufferExt;
use vortex::io::runtime::BlockingRuntime;
use vortex::ipc::messages::EncoderMessage;
use vortex::ipc::messages::MessageEncoder;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_python_abi::BUFFER_EXPORT_CAPSULE_NAME;
use vortex_python_abi::VORTEX_BUFFER_EXPORT_VERSION;
use vortex_python_abi::VORTEX_BUFFER_HOST;
use vortex_python_abi::VortexBufferExport;

use crate::PyVortex;
use crate::arrays::native::PyNativeArray;
use crate::arrays::py::PyPythonArray;
use crate::arrays::py::PythonArray;
use crate::arrays::py::PythonVTable;
use crate::arrow::FromPyArrow;
use crate::arrow::ToPyArrow;
use crate::arrow::array_data_with_field_to_pyarrow;
use crate::classes::chunked_array_fn;
use crate::current_runtime;
use crate::dtype::PyDType;
use crate::error::PyVortexError;
use crate::error::PyVortexResult;
use crate::expr::PyExpr;
use crate::install_module;
use crate::python_repr::PythonRepr;
use crate::scalar::PyScalar;
use crate::serde::context::PyArrayContext;
use crate::session::session;
use crate::with_pool;

fn export_buffer<'py>(py: Python<'py>, handle: &BufferHandle) -> PyResult<Bound<'py, PyCapsule>> {
    let Some(byte_buffer) = handle.as_host_opt() else {
        return Err(PyNotImplementedError::new_err(
            "Vortex Python CUDA buffer handoff only supports host buffers for now",
        ));
    };
    let byte_buffer = byte_buffer.clone();
    let ptr = byte_buffer.as_slice().as_ptr();
    let len = byte_buffer.as_slice().len();
    let alignment = usize::from(byte_buffer.alignment());
    let private_data = Box::into_raw(Box::new(byte_buffer)).cast::<c_void>();

    let export = VortexBufferExport {
        version: VORTEX_BUFFER_EXPORT_VERSION,
        kind: VORTEX_BUFFER_HOST,
        ptr,
        len,
        alignment,
        device_id: -1,
        sync_event: ptr::null_mut(),
        private_data,
        release: Some(release_buffer_export),
    };

    let capsule_ptr = Box::into_raw(Box::new(export)).cast::<c_void>();
    let capsule_ptr = NonNull::new(capsule_ptr)
        .ok_or_else(|| PyRuntimeError::new_err("failed to allocate buffer export capsule"))?;
    let capsule = unsafe {
        PyCapsule::new_with_pointer_and_destructor(
            py,
            capsule_ptr,
            BUFFER_EXPORT_CAPSULE_NAME,
            Some(release_buffer_export_capsule),
        )
    };
    match capsule {
        Ok(capsule) => Ok(capsule),
        Err(err) => {
            let export = capsule_ptr.as_ptr().cast::<VortexBufferExport>();
            unsafe { release_buffer_export(export) };
            Err(err)
        }
    }
}

unsafe extern "C" fn release_buffer_export(export: *mut VortexBufferExport) {
    if export.is_null() {
        return;
    }
    let mut export = unsafe { Box::from_raw(export) };
    let private = export.private_data;
    if !private.is_null() {
        drop(unsafe { Box::from_raw(private.cast::<ByteBuffer>()) });
        export.private_data = ptr::null_mut();
    }
}

unsafe extern "C" fn release_buffer_export_capsule(capsule: *mut pyo3::ffi::PyObject) {
    let ptr =
        unsafe { pyo3::ffi::PyCapsule_GetPointer(capsule, BUFFER_EXPORT_CAPSULE_NAME.as_ptr()) };
    if ptr.is_null() {
        unsafe { pyo3::ffi::PyErr_Clear() };
        return;
    }
    unsafe { release_buffer_export(ptr.cast::<VortexBufferExport>()) };
}

fn array_metadata_tuple<'py>(
    py: Python<'py>,
    array: &ArrayRef,
) -> PyVortexResult<Bound<'py, PyTuple>> {
    let serialization = session().array_serialize(array)?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "Array {} does not support serialization",
            array.encoding_id()
        ))
    })?;
    let dtype = array.dtype().write_flatbuffer_bytes()?;

    let buffers = serialization
        .buffers
        .iter()
        .map(|buffer| {
            export_buffer(py, &BufferHandle::new_host(buffer.clone())).map(|cap| cap.into_any())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let buffers = PyList::new(py, buffers)?;

    let children = serialization
        .children
        .iter()
        .map(|child| array_metadata_tuple(py, child).map(|tuple| tuple.into_any()))
        .collect::<PyVortexResult<Vec<_>>>()?;
    let children = PyList::new(py, children)?;

    PyTuple::new(
        py,
        [
            serialization.serialized_id.to_string().into_py_any(py)?,
            PyBytes::new(py, dtype.as_slice()).into_any().into(),
            array.len().into_py_any(py)?,
            PyBytes::new(py, serialization.metadata.as_slice())
                .into_any()
                .into(),
            buffers.into_any().into(),
            children.into_any().into(),
        ],
    )
    .map_err(Into::into)
}

/// Read the requested pyarrow type as the Arrow field that an export of `dtype` targets.
pub(crate) fn arrow_target_field(
    arrow_type: Option<&Bound<PyAny>>,
    dtype: &DType,
) -> PyResult<Option<Field>> {
    Ok(arrow_type
        .map(|arrow_type| Field::from_pyarrow(&arrow_type.as_borrowed()))
        .transpose()?
        .map(|field| field.with_name("").with_nullable(dtype.is_nullable())))
}

/// An array executed into Arrow, but not yet given to pyarrow.
///
/// Execution does the work of an export and does not need the GIL, so callers run it detached.
/// The conversion to pyarrow needs the GIL. Keeping the two apart lets a caller release the GIL
/// once for all the work before an export, rather than once per step.
pub(crate) enum ArrowExport {
    /// One Arrow array per chunk, all converted to the type of the field.
    Chunked(Vec<ArrowArrayRef>, Field),
    /// A single Arrow array, plus its export field when field metadata (e.g. extension type)
    /// must be preserved across the C Data Interface.
    Single(ArrowArrayRef, Option<Field>),
}

impl ArrowExport {
    /// Execute `array` into Arrow, into `target_field` when one is given.
    ///
    /// A chunked array stays chunked unless `combine_chunks` is set.
    pub(crate) fn execute(
        array: ArrayRef,
        target_field: Option<Field>,
        combine_chunks: bool,
    ) -> VortexResult<Self> {
        if let Some(chunked_array) = array.as_opt::<Chunked>()
            && !combine_chunks
        {
            // We figure out a single Arrow Data Type to convert all chunks into, otherwise
            // the preferred type of each chunk may be different.
            let arrow_field = match target_field {
                Some(target_field) => target_field,
                None => session()
                    .arrow()
                    .default_arrow_export_field(chunked_array.dtype())?,
            };

            let (chunks, arrow_field) = export_chunks(chunked_array, arrow_field)?;

            return Ok(Self::Chunked(chunks, arrow_field));
        }

        let export_field = match target_field {
            Some(field) => Some(field),
            None if array.dtype().is_extension() || array.dtype().is_variant() => {
                let default_field = session()
                    .arrow()
                    .default_arrow_export_field(array.dtype())?;
                // Keep the root field for ordered dictionaries, which have no extension name.
                (default_field.extension_type_name().is_some()
                    || default_field.dict_is_ordered() == Some(true))
                .then_some(default_field)
            }
            None => None,
        };
        let arrow_array =
            array.execute_arrow(export_field.as_ref(), &mut session().create_execution_ctx())?;
        Ok(Self::Single(arrow_array, export_field))
    }

    /// Give the Arrow data to pyarrow, as a ``pyarrow.ChunkedArray`` for chunks.
    pub(crate) fn into_pyarrow(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        match self {
            Self::Chunked(chunks, arrow_field) => {
                // Export through `Field` so pyarrow preserves `ARROW:extension:name` and
                // `ARROW:extension:metadata` on both the chunked array type and each chunk.
                let pa_field = arrow_field.to_pyarrow(py)?;
                let pa_data_type = pa_field.getattr(py, intern!(py, "type"))?;
                let chunks = chunks
                    .iter()
                    .map(|arrow_array| {
                        array_data_with_field_to_pyarrow(&arrow_array.into_data(), &arrow_field, py)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                let kwargs = [(intern!(py, "type"), pa_data_type)].into_py_dict(py)?;

                // Combine into a chunked array
                chunked_array_fn(py)?.call((PyList::new(py, chunks)?,), Some(&kwargs))
            }
            Self::Single(arrow_array, Some(arrow_field)) => {
                Ok(
                    array_data_with_field_to_pyarrow(&arrow_array.into_data(), &arrow_field, py)?
                        .into_bound(py),
                )
            }
            Self::Single(arrow_array, None) => {
                Ok(arrow_array.into_data().to_pyarrow(py)?.into_bound(py))
            }
        }
    }
}

/// Execute `work` across at most `workers` concurrent CPU tasks on the runtime pool, preserving
/// input order in the returned vector without head-of-line blocking behind a slow earlier item.
fn map_ordered_on_pool<T, O, F>(items: Vec<T>, workers: usize, work: F) -> VortexResult<Vec<O>>
where
    T: Send + 'static,
    O: Send + 'static,
    F: Fn(T) -> VortexResult<O> + Send + Sync + 'static,
{
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 || workers <= 1 {
        return items.into_iter().map(work).collect();
    }

    let work = Arc::new(work);
    let runtime = current_runtime();
    let handle = runtime.handle();
    let driver_handle = handle.clone();
    // Spawn the `buffer_unordered` driver onto the executor so any free thread can poll it and
    // feed idle workers even if the calling thread steals a slow chunk task during `block_on`.
    let driver = handle.spawn(async move {
        let tasks = stream::iter(items.into_iter().enumerate())
            .map(|(idx, item)| {
                let work = Arc::clone(&work);
                driver_handle.spawn_cpu(move || work(item).map(|out| (idx, out)))
            })
            .buffer_unordered(workers);

        let mut slots: Vec<Option<O>> = (0..n).map(|_| None).collect();
        tasks
            .try_for_each(|(idx, out)| {
                slots[idx] = Some(out);
                future::ready(Ok(()))
            })
            .await?;

        Ok::<Vec<O>, vortex::error::VortexError>(
            slots
                .into_iter()
                .map(|slot| slot.vortex_expect("every chunk slot was populated"))
                .collect(),
        )
    });

    runtime.block_on(driver)
}

/// Export each chunk of a [`Chunked`] array to Arrow targeting `arrow_field`.
///
/// When there are multiple chunks and the background worker pool has more than one worker,
/// chunks are converted concurrently across the runtime's CPU workers while preserving chunk
/// order.
fn export_chunks(
    chunked_array: ArrayView<'_, Chunked>,
    arrow_field: Field,
) -> VortexResult<(Vec<ArrowArrayRef>, Field)> {
    let nchunks = chunked_array.nchunks();
    if nchunks == 0 {
        return Ok((Vec::new(), arrow_field));
    }

    let workers = with_pool(|pool| pool.worker_count());
    if nchunks == 1 || workers <= 1 {
        let mut ctx = session().create_execution_ctx();
        let chunks = chunked_array
            .iter_chunks()
            .map(|chunk| chunk.clone().execute_arrow(Some(&arrow_field), &mut ctx))
            .collect::<VortexResult<Vec<ArrowArrayRef>>>()?;
        return Ok((chunks, arrow_field));
    }

    let arrow_field = Arc::new(arrow_field);
    let work_field = Arc::clone(&arrow_field);
    let items: Vec<ArrayRef> = chunked_array.iter_chunks().cloned().collect();
    let chunks = map_ordered_on_pool(items, workers, move |chunk| {
        chunk.execute_arrow(
            Some(work_field.as_ref()),
            &mut session().create_execution_ctx(),
        )
    })?;
    Ok((chunks, Arc::unwrap_or_clone(arrow_field)))
}

pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "arrays")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.arrays", &m)?;

    m.add_class::<PyArray>()?;
    m.add_class::<PyNativeArray>()?;
    m.add_class::<PyPythonArray>()?;

    // Canonical encodings
    m.add_class::<builtins::PyNullArray>()?;
    m.add_class::<builtins::PyBoolArray>()?;
    m.add_class::<builtins::PyPrimitiveArray>()?;
    m.add_class::<builtins::PyDecimalArray>()?;
    m.add_class::<builtins::PyVarBinArray>()?;
    m.add_class::<builtins::PyVarBinViewArray>()?;
    m.add_class::<builtins::PyFixedSizeBinaryArray>()?;
    m.add_class::<builtins::PyStructArray>()?;
    m.add_class::<builtins::PyListArray>()?;
    m.add_class::<builtins::PyFixedSizeListArray>()?;
    m.add_class::<builtins::PyExtensionArray>()?;

    // Utility encodings
    m.add_class::<builtins::PyConstantArray>()?;
    m.add_class::<builtins::PyChunkedArray>()?;
    m.add_class::<builtins::PyByteBoolArray>()?;

    // Compressed encodings
    m.add_class::<compressed::PyAlpArray>()?;
    m.add_class::<compressed::PyAlpRdArray>()?;
    m.add_class::<compressed::PyDateTimePartsArray>()?;
    m.add_class::<compressed::PyDictArray>()?;
    m.add_class::<compressed::PyFsstArray>()?;
    m.add_class::<compressed::PyRunEndArray>()?;
    m.add_class::<compressed::PySequenceArray>()?;
    m.add_class::<compressed::PySparseArray>()?;
    m.add_class::<compressed::PyZigZagArray>()?;

    // Fastlanes encodings
    m.add_class::<fastlanes::PyFastLanesBitPackedArray>()?;
    m.add_class::<fastlanes::PyFastLanesDeltaArray>()?;
    m.add_class::<fastlanes::PyFastLanesFoRArray>()?;

    Ok(())
}

/// A type adapter used to extract an ArrayRef from a Python object.
pub type PyArrayRef = PyVortex<ArrayRef>;

impl<'py> FromPyObject<'_, 'py> for PyArrayRef {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        // If it's already native, then we're done.
        if let Ok(native) = ob.cast::<PyNativeArray>() {
            return Ok(Self(native.get().inner().clone()));
        }

        // Otherwise, if it's a subclass of `PyArray`, then we can extract the inner array.
        PythonArray::extract(ob).map(|instance| Self(instance.into_array()))
    }
}

impl<'py> IntoPyObject<'py> for PyArrayRef {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyVortexError;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        // If the ArrayRef is a PyArrayInstance, extract the Python object.
        if let Some(pyarray) = self.0.as_opt::<PythonVTable>() {
            return pyarray.data().clone().into_pyobject(py);
        }

        // Otherwise, wrap the ArrayRef in a PyNativeArray.
        Ok(PyNativeArray::init(py, self.0)?.into_any())
    }
}

/// An array of zero or more *rows* each with the same set of *columns*.
///
/// Examples
/// --------
///
/// Arrays support all the standard comparison operations:
///
/// ```python
/// >>> import vortex as vx
/// >>> a = vx.array(['dog', None, 'cat', 'mouse', 'fish'])
/// >>> b = vx.array(['doug', 'jennifer', 'casper', 'mouse', 'faust'])
/// >>> (a < b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    true,
///    null,
///    false,
///    false,
///    false
/// ]
/// >>> (a <= b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    true,
///    null,
///    false,
///    true,
///    false
/// ]
/// >>> (a == b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    false,
///    null,
///    false,
///    true,
///    false
/// ]
/// >>> (a != b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    true,
///    null,
///    true,
///    false,
///    true
/// ]
/// >>> (a >= b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    false,
///    null,
///    true,
///    true,
///    true
/// ]
/// >>> (a > b).to_arrow_array()
/// <pyarrow.lib.BooleanArray object at ...>
/// [
///    false,
///    null,
///    true,
///    false,
///    true
/// ]
/// ```
#[pyclass(name = "Array", module = "vortex", sequence, subclass, frozen)]
pub struct PyArray;

#[pymethods]
impl PyArray {
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    #[expect(unused_variables)]
    fn new(args: &Bound<'_, PyAny>, kwargs: Option<&Bound<'_, PyAny>>) -> Self {
        Self
    }

    /// Convert a PyArrow object into a Vortex array.
    ///
    /// Parameters
    /// ----------
    /// obj: pyarrow.Array | pyarrow.ChunkedArray | pyarrow.Table
    ///     The array to convert.
    ///
    /// Returns
    /// -------
    /// :class:`~vortex.Array`
    #[staticmethod]
    fn from_arrow(obj: Bound<'_, PyAny>) -> PyVortexResult<PyArrayRef> {
        from_arrow::from_arrow(&obj.as_borrowed())
    }

    /// Convert a Python range into a Vortex array.
    ///
    /// Unless the array is empty, the encoding of the array is Sequence, which uses O(1) bytes to
    /// represent an array of any size.
    ///
    /// Parameters
    /// ----------
    /// range: range
    ///     The range to convert.
    ///
    /// Returns
    /// -------
    /// :class:`~vortex.Array`
    ///
    ///
    /// Examples
    /// --------
    ///
    /// ```python
    /// >>> array = vx.Array.from_range(range(0, 10))
    /// >>> array
    /// <vortex.SequenceArray object at ...>
    /// >>> array.to_arrow_array()
    /// <pyarrow.lib.Int64Array object at ...>
    /// [
    ///   0,
    ///   1,
    ///   2,
    ///   3,
    ///   4,
    ///   5,
    ///   6,
    ///   7,
    ///   8,
    ///   9
    /// ]
    /// ```
    #[staticmethod]
    #[pyo3(signature = (range, *, dtype = None))]
    fn from_range(
        range: Bound<PyAny>,
        dtype: Option<Bound<PyDType>>,
    ) -> PyVortexResult<PyArrayRef> {
        let range = range.cast::<PyRange>()?;
        let start = range.start()?;
        let stop = range.stop()?;
        let step = range.step()?;

        let (ptype, dtype) = if let Some(dtype) = dtype {
            let dtype = dtype.cast::<PyDType>()?.get().inner().clone();
            let DType::Primitive(ptype, ..) = &dtype else {
                return Err(PyValueError::new_err(
                    "Cannot construct non-numeric array from a range.",
                )
                .into());
            };
            (*ptype, dtype)
        } else {
            let ptype = range_to_sequence::range_ptype(start, stop, step);
            let dtype = DType::Primitive(ptype, Nullability::NonNullable);
            (ptype, dtype)
        };

        let array = match_each_integer_ptype!(ptype, |T| {
            range_to_sequence::sequence_array_from_range::<T>(start, stop, step, dtype)
        })?;

        Ok(PyVortex(array))
    }

    /// Convert this array to a PyArrow array.
    ///
    /// .. seealso::
    ///     :meth:`.to_arrow_table`
    ///
    /// Parameters
    /// ----------
    /// arrow_type : :class:`pyarrow.DataType`, optional
    ///     The Arrow type to return. By default, UTF-8 data returns a ``StringViewArray`` and
    ///     binary data returns a ``BinaryViewArray``.
    /// combine_chunks : :class:`bool`, optional
    ///     If ``True``, a chunked Vortex array is exported as a single contiguous
    ///     :class:`pyarrow.Array` instead of a :class:`pyarrow.ChunkedArray`. The chunks are
    ///     concatenated natively during export, which is faster than calling
    ///     :meth:`pyarrow.ChunkedArray.combine_chunks` on the result. Defaults to ``False``.
    ///
    /// Returns
    /// -------
    /// :class:`pyarrow.Array` or :class:`pyarrow.ChunkedArray`
    ///     A :class:`pyarrow.ChunkedArray` is returned only for chunked arrays when
    ///     ``combine_chunks`` is ``False``.
    ///
    /// Examples
    /// --------
    ///
    /// Round-trip an Arrow array through a Vortex array:
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> vx.array([1, 2, 3]).to_arrow_array()
    /// <pyarrow.lib.Int64Array object at ...>
    /// [
    ///   1,
    ///   2,
    ///   3
    /// ]
    /// ```
    /// Export a ``StringArray`` instead of a ``StringViewArray``:
    ///
    /// ```python
    /// >>> import pyarrow
    /// >>> import vortex as vx
    /// >>> vx.array(["hello", "world"]).to_arrow_array(arrow_type=pyarrow.string())
    /// <pyarrow.lib.StringArray object at ...>
    /// [
    ///   "hello",
    ///   "world"
    /// ]
    /// ```
    ///
    /// Export a chunked array as a single contiguous Arrow array:
    ///
    /// ```python
    /// >>> import pyarrow
    /// >>> import vortex as vx
    /// >>> chunked = vx.array(pyarrow.chunked_array([[1, 2], [3]]))
    /// >>> chunked.to_arrow_array(combine_chunks=True)
    /// <pyarrow.lib.Int64Array object at ...>
    /// [
    ///   1,
    ///   2,
    ///   3
    /// ]
    /// ```
    #[pyo3(signature = (*, arrow_type = None, combine_chunks = false))]
    fn to_arrow_array<'py>(
        self_: &'py Bound<'py, Self>,
        arrow_type: Option<&Bound<'py, PyAny>>,
        combine_chunks: bool,
    ) -> PyVortexResult<Bound<'py, PyAny>> {
        // NOTE(ngates): for struct arrays, we could also return a RecordBatchStreamReader.
        let array = self_.as_any().extract::<PyArrayRef>()?.into_inner();
        let py = self_.py();
        let target_field = arrow_target_field(arrow_type, array.dtype())?;

        let export = py.detach(|| ArrowExport::execute(array, target_field, combine_chunks))?;
        Ok(export.into_pyarrow(py)?)
    }

    /// Export this array's vtable metadata tree for optional native extensions.
    ///
    /// The returned private tuple includes vtable metadata plus private buffer-export capsules.
    /// The capsule ABI is version-pinned between the `vortex-data` and `vortex-data-cuda` wheels.
    fn __vortex_array_metadata__<'py>(
        self_: &'py Bound<'py, Self>,
    ) -> PyVortexResult<Bound<'py, PyTuple>> {
        let array = self_.as_any().extract::<PyArrayRef>()?.into_inner();
        array_metadata_tuple(self_.py(), &array)
    }

    fn __len__(&self) -> PyResult<usize> {
        Err(PyTypeError::new_err("__len__ is not implemented for Array"))
    }

    fn __str__(&self) -> PyResult<String> {
        Err(PyTypeError::new_err("__str__ is not implemented for Array"))
    }

    /// Returns the encoding ID of this array.
    #[getter]
    fn id(slf: &Bound<Self>) -> PyResult<String> {
        Ok(slf
            .as_any()
            .extract::<PyArrayRef>()?
            .encoding_id()
            .to_string())
    }

    /// Returns the total buffer payload length across this array tree, including children.
    ///
    /// Array metadata, type information and in-memory struct sizes are not included.
    /// An encoding without buffers may return zero.
    #[getter]
    fn nbytes(slf: &Bound<Self>) -> PyResult<u64> {
        Ok(slf.as_any().extract::<PyArrayRef>()?.nbytes())
    }

    /// Returns the data type of this array.
    ///
    /// Returns
    /// -------
    /// :class:`vortex.DType`
    ///
    /// Examples
    /// --------
    ///
    /// By default, :func:`vortex.array` uses the largest available bit-width:
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> vx.array([1, 2, 3]).dtype
    /// int(64, nullable=False)
    /// ```
    ///
    /// Including a :obj:`None` forces a nullable type:
    ///
    /// ```python
    /// >>> vx.array([1, None, 2, 3]).dtype
    /// int(64, nullable=True)
    /// ```
    ///
    /// A UTF-8 string array:
    ///
    /// ```python
    /// >>> vx.array(['hello, ', 'is', 'it', 'me?']).dtype
    /// utf8(nullable=False)
    /// ```
    #[getter]
    fn dtype<'py>(slf: &'py Bound<'py, Self>) -> PyResult<Bound<'py, PyDType>> {
        PyDType::init(
            slf.py(),
            slf.as_any().extract::<PyArrayRef>()?.dtype().clone(),
        )
    }

    /// Apply an expression on this array
    ///
    /// Examples
    /// --------
    ///
    /// Extract one column from a Vortex array:
    ///
    /// ```python
    /// >>> import vortex.expr as ve
    /// >>> import vortex as vx
    /// >>> array = vx.array([{"a": 0, "b": "hello"}, {"a": 1, "b": "goodbye"}])
    /// >>> expr = ve.column("a")
    /// >>> array = array.apply(expr)
    /// >>> array.to_arrow_array().to_pylist()
    /// [0, 1]
    /// ```
    ///
    /// See also
    /// --------
    /// vortex.open : Open an on-disk Vortex array for scanning with an expression.
    /// vortex.VortexFile : An on-disk Vortex array ready to scan with an expression.
    /// vortex.VortexFile.scan : Scan an on-disk Vortex array with an expression.
    pub fn apply(slf: Bound<Self>, expr: PyExpr) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();

        let inner = slf.apply(&expr)?;

        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __lt__: https://github.com/PyO3/pyo3/issues/4326
    fn __lt__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::Lt,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __le__: https://github.com/PyO3/pyo3/issues/4326
    fn __le__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::Lte,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __eq__: https://github.com/PyO3/pyo3/issues/4326
    fn __eq__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __ne__: https://github.com/PyO3/pyo3/issues/4326
    fn __ne__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::NotEq,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __ge__: https://github.com/PyO3/pyo3/issues/4326
    fn __ge__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::Gte,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Rust docs are *not* copied into Python for __gt__: https://github.com/PyO3/pyo3/issues/4326
    fn __gt__(slf: Bound<Self>, other: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf
            .compare(
                other.into_inner(),
                CompareOperator::Gt,
                CompareMode::TOTAL_ORDER,
            )?
            .optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Filter an Array by another Boolean array.
    ///
    /// Parameters
    /// ----------
    /// filter : :class:`~vortex.Array`
    ///     Keep all the rows in ``self`` for which the correspondingly indexed row in `filter` is True.
    ///
    /// Returns
    /// -------
    /// :class:`~vortex.Array`
    ///
    /// Examples
    /// --------
    ///
    /// Keep only the single digit positive integers.
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> a = vx.array([0, 42, 1_000, -23, 10, 9, 5])
    /// >>> filter = vx.array([True, False, False, False, False, True, True])
    /// >>> a.filter(filter).to_arrow_array()
    /// <pyarrow.lib.Int64Array object at ...>
    /// [
    ///   0,
    ///   9,
    ///   5
    /// ]
    /// ```
    fn filter(slf: Bound<Self>, mask: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        // PyArray/PyArrayRef do not currently carry a VortexSession; threading one
        // through would change the FromPyObject contract. Use the crate session
        // until the wrappers are refactored.
        let py = slf.py();
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let mask = mask.into_inner();
        let inner = py.detach(move || -> VortexResult<ArrayRef> {
            let mut ctx = session().create_execution_ctx();
            let mask = mask
                .execute::<BoolArray>(&mut ctx)?
                .to_mask_fill_null_false(&mut ctx)?;
            Ok(slf
                .filter(mask)?
                .execute::<Canonical>(&mut ctx)?
                .into_array())
        })?;
        Ok(PyArrayRef::from(inner))
    }

    /// Retrieve a row by its index.
    ///
    /// Parameters
    /// ----------
    /// index : :class:`int`
    ///     The index of interest. Must be greater than or equal to zero and less than the length of
    ///     this array.
    ///
    /// Returns
    /// -------
    /// :class:`vortex.Scalar`
    ///
    /// Examples
    /// --------
    ///
    /// Retrieve the last element from an array of integers:
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> vx.array([10, 42, 999, 1992]).scalar_at(3).as_py()
    /// 1992
    /// ```
    ///
    /// Retrieve the third element from an array of strings:
    ///
    /// ```python
    /// >>> array = vx.array(["hello", "goodbye", "it", "is"])
    /// >>> array.scalar_at(2).as_py()
    /// 'it'
    /// ```
    ///
    /// Retrieve an element from an array of structures:
    ///
    /// ```python
    /// >>> array = vx.array([
    /// ...     {'name': 'Joseph', 'age': 25},
    /// ...     {'name': 'Narendra', 'age': 31},
    /// ...     {'name': 'Angela', 'age': 33},
    /// ...     None,
    /// ...     {'name': 'Mikhail', 'age': 57},
    /// ... ])
    /// >>> array.scalar_at(2).as_py()
    /// {'name': 'Angela', 'age': 33}
    /// ```
    ///
    /// Retrieve a missing element from an array of structures:
    ///
    /// ```python
    /// >>> array.scalar_at(3).as_py() is None
    /// True
    /// ```
    ///
    /// Out of bounds accesses are prohibited:
    ///
    /// ```python
    /// >>> vx.array([10, 42, 999, 1992]).scalar_at(10)
    /// Traceback (most recent call last):
    /// ...
    /// IndexError: Index 10 out of bounds from 0 to 4
    /// ```
    ///
    /// Unlike Python, negative indices are not supported:
    ///
    /// ```python
    /// >>> vx.array([10, 42, 999, 1992]).scalar_at(-2)
    /// Traceback (most recent call last):
    /// ...
    /// OverflowError: can't convert negative int to unsigned
    /// ```
    // TODO(ngates): return a vortex.Scalar
    fn scalar_at(slf: Bound<Self>, index: usize) -> PyVortexResult<Bound<PyScalar>> {
        // PyArray/PyArrayRef do not currently carry a VortexSession; threading one
        // through would change the FromPyObject contract. Use the crate session
        // until the wrappers are refactored.
        let mut ctx = session().create_execution_ctx();
        let py = slf.py();
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        if index >= slf.len() {
            return Err(PyIndexError::new_err(format!(
                "Index {index} out of bounds from 0 to {}",
                slf.len()
            ))
            .into());
        }
        Ok(PyScalar::init(py, slf.execute_scalar(index, &mut ctx)?)?)
    }

    /// Filter, permute, and/or repeat elements by their index.
    ///
    /// Parameters
    /// ----------
    /// indices : :class:`~vortex.Array`
    ///     An array of indices to keep.
    ///
    /// Returns
    /// -------
    /// :class:`~vortex.Array`
    ///
    /// Examples
    /// --------
    ///
    /// Keep only the first and third elements:
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> a = vx.array(['a', 'b', 'c', 'd'])
    /// >>> indices = vx.array([0, 2])
    /// >>> a.take(indices).to_arrow_array()
    /// <pyarrow.lib.StringViewArray object at ...>
    /// [
    ///   "a",
    ///   "c"
    /// ]
    /// ```
    ///
    /// Permute and repeat the first and second elements:
    ///
    /// ```python
    /// >>> a = vx.array(['a', 'b', 'c', 'd'])
    /// >>> indices = vx.array([0, 1, 1, 0])
    /// >>> a.take(indices).to_arrow_array()
    /// <pyarrow.lib.StringViewArray object at ...>
    /// [
    ///   "a",
    ///   "b",
    ///   "b",
    ///   "a"
    /// ]
    /// ```
    fn take(slf: Bound<Self>, indices: PyArrayRef) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();

        if !indices.dtype().is_int() {
            return Err(PyValueError::new_err(format!(
                "indices: expected int or uint arra sy, but found: {}",
                indices.dtype().python_repr()
            ))
            .into());
        }

        let inner = slf.take(indices.clone())?.optimize_ctx(session())?;

        Ok(PyArrayRef::from(inner))
    }

    #[pyo3(signature = (start, end))]
    fn slice(slf: Bound<Self>, start: usize, end: usize) -> PyVortexResult<PyArrayRef> {
        let slf = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        let inner = slf.slice(start..end)?.optimize_ctx(session())?;
        Ok(PyArrayRef::from(inner))
    }

    /// Internal technical details about the encoding of this Array.
    ///
    /// Warnings
    /// --------
    /// The format of the returned string may change without notice.
    ///
    /// Returns
    /// -------
    /// :class:`.str`
    ///
    /// Examples
    /// --------
    ///
    /// Uncompressed arrays have straightforward encodings:
    ///
    /// ```python
    /// >>> import vortex as vx
    /// >>> arr = vx.array([1, 2, None, 3])
    /// >>> print(arr.display_tree()) # doctest: +ELLIPSIS
    /// root: vortex.primitive(i64?, len=4) nbytes=33 B (100.00%)
    ///   metadata: ptype: i64
    ///   buffer: values host 32 B (align=8) (96.97%)
    ///   validity_child: vortex.bool(bool, len=4) nbytes=1 B (3.03%)...
    ///     metadata: offset: 0
    ///     buffer: bits host 1 B (align=1) (100.00%)
    /// <BLANKLINE>
    /// ```
    ///
    /// Compressed arrays often have more complex, deeply nested encoding trees.
    fn display_tree(slf: &Bound<Self>) -> PyResult<String> {
        Ok(slf
            .as_any()
            .extract::<PyArrayRef>()?
            .display_tree()
            .to_string())
    }

    fn serialize(slf: &Bound<Self>, ctx: &PyArrayContext) -> PyVortexResult<Vec<Vec<u8>>> {
        // FIXME(ngates): do not copy to vec, use buffer protocol
        let array = slf.as_any().extract::<PyArrayRef>()?.into_inner();
        Ok(slf.py().detach(|| -> VortexResult<_> {
            Ok(array
                .serialize(ctx, session(), &Default::default())?
                .into_iter()
                .map(|buffer| buffer.to_vec())
                .collect())
        })?)
    }

    /// Support for Python's pickle protocol.
    ///
    /// This method serializes the array using Vortex IPC format and returns
    /// the data needed for pickle to reconstruct the array.
    fn __reduce__<'py>(
        slf: &'py Bound<'py, Self>,
    ) -> PyVortexResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();
        let array = slf.as_any().extract::<PyArrayRef>()?.into_inner();

        // Encoding and copying every buffer is O(bytes), so release the GIL for it.
        let (array_buffers, dtype_buffers) = py.detach(|| -> VortexResult<_> {
            let mut encoder = MessageEncoder::new(session().clone());
            // Return buffers as a list instead of concatenating
            let array_buffers: Vec<Vec<u8>> = encoder
                .encode(EncoderMessage::Array(&array))?
                .iter()
                .map(|b| b.to_vec())
                .collect();
            let dtype_buffers: Vec<Vec<u8>> = encoder
                .encode(EncoderMessage::DType(array.dtype()))?
                .iter()
                .map(|b| b.to_vec())
                .collect();
            Ok((array_buffers, dtype_buffers))
        })?;

        let vortex_module = PyModule::import(py, "vortex")?;
        let unpickle_fn = vortex_module.getattr(intern!(py, "_unpickle_array"))?;

        let args = (array_buffers, dtype_buffers).into_pyobject(py)?;
        Ok((unpickle_fn, args.into_any()))
    }

    /// Support for Python's pickle protocol for protocol >= 5
    ///
    /// uses PickleBuffer for out-of-band buffer transfer,
    /// which potentially avoids copying large data buffers.
    fn __reduce_ex__<'py>(
        slf: &'py Bound<'py, Self>,
        protocol: i32,
    ) -> PyVortexResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let py = slf.py();

        if protocol < 5 {
            return Self::__reduce__(slf);
        }

        let array = slf.as_any().extract::<PyArrayRef>()?.into_inner();

        let mut encoder = MessageEncoder::new(session().clone());
        let array_buffers = encoder.encode(EncoderMessage::Array(&array))?;
        let dtype_buffers = encoder.encode(EncoderMessage::DType(array.dtype()))?;

        let pickle_module = PyModule::import(py, "pickle")?;
        let pickle_buffer_class = pickle_module.getattr(intern!(py, "PickleBuffer"))?;

        let mut pickle_buffers = Vec::new();
        for buf in array_buffers.into_iter() {
            // PyBytes wraps bytes::Bytes and implements the buffer protocol
            // This allows PickleBuffer to reference the data without copying
            let py_bytes = PyBufferBytes::new(buf).into_py_any(py)?;
            let pickle_buffer = pickle_buffer_class.call1((py_bytes,))?;
            pickle_buffers.push(pickle_buffer);
        }

        let mut dtype_pickle_buffers = Vec::new();
        for buf in dtype_buffers.into_iter() {
            let py_bytes = PyBufferBytes::new(buf).into_py_any(py)?;
            let pickle_buffer = pickle_buffer_class.call1((py_bytes,))?;
            dtype_pickle_buffers.push(pickle_buffer);
        }

        let vortex_module = PyModule::import(py, "vortex")?;
        let unpickle_fn = vortex_module.getattr(intern!(py, "_unpickle_array"))?;

        let args = (pickle_buffers, dtype_pickle_buffers).into_pyobject(py)?;
        Ok((unpickle_fn, args.into_any()))
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Array as _;
    use arrow_array::Int64Array;
    use arrow_array::StringArray;
    use arrow_array::StructArray as ArrowStructArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::dtype::DType;
    use vortex::dtype::FieldNames;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex_array::validity::Validity;

    use crate::arrays::ArrowExport;
    use crate::arrays::map_ordered_on_pool;
    use crate::with_pool;

    #[test]
    fn arrow_export_chunked_empty() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let chunked = ChunkedArray::try_new(vec![], dtype)?;

        let ArrowExport::Chunked(chunks, field) =
            ArrowExport::execute(chunked.clone().into_array(), None, false)?
        else {
            panic!("expected chunked export");
        };
        assert!(chunks.is_empty());
        assert_eq!(field.data_type(), &DataType::Int64);
        assert!(field.is_nullable());

        let ArrowExport::Single(arrow, _) = ArrowExport::execute(chunked.into_array(), None, true)?
        else {
            panic!("expected single export");
        };
        assert_eq!(arrow.len(), 0);
        assert_eq!(arrow.data_type(), &DataType::Int64);

        Ok(())
    }

    #[test]
    fn arrow_export_chunked_single_chunk() -> VortexResult<()> {
        let chunk = PrimitiveArray::from_option_iter([Some(10i64), None, Some(30)]).into_array();
        let dtype = chunk.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk], dtype)?;
        let expected = Int64Array::from(vec![Some(10), None, Some(30)]);

        let ArrowExport::Chunked(chunks, field) =
            ArrowExport::execute(chunked.clone().into_array(), None, false)?
        else {
            panic!("expected chunked export");
        };
        assert_eq!(field.data_type(), &DataType::Int64);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].to_data(), expected.to_data());

        let ArrowExport::Single(arrow, _) = ArrowExport::execute(chunked.into_array(), None, true)?
        else {
            panic!("expected single export");
        };
        assert_eq!(arrow.to_data(), expected.to_data());

        Ok(())
    }

    #[test]
    fn arrow_export_chunked_multi_chunk_preserves_order_and_values() -> VortexResult<()> {
        let nchunks = 16usize;
        let mut chunks = Vec::with_capacity(nchunks);
        let mut expected_all_nums = Vec::new();
        let mut expected_all_strs = Vec::new();

        for i in 0..nchunks {
            let nums: Vec<Option<i64>> = (0..=i)
                .map(|j| {
                    if (i + j).is_multiple_of(3) {
                        None
                    } else {
                        Some((i * 100 + j) as i64)
                    }
                })
                .collect();
            let strs: Vec<String> = (0..=i).map(|j| format!("chunk-{i}-row-{j}")).collect();
            expected_all_nums.extend(nums.iter().copied());
            expected_all_strs.extend(strs.iter().cloned());

            let num_arr = PrimitiveArray::from_option_iter(nums).into_array();
            let str_arr = VarBinViewArray::from_iter_str(strs).into_array();
            let struct_arr = StructArray::try_new(
                FieldNames::from(["num", "text"]),
                vec![num_arr, str_arr],
                i + 1,
                Validity::NonNullable,
            )?;
            chunks.push(struct_arr.into_array());
        }

        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?;

        let target_field = Field::new_struct(
            "",
            vec![
                Field::new("num", DataType::Int64, true),
                Field::new("text", DataType::Utf8, false),
            ],
            false,
        );

        let ArrowExport::Chunked(exported_chunks, field) = ArrowExport::execute(
            chunked.clone().into_array(),
            Some(target_field.clone()),
            false,
        )?
        else {
            panic!("expected chunked export");
        };
        assert_eq!(field, target_field);
        assert_eq!(exported_chunks.len(), nchunks);

        let mut offset = 0;
        for (i, exported) in exported_chunks.iter().enumerate() {
            let chunk_len = i + 1;
            let arrow_struct = exported
                .as_any()
                .downcast_ref::<ArrowStructArray>()
                .expect("expected StructArray");
            assert_eq!(arrow_struct.len(), chunk_len);
            let expected_nums =
                Int64Array::from(expected_all_nums[offset..offset + chunk_len].to_vec());
            let expected_strs = StringArray::from(
                expected_all_strs[offset..offset + chunk_len]
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            );
            assert_eq!(arrow_struct.column(0).to_data(), expected_nums.to_data());
            assert_eq!(arrow_struct.column(1).to_data(), expected_strs.to_data());
            offset += chunk_len;
        }

        let ArrowExport::Single(combined, field) =
            ArrowExport::execute(chunked.into_array(), Some(target_field.clone()), true)?
        else {
            panic!("expected single export");
        };
        assert_eq!(field, Some(target_field));
        let arrow_struct = combined
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .expect("expected StructArray");
        assert_eq!(arrow_struct.len(), expected_all_nums.len());
        assert_eq!(
            arrow_struct.column(0).to_data(),
            Int64Array::from(expected_all_nums).to_data()
        );
        assert_eq!(
            arrow_struct.column(1).to_data(),
            StringArray::from(
                expected_all_strs
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
            )
            .to_data()
        );

        Ok(())
    }

    #[test]
    fn arrow_export_chunked_error_propagation() -> VortexResult<()> {
        let nchunks = 16usize;
        let failing_chunk = 11usize;
        let mut chunks = Vec::with_capacity(nchunks);

        for i in 0..nchunks {
            let values = if i == failing_chunk {
                vec![Some(i as i64), None]
            } else {
                vec![Some(i as i64), Some((i + 1) as i64)]
            };
            let xs = PrimitiveArray::from_option_iter(values).into_array();
            let struct_arr =
                StructArray::try_new(FieldNames::from(["xs"]), vec![xs], 2, Validity::NonNullable)?;
            chunks.push(struct_arr.into_array());
        }

        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?;
        let non_nullable_target =
            Field::new_struct("", vec![Field::new("xs", DataType::Int64, false)], false);

        for combine_chunks in [false, true] {
            let err = ArrowExport::execute(
                chunked.clone().into_array(),
                Some(non_nullable_target.clone()),
                combine_chunks,
            )
            .err()
            .expect("expected conversion error for null in non-nullable field");
            assert!(
                err.to_string()
                    .contains("non-nullable Arrow field because it contains nulls"),
                "unexpected error for combine_chunks={combine_chunks}: {err}",
            );
        }

        Ok(())
    }

    #[test]
    fn parallel_chunk_export_does_not_head_of_line_block_behind_slow_first_chunk()
    -> VortexResult<()> {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        use parking_lot::Condvar;
        use parking_lot::Mutex;

        let workers = with_pool(|pool| pool.worker_count());
        if workers <= 1 {
            return Ok(());
        }

        // Schedule more items than `workers` so that under `.buffered(workers)`, blocking item 0
        // would stall items >= `workers` and deadlock waiting for all later items to finish.
        let total = workers * 3;
        let later_count = total - 1;
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let finished_later = Arc::new(AtomicUsize::new(0));

        let gate_clone = Arc::clone(&gate);
        let finished_clone = Arc::clone(&finished_later);
        let results = map_ordered_on_pool((0..total).collect(), workers, move |idx| {
            if idx == 0 {
                let (lock, cvar) = &*gate_clone;
                let mut ready = lock.lock();
                while !*ready {
                    cvar.wait(&mut ready);
                }
            } else if finished_clone.fetch_add(1, Ordering::AcqRel) + 1 == later_count {
                let (lock, cvar) = &*gate_clone;
                *lock.lock() = true;
                cvar.notify_all();
            }
            Ok(idx * 10)
        })?;

        let expected: Vec<usize> = (0..total).map(|idx| idx * 10).collect();
        assert_eq!(results, expected);
        assert_eq!(finished_later.load(Ordering::Acquire), later_count);
        Ok(())
    }
}
