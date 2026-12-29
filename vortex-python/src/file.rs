// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow_array::RecordBatchReader;
use arrow_schema::Schema;
use memmap2::Mmap;
use pyo3::exceptions::PyIndexError;
use pyo3::exceptions::PyOverflowError;
use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3::types::PyByteArray;
use pyo3::types::PyBytes;
use pyo3::types::PyList;
use pyo3::types::PyRange;
use pyo3::types::PySequence;
use pyo3::types::PyString;
use vortex::array::ArrayRef;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::buffer::BufferMut;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::FieldNames;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::expr::Expression;
use vortex::expr::root;
use vortex::expr::select;
use vortex::file::Footer;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VortexFile;
use vortex::file::VortexOpenOptions;
use vortex::io::VortexReadAt;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::scan::split_by::SplitBy;
use vortex::layout::segments::MokaSegmentCache;
use vortex::layout::segments::SegmentEviction;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::PyArray;
use crate::arrays::PyArrayRef;
use crate::arrays::from_arrow::from_arrow;
use crate::arrow::FromPyArrow;
use crate::arrow::IntoPyArrow;
use crate::classes::array_class;
use crate::classes::array_fn;
use crate::classes::chunked_array_class;
use crate::current_runtime;
use crate::dataset::PyVortexDataset;
use crate::dtype::PyDType;
use crate::error::PyVortexResult;
use crate::expr::PyExpr;
use crate::install_module;
use crate::io::AnyVortexStore;
use crate::iter::PyArrayIterator;
use crate::object_store::resolve::ResolvedStore;
use crate::object_store::resolve::resolve_store;
use crate::readable::PyReadable;
use crate::scan::PyRepeatedScan;
use crate::session::session;

pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "file")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.file", &m)?;

    m.add_function(wrap_pyfunction!(open, &m)?)?;
    m.add_function(wrap_pyfunction!(open_readable, &m)?)?;
    m.add_function(wrap_pyfunction!(_reopen, &m)?)?;
    m.add_class::<PyVortexFile>()?;
    m.add_class::<PyFooter>()?;
    m.add_class::<PySegmentCache>()?;

    Ok(())
}

/// Reopen a Vortex file by path. The unpickling half of [`PyVortexFile::__reduce__`].
#[pyfunction]
#[pyo3(signature = (path, without_segment_cache, memory_map = false))]
fn _reopen(
    py: Python,
    path: &str,
    without_segment_cache: bool,
    memory_map: bool,
) -> PyVortexResult<PyVortexFile> {
    open(
        py,
        path,
        None,
        None,
        without_segment_cache,
        None,
        None,
        memory_map,
    )
}

/// Open a Vortex file for reading.
///
/// Callers can optionally configure an object store to build from using one of the definitions
/// in the `vortex.store` crate.
#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    store = None,
    footer = None,
    without_segment_cache = false,
    segment_cache = None,
    cache_key = None,
    memory_map = false,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the keyword arguments of vortex.open"
)]
pub fn open(
    py: Python,
    path: &str,
    store: Option<AnyVortexStore>,
    footer: Option<PyRef<PyFooter>>,
    without_segment_cache: bool,
    segment_cache: Option<PyRef<PySegmentCache>>,
    cache_key: Option<String>,
    memory_map: bool,
) -> PyVortexResult<PyVortexFile> {
    if memory_map {
        if store.is_some() {
            return Err(
                PyValueError::new_err("memory_map=True needs a local path, not a store").into(),
            );
        }
        if segment_cache.is_some() || cache_key.is_some() {
            return Err(PyValueError::new_err(
                "memory_map=True reads segments from the page cache; it cannot use a segment_cache",
            )
            .into());
        }

        let footer = footer.map(|footer| footer.footer.clone());
        return open_memory_mapped(py, path, footer);
    }

    let origin = if store.is_some() {
        Origin::Store
    } else {
        Origin::Path
    };
    let mut options = open_options(
        without_segment_cache,
        segment_cache.as_deref(),
        cache_key.as_deref(),
    )?;
    if let Some(footer) = footer {
        // The file size is not known without IO here, so a footer from a different file is not
        // detected. The caller must pass the footer of this same, unchanged file.
        options = options.with_footer(footer.footer.clone());
    }

    let vxf = py.detach(|| {
        current_runtime().block_on(async {
            match resolve_store(path, store.map(|x| x.into_inner()))? {
                ResolvedStore::ObjectStore(store, path) => {
                    options.open_object_store(&store, path).await
                }
                ResolvedStore::Path(path) => options.open_path(path).await,
            }
        })
    })?;

    Ok(PyVortexFile {
        vxf,
        path: path.to_string(),
        origin,
        without_segment_cache,
        memory_map: false,
    })
}

/// Open a local file as a memory map, whose segments are then slices of the map.
///
/// Reads then need no IO requests, no IO threads and no copies: the page cache serves them. A
/// known `footer` means the open reads nothing, so it keeps the GIL. Without one, the footer read
/// can fault pages in from disk, so the GIL is released.
fn open_memory_mapped(
    py: Python,
    path: &str,
    footer: Option<Footer>,
) -> PyVortexResult<PyVortexFile> {
    let path_buf = match resolve_store(path, None)? {
        ResolvedStore::Path(path) => path,
        ResolvedStore::ObjectStore(..) => {
            return Err(PyValueError::new_err(format!(
                "memory_map=True needs a local path, not {path:?}"
            ))
            .into());
        }
    };

    let has_footer = footer.is_some();
    let open = move || -> VortexResult<VortexFile> {
        let file = std::fs::File::open(&path_buf)?;
        // SAFETY: Vortex files are immutable once written. A file that is changed or truncated
        // while mapped gives wrong data or SIGBUS, as with any memory-mapped reader.
        let mmap = unsafe { Mmap::map(&file)? };

        let mut options = session().open_options();
        if let Some(footer) = footer {
            options = options.with_footer(footer);
        }
        options.open_buffer(ByteBuffer::from(mmap))
    };

    let vxf = if has_footer {
        open()?
    } else {
        py.detach(open)?
    };

    Ok(PyVortexFile {
        vxf,
        path: path.to_string(),
        origin: Origin::Path,
        without_segment_cache: true,
        memory_map: true,
    })
}

/// Open a Vortex file through a Python object that performs the IO itself (see [`PyReadable`]).
///
/// A `footer` taken from an earlier open of the same file skips the footer read entirely.
#[pyfunction]
#[pyo3(signature = (
    reader,
    *,
    footer = None,
    concurrency = None,
    without_segment_cache = false,
    segment_cache = None,
    cache_key = None,
))]
pub fn open_readable(
    py: Python,
    reader: &Bound<PyAny>,
    footer: Option<PyRef<PyFooter>>,
    concurrency: Option<usize>,
    without_segment_cache: bool,
    segment_cache: Option<PyRef<PySegmentCache>>,
    cache_key: Option<String>,
) -> PyVortexResult<PyVortexFile> {
    let options = open_options(
        without_segment_cache,
        segment_cache.as_deref(),
        cache_key.as_deref(),
    )?;
    let readable = Arc::new(PyReadable::try_new(
        reader,
        session().handle(),
        concurrency,
    )?);
    let name = readable
        .uri()
        .map(|uri| uri.to_string())
        .unwrap_or_default();

    let footer = footer.map(|footer| footer.footer.clone());

    let vxf = py.detach(|| {
        current_runtime().block_on(async {
            let mut options = options;
            if let Some(footer) = footer {
                // The size was read when the readable was created, so this does no IO. With it,
                // the open rejects a footer whose segments lie past the end of this source.
                let file_size = readable.size().await?;
                options = options.with_footer(footer).with_file_size(file_size);
            }
            options.open(readable).await
        })
    })?;

    Ok(PyVortexFile {
        vxf,
        path: name,
        origin: Origin::Readable,
        without_segment_cache,
        memory_map: false,
    })
}

/// Open options with the segment cache that the caller asked for.
///
/// A shared `segment_cache` needs a `cache_key`. Without one, each file gets a private cache,
/// unless `without_segment_cache` is set.
fn open_options(
    without_segment_cache: bool,
    segment_cache: Option<&PySegmentCache>,
    cache_key: Option<&str>,
) -> PyResult<VortexOpenOptions> {
    let options = session().open_options();

    match (segment_cache, cache_key) {
        (Some(_), _) if without_segment_cache => Err(PyValueError::new_err(
            "segment_cache cannot be combined with without_segment_cache=True",
        )),
        (Some(cache), Some(key)) => {
            Ok(options.with_segment_cache(Arc::new(cache.cache.for_file(key))))
        }
        (Some(_), None) => Err(PyValueError::new_err(
            "segment_cache requires a cache_key that identifies the file's contents",
        )),
        (None, Some(_)) => Err(PyValueError::new_err("cache_key requires a segment_cache")),
        (None, None) if without_segment_cache => Ok(options),
        // A private cache holds only this file, so any key will do. It serves re-reads of this
        // one file, where TinyLFU keeps a stable hot set that LRU would evict on every pass.
        (None, None) => Ok(options.with_segment_cache(Arc::new(
            MokaSegmentCache::new(256 << 20, SegmentEviction::TinyLfu).for_file(""),
        ))),
    }
}

/// A segment cache that many Vortex files share, capped by total bytes.
///
/// Pass it to :func:`vortex.open` or :func:`vortex.open_readable` with a ``cache_key``. Files
/// opened with the same key share cached segments, so a file opened again, for example once per
/// batch, does not read them again. The key must identify the file's contents, not only its
/// location: a file that has changed must get a new key.
///
/// It is safe to share between threads, but it is not picklable: create one in each process.
///
/// Parameters
/// ----------
/// max_bytes : :class:`int`
///     The most bytes of segments to hold. The least recently used segments are evicted first.
#[pyclass(name = "SegmentCache", module = "vortex", frozen)]
pub struct PySegmentCache {
    cache: MokaSegmentCache,
}

#[pymethods]
impl PySegmentCache {
    #[new]
    fn new(max_bytes: u64) -> Self {
        Self {
            cache: MokaSegmentCache::new(max_bytes, SegmentEviction::Lru),
        }
    }

    /// The total bytes of the cached segments.
    ///
    /// Returns
    /// -------
    /// :class:`int`
    #[getter]
    fn size_bytes(&self, py: Python) -> u64 {
        self.sync(py);
        self.cache.weighted_size()
    }

    /// The number of cached segments.
    ///
    /// Returns
    /// -------
    /// :class:`int`
    #[getter]
    fn entry_count(&self, py: Python) -> u64 {
        self.sync(py);
        self.cache.entry_count()
    }

    /// Remove every cached segment.
    fn clear(&self) {
        self.cache.invalidate_all();
    }
}

impl PySegmentCache {
    /// Apply pending inserts and evictions, so that the counts are exact.
    fn sync(&self, py: Python) {
        py.detach(|| current_runtime().block_on(self.cache.run_pending_tasks()));
    }
}

/// Where a [`PyVortexFile`] was opened from, which decides whether it can be pickled.
#[derive(Clone, Copy)]
enum Origin {
    /// A path or URL resolved through the default registry: reopenable by path alone.
    Path,
    /// A path within an explicit object store, which is not picklable.
    Store,
    /// A Python readable, whose IO state cannot be transferred.
    Readable,
}

/// The parsed footer of a Vortex file: its layout, segment map and dtype.
///
/// Pass it to :func:`vortex.open` or :func:`vortex.open_readable` to open the same file again
/// without reading the footer. It holds no IO state, but it is not picklable.
#[pyclass(name = "Footer", module = "vortex", frozen)]
pub struct PyFooter {
    footer: Footer,
}

#[pymethods]
impl PyFooter {
    /// The number of rows in the file.
    ///
    /// Returns
    /// -------
    /// :class:`int`
    #[getter]
    fn row_count(&self) -> u64 {
        self.footer.row_count()
    }
}

#[pyclass(name = "VortexFile", module = "vortex", frozen)]
pub struct PyVortexFile {
    vxf: VortexFile,
    /// The path this file was opened from, retained so that it can be reopened in another process.
    /// For a Python readable this is its `name`, if it has one, and empty otherwise.
    path: String,
    origin: Origin,
    without_segment_cache: bool,
    /// Whether the file is a memory map of a local file; a reopen maps it again.
    memory_map: bool,
}

#[pymethods]
impl PyVortexFile {
    fn __len__(slf: PyRef<Self>) -> PyResult<usize> {
        Ok(usize::try_from(slf.vxf.row_count())?)
    }

    /// The path or URL this file was opened from.
    ///
    /// Returns
    /// -------
    /// :class:`.str`
    #[getter]
    fn path(slf: PyRef<Self>) -> String {
        slf.path.clone()
    }

    /// Support for Python's pickle protocol: the file is reopened by path in the receiving process.
    ///
    /// Only the path is transferred, never any read state or segment cache, so this is cheap enough
    /// to send a file to every worker of a multiprocessing pool or Ray job.
    ///
    /// Raises
    /// ------
    /// :class:`TypeError`
    ///     If the file was opened with an explicit ``store``, since object stores cannot be
    ///     pickled, or from a Python file object or readable. Pass the URL to
    ///     :func:`vortex.open` in the worker instead.
    fn __reduce__<'py>(
        slf: PyRef<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (String, bool, bool))> {
        match slf.origin {
            Origin::Path => {}
            Origin::Store => {
                return Err(PyTypeError::new_err(
                    "cannot pickle a VortexFile opened with an explicit store, because object \
                     stores are not picklable; open it from its URL in the receiving process \
                     instead",
                ));
            }
            Origin::Readable => {
                return Err(PyTypeError::new_err(
                    "cannot pickle a VortexFile opened from a Python readable; open it again in \
                     the receiving process instead",
                ));
            }
        }
        let py = slf.py();
        let module = PyModule::import(py, "vortex._lib.file")?;
        let reopen = module.getattr(intern!(py, "_reopen"))?;
        Ok((
            reopen,
            (slf.path.clone(), slf.without_segment_cache, slf.memory_map),
        ))
    }

    #[getter]
    fn dtype(slf: Bound<Self>) -> PyResult<Bound<PyDType>> {
        PyDType::init(slf.py(), slf.get().vxf.dtype().clone())
    }

    /// The parsed footer, for opening the same file again without reading it.
    #[getter]
    fn footer(&self) -> PyFooter {
        PyFooter {
            footer: self.vxf.footer().clone(),
        }
    }

    #[pyo3(signature = (projection = None, *, expr = None, limit = None, indices = None, batch_size = None, concurrency = None))]
    fn scan(
        slf: Bound<Self>,
        projection: Option<PyIntoProjection>,
        expr: Option<PyExpr>,
        limit: Option<u64>,
        indices: Option<&Bound<PyAny>>,
        batch_size: Option<usize>,
        concurrency: Option<usize>,
    ) -> PyVortexResult<PyArrayIterator> {
        let vxf = &slf.get().vxf;
        let projection = projection.map(|p| p.0);
        let expr = expr.map(|e| e.into_inner());
        let indices = row_indices(slf.py(), indices, Some(vxf.row_count()))?;
        let concurrency = check_concurrency(concurrency)?;

        // Building the scan is lazy and cheap, so it runs without releasing the GIL.
        let builder = scan_builder(
            vxf,
            projection,
            expr,
            limit,
            indices,
            batch_size,
            concurrency,
        )?;
        Ok(PyArrayIterator::new(Box::new(
            builder.into_array_iter(&current_runtime())?,
        )))
    }

    #[pyo3(signature = (projection = None, *, expr = None, limit = None, indices = None, batch_size = None, concurrency = None))]
    fn prepare(
        slf: Bound<Self>,
        projection: Option<PyIntoProjection>,
        expr: Option<PyExpr>,
        limit: Option<u64>,
        indices: Option<&Bound<PyAny>>,
        batch_size: Option<usize>,
        concurrency: Option<usize>,
    ) -> PyVortexResult<PyRepeatedScan> {
        let vxf = &slf.get().vxf;
        let projection = projection.map(|p| p.0);
        let expr = expr.map(|e| e.into_inner());
        let indices = row_indices(slf.py(), indices, Some(vxf.row_count()))?;
        let concurrency = check_concurrency(concurrency)?;

        let scan = scan_builder(
            vxf,
            projection,
            expr,
            limit,
            indices,
            batch_size,
            concurrency,
        )?
        .prepare()?;

        Ok(PyRepeatedScan {
            scan: Arc::new(scan),
            row_count: slf.get().vxf.row_count(),
        })
    }

    #[pyo3(signature = (projection = None, *, expr = None, limit = None, indices = None, batch_size = None, schema = None, concurrency = None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Python keyword arguments"
    )]
    fn to_arrow(
        slf: Bound<Self>,
        projection: Option<PyIntoProjection>,
        expr: Option<PyExpr>,
        limit: Option<u64>,
        indices: Option<&Bound<PyAny>>,
        batch_size: Option<usize>,
        schema: Option<&Bound<PyAny>>,
        concurrency: Option<usize>,
    ) -> PyVortexResult<Py<PyAny>> {
        let vxf = &slf.get().vxf;
        let projection = projection.map(|p| p.0);
        let expr = expr.map(|e| e.into_inner());
        let indices = row_indices(slf.py(), indices, Some(vxf.row_count()))?;
        let concurrency = check_concurrency(concurrency)?;
        let schema = schema
            .map(|schema| Schema::from_pyarrow(&schema.as_borrowed()))
            .transpose()?
            .map(Arc::new);

        // Building the reader is lazy and cheap, so it runs without releasing the GIL. The scan
        // runs as pyarrow pulls batches, and pyarrow releases the GIL while it does.
        let builder = scan_builder(
            vxf,
            projection,
            expr,
            limit,
            indices,
            batch_size,
            concurrency,
        )?;

        let schema = match schema {
            Some(schema) => schema,
            None => Arc::new(session().arrow().to_arrow_schema(&builder.dtype()?)?),
        };
        let reader = builder.into_record_batch_reader(schema, &current_runtime())?;

        let rbr: Box<dyn RecordBatchReader + Send> = Box::new(reader);
        Ok(rbr.into_pyarrow(slf.py())?)
    }

    #[pyo3(signature = (*, concurrency = None))]
    fn to_dataset(slf: Bound<Self>, concurrency: Option<usize>) -> PyVortexResult<PyVortexDataset> {
        let concurrency = check_concurrency(concurrency)?;
        Ok(PyVortexDataset::try_new(
            slf.get().vxf.clone(),
            concurrency,
        )?)
    }

    #[pyo3(signature = (*))]
    pub fn splits(&self) -> PyVortexResult<Vec<(u64, u64)>> {
        Ok(self
            .vxf
            .splits()?
            .into_iter()
            .map(|x| (x.start, x.end))
            .collect())
    }
}

/// Index counts below this are decoded with the GIL held.
///
/// Releasing the GIL costs a wait to take it back. When other threads hold it, that wait is much
/// longer than decoding a short index list, which is the usual request for random row reads.
const DETACHED_ROW_INDICES: usize = 1 << 16;

/// Decode row indices from a Vortex array, PyArrow array, NumPy array, range, or Python integer
/// sequence into a strictly sorted `u64` buffer.
///
/// Immutable Vortex arrays keep zero-copy decoding for `u64`/`i64` buffers (and release the GIL
/// for long lists above [`DETACHED_ROW_INDICES`]). Externally backed Arrow and NumPy arrays are
/// snapshotted into an owned `Buffer<u64>` while holding the GIL so subsequent Python mutations
/// cannot break the [`StrictSortedBuffer`] invariant or race with background scan threads.
pub(crate) fn row_indices<'py>(
    py: Python<'py>,
    indices: Option<&Bound<'py, PyAny>>,
    row_count: Option<u64>,
) -> PyVortexResult<Option<StrictSortedBuffer<u64>>> {
    let Some(ob) = indices else {
        return Ok(None);
    };

    if ob.is_instance_of::<PyArray>() {
        let array = ob.extract::<PyArrayRef>()?.into_inner();
        let sorted = decode_vortex_array_row_indices(py, array)?;
        check_row_indices_upper_bound(&sorted, row_count)?;
        return Ok(Some(sorted));
    }

    if ob.is_instance(array_class(py)?)? || ob.is_instance(chunked_array_class(py)?)? {
        let array = from_arrow(&ob.as_borrowed())?.into_inner();
        return Ok(Some(external_array_to_row_indices(array, row_count)?));
    }

    if let Ok(range) = ob.cast::<PyRange>() {
        return Ok(Some(range_to_row_indices(py, range, row_count)?));
    }

    if ob.hasattr(intern!(py, "__arrow_c_array__"))?
        || ob.hasattr(intern!(py, "__array_interface__"))?
    {
        let pa_array = array_fn(py)?.call1((ob,))?;
        let array = from_arrow(&pa_array.as_borrowed())?.into_inner();
        return Ok(Some(external_array_to_row_indices(array, row_count)?));
    }

    if ob.is_instance_of::<PyString>()
        || ob.is_instance_of::<PyBytes>()
        || ob.is_instance_of::<PyByteArray>()
    {
        return Err(PyTypeError::new_err(
            "indices must be a Vortex Array, Arrow Array, NumPy array, or sequence of integers",
        )
        .into());
    }

    if let Ok(seq) = ob.cast::<PySequence>() {
        return Ok(Some(sequence_to_row_indices(py, seq, row_count)?));
    }

    Err(PyTypeError::new_err(
        "indices must be a Vortex Array, Arrow Array, NumPy array, or sequence of integers",
    )
    .into())
}

fn check_row_indices_upper_bound(
    indices: &StrictSortedBuffer<u64>,
    row_count: Option<u64>,
) -> PyVortexResult<()> {
    let Some(&last) = indices.last() else {
        return Ok(());
    };
    if let Some(row_count) = row_count {
        if last >= row_count {
            return Err(PyIndexError::new_err(format!(
                "index {last} is out of bounds for file with {row_count} rows"
            ))
            .into());
        }
    } else if last == u64::MAX {
        return Err(PyIndexError::new_err("row index u64::MAX is out of bounds").into());
    }
    Ok(())
}

fn check_u64_buffer_capacity(len: usize) -> PyVortexResult<()> {
    let Some(bytes) = len.checked_mul(size_of::<u64>()) else {
        return Err(PyOverflowError::new_err(format!(
            "row index count {len} exceeds maximum allocatable size"
        ))
        .into());
    };
    if bytes > isize::MAX as usize {
        return Err(PyOverflowError::new_err(format!(
            "row index count {len} exceeds maximum allocatable size"
        ))
        .into());
    }
    Ok(())
}

fn decode_vortex_array_row_indices(
    py: Python<'_>,
    indices: ArrayRef,
) -> VortexResult<StrictSortedBuffer<u64>> {
    let detach = indices.len() >= DETACHED_ROW_INDICES;
    let decode = move || array_to_row_indices(indices);
    if detach { py.detach(decode) } else { decode() }
}

/// Validate and copy an externally backed (Arrow / NumPy) integer array into an owned, strictly
/// increasing `u64` buffer while raising consistent Python exception types.
fn external_array_to_row_indices(
    indices: ArrayRef,
    row_count: Option<u64>,
) -> PyVortexResult<StrictSortedBuffer<u64>> {
    let DType::Primitive(ptype, _) = indices.dtype() else {
        return Err(PyTypeError::new_err(format!(
            "row indices must be an integer array, got {}",
            indices.dtype()
        ))
        .into());
    };
    if !ptype.is_int() {
        return Err(PyTypeError::new_err(format!(
            "row indices must be an integer array, got {}",
            indices.dtype()
        ))
        .into());
    }

    let prim = match indices.try_downcast::<Primitive>() {
        Ok(prim) => prim,
        Err(array) => array.execute::<PrimitiveArray>(&mut session().create_execution_ctx())?,
    };

    let has_nulls = match prim.validity()? {
        Validity::NonNullable | Validity::AllValid => false,
        Validity::AllInvalid => !prim.is_empty(),
        Validity::Array(_) => !prim.all_valid(&mut session().create_execution_ctx())?,
    };
    if has_nulls {
        return Err(PyValueError::new_err("row indices must not contain null values").into());
    }

    let sorted = match prim.ptype() {
        PType::U64 => snapshot_unsigned_row_indices(prim.into_buffer::<u64>().as_slice())?,
        PType::I64 => snapshot_signed_row_indices(prim.into_buffer::<i64>().as_slice())?,
        PType::U32 => snapshot_unsigned_row_indices(prim.into_buffer::<u32>().as_slice())?,
        PType::U16 => snapshot_unsigned_row_indices(prim.into_buffer::<u16>().as_slice())?,
        PType::U8 => snapshot_unsigned_row_indices(prim.into_buffer::<u8>().as_slice())?,
        PType::I32 => snapshot_signed_row_indices(prim.into_buffer::<i32>().as_slice())?,
        PType::I16 => snapshot_signed_row_indices(prim.into_buffer::<i16>().as_slice())?,
        PType::I8 => snapshot_signed_row_indices(prim.into_buffer::<i8>().as_slice())?,
        other => {
            return Err(PyTypeError::new_err(format!(
                "row indices must be an integer array, got {other}"
            ))
            .into());
        }
    };
    check_row_indices_upper_bound(&sorted, row_count)?;
    Ok(sorted)
}

fn snapshot_unsigned_row_indices<T: Copy + Into<u64>>(
    values: &[T],
) -> PyVortexResult<StrictSortedBuffer<u64>> {
    check_u64_buffer_capacity(values.len())?;
    let mut out = BufferMut::<u64>::with_capacity(values.len());
    let mut prev: Option<u64> = None;
    for (idx, &v) in values.iter().enumerate() {
        let v = v.into();
        if let Some(p) = prev
            && p >= v
        {
            return Err(PyValueError::new_err(format!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            ))
            .into());
        }
        prev = Some(v);
        out.push(v);
    }
    // SAFETY: every consecutive pair was checked to satisfy `prev < v`, and `out` is a freshly
    // allocated owned buffer.
    Ok(unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) })
}

fn snapshot_signed_row_indices<T: Copy + TryInto<u64> + Display>(
    values: &[T],
) -> PyVortexResult<StrictSortedBuffer<u64>> {
    check_u64_buffer_capacity(values.len())?;
    let mut out = BufferMut::<u64>::with_capacity(values.len());
    let mut prev: Option<u64> = None;
    for (idx, &v) in values.iter().enumerate() {
        let Ok(v) = v.try_into() else {
            return Err(PyIndexError::new_err(format!(
                "row index {v} at position {idx} must be non-negative"
            ))
            .into());
        };
        if let Some(p) = prev
            && p >= v
        {
            return Err(PyValueError::new_err(format!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            ))
            .into());
        }
        prev = Some(v);
        out.push(v);
    }
    // SAFETY: every consecutive pair was checked to satisfy `prev < v`, and `out` is a freshly
    // allocated owned buffer.
    Ok(unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) })
}

/// Validate and convert an integer Vortex array into a strictly increasing `u64` buffer.
///
/// For `u64` and `i64` primitive arrays this is zero-copy (single pass); narrower integer types
/// widen into a `Buffer<u64>` while validating non-negativity and strict ascending order in a
/// single pass.
pub(crate) fn array_to_row_indices(indices: ArrayRef) -> VortexResult<StrictSortedBuffer<u64>> {
    let DType::Primitive(ptype, _) = indices.dtype() else {
        vortex_bail!(
            "row indices must be an integer array, got {}",
            indices.dtype()
        );
    };
    if !ptype.is_int() {
        vortex_bail!(
            "row indices must be an integer array, got {}",
            indices.dtype()
        );
    }

    let prim = match indices.try_downcast::<Primitive>() {
        Ok(prim) => prim,
        Err(array) => array.execute::<PrimitiveArray>(&mut session().create_execution_ctx())?,
    };

    let has_nulls = match prim.validity()? {
        Validity::NonNullable | Validity::AllValid => false,
        Validity::AllInvalid => !prim.is_empty(),
        Validity::Array(_) => !prim.all_valid(&mut session().create_execution_ctx())?,
    };
    if has_nulls {
        vortex_bail!("row indices must not contain null values");
    }

    primitive_to_row_indices(prim)
}

fn primitive_to_row_indices(prim: PrimitiveArray) -> VortexResult<StrictSortedBuffer<u64>> {
    match prim.ptype() {
        PType::U64 => StrictSortedBuffer::try_new(prim.into_buffer::<u64>()),
        PType::I64 => {
            let buf = prim.into_buffer::<i64>();
            validate_non_negative_strictly_increasing_i64(buf.as_slice())?;
            let u64_buf = Buffer::<u64>::from_byte_buffer(buf.into_byte_buffer());
            // SAFETY: every element was checked to be >= 0 and strictly increasing; non-negative
            // two's-complement `i64` values have identical representation and ordering as `u64`.
            Ok(unsafe { StrictSortedBuffer::new_unchecked(u64_buf) })
        }
        PType::U32 => widen_unsigned_row_indices(prim.into_buffer::<u32>().as_slice()),
        PType::U16 => widen_unsigned_row_indices(prim.into_buffer::<u16>().as_slice()),
        PType::U8 => widen_unsigned_row_indices(prim.into_buffer::<u8>().as_slice()),
        PType::I32 => widen_signed_row_indices(prim.into_buffer::<i32>().as_slice()),
        PType::I16 => widen_signed_row_indices(prim.into_buffer::<i16>().as_slice()),
        PType::I8 => widen_signed_row_indices(prim.into_buffer::<i8>().as_slice()),
        other => vortex_bail!("row indices must be an integer array, got {other}"),
    }
}

fn validate_non_negative_strictly_increasing_i64(values: &[i64]) -> VortexResult<()> {
    let mut prev: Option<i64> = None;
    for (idx, &v) in values.iter().enumerate() {
        if v < 0 {
            vortex_bail!("row index {v} at position {idx} must be non-negative");
        }
        if let Some(p) = prev
            && p >= v
        {
            vortex_bail!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            );
        }
        prev = Some(v);
    }
    Ok(())
}

fn widen_unsigned_row_indices<T: Copy + Into<u64>>(
    values: &[T],
) -> VortexResult<StrictSortedBuffer<u64>> {
    let mut out = BufferMut::<u64>::with_capacity(values.len());
    let mut prev: Option<u64> = None;
    for (idx, &v) in values.iter().enumerate() {
        let v = v.into();
        if let Some(p) = prev
            && p >= v
        {
            vortex_bail!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            );
        }
        prev = Some(v);
        out.push(v);
    }
    // SAFETY: every consecutive pair was checked to satisfy `prev < v`.
    Ok(unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) })
}

fn widen_signed_row_indices<T: Copy + TryInto<u64> + Display>(
    values: &[T],
) -> VortexResult<StrictSortedBuffer<u64>> {
    let mut out = BufferMut::<u64>::with_capacity(values.len());
    let mut prev: Option<u64> = None;
    for (idx, &v) in values.iter().enumerate() {
        let Ok(v) = v.try_into() else {
            vortex_bail!("row index {v} at position {idx} must be non-negative");
        };
        if let Some(p) = prev
            && p >= v
        {
            vortex_bail!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            );
        }
        prev = Some(v);
        out.push(v);
    }
    // SAFETY: every consecutive pair was checked to satisfy `prev < v`.
    Ok(unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) })
}

fn range_to_row_indices(
    py: Python<'_>,
    range: &Bound<'_, PyRange>,
    row_count: Option<u64>,
) -> PyVortexResult<StrictSortedBuffer<u64>> {
    let start_obj = range.getattr(intern!(py, "start"))?;
    let stop_obj = range.getattr(intern!(py, "stop"))?;
    let step_obj = range.getattr(intern!(py, "step"))?;
    let step_neg = step_obj.lt(0)?;

    // Check emptiness using arbitrary-precision Python ints so huge empty ranges like
    // `range(1 << 64, 0)` never overflow `isize`.
    if (!step_neg && start_obj.ge(&stop_obj)?) || (step_neg && start_obj.le(&stop_obj)?) {
        return Ok(StrictSortedBuffer::default());
    }

    let start_u64 = match start_obj.extract::<u64>() {
        Ok(v) => v,
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            if start_obj.lt(0)? {
                return Err(PyIndexError::new_err(format!(
                    "row index {start_obj} at position 0 must be non-negative"
                ))
                .into());
            }
            return Err(PyIndexError::new_err(format!(
                "row index {start_obj} at position 0 exceeds u64::MAX"
            ))
            .into());
        }
        Err(err) => return Err(err.into()),
    };

    if let Some(rc) = row_count {
        if start_u64 >= rc {
            return Err(PyIndexError::new_err(format!(
                "index {start_u64} is out of bounds for file with {rc} rows"
            ))
            .into());
        }
    } else if start_u64 == u64::MAX {
        return Err(PyIndexError::new_err("row index u64::MAX is out of bounds").into());
    }

    // Handle singleton ranges (e.g. `range(0, 1, 1 << 100)` or `range(3, 2, -1)`) before
    // extracting `step` or `len` as machine integers.
    let second_obj = start_obj.add(&step_obj)?;
    if (!step_neg && second_obj.ge(&stop_obj)?) || (step_neg && second_obj.le(&stop_obj)?) {
        let mut out = BufferMut::<u64>::with_capacity(1);
        out.push(start_u64);
        // SAFETY: a 1-element buffer is strictly increasing.
        return Ok(unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) });
    }

    if step_neg {
        if second_obj.lt(0)? {
            return Err(
                PyIndexError::new_err("row index at position 1 must be non-negative").into(),
            );
        }
        return Err(PyValueError::new_err(
            "buffer values must be strictly increasing at positions 0 and 1",
        )
        .into());
    }

    // Multi-element positive-step range: validate upper bound BEFORE allocating.
    let len = match range.len() {
        Ok(len) => len,
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            if let Some(rc) = row_count
                && rc <= isize::MAX as u64
            {
                return Err(
                    PyIndexError::new_err(format!("range exceeds file row count {rc}")).into(),
                );
            }
            return Err(err.into());
        }
        Err(err) => return Err(err.into()),
    };

    let step_u64 = match step_obj.extract::<u64>() {
        Ok(step) => step,
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            return Err(PyIndexError::new_err("row index at position 1 exceeds u64::MAX").into());
        }
        Err(err) => return Err(err.into()),
    };

    let last = step_u64
        .checked_mul((len - 1) as u64)
        .and_then(|delta| start_u64.checked_add(delta))
        .ok_or_else(|| {
            PyIndexError::new_err(format!(
                "row index at position {} exceeds u64::MAX",
                len - 1
            ))
        })?;

    if let Some(rc) = row_count {
        if last >= rc {
            return Err(PyIndexError::new_err(format!(
                "index {last} is out of bounds for file with {rc} rows"
            ))
            .into());
        }
    } else if last == u64::MAX {
        return Err(PyIndexError::new_err("row index u64::MAX is out of bounds").into());
    }

    check_u64_buffer_capacity(len)?;

    let build = move || {
        let mut out = BufferMut::<u64>::with_capacity(len);
        let mut value = start_u64;
        for _ in 0..len {
            out.push(value);
            value = value.wrapping_add(step_u64);
        }
        // SAFETY: Multi-element ranges have a positive step, and the last
        // emitted value was checked above. Only the unused next value may wrap.
        unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) }
    };

    Ok(if len >= DETACHED_ROW_INDICES {
        py.detach(build)
    } else {
        build()
    })
}

fn sequence_to_row_indices(
    py: Python<'_>,
    seq: &Bound<'_, PySequence>,
    row_count: Option<u64>,
) -> PyVortexResult<StrictSortedBuffer<u64>> {
    let len = seq.len()?;
    check_u64_buffer_capacity(len)?;
    let mut out = BufferMut::<u64>::with_capacity(len);
    let mut prev: Option<u64> = None;
    for (idx, item) in seq.try_iter()?.enumerate() {
        let item = item?;
        if item.is_none() {
            return Err(PyValueError::new_err("row indices must not contain null values").into());
        }
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "row index at position {idx} must be an integer, not bool"
            ))
            .into());
        }
        let value = match item.extract::<u64>() {
            Ok(v) => v,
            Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
                if item.lt(0)? {
                    return Err(PyIndexError::new_err(format!(
                        "row index {item} at position {idx} must be non-negative"
                    ))
                    .into());
                }
                return Err(PyIndexError::new_err(format!(
                    "row index {item} at position {idx} exceeds u64::MAX"
                ))
                .into());
            }
            Err(_) => {
                return Err(PyTypeError::new_err(format!(
                    "row index at position {idx} must be an integer, got {}",
                    item.get_type()
                ))
                .into());
            }
        };
        if let Some(p) = prev
            && p >= value
        {
            return Err(PyValueError::new_err(format!(
                "buffer values must be strictly increasing at positions {} and {}",
                idx - 1,
                idx
            ))
            .into());
        }
        prev = Some(value);
        out.push(value);
    }
    // SAFETY: every consecutive pair was verified to satisfy `prev < value`.
    let sorted = unsafe { StrictSortedBuffer::new_unchecked(out.freeze()) };
    check_row_indices_upper_bound(&sorted, row_count)?;
    Ok(sorted)
}

pub(crate) fn validate_positive_split_size(size: Option<usize>) -> PyVortexResult<Option<usize>> {
    if size == Some(0) {
        return Err(PyValueError::new_err("batch_size must be greater than zero").into());
    }
    Ok(size)
}

/// Check a `concurrency` argument from Python, which must be at least 1 when given.
pub(crate) fn check_concurrency(concurrency: Option<usize>) -> PyResult<Option<usize>> {
    match concurrency {
        Some(0) => Err(PyValueError::new_err("concurrency must be at least 1")),
        concurrency => Ok(concurrency),
    }
}

fn scan_builder(
    vxf: &VortexFile,
    projection: Option<Expression>,
    expr: Option<Expression>,
    limit: Option<u64>,
    indices: Option<StrictSortedBuffer<u64>>,
    batch_size: Option<usize>,
    concurrency: Option<usize>,
) -> PyVortexResult<ScanBuilder<ArrayRef>> {
    let batch_size = validate_positive_split_size(batch_size)?;
    let projection = projection
        .unwrap_or_else(root)
        .bind(vxf.dtype())?
        .optimize_recursive()?;
    let expr = expr
        .map(|expr| expr.bind(vxf.dtype())?.optimize_recursive())
        .transpose()?;
    let mut builder = vxf
        .scan()?
        .with_some_filter(expr)
        .with_projection(projection);

    if let Some(limit) = limit {
        builder = builder.with_limit(limit);
    }

    if let Some(indices) = indices {
        builder = builder.with_row_indices(indices);
    }

    if let Some(batch_size) = batch_size {
        builder = builder.with_split_by(SplitBy::RowCount(batch_size));
    }

    // The bound applies to the per-worker concurrency scaled by the worker count. Setting both to
    // `concurrency` makes it the total, so it can also raise the default.
    if let Some(concurrency) = concurrency {
        builder = builder
            .with_concurrency(concurrency)
            .with_some_max_splits_in_flight(NonZeroUsize::new(concurrency));
    }

    Ok(builder)
}

pub struct PyIntoProjection(Expression);

impl<'py> FromPyObject<'_, 'py> for PyIntoProjection {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        // If it's a list of strings, convert to a column selection.
        if let Ok(py_list) = ob.cast::<PyList>() {
            let cols = py_list
                .iter()
                .map(|item| item.extract::<String>())
                .collect::<PyResult<Vec<String>>>()?;
            return Ok(PyIntoProjection(select(
                cols.into_iter().collect::<FieldNames>(),
                root(),
            )));
        }

        // If it's an expression, just return it.
        if let Ok(py_expr) = ob.cast::<PyExpr>() {
            return Ok(PyIntoProjection(py_expr.get().inner().clone()));
        }

        Err(PyTypeError::new_err(
            "projection must be a list of strings or a vortex.Expr",
        ))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::ChunkedArray;
    use vortex::array::arrays::NullArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::VarBinViewArray;
    use vortex::array::validity::Validity;
    use vortex::buffer::Buffer;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::encodings::sequence::Sequence;
    use vortex::error::VortexResult;

    use super::array_to_row_indices;

    #[test]
    fn test_array_to_row_indices_u64_zero_copy() -> VortexResult<()> {
        let buf = buffer![0u64, 5, 100, u64::MAX];
        let ptr = buf.as_ptr();
        let arr = PrimitiveArray::new(buf, Validity::NonNullable).into_array();
        let sorted = array_to_row_indices(arr)?;
        assert_eq!(sorted.as_slice(), &[0, 5, 100, u64::MAX]);
        assert_eq!(sorted.as_ptr(), ptr);
        Ok(())
    }

    #[test]
    fn test_array_to_row_indices_i64_zero_copy() -> VortexResult<()> {
        let buf = buffer![0i64, 5, 100, i64::MAX];
        let ptr = buf.as_ptr().cast::<u64>();
        let arr = PrimitiveArray::new(buf, Validity::NonNullable).into_array();
        let sorted = array_to_row_indices(arr)?;
        assert_eq!(sorted.as_slice(), &[0, 5, 100, i64::MAX as u64]);
        assert_eq!(sorted.as_ptr(), ptr);
        Ok(())
    }

    #[rstest]
    #[case::u8(PrimitiveArray::new(buffer![0u8, 4, 255], Validity::NonNullable).into_array(), &[0, 4, 255])]
    #[case::u16(PrimitiveArray::new(buffer![1u16, 1000], Validity::NonNullable).into_array(), &[1, 1000])]
    #[case::u32(PrimitiveArray::new(buffer![0u32, 42, u32::MAX], Validity::NonNullable).into_array(), &[0, 42, u32::MAX as u64])]
    #[case::i8(PrimitiveArray::new(buffer![0i8, 12, 127], Validity::NonNullable).into_array(), &[0, 12, 127])]
    #[case::i16(PrimitiveArray::new(buffer![2i16, 500], Validity::NonNullable).into_array(), &[2, 500])]
    #[case::i32(PrimitiveArray::new(buffer![0i32, 42, i32::MAX], Validity::NonNullable).into_array(), &[0, 42, i32::MAX as u64])]
    #[case::nullable_all_valid(PrimitiveArray::new(buffer![1i64, 3, 9], Validity::AllValid).into_array(), &[1, 3, 9])]
    #[case::nullable_bitmap_all_valid(
        PrimitiveArray::from_option_iter([Some(2i32), Some(7), Some(9)]).into_array(),
        &[2, 7, 9],
    )]
    #[case::empty_i64(PrimitiveArray::new(Buffer::<i64>::empty(), Validity::NonNullable).into_array(), &[])]
    #[case::empty_u64(PrimitiveArray::new(Buffer::<u64>::empty(), Validity::NonNullable).into_array(), &[])]
    #[case::empty_all_invalid(PrimitiveArray::new(Buffer::<u32>::empty(), Validity::AllInvalid).into_array(), &[])]
    #[case::sequence(Sequence::try_new_typed::<i64>(1, 3, Nullability::NonNullable, 4)?.into_array(), &[1, 4, 7, 10])]
    #[case::chunked(
        ChunkedArray::try_new(
            vec![
                PrimitiveArray::new(buffer![0i64, 2], Validity::NonNullable).into_array(),
                PrimitiveArray::new(buffer![5i64, 9], Validity::NonNullable).into_array(),
            ],
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )?.into_array(),
        &[0, 2, 5, 9],
    )]
    fn test_array_to_row_indices_valid(
        #[case] array: ArrayRef,
        #[case] expected: &[u64],
    ) -> VortexResult<()> {
        let sorted = array_to_row_indices(array)?;
        assert_eq!(sorted.as_slice(), expected);
        Ok(())
    }

    #[rstest]
    #[case::negative_i64_first(PrimitiveArray::new(buffer![-1i64, 0, 2], Validity::NonNullable).into_array(), "non-negative")]
    #[case::negative_i64_later(PrimitiveArray::new(buffer![5i64, -1], Validity::NonNullable).into_array(), "non-negative")]
    #[case::negative_i32(PrimitiveArray::new(buffer![0i32, -3], Validity::NonNullable).into_array(), "non-negative")]
    #[case::negative_i16(PrimitiveArray::new(buffer![-1i16], Validity::NonNullable).into_array(), "non-negative")]
    #[case::negative_i8(PrimitiveArray::new(buffer![-1i8], Validity::NonNullable).into_array(), "non-negative")]
    #[case::unsorted_i64(PrimitiveArray::new(buffer![5i64, 2], Validity::NonNullable).into_array(), "strictly increasing")]
    #[case::duplicate_i64(PrimitiveArray::new(buffer![2i64, 2], Validity::NonNullable).into_array(), "strictly increasing")]
    #[case::unsorted_u64(PrimitiveArray::new(buffer![5u64, 2], Validity::NonNullable).into_array(), "strictly increasing")]
    #[case::duplicate_u32(PrimitiveArray::new(buffer![3u32, 3], Validity::NonNullable).into_array(), "strictly increasing")]
    #[case::unsorted_i32(PrimitiveArray::new(buffer![4i32, 1], Validity::NonNullable).into_array(), "strictly increasing")]
    #[case::null_in_bitmap(PrimitiveArray::from_option_iter([Some(0i64), None, Some(2)]).into_array(), "null")]
    #[case::all_invalid_non_empty(PrimitiveArray::new(buffer![0i64, 1], Validity::AllInvalid).into_array(), "null")]
    #[case::float_array(PrimitiveArray::new(buffer![0.0f64, 1.0], Validity::NonNullable).into_array(), "integer")]
    #[case::bool_array(BoolArray::from_iter([false, true]).into_array(), "integer")]
    #[case::utf8_array(VarBinViewArray::from_iter_str(["0", "1"]).into_array(), "integer")]
    #[case::null_array(NullArray::new(2).into_array(), "integer")]
    fn test_array_to_row_indices_errors(#[case] array: ArrayRef, #[case] expected_substr: &str) {
        let err = array_to_row_indices(array).unwrap_err();
        assert!(
            err.to_string().contains(expected_substr),
            "expected error containing {expected_substr:?}, got {err}"
        );
    }
}
