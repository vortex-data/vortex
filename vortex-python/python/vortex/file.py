# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

from collections.abc import Sequence
from typing import IO, TYPE_CHECKING, Any, final

import pyarrow as pa
import pyarrow.compute as pc

from ._lib import file as _file
from ._lib.arrays import Array
from ._lib.dtype import DType
from ._lib.expr import Expr
from ._lib.file import Footer, SegmentCache
from ._lib.iter import ArrayIterator
from .arrays import array
from .dataset import VortexDataset
from .io import ReadAt, ReadBytesAt
from .scan import RepeatedScan
from .store import (
    AzureStore,
    CosStore,
    GCSStore,
    HfStore,
    HTTPStore,
    LocalStore,
    MemoryStore,
    S3Store,
)
from .type_aliases import IntoProjection, IntoRowIndices, RecordBatchReader, Table

if TYPE_CHECKING:
    import polars


def open(
    path: str,
    *,
    store: AzureStore | CosStore | GCSStore | HfStore | HTTPStore | LocalStore | MemoryStore | S3Store | None = None,
    footer: Footer | None = None,
    without_segment_cache: bool = False,
    segment_cache: SegmentCache | None = None,
    cache_key: str | None = None,
    memory_map: bool = False,
) -> VortexFile:
    """
    Lazily open a Vortex file located at the given path or URL.

    Parameters
    ----------
    path : :class:`str`
        A local path or URL to the Vortex file.
    store :
        An object store created from the `vortex.store` package. By default
        the store is inferred based on the path
    footer : :class:`vortex.file.Footer` | None
        The :attr:`VortexFile.footer` of an earlier open of the same file. Opening then does not
        read the footer. Vortex cannot check that it belongs to this file, so the file must be the
        same one and must not have changed since.
    without_segment_cache : :class:`bool`
        If true, disable the segment cache for this file, useful when memory is constrained.
    segment_cache : :class:`vortex.SegmentCache` | None
        A cache shared with other files, used in place of this file's own segment cache.
        Requires ``cache_key``.
    cache_key : :class:`str` | None
        Identifies this file's contents within ``segment_cache``. Files opened with the same key
        share cached segments, so the key must change whenever the file does.
    memory_map : :class:`bool`
        If true, map a local file into memory and read segments as slices of the map. Reads then
        need no IO threads, IO requests or copies, and the page cache takes the place of the
        segment cache, so this cannot be combined with ``store``, ``segment_cache`` or
        ``cache_key``. The file must not change while it is open: a truncated file can crash the
        process with ``SIGBUS``. With ``footer`` set, the open reads nothing.

    Examples
    --------
    Open a Vortex file and perform a scan operation:

    >>> import vortex as vx
    >>> vxf = vx.open("data.vortex") # doctest: +SKIP
    >>> array_iterator = vxf.scan() # doctest: +SKIP

    See also: :func:`vortex.open_readable`, :class:`vortex.dataset.VortexDataset`
    """

    return VortexFile(
        _file.open(
            path,
            store=store,
            footer=footer,
            without_segment_cache=without_segment_cache,
            segment_cache=segment_cache,
            cache_key=cache_key,
            memory_map=memory_map,
        )
    )


def open_readable(
    reader: ReadBytesAt | ReadAt | IO[bytes] | pa.NativeFile,
    *,
    footer: Footer | None = None,
    concurrency: int | None = None,
    without_segment_cache: bool = False,
    segment_cache: SegmentCache | None = None,
    cache_key: str | None = None,
) -> VortexFile:
    """
    Lazily open a Vortex file through a Python object that performs the IO itself.

    Use this for storage only reachable from Python. Storage with a native object store should be
    opened with :func:`vortex.open` instead, which does its IO without taking the GIL.

    Parameters
    ----------
    reader : :class:`vortex.io.ReadBytesAt` | :class:`vortex.io.ReadAt` | pyarrow file | binary file object
        An object implementing :class:`vortex.io.ReadBytesAt` or :class:`vortex.io.ReadAt`, a
        pyarrow file such as one from :meth:`pyarrow.fs.FileSystem.open_input_file`, or a binary
        file object with ``seek`` and ``readinto`` (or ``read``), such as ``open(path, "rb")``,
        :class:`io.BytesIO` or an fsspec file. Vortex does not close it; keep it open for as long
        as the returned file, or anything scanned from it, is in use.
    footer : :class:`vortex.file.Footer` | None
        The :attr:`VortexFile.footer` of an earlier open of the same file. Opening then does no IO,
        which saves the footer read when a file is opened again and again. Vortex checks only that
        the footer fits within the size of ``reader``, so the file must not have changed since.
    concurrency : :class:`int` | None
        The most reads to have in flight at once through a :class:`vortex.io.ReadBytesAt`, a
        :class:`vortex.io.ReadAt` or a pyarrow file, 192 by default. Not accepted for a binary file
        object, whose reads are serialized because each one has to ``seek`` first.
    without_segment_cache : :class:`bool`
        If true, disable the segment cache for this file, useful when memory is constrained.
    segment_cache : :class:`vortex.SegmentCache` | None
        A cache shared with other files, used in place of this file's own segment cache.
        Requires ``cache_key``.
    cache_key : :class:`str` | None
        Identifies this file's contents within ``segment_cache``. Files opened with the same key
        share cached segments, so the key must change whenever the file does.

    Examples
    --------
    Open a Vortex file through an fsspec file object:

    >>> import fsspec # doctest: +SKIP
    >>> import vortex as vx
    >>> with fsspec.open("memory://data.vortex", "rb") as f: # doctest: +SKIP
    ...     table = vx.open_readable(f).to_arrow().read_all()

    Open the same file again without reading its footer:

    >>> with fsspec.open("memory://data.vortex", "rb") as f: # doctest: +SKIP
    ...     footer = vx.open_readable(f).footer
    ...     vxf = vx.open_readable(f, footer=footer)
    """

    if isinstance(reader, pa.NativeFile):
        reader = _NativeFileReader(reader)
    return VortexFile(
        _file.open_readable(
            reader,
            footer=footer,
            concurrency=concurrency,
            without_segment_cache=without_segment_cache,
            segment_cache=segment_cache,
            cache_key=cache_key,
        )
    )


def _is_strictly_increasing(indices: pa.Array[Any]) -> bool:
    return len(indices) < 2 or bool(pc.all(pc.greater(indices[1:], indices[:-1])).as_py())  # ty: ignore[invalid-argument-type]


@final
class _NativeFileReader:
    """A :class:`vortex.io.ReadBytesAt` over a pyarrow file, whose ``read_at`` takes ``(nbytes, offset)``."""

    def __init__(self, file: pa.NativeFile) -> None:
        self._file = file

    def size(self) -> int:
        return self._file.size()

    def read_at(self, offset: int, length: int) -> bytes:
        return self._file.read_at(length, offset)  # ty: ignore[too-many-positional-arguments]


@final
class VortexFile:
    def __init__(self, file: _file.VortexFile) -> None:
        self._file = file

    def __len__(self) -> int:
        return self._file.__len__()

    @property
    def dtype(self) -> DType:
        """The dtype of the file."""
        return self._file.dtype

    @property
    def path(self) -> str:
        """The path or URL this file was opened from."""
        return self._file.path

    @property
    def footer(self) -> Footer:
        """The parsed footer, to pass to :func:`vortex.open` or :func:`vortex.open_readable` to open this file again."""
        return self._file.footer

    def splits(self) -> list[tuple[int, int]]:
        return self._file.splits()

    def scan(
        self,
        projection: IntoProjection = None,
        *,
        expr: Expr | None = None,
        limit: int | None = None,
        indices: IntoRowIndices | None = None,
        batch_size: int | None = None,
        concurrency: int | None = None,
    ) -> ArrayIterator:
        """Scan the Vortex file returning a :class:`vortex.ArrayIterator`.

        Parameters
        ----------
        projection : :class:`vortex.Expr` | list[str] | None
            The projection expression to read, or else read all columns.
        expr : :class:`vortex.Expr` | None
            The predicate used to filter rows. The filter columns do not need to be in the projection.
        limit : :class:`int` | None
            The maximum number of rows to read after filtering. If None, read all rows.
        indices : :class:`vortex.Array` | :class:`pyarrow.Array` | :class:`numpy.ndarray` | Sequence[int] | None
            The indices of the rows to read. Must be strictly increasing and non-null.
        batch_size : :class:`int` | None
            The number of rows to read per chunk.
        concurrency : :class:`int` | None
            The maximum number of splits fetched and decoded ahead of the consumer. By default, four
            per worker thread. Lower it to bound the memory a scan holds; raise it to keep more
            reads in flight against a high-latency store.

        Examples
        --------

        Scan a file with a structured column and nulls at multiple levels and in multiple columns.

        >>> import vortex as vx
        >>> import vortex.expr as ve
        >>> a = vx.array([
        ...     {'name': 'Joseph', 'age': 25},
        ...     {'name': None, 'age': 31},
        ...     {'name': 'Angela', 'age': None},
        ...     {'name': 'Mikhail', 'age': 57},
        ...     {'name': None, 'age': None},
        ... ])
        >>> vx.io.write(a, "a.vortex")
        >>> vxf = vx.open("a.vortex")
        >>> vxf.scan().read_all().to_arrow_array()
        <pyarrow.lib.StructArray object at ...>
        -- is_valid: all not null
        -- child 0 type: string_view
          [
            "Joseph",
            null,
            "Angela",
            "Mikhail",
            null
          ]
        -- child 1 type: int64
          [
            25,
            31,
            null,
            57,
            null
          ]

        Read just the age column:

        >>> vxf.scan(['age']).read_all().to_arrow_array()
        <pyarrow.lib.StructArray object at ...>
        -- is_valid: all not null
        -- child 0 type: int64
          [
            25,
            31,
            null,
            57,
            null
          ]


        Keep rows with an age above 35. This will read O(N_KEPT) rows, when the file format allows.

        >>> vxf.scan(expr=ve.column("age") > 35).read_all().to_arrow_array()
        <pyarrow.lib.StructArray object at ...>
        -- is_valid: all not null
        -- child 0 type: string_view
          [
            "Mikhail"
          ]
        -- child 1 type: int64
          [
            57
          ]
        """
        return self._file.scan(
            projection, expr=expr, limit=limit, indices=indices, batch_size=batch_size, concurrency=concurrency
        )

    def to_repeated_scan(
        self,
        projection: IntoProjection = None,
        *,
        expr: Expr | None = None,
        limit: int | None = None,
        indices: IntoRowIndices | None = None,
        batch_size: int | None = None,
        concurrency: int | None = None,
    ) -> RepeatedScan:
        """Prepare a scan of the Vortex file for repeated reads, returning a :class:`vortex.RepeatedScan`.

        Parameters
        ----------
        projection : :class:`vortex.Expr` | list[str] | None
            The projection expression to read, or else read all columns.
        expr : :class:`vortex.Expr` | None
            The predicate used to filter rows. The filter columns do not need to be in the projection.
        indices : :class:`vortex.Array` | :class:`pyarrow.Array` | :class:`numpy.ndarray` | Sequence[int] | None
            The indices of the rows to read. Must be strictly increasing and non-null.
        batch_size : :class:`int` | None
            The number of rows to read per chunk.
        concurrency : :class:`int` | None
            The maximum number of splits each execution fetches and decodes ahead of the consumer.
            By default, four per worker thread.
        """
        return RepeatedScan(
            self._file.prepare(
                projection,
                expr=expr,
                limit=limit,
                indices=indices,
                batch_size=batch_size,
                concurrency=concurrency,
            )
        )

    def to_arrow(
        self,
        projection: IntoProjection = None,
        *,
        limit: int | None = None,
        expr: Expr | None = None,
        indices: IntoRowIndices | None = None,
        batch_size: int | None = None,
        schema: pa.Schema | None = None,
        concurrency: int | None = None,
    ) -> RecordBatchReader:
        """Scan the Vortex file as a :class:`pyarrow.RecordBatchReader`.

        Parameters
        ----------
        projection : :class:`vortex.Expr` | list[str] | None
            Either an expression over the columns of the file (only referenced columns will be read
            from the file) or an explicit list of desired columns.
        expr : :class:`vortex.Expr` | None
            The predicate used to filter rows. The filter columns need not appear in the projection.
        indices : :class:`vortex.Array` | :class:`pyarrow.Array` | :class:`numpy.ndarray` | Sequence[int] | None
            The indices of the rows to read. Must be strictly increasing and non-null.
        batch_size : :class:`int` | None
            The number of rows to read per chunk.
        schema : :class:`pyarrow.Schema` | None
            The Arrow schema to return. Use ``pyarrow.string()`` for ``StringArray`` fields.
            Use ``pyarrow.binary()`` for ``BinaryArray`` fields.
        concurrency : :class:`int` | None
            The maximum number of splits fetched and decoded ahead of the consumer. By default, four
            per worker thread. Lower it to bound the memory a scan holds; raise it to keep more
            reads in flight against a high-latency store.

        Examples
        --------

        Read up to ten thousand long strings from every eighth row, with at most 32 splits in
        flight:

        >>> import pyarrow as pa
        >>> import vortex as vx
        >>> import vortex.expr as ve
        >>> vx.io.write(pa.table({"text": ["x" * (i % 200) for i in range(1_000)]}), "text.vortex")
        >>> file = vx.open("text.vortex")
        >>> reader = file.to_arrow(
        ...     ["text"],
        ...     expr=ve.byte_length(ve.column("text")) >= ve.literal(vx.uint(64), 100),
        ...     indices=vx.Array.from_range(range(3, len(file), 8)),
        ...     limit=10_000,
        ...     schema=pa.schema([("text", pa.large_string())]),
        ...     concurrency=32,
        ... )
        >>> reader.read_all().num_rows
        60
        """
        return self._file.to_arrow(
            projection,
            expr=expr,
            limit=limit,
            indices=indices,
            batch_size=batch_size,
            schema=schema,
            concurrency=concurrency,
        )

    def take(
        self,
        indices: IntoRowIndices,
        columns: IntoProjection = None,
        *,
        schema: pa.Schema | None = None,
        concurrency: int | None = None,
    ) -> Table:
        """Read a subset of rows by their zero-based indices as a :class:`pyarrow.Table`.

        Rows are returned in the order of ``indices``, which may be unordered or contain
        duplicates. Strictly increasing indices are scanned directly; unsorted or duplicate
        indices are deduplicated and sorted to scan each row once, then gathered into the
        requested order.

        Parameters
        ----------
        indices : :class:`vortex.Array` | :class:`pyarrow.Array` | :class:`numpy.ndarray` | Sequence[int]
            Zero-based row indices to read. Must be non-null integers within ``[0, len(self))``.
        columns : :class:`vortex.Expr` | list[str] | None
            Columns or projection expression to read, or ``None`` for all columns.
        schema : :class:`pyarrow.Schema` | None
            The Arrow schema to return.
        concurrency : :class:`int` | None
            The maximum number of splits fetched and decoded ahead of the consumer.

        Returns
        -------
        :class:`pyarrow.Table`
        """
        if isinstance(indices, (str, bytes, bytearray, set, frozenset, dict)):
            raise TypeError("indices must be a Vortex Array, Arrow Array, NumPy array, or sequence of integers")

        row_count = len(self)

        if isinstance(indices, range):
            if not indices:
                return self.to_arrow(
                    projection=columns, indices=indices, schema=schema, concurrency=concurrency
                ).read_all()
            if indices.step > 0:
                if indices[0] < 0:
                    raise IndexError(f"index {indices[0]} is out of bounds for file with {row_count} rows")
                if indices[-1] >= row_count:
                    raise IndexError(f"index {indices[-1]} is out of bounds for file with {row_count} rows")
                return self.to_arrow(
                    projection=columns, indices=indices, schema=schema, concurrency=concurrency
                ).read_all()
            # Negative step: check bounds in O(1) before materializing indices.
            if indices[-1] < 0:
                raise IndexError(f"index {indices[-1]} is out of bounds for file with {row_count} rows")
            if indices[0] >= row_count:
                raise IndexError(f"index {indices[0]} is out of bounds for file with {row_count} rows")
            if indices.start + indices.step <= indices.stop:
                return self.to_arrow(
                    projection=columns, indices=[indices[0]], schema=schema, concurrency=concurrency
                ).read_all()

        direct_indices: IntoRowIndices
        pa_indices: pa.Array[Any]
        if isinstance(indices, Array):
            pa_indices = indices.to_arrow_array(combine_chunks=True)
            direct_indices = pa_indices
        elif isinstance(indices, pa.ChunkedArray):
            pa_indices = indices.combine_chunks()
            direct_indices = pa_indices
        elif isinstance(indices, pa.Array):
            pa_indices = indices
            direct_indices = pa_indices
        else:
            if isinstance(indices, Sequence) and len(indices) == 0:
                return self.to_arrow(projection=columns, indices=[], schema=schema, concurrency=concurrency).read_all()
            try:
                pa_indices = pa.array(indices)
            except OverflowError as err:
                if isinstance(indices, Sequence):
                    for idx in indices:
                        if idx is None:
                            raise ValueError("row indices must not contain null values") from err
                        if isinstance(idx, bool) or not isinstance(idx, int):
                            raise TypeError(
                                "indices must be a Vortex Array, Arrow Array, NumPy array, or sequence of integers"
                            ) from err
                        if idx < 0 or idx >= row_count:
                            raise IndexError(f"index {idx} is out of bounds for file with {row_count} rows") from err
                raise IndexError(f"row index is out of bounds for file with {row_count} rows") from err
            except (pa.ArrowInvalid, pa.ArrowTypeError) as err:
                raise TypeError(
                    "indices must be a Vortex Array, Arrow Array, NumPy array, or sequence of integers"
                ) from err
            direct_indices = pa_indices

        if pa_indices.null_count > 0:
            raise ValueError("row indices must not contain null values")
        if not pa.types.is_integer(pa_indices.type):
            raise TypeError(f"row indices must be integers, got {pa_indices.type}")
        if len(pa_indices) == 0:
            return self.to_arrow(
                projection=columns, indices=direct_indices, schema=schema, concurrency=concurrency
            ).read_all()

        if _is_strictly_increasing(pa_indices):
            first = pa_indices[0].as_py()
            last = pa_indices[-1].as_py()
            if first < 0:
                raise IndexError(f"index {first} is out of bounds for file with {row_count} rows")
            if last >= row_count:
                raise IndexError(f"index {last} is out of bounds for file with {row_count} rows")
            return self.to_arrow(
                projection=columns, indices=direct_indices, schema=schema, concurrency=concurrency
            ).read_all()

        distinct = pc.unique(pa_indices)
        distinct = distinct.take(pc.sort_indices(distinct))
        first = distinct[0].as_py()
        last = distinct[-1].as_py()
        if first < 0:
            raise IndexError(f"index {first} is out of bounds for file with {row_count} rows")
        if last >= row_count:
            raise IndexError(f"index {last} is out of bounds for file with {row_count} rows")

        table = self.to_arrow(projection=columns, indices=distinct, schema=schema, concurrency=concurrency).read_all()
        if table.num_columns == 0:
            # PyArrow's Table.take() returns 0 rows on 0-column tables; build the zero-column
            # table directly with the requested row count and preserved schema.
            batch = pa.RecordBatch.from_struct_array(
                # pyarrow-stubs types inherited Array.from_buffers as Array rather than StructArray.
                pa.StructArray.from_buffers(pa.struct([]), len(pa_indices), [None])  # ty: ignore[invalid-argument-type]
            )
            return pa.Table.from_batches([batch], schema=table.schema)

        positions = pc.index_in(pa_indices, value_set=distinct)
        try:
            return table.take(positions)
        except pa.ArrowNotImplementedError:
            # PyArrow's take kernel does not support all Vortex export types (notably string_view
            # and binary_view); gather only unsupported columns via Vortex and preserve the schema.
            vx_positions = array(positions)
            taken_columns: list[pa.Array[Any] | pa.ChunkedArray[Any]] = []
            for col, field in zip(table.columns, table.schema, strict=True):
                try:
                    taken_columns.append(col.take(positions))
                except pa.ArrowNotImplementedError:
                    taken_columns.append(array(col).take(vx_positions).to_arrow_array(arrow_type=field.type))
            return pa.Table.from_arrays(taken_columns, schema=table.schema)

    def to_dataset(self, *, concurrency: int | None = None) -> VortexDataset:
        """Scan the Vortex file using the :class:`pyarrow.dataset.Dataset` API.

        Parameters
        ----------
        concurrency : :class:`int` | None
            The maximum number of splits each read of the dataset fetches and decodes ahead of the
            consumer, unless the read sets its own. Query engines such as DuckDB and Polars read
            the dataset without setting one, so this is how to tune their reads.
        """
        return VortexDataset(self._file.to_dataset(concurrency=concurrency))

    def to_polars(self, *, concurrency: int | None = None) -> polars.LazyFrame:
        """Read the Vortex file as a pl.LazyFrame, supporting column pruning and predicate pushdown.

        Parameters
        ----------
        concurrency : :class:`int` | None
            The maximum number of splits fetched and decoded ahead of Polars.
        """
        from vortex.polars_ import lazy_frame

        def read(columns: list[str] | None, predicate: Expr | None, limit: int | None) -> RecordBatchReader:
            return self.to_arrow(projection=columns, expr=predicate, limit=limit, concurrency=concurrency)

        return lazy_frame(self.dtype, read)
