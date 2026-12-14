#  SPDX-License-Identifier: Apache-2.0
#  SPDX-FileCopyrightText: Copyright the Vortex contributors

"""A NumPy-compatible array backed by a compressed Vortex array.

:class:`ndarray` implements NumPy's dispatch protocols (``__array_ufunc__`` from NEP 13 and
``__array_function__`` from NEP 18), so NumPy code such as ``np.sum(a[a > 3] * 2)`` runs on it
without decompressing it first. Each supported operation runs as Vortex compute on the encoded
array:

- Arithmetic (``+``, ``-``, ``*``, ``/``) and comparisons build lazy Vortex arrays. Against a
  constant, they are pushed into the encoding where a rule exists, for example into the values of
  a dictionary or of a run-end array, so the work is proportional to the number of distinct
  values or runs rather than to the number of rows.
- Boolean indexing filters the encoded array: a dictionary filters its codes, a run-end array its
  runs.
- ``sum``, ``min``, ``max``, ``mean``, ``count_nonzero``, ``any`` and ``all`` dispatch to the
  per-encoding aggregate kernels, and use statistics that the compressor already stored.

Anything else falls back to NumPy: the operands are decompressed and the result is a plain
:class:`numpy.ndarray`.

Only one-dimensional arrays are supported. Unlike NumPy, integer arithmetic that overflows raises
an error rather than wrapping, and comparisons order floats by their total order, so ``NaN`` is
greater than every other value and ``-0.0`` is less than ``0.0``.

Examples
--------

>>> import numpy as np
>>> import vortex.numpy as vnp
>>> a = vnp.array(np.repeat(np.arange(5), 1000))
>>> a.encoding
'vortex.dict'
>>> (a * 10).encoding
'vortex.dict'
>>> int(np.count_nonzero(a == 3))
1000
>>> int(np.sum(a[a > 2] * 10))
70000
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy
import pyarrow

from . import _lib
from ._lib import compute as _compute
from ._lib.arrays import Array
from ._lib.compress import compress as _compress

__all__ = ["ndarray", "array", "asarray"]

_NUMERIC_UFUNCS: dict[numpy.ufunc, str] = {
    numpy.add: "add",
    numpy.subtract: "sub",
    numpy.multiply: "mul",
    numpy.true_divide: "div",
}

_COMPARE_UFUNCS: dict[numpy.ufunc, str] = {
    numpy.equal: "eq",
    numpy.not_equal: "not_eq",
    numpy.less: "lt",
    numpy.less_equal: "lt_eq",
    numpy.greater: "gt",
    numpy.greater_equal: "gt_eq",
}

_BOOLEAN_UFUNCS: dict[numpy.ufunc, str] = {
    numpy.logical_and: "and",
    numpy.logical_or: "or",
    numpy.bitwise_and: "and",
    numpy.bitwise_or: "or",
}

_PTYPE_TO_NUMPY = {
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "f16": "float16",
    "f32": "float32",
    "f64": "float64",
}


def _numpy_dtype(dtype: _lib.dtype.DType) -> numpy.dtype[Any]:
    """The NumPy dtype that a Vortex dtype decompresses to."""
    name = str(dtype).rstrip("?")
    if name == "bool":
        return numpy.dtype(numpy.bool_)
    if name in _PTYPE_TO_NUMPY:
        return numpy.dtype(_PTYPE_TO_NUMPY[name])
    return numpy.dtype(object)


def _vortex_dtype(dtype: numpy.dtype[Any], nullable: bool) -> _lib.dtype.DType:
    """The Vortex dtype for a NumPy bool, integer or float dtype."""
    if dtype.kind == "b":
        return _lib.dtype.bool_(nullable=nullable)
    width = dtype.itemsize * 8
    if dtype.kind == "i":
        return _lib.dtype.int_(width, nullable=nullable)  # ty: ignore[invalid-argument-type]
    if dtype.kind == "u":
        return _lib.dtype.uint(width, nullable=nullable)  # ty: ignore[invalid-argument-type]
    if dtype.kind == "f":
        return _lib.dtype.float_(width, nullable=nullable)  # ty: ignore[invalid-argument-type]
    raise TypeError(f"no Vortex dtype for {dtype}")


def _is_numeric(dtype: numpy.dtype[Any]) -> bool:
    return dtype.kind in "biuf"


def _is_python_scalar(value: object) -> bool:
    return isinstance(value, (bool, int, float, str, numpy.generic))


class ndarray(numpy.lib.mixins.NDArrayOperatorsMixin):
    """A one-dimensional, NumPy-compatible view of a Vortex array.

    The wrapped array stays encoded. Results of element-wise operations are lazy Vortex arrays
    that run when they are aggregated, indexed with, or converted to NumPy.

    Parameters
    ----------
    array : :class:`~vortex.Array`
        The array to wrap. Use :func:`array` to build one from NumPy data and compress it.
    """

    __slots__ = ("_vx", "_cache")

    def __init__(self, array: Array) -> None:
        if not isinstance(array, Array):
            raise TypeError(f"expected a vortex.Array, got {type(array).__name__}")
        self._vx: Array = array
        self._cache: numpy.ndarray | None = None

    # ------------------------------------------------------------------ attributes

    @property
    def vortex(self) -> Array:
        """The wrapped Vortex array."""
        return self._vx

    @property
    def encoding(self) -> str:
        """The ID of the outermost encoding of the wrapped array, such as ``vortex.dict``."""
        return self._vx.id

    @property
    def dtype(self) -> numpy.dtype[Any]:
        """The NumPy dtype that the array decompresses to."""
        return _numpy_dtype(self._vx.dtype)

    @property
    def shape(self) -> tuple[int]:
        return (len(self._vx),)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return len(self._vx)

    @property
    def nbytes(self) -> int:
        """The size of the encoded array in bytes."""
        return self._vx.nbytes

    def __len__(self) -> int:
        return len(self._vx)

    def __repr__(self) -> str:
        return f"vortex.numpy.ndarray({self._vx.dtype}, len={len(self)}, encoding={self.encoding})"

    # ------------------------------------------------------------------ conversion

    def to_numpy(self) -> numpy.ndarray:
        """Decompress into a NumPy array. Nulls become ``NaN``."""
        if self._cache is None:
            self._cache = self._vx.to_numpy(zero_copy_only=False)
        return self._cache

    def __array__(self, dtype: numpy.dtype[Any] | None = None, copy: bool | None = None) -> numpy.ndarray:
        result = self.to_numpy()
        if dtype is not None:
            result = result.astype(dtype, copy=False)
        return result.copy() if copy else result

    def astype(self, dtype: Any) -> ndarray:
        """Lazily cast to a NumPy bool, integer or float dtype."""
        dtype = numpy.dtype(dtype)
        if dtype == self.dtype:
            return self
        return ndarray(_compute.cast(self._vx, _vortex_dtype(dtype, self._vx.dtype.is_nullable())))

    # ------------------------------------------------------------------ indexing

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, ndarray) and key.dtype.kind == "b":
            return ndarray(_compute.filter(self._vx, key._vx))
        if isinstance(key, numpy.ndarray) and key.dtype.kind == "b":
            return ndarray(_compute.filter(self._vx, _lib.arrays.Array.from_arrow(pyarrow.array(key))))
        if isinstance(key, (int, numpy.integer)):
            index = int(key) + len(self) if key < 0 else int(key)
            return _to_numpy_scalar(self._vx.scalar_at(index).as_py(), self.dtype)
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                return ndarray(self._vx.slice(start, max(start, stop)))
        if isinstance(key, (ndarray, numpy.ndarray, list)) and numpy.asarray(key).dtype.kind in "iu":
            indices = numpy.asarray(key).astype(numpy.int64)
            indices = numpy.where(indices < 0, indices + len(self), indices)
            return ndarray(self._vx.take(_lib.arrays.Array.from_arrow(pyarrow.array(indices))))
        return self.to_numpy()[key]

    # ------------------------------------------------------------------ NumPy protocols

    def __array_ufunc__(self, ufunc: numpy.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method == "__call__" and not kwargs:
            result = _try_elementwise(ufunc, inputs)
            if result is not None:
                return result
        if method == "reduce" and len(inputs) == 1 and isinstance(inputs[0], ndarray):
            result = _try_reduce(ufunc, inputs[0], kwargs)
            if result is not None:
                return result
        return getattr(ufunc, method)(*_decompress_all(inputs), **_decompress_all(kwargs))

    def __array_function__(self, func: Callable[..., Any], types: Any, args: Any, kwargs: Any) -> Any:
        handler = _FUNCTIONS.get(func)
        if handler is not None:
            result = handler(*args, **kwargs)
            if result is not NotImplemented:
                return result
        return func(*_decompress_all(args), **_decompress_all(kwargs))

    # ------------------------------------------------------------------ methods

    def sum(self, axis: int | None = None, dtype: Any = None, out: None = None) -> Any:
        return _sum(self, axis=axis, dtype=dtype, out=out)

    def min(self, axis: int | None = None, out: None = None) -> Any:
        return _min(self, axis=axis, out=out)

    def max(self, axis: int | None = None, out: None = None) -> Any:
        return _max(self, axis=axis, out=out)

    def mean(self, axis: int | None = None, dtype: Any = None, out: None = None) -> Any:
        return _mean(self, axis=axis, dtype=dtype, out=out)

    def any(self, axis: int | None = None, out: None = None) -> Any:
        return _any(self, axis=axis, out=out)

    def all(self, axis: int | None = None, out: None = None) -> Any:
        return _all(self, axis=axis, out=out)


# ---------------------------------------------------------------------- constructors


def array(obj: Any, *, compress: bool = True) -> ndarray:
    """Build an :class:`ndarray` from NumPy, Arrow, Python or Vortex data.

    Parameters
    ----------
    obj
        A one-dimensional :class:`numpy.ndarray`, :class:`pyarrow.Array` or
        :class:`pyarrow.ChunkedArray`, list, or :class:`~vortex.Array`.
    compress : :class:`bool`
        Whether to compress the data with :func:`vortex.compress`, which chooses the encodings.
    """
    if isinstance(obj, ndarray):
        vx = obj.vortex
    elif isinstance(obj, Array):
        vx = obj
    else:
        if isinstance(obj, pyarrow.ChunkedArray):
            obj = obj.combine_chunks()
        if not isinstance(obj, pyarrow.Array):
            obj = pyarrow.array(numpy.asarray(obj) if not isinstance(obj, list) else obj)
        vx = Array.from_arrow(obj)
    return ndarray(_compress(vx) if compress else vx)


def asarray(obj: Any) -> ndarray:
    """Wrap ``obj`` without compressing it again if it is already a Vortex array."""
    if isinstance(obj, ndarray):
        return obj
    return array(obj, compress=not isinstance(obj, Array))


# ---------------------------------------------------------------------- helpers


def _decompress_all(value: Any) -> Any:
    if isinstance(value, ndarray):
        return value.to_numpy()
    if isinstance(value, tuple):
        return tuple(_decompress_all(v) for v in value)
    if isinstance(value, list):
        return [_decompress_all(v) for v in value]
    if isinstance(value, dict):
        return {k: _decompress_all(v) for k, v in value.items()}
    return value


def _to_numpy_scalar(value: Any, dtype: numpy.dtype[Any]) -> Any:
    if value is None:
        return numpy.nan if dtype.kind == "f" else None
    if dtype.kind in "biuf":
        return dtype.type(value)
    return value


def _operand(value: Any, dtype: numpy.dtype[Any]) -> Any:
    """Cast an ndarray operand to ``dtype``, or a scalar to the matching Python value."""
    if isinstance(value, ndarray):
        return value.astype(dtype).vortex
    return dtype.type(value).item()


def _try_elementwise(ufunc: numpy.ufunc, inputs: tuple[Any, ...]) -> ndarray | None:
    """Run a ufunc as lazy Vortex compute, or return ``None`` if it has no Vortex equivalent."""
    if ufunc in (numpy.logical_not, numpy.invert) and len(inputs) == 1:
        (operand,) = inputs
        if isinstance(operand, ndarray) and operand.dtype.kind == "b":
            return ndarray(_compute.not_(operand.vortex))
        return None

    if len(inputs) != 2:
        return None
    lhs, rhs = inputs
    if not all(isinstance(x, ndarray) or _is_python_scalar(x) for x in inputs):
        return None
    arrays = [x for x in inputs if isinstance(x, ndarray)]
    if len(arrays) == 2 and len(arrays[0]) != len(arrays[1]):
        return None

    if ufunc in _BOOLEAN_UFUNCS:
        if all(isinstance(x, ndarray) and x.dtype.kind == "b" for x in inputs):
            return ndarray(_compute.boolean(lhs.vortex, rhs.vortex, _BOOLEAN_UFUNCS[ufunc]))
        return None

    if ufunc in _COMPARE_UFUNCS and all(x.dtype == numpy.dtype(object) for x in arrays):
        # Strings: compare against a string, or against another string array.
        if all(isinstance(x, (ndarray, str)) for x in inputs):
            return ndarray(
                _compute.compare(
                    lhs.vortex if isinstance(lhs, ndarray) else lhs,
                    rhs.vortex if isinstance(rhs, ndarray) else rhs,
                    _COMPARE_UFUNCS[ufunc],
                )
            )
        return None

    if not all(_is_numeric(x.dtype) for x in arrays) or any(isinstance(x, str) for x in inputs):
        return None

    if ufunc in _NUMERIC_UFUNCS:
        op = _NUMERIC_UFUNCS[ufunc]
        result_dtype = numpy.result_type(*(x.dtype if isinstance(x, ndarray) else x for x in inputs))
        if op == "div" and result_dtype.kind != "f":
            result_dtype = numpy.result_type(result_dtype, numpy.float64)
        if result_dtype.kind == "b":
            return None
        return ndarray(_compute.numeric(_operand(lhs, result_dtype), _operand(rhs, result_dtype), op))

    if ufunc in _COMPARE_UFUNCS:
        if any(x.vortex.dtype.is_nullable() for x in arrays):
            # Nulls decompress to NaN, which NumPy compares as unequal to everything rather than
            # propagating like a Vortex null.
            return None
        op = _COMPARE_UFUNCS[ufunc]
        # Compare against a scalar in the array's own dtype when that is exact, so that the
        # comparison reaches the encoding's kernel without a cast.
        if len(arrays) == 1:
            array_, scalar = (lhs, rhs) if isinstance(lhs, ndarray) else (rhs, lhs)
            try:
                same = array_.dtype.type(scalar)
                exact = same == scalar and not isinstance(scalar, bool)
            except (OverflowError, ValueError):
                exact = False
            if exact:
                return ndarray(
                    _compute.compare(
                        lhs.vortex if lhs is array_ else same.item(),
                        rhs.vortex if rhs is array_ else same.item(),
                        op,
                    )
                )
        common = numpy.result_type(*(x.dtype if isinstance(x, ndarray) else x for x in inputs))
        return ndarray(_compute.compare(_operand(lhs, common), _operand(rhs, common), op))

    return None


def _try_reduce(ufunc: numpy.ufunc, operand: ndarray, kwargs: dict[str, Any]) -> Any:
    if kwargs.get("out") is not None or kwargs.get("axis", 0) not in (0, None, (0,)):
        return None
    if kwargs.get("keepdims") or "initial" in kwargs or "where" in kwargs:
        return None
    if ufunc is numpy.add:
        return _sum(operand, dtype=kwargs.get("dtype"))
    if ufunc is numpy.minimum:
        return _min(operand)
    if ufunc is numpy.maximum:
        return _max(operand)
    if ufunc is numpy.logical_and:
        return _all(operand)
    if ufunc is numpy.logical_or:
        return _any(operand)
    return None


def _supported(a: Any, axis: Any, out: Any) -> bool:
    return isinstance(a, ndarray) and axis in (None, 0, -1) and out is None


def _sum(a: Any, axis: Any = None, dtype: Any = None, out: Any = None, **kwargs: Any) -> Any:
    if not _supported(a, axis, out) or kwargs or not _is_numeric(a.dtype):
        return NotImplemented
    if a.dtype.kind == "f" and a.vortex.dtype.is_nullable():
        # NumPy propagates the NaN that a null decompresses to.
        return NotImplemented
    result_dtype = numpy.dtype(dtype) if dtype is not None else numpy.add.reduce(numpy.zeros(0, a.dtype)).dtype
    value = _compute.sum(a.vortex).as_py()
    if value is None:
        return NotImplemented  # Vortex returns null on integer overflow; let NumPy wrap.
    return result_dtype.type(value)


def _min_max(a: ndarray) -> tuple[Any, Any] | None:
    result = _compute.min_max(a.vortex)
    if result is None:
        return None
    return (_to_numpy_scalar(result[0].as_py(), a.dtype), _to_numpy_scalar(result[1].as_py(), a.dtype))


def _extremum(index: int) -> Callable[..., Any]:
    def extremum(a: Any, axis: Any = None, out: Any = None, **kwargs: Any) -> Any:
        if not _supported(a, axis, out) or kwargs or not _is_numeric(a.dtype) or len(a) == 0:
            return NotImplemented
        if a.dtype.kind == "f" and a.vortex.dtype.is_nullable():
            return NotImplemented
        result = _min_max(a)
        if result is None:
            return NotImplemented
        return result[index]

    return extremum


_min = _extremum(0)
_max = _extremum(1)


def _mean(a: Any, axis: Any = None, dtype: Any = None, out: Any = None, **kwargs: Any) -> Any:
    if not _supported(a, axis, out) or kwargs or not _is_numeric(a.dtype) or len(a) == 0:
        return NotImplemented
    total = _sum(a, dtype=numpy.float64 if a.dtype.kind in "biu" else None)
    if total is NotImplemented:
        return NotImplemented
    result = total / len(a)
    return numpy.dtype(dtype).type(result) if dtype is not None else result


def _count_nonzero(a: Any, axis: Any = None, *, keepdims: bool = False) -> Any:
    if not isinstance(a, ndarray) or axis is not None or keepdims:
        return NotImplemented
    if a.dtype.kind != "b":
        if not _is_numeric(a.dtype):
            return NotImplemented
        a = ndarray(_compute.compare(a.vortex, 0, "not_eq"))
    if a.vortex.dtype.is_nullable():
        return NotImplemented
    return int(_compute.sum(a.vortex).as_py())


def _any(a: Any, axis: Any = None, out: Any = None, **kwargs: Any) -> Any:
    if not _supported(a, axis, out) or kwargs:
        return NotImplemented
    count = _count_nonzero(a)
    return NotImplemented if count is NotImplemented else numpy.bool_(count > 0)


def _all(a: Any, axis: Any = None, out: Any = None, **kwargs: Any) -> Any:
    if not _supported(a, axis, out) or kwargs:
        return NotImplemented
    count = _count_nonzero(a)
    return NotImplemented if count is NotImplemented else numpy.bool_(count == len(a))


def _ptp(a: Any, axis: Any = None, out: Any = None, **kwargs: Any) -> Any:
    if not _supported(a, axis, out) or kwargs or not _is_numeric(a.dtype) or len(a) == 0:
        return NotImplemented
    if a.vortex.dtype.is_nullable():
        return NotImplemented
    result = _min_max(a)
    return NotImplemented if result is None else result[1] - result[0]


def _compress_fn(condition: Any, a: Any, axis: Any = None, out: Any = None) -> Any:
    if not _supported(a, axis, out) or not isinstance(condition, (ndarray, numpy.ndarray)):
        return NotImplemented
    if len(condition) != len(a) or numpy.dtype(condition.dtype).kind != "b":
        return NotImplemented
    return a[condition]


def _shape(a: Any) -> Any:
    return a.shape if isinstance(a, ndarray) else NotImplemented


def _size(a: Any, axis: Any = None) -> Any:
    return a.size if isinstance(a, ndarray) and axis is None else NotImplemented


_FUNCTIONS: dict[Callable[..., Any], Callable[..., Any]] = {
    numpy.sum: _sum,
    numpy.min: _min,
    numpy.max: _max,
    numpy.amin: _min,
    numpy.amax: _max,
    numpy.mean: _mean,
    numpy.count_nonzero: _count_nonzero,
    numpy.any: _any,
    numpy.all: _all,
    numpy.ptp: _ptp,
    numpy.compress: _compress_fn,
    numpy.shape: _shape,
    numpy.size: _size,
}
