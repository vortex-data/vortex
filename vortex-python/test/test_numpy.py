# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import vortex.numpy as vnp

RNG = np.random.default_rng(42)
N = 20_000

# Columns shaped so that the compressor picks different encodings.
COLUMNS: dict[str, np.ndarray] = {
    "dict_i64": RNG.choice(np.array([3, 17, 250, 1_000_003]), N),
    "runs_i32": np.repeat(np.arange(40, dtype=np.int32), N // 40),
    "bitpacked_u16": RNG.integers(0, 1000, N).astype(np.uint16),
    "for_i64": RNG.integers(10_000_000, 10_001_000, N),
    "alp_f64": np.round(RNG.uniform(-100, 100, N), 2),
    "dict_f64": RNG.choice(np.array([0.5, 1.0, 2.5]), N),
    "sorted_i64": np.arange(N, dtype=np.int64) * 3,
}


@pytest.fixture(params=list(COLUMNS))
def column(request: pytest.FixtureRequest) -> tuple[np.ndarray, vnp.ndarray]:
    values = COLUMNS[request.param]
    return values, vnp.array(values)


def assert_same(actual: Any, expected: Any) -> None:
    if isinstance(actual, vnp.ndarray):
        actual = actual.to_numpy()
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
    else:
        np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)


OPS: dict[str, Callable[[Any], Any]] = {
    "add_scalar": lambda x: x + 7,
    "radd_scalar": lambda x: 7 + x,
    "rsub_scalar": lambda x: 1000 - x,
    "mul_float": lambda x: x * 1.5,
    "div": lambda x: x / 4,
    "add_self": lambda x: x + x,
    "lt": lambda x: x < 500,
    "eq_first": lambda x: x == x[0],
    "ne_float": lambda x: x != 2.5,
    "filter": lambda x: x[x > x[len(x) // 2]],
    "filter_and": lambda x: x[(x > 2) & (x < 600)],
    "filter_not": lambda x: x[~(x > 2)],
    "sum": lambda x: np.sum(x),
    "sum_method": lambda x: x.sum(),
    "add_reduce": lambda x: np.add.reduce(x),
    "min": lambda x: np.min(x),
    "max": lambda x: np.max(x),
    "mean": lambda x: np.mean(x),
    "ptp": lambda x: np.ptp(x),
    "count_nonzero": lambda x: np.count_nonzero(x > 100),
    "any": lambda x: np.any(x > 600),
    "all": lambda x: np.all(x >= 0),
    "sum_of_filtered_expression": lambda x: np.sum((x * 2 + 1)[x > 10]),
    "take": lambda x: x[[0, 5, -1, 3]],
    "slice": lambda x: x[10:500],
    "index": lambda x: x[-3],
    "fallback_cumsum": lambda x: np.cumsum(x),
    "fallback_sort": lambda x: np.sort(x),
}


@pytest.mark.parametrize("op", list(OPS))
def test_matches_numpy(column: tuple[np.ndarray, vnp.ndarray], op: str) -> None:
    values, array = column
    assert_same(OPS[op](array), OPS[op](values))


def test_array_protocol() -> None:
    values = COLUMNS["dict_i64"]
    array = vnp.array(values)
    assert array.shape == values.shape
    assert array.dtype == values.dtype
    assert len(array) == len(values)
    assert array.nbytes < values.nbytes
    np.testing.assert_array_equal(np.asarray(array), values)


def test_operations_stay_encoded() -> None:
    array = vnp.array(COLUMNS["dict_i64"])
    assert array.encoding == "vortex.dict"
    # Arithmetic and comparisons against a constant are pushed into the dictionary values.
    assert (array * 2 + 1).encoding == "vortex.dict"
    assert (array > 100).encoding == "vortex.dict"
    # Filtering keeps the dictionary and filters its codes.
    assert array[array > 100].encoding == "vortex.dict"


def test_strings() -> None:
    values = np.array(RNG.choice(np.array(["", "apple", "banana", "cherry"]), N), dtype=object)
    array = vnp.array(values)
    assert array.dtype == np.dtype(object)
    assert np.count_nonzero(array != "") == np.count_nonzero(values != "")
    np.testing.assert_array_equal(array[array == "apple"].to_numpy(), values[values == "apple"])


def test_numpy_mask_and_mixed_arrays() -> None:
    a = COLUMNS["bitpacked_u16"]
    b = COLUMNS["runs_i32"]
    va, vb = vnp.array(a), vnp.array(b)
    assert_same(va[b > 20], a[b > 20])
    assert_same(va[vb > 20], a[b > 20])
    assert_same(va + vb, a + b)


def test_nullable_floats_fall_back_to_nan_semantics() -> None:
    array = vnp.array(pa.array([1.5, None, 2.0, None, 4.0]))
    assert np.isnan(np.sum(array))
    assert np.nansum(array) == 7.5
    assert_same(array > 1.6, np.array([False, False, True, False, True]))
