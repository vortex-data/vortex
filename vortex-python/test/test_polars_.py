# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

from __future__ import annotations

import math
import os
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

import vortex as vx
import vortex.expr as ve
from vortex.polars_ import decompose_predicate, lazy_frame, polars_to_vortex


@pytest.mark.parametrize(
    "polars, vortex",
    [
        (pl.col("AdvEngineID") != 0, ve.column("AdvEngineID") != 0),
        (pl.col("MobilePhoneModel") != "", ve.column("MobilePhoneModel") != ""),
        (pl.col("UserID") == 435090932899640449, ve.column("UserID") == 435090932899640449),
        # (pl.col("URL").str.contains("google"), ve.column("URL").str.contains("google")),
        # (
        #     (
        #         (pl.col("Title").str.contains("Google"))
        #         & (~pl.col("URL").str.contains(".google."))
        #         & (pl.col("SearchPhrase") != "")
        #     ),
        #     (
        #         (ve.column("Title").str.contains("Google"))
        #         & (~ve.column("URL").str.contains(".google."))
        #         & (ve.column("SearchPhrase") != "")
        #     ),
        # ),
        (pl.col("c") > 10000, ve.column("c") > 10000),
        #        (pl.col("EventDate") >= date(2013, 7, 1), ve.column("EventDate") >= date(2013, 7, 1)),
    ],
)
def test_exprs(polars: pl.Expr, vortex: ve.Expr) -> None:
    assert polars_to_vortex(polars).serialize() == vortex.serialize()


@pytest.fixture(scope="module")
def vxf(tmpdir_factory) -> vx.VortexFile:
    fname = tmpdir_factory.mktemp("data") / "polars_test.vortex"

    if not os.path.exists(fname):
        indices = np.arange(1_000_000, dtype=np.int64)
        a = pa.StructArray.from_arrays(
            [pa.array(indices), pa.array(np.sqrt(indices))],
            names=["index", "value"],
        )
        vx.io.write(vx.array(a), str(fname))
    return vx.open(str(fname), without_segment_cache=True)


def test_to_polars_with_limit(vxf: vx.VortexFile) -> None:
    df = vxf.to_polars().limit(100).collect()
    assert df.to_dicts() == [{"index": x, "value": math.sqrt(x)} for x in range(100)]


def test_to_polars_with_filter(vxf: vx.VortexFile) -> None:
    df = vxf.to_polars().filter(pl.col("index") < 500).collect()
    assert len(df) == 500
    assert df["index"].to_list() == list(range(500))


def test_to_polars_with_projection(vxf: vx.VortexFile) -> None:
    df = vxf.to_polars().select("index").limit(10).collect()
    assert df.columns == ["index"]
    assert df["index"].to_list() == list(range(10))


def test_to_polars_with_projection_and_filter(vxf: vx.VortexFile) -> None:
    df = vxf.to_polars().select("index", "value").filter(pl.col("index") < 100).collect()
    assert df.columns == ["index", "value"]
    assert df.to_dicts() == [{"index": x, "value": math.sqrt(x)} for x in range(100)]


def test_polars_time_literals(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [time(11), time(12), None, time(13)]})
    expr = pl.col("x") >= time(12)
    array = vx.array(frame.to_arrow())
    pushed, residual = decompose_predicate(expr, array)
    assert pushed is not None
    assert residual is None

    path = tmp_path / "time_literals.vortex"
    vx.io.write(array, str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1, 3]


def test_polars_conditional(tmp_path):
    frame = pl.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "p": [True, False, None, False],
            "x": [1, 2, 3, 4],
            "y": [4, 5, 6, None],
        }
    )
    expr = pl.when(pl.col("p")).then(pl.col("x")).otherwise(pl.col("y")) >= 5
    path = tmp_path / "conditional.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1, 2]


def test_polars_decimal_literals(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [Decimal("1.24"), Decimal("1.25"), None, Decimal("1.26")]})
    expr = pl.col("x") >= Decimal("1.25")
    path = tmp_path / "decimal_literals.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1, 3]


@pytest.mark.parametrize(
    "closed, expected",
    [("both", [0, 1, 2]), ("left", [0, 1]), ("right", [1, 2]), ("none", [1])],
)
def test_polars_is_between(tmp_path, closed, expected):
    frame = pl.DataFrame({"id": list(range(6)), "x": [1, 2, 3, 4, None, 2], "l": [1, 1, 1, 1, 1, None], "u": [3] * 6})
    expr = pl.col("x").is_between(pl.col("l"), pl.col("u"), closed=closed)
    path = tmp_path / "between.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == expected


@pytest.mark.parametrize(
    "arrow_type, threshold",
    [(pa.uint8(), 50), (pa.uint16(), 500), (pa.uint32(), 500), (pa.uint64(), 500)],
)
def test_unsigned_predicate_pushdown(tmp_path, arrow_type, threshold):
    table = pa.table(
        {
            "id": [0, 1, 2],
            "value": pa.array([threshold - 1, threshold, threshold + 1], type=arrow_type),
        }
    )
    path = tmp_path / "unsigned.vortex"
    vx.io.write(vx.array(table), str(path))
    expr = pl.col("value") >= threshold
    expected = pl.DataFrame(table).lazy().filter(expr).collect()
    result = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(result, expected)
    assert result["id"].to_list() == [1, 2]


def test_is_not_null_predicate_pushdown(tmp_path):
    table = pa.table({"id": [0, 1, 2], "value": ["first", None, "last"]})
    path = tmp_path / "non_null.vortex"
    vx.io.write(vx.array(table), str(path))
    expr = pl.col("value").is_not_null()
    expected = pl.DataFrame(table).lazy().filter(expr).collect()
    result = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(result, expected)
    assert result["id"].to_list() == [0, 2]


def test_polars_date_literals(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [date(2024, 1, 1), date(2024, 1, 2), None, date(2024, 1, 3)]})
    expr = pl.col("x") >= date(2024, 1, 2)
    array = vx.array(frame.to_arrow())
    pushed, residual = decompose_predicate(expr, array)
    assert pushed is not None
    assert residual is None

    path = tmp_path / "date_literals.vortex"
    vx.io.write(array, str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1, 3]


def test_polars_binary_literals(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2], "x": [b"a", None, b"b"]})
    expr = pl.col("x") == b"a"
    path = tmp_path / "binary_literals.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [0]


def test_polars_is_null(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2], "x": [1, None, 3]})
    expr = pl.col("x").is_null()
    path = tmp_path / "is_null.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1]


def test_polars_boolean_not(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2], "x": [True, None, False]})
    expr = ~pl.col("x")
    path = tmp_path / "boolean_not.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [2]


def test_polars_fill_null(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [1, None, None, 5], "y": [4, 5, None, 6]})
    expr = pl.col("x").fill_null(pl.col("y")) == 5
    path = tmp_path / "fill_null.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1, 3]


@pytest.mark.parametrize("fill_value, expected_ids", [(5, [1, 2, 3]), (0, [1, 2]), (-1, [1, 2])])
def test_polars_fill_null_literal(tmp_path, fill_value, expected_ids):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [1, None, None, 5]})
    filled = pl.col("x").fill_null(fill_value)
    assert polars_to_vortex(filled).serialize() == ve.fill_null(ve.column("x"), fill_value).serialize()
    predicate = filled == fill_value
    path = tmp_path / "fill_null_literal.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(predicate).collect()
    actual = vx.open(str(path)).to_polars().filter(predicate).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == expected_ids


def test_polars_fill_null_string_literal(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2], "x": ["a", None, "c"]})
    filled = pl.col("x").fill_null("z")
    assert polars_to_vortex(filled).serialize() == ve.fill_null(ve.column("x"), "z").serialize()
    expr = filled == "z"
    path = tmp_path / "fill_null_string.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1]


@pytest.mark.parametrize("unit", ["ms", "us"])
@pytest.mark.parametrize("zone", ["UTC", "Europe/Amsterdam"])
def test_datetime_predicate_pushdown(tmp_path, unit, zone):
    table = pa.table(
        {
            "id": [0, 1, 2],
            "value": pa.array(
                [datetime(2026, 9, day, tzinfo=ZoneInfo(zone)) for day in [16, 17, 18]],
                type=pa.timestamp(unit, tz=zone),
            ),
        }
    )
    array = vx.array(table)
    # Polars 1.x serializes this literal as a cast to a naive datetime followed by
    # `replace_time_zone`, and Polars 2.x as a plain literal.
    predicate = pl.col("value") >= pl.lit(datetime(2026, 9, 17, tzinfo=ZoneInfo(zone)), dtype=pl.Datetime(unit, zone))
    pushed, residual = decompose_predicate(predicate, array)
    assert pushed is not None
    assert residual is None

    path = tmp_path / "datetimes.vortex"
    vx.io.write(array, str(path))
    expected = pl.DataFrame(table).lazy().filter(predicate).collect()
    result = vx.open(str(path)).to_polars().filter(predicate).collect()
    assert_frame_equal(result, expected)
    assert result["id"].to_list() == [1, 2]


@pytest.mark.parametrize("unit, scale", [("ms", 1_000), ("us", 1_000_000), ("ns", 1_000_000_000)])
@pytest.mark.parametrize("source_zone", [None, "UTC", "Europe/London"])
@pytest.mark.parametrize("target_zone", [None, "UTC", "America/New_York"])
def test_replace_time_zone_columns(tmp_path, unit, scale, source_zone, target_zone):
    seconds = [1_705_320_000, 1_721_041_200 if source_zone == "Europe/London" else 1_721_044_800, None]
    values = pa.array(
        [None if value is None else value * scale for value in seconds],
        type=pa.timestamp(unit, tz=source_zone),
    )
    reference, frame = _time_zone_scan(tmp_path, values)
    expression = pl.col("dt").dt.replace_time_zone(target_zone)
    threshold = pl.lit(
        datetime(2024, 7, 15, 12, tzinfo=None if target_zone is None else ZoneInfo(target_zone)),
        dtype=pl.Datetime(unit, target_zone),
    )
    expected_frame = reference.filter(expression >= threshold).collect()
    actual = frame.filter(expression >= threshold).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1]


@pytest.mark.parametrize(
    "ambiguous, fold, expected",
    [
        ("earliest", 0, [0]),
        ("earliest", 1, []),
        ("latest", 0, []),
        ("latest", 1, [0]),
        ("null", 0, []),
        ("null", 1, []),
    ],
)
def test_replace_time_zone_ambiguous(tmp_path, ambiguous, fold, expected):
    values = pa.array([datetime(2024, 11, 3, 1, 30), None], type=pa.timestamp("us"))
    reference, frame = _time_zone_scan(tmp_path, values)
    expression = pl.col("dt").dt.replace_time_zone("America/New_York", ambiguous=ambiguous)
    threshold = datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=fold)
    expected_frame = reference.filter(expression == threshold).collect()
    actual = frame.filter(expression == threshold).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == expected


@pytest.mark.parametrize("fold, expected", [(0, [0]), (1, [1])])
def test_replace_time_zone_policy_column(tmp_path, fold, expected):
    values = pa.array([datetime(2024, 11, 3, 1, 30)] * 4, type=pa.timestamp("us"))
    reference, frame = _time_zone_scan(tmp_path, values, ["earliest", "latest", "null", None])
    expression = pl.col("dt").dt.replace_time_zone("America/New_York", ambiguous=pl.col("policy"))
    threshold = datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=fold)
    expected_frame = reference.filter(expression == threshold).collect()
    actual = frame.filter(expression == threshold).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == expected


def test_replace_time_zone_non_existent_null(tmp_path):
    values = pa.array([datetime(2024, 3, 10, 2, 30), datetime(2024, 3, 10, 3, 30)], type=pa.timestamp("us"))
    reference, frame = _time_zone_scan(tmp_path, values)
    expression = pl.col("dt").dt.replace_time_zone("America/New_York", non_existent="null")
    threshold = datetime(2024, 3, 10, 3, 30, tzinfo=ZoneInfo("America/New_York"))
    expected_frame = reference.filter(expression == threshold).collect()
    actual = frame.filter(expression == threshold).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [1]


@pytest.mark.parametrize("value", [datetime(2024, 11, 3, 1, 30), datetime(2024, 3, 10, 2, 30)])
def test_replace_time_zone_raises(tmp_path, value):
    reference, frame = _time_zone_scan(tmp_path, pa.array([value], type=pa.timestamp("us")))
    expression = pl.col("dt").dt.replace_time_zone("America/New_York")
    threshold = datetime(2024, 1, 1, tzinfo=ZoneInfo("America/New_York"))
    with pytest.raises(pl.exceptions.ComputeError):
        reference.filter(expression >= threshold).collect()
    with pytest.raises((RuntimeError, pl.exceptions.ComputeError), match="ambiguous|gap|fold"):
        frame.filter(expression >= threshold).collect()


def test_replace_time_zone_maps_to_native_expression():
    expression = pl.col("dt").dt.replace_time_zone("America/New_York", ambiguous=pl.col("policy"), non_existent="null")
    expected = ve.replace_time_zone(
        ve.column("dt"), "America/New_York", ambiguous=ve.column("policy"), non_existent="null"
    )
    assert polars_to_vortex(expression).serialize() == expected.serialize()


def test_replace_time_zone_same_zone_during_fold(tmp_path):
    # 2024-11-03 06:30 UTC is the second 01:30 in New York.
    values = pa.array([1_730_615_400_000_000], type=pa.timestamp("us", tz="America/New_York"))
    reference, frame = _time_zone_scan(tmp_path, values)
    expression = pl.col("dt").dt.replace_time_zone("America/New_York")
    threshold = datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=1)
    expected_frame = reference.filter(expression == threshold).collect()
    actual = frame.filter(expression == threshold).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [0]


def _time_zone_scan(tmp_path, values, policy=None) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    columns = {"id": pa.array(range(len(values))), "dt": values}
    if policy is not None:
        columns["policy"] = pa.array(policy)
    path = tmp_path / "timezones.vortex"
    table = pa.table(columns)
    vx.io.write(vx.array(table), str(path))
    return pl.DataFrame(table).lazy(), vx.open(str(path)).to_polars()


def test_polars_struct_field(tmp_path):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [{"a": 1}, None, {"a": 3}, {"a": None}]})
    expr = pl.col("x").struct.field("a") >= 2
    path = tmp_path / "struct_field.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected_frame = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected_frame)
    assert actual["id"].to_list() == [2]


def _unmasked_field(array: pa.Array[Any], *names: str) -> pa.Array[Any]:
    for name in names:
        array = cast(pa.StructArray, array).field(name)
    return array


def _assert_struct_field_scan(tmp_path, array, predicate, expected):
    table = pa.table({"id": list(range(len(array))), "x": array})
    polars_result = pl.DataFrame(table).lazy().filter(predicate).collect()
    path = tmp_path / "struct_parent_nulls.vortex"
    vx.io.write(vx.array(table), str(path))
    vortex_result = vx.open(str(path)).to_polars().filter(predicate).collect()
    assert_frame_equal(polars_result, expected)
    assert_frame_equal(vortex_result, expected)


def test_polars_struct_field_null_parent(tmp_path):
    leaf = pa.array([10, 20])
    parent = pa.StructArray.from_arrays([leaf], names=["value"], mask=pa.array([True, False]))
    assert parent.field("value").to_pylist() == [10, 20]
    predicate = pl.col("x").struct.field("value") >= 0
    expected = pl.DataFrame({"id": [1], "x": [{"value": 20}]})
    _assert_struct_field_scan(tmp_path, parent, predicate, expected)


def test_polars_struct_field_null_inner_parent(tmp_path):
    leaf = pa.array([10, 20])
    inner = pa.StructArray.from_arrays([leaf], names=["value"], mask=pa.array([True, False]))
    outer = pa.StructArray.from_arrays([inner], names=["child"])
    assert _unmasked_field(outer, "child", "value").to_pylist() == [10, 20]
    predicate = pl.col("x").struct.field("child").struct.field("value") >= 0
    expected = pl.DataFrame({"id": [1], "x": [{"child": {"value": 20}}]})
    _assert_struct_field_scan(tmp_path, outer, predicate, expected)


def test_polars_struct_field_null_outer_parent(tmp_path):
    leaf = pa.array([10, 20])
    inner = pa.StructArray.from_arrays([leaf], names=["value"])
    outer = pa.StructArray.from_arrays([inner], names=["child"], mask=pa.array([True, False]))
    assert _unmasked_field(outer, "child", "value").to_pylist() == [10, 20]
    predicate = pl.col("x").struct.field("child").struct.field("value") >= 0
    expected = pl.DataFrame({"id": [1], "x": [{"child": {"value": 20}}]})
    _assert_struct_field_scan(tmp_path, outer, predicate, expected)


def test_polars_struct_field_null_middle_parent(tmp_path):
    leaf = pa.array([10, 20])
    inner = pa.StructArray.from_arrays([leaf], names=["value"])
    middle = pa.StructArray.from_arrays([inner], names=["child"], mask=pa.array([True, False]))
    outer = pa.StructArray.from_arrays([middle], names=["child"])
    assert _unmasked_field(outer, "child", "child", "value").to_pylist() == [10, 20]
    predicate = pl.col("x").struct.field("child").struct.field("child").struct.field("value") >= 0
    expected = pl.DataFrame({"id": [1], "x": [{"child": {"child": {"value": 20}}}]})
    _assert_struct_field_scan(tmp_path, outer, predicate, expected)


def test_polars_struct_field_null_parents_and_leaf(tmp_path):
    leaf = pa.array([10, 20, 30, None, 50])
    inner = pa.StructArray.from_arrays([leaf], names=["value"], mask=pa.array([True, False, True, False, False]))
    outer = pa.StructArray.from_arrays([inner], names=["child"], mask=pa.array([False, True, True, False, False]))
    assert _unmasked_field(outer, "child", "value").to_pylist() == [10, 20, 30, None, 50]
    predicate = pl.col("x").struct.field("child").struct.field("value") >= 0
    expected = pl.DataFrame({"id": [4], "x": [{"child": {"value": 50}}]})
    _assert_struct_field_scan(tmp_path, outer, predicate, expected)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").is_in([1, 3]),
        pl.col("x").is_in([1, None]),
        pl.col("x").is_in([]),
        pl.col("x").is_in([1, None], nulls_equal=True),
        pl.col("x").is_in([1], nulls_equal=True),
        ~pl.col("x").is_in([1, 3]),
        ~pl.col("x").is_in([1, None]),
        pl.col("x").is_in(pl.Series([2, 3]).implode()),
        pl.col("s").is_in(["a", "c"]),
        ~pl.col("s").is_in(["a", None]),
    ],
)
def test_polars_is_in(tmp_path, expr):
    frame = pl.DataFrame({"id": [0, 1, 2, 3], "x": [1, 2, None, 3], "s": ["a", "b", None, "c"]})
    path = tmp_path / "is_in.vortex"
    vx.io.write(vx.array(frame.to_arrow()), str(path))
    expected = frame.lazy().filter(expr).collect()
    actual = vx.open(str(path)).to_polars().filter(expr).collect()
    assert_frame_equal(actual, expected)


def _assert_has_residual(predicate: pl.Expr) -> None:
    # These tests exercise the per-batch Polars fallback; fail loudly if the predicate becomes
    # fully translatable instead of silently testing plain pushdown.
    assert decompose_predicate(predicate)[1] is not None


def test_decompose_predicate_mixed() -> None:
    predicate = (pl.col("a") > 1) & (pl.col("b") % 2 == 0) & (pl.col("c") == "x")
    pushed, residual = decompose_predicate(predicate)
    assert pushed is not None
    assert pushed.serialize() == ((ve.column("a") > 1) & (ve.column("c") == "x")).serialize()
    assert residual is not None
    assert residual.meta.eq(pl.col("b") % 2 == 0)


def test_decompose_predicate_all_pushed() -> None:
    pushed, residual = decompose_predicate((pl.col("a") > 1) & (pl.col("b") == 2))
    assert pushed is not None
    assert pushed.serialize() == ((ve.column("a") > 1) & (ve.column("b") == 2)).serialize()
    assert residual is None


def test_decompose_predicate_none_pushed() -> None:
    predicate = pl.col("a") % 2 == 0
    pushed, residual = decompose_predicate(predicate)
    assert pushed is None
    assert residual is not None
    assert residual.meta.eq(predicate)


def test_to_polars_with_unsupported_filter(vxf: vx.VortexFile) -> None:
    predicate = pl.col("index") % 250_000 == 7
    _assert_has_residual(predicate)
    df = vxf.to_polars().filter(predicate).collect()
    assert sorted(df["index"].to_list()) == [7, 250_007, 500_007, 750_007]


def test_to_polars_with_partially_supported_filter(vxf: vx.VortexFile) -> None:
    predicate = (pl.col("index") < 10) & (pl.col("index") % 3 == 0)
    _assert_has_residual(predicate)
    df = vxf.to_polars().filter(predicate).collect()
    assert sorted(df["index"].to_list()) == [0, 3, 6, 9]


def test_to_polars_with_projection_and_unsupported_filter(vxf: vx.VortexFile) -> None:
    # value = sqrt(index), so 2 * value in [4, 6] keeps indices 4 through 9.
    predicate = (pl.col("value") * 2).is_between(4.0, 6.0)
    _assert_has_residual(predicate)
    df = vxf.to_polars().filter(predicate).select("index").collect()
    assert df.columns == ["index"]
    assert sorted(df["index"].to_list()) == [4, 5, 6, 7, 8, 9]


def test_to_polars_with_unsupported_filter_and_limit(vxf: vx.VortexFile) -> None:
    predicate = pl.col("index") % 2 == 0
    _assert_has_residual(predicate)
    df = vxf.to_polars().filter(predicate).limit(10).collect()
    assert df["index"].to_list() == list(range(0, 20, 2))


def test_decompose_predicate_or_pushes_implied_predicate() -> None:
    a = pl.col("a")
    predicate = ((a < 10) & (a % 2 == 0)) | ((a > 990) & (a % 2 == 1))
    pushed, residual = decompose_predicate(predicate)
    # Every row passing the predicate passes (a < 10) | (a > 990); Polars re-checks the rest.
    assert pushed is not None
    assert pushed.serialize() == ((ve.column("a") < 10) | (ve.column("a") > 990)).serialize()
    assert residual is not None
    assert residual.meta.eq(predicate)


def test_decompose_predicate_or_with_unconstrained_side() -> None:
    # Any row may satisfy `a % 2 == 0`, so nothing about the OR can be pushed down.
    predicate = (pl.col("a") < 10) | (pl.col("a") % 2 == 0)
    pushed, residual = decompose_predicate(predicate)
    assert pushed is None
    assert residual is not None
    assert residual.meta.eq(predicate)


def test_to_polars_with_partially_supported_or(vxf: vx.VortexFile) -> None:
    index = pl.col("index")
    predicate = ((index < 10) & (index % 2 == 0)) | ((index > 999_990) & (index % 2 == 1))
    _assert_has_residual(predicate)
    df = vxf.to_polars().filter(predicate).collect()
    assert sorted(df["index"].to_list()) == [0, 2, 4, 6, 8, 999_991, 999_993, 999_995, 999_997, 999_999]


def test_decompose_predicate_scope_rejects_bitwise_and() -> None:
    # Polars serializes a bitwise `&` of integers like a logical one, and the translation
    # only fails once Vortex binds it to the data.
    scope = vx.array(pa.table({"a": pa.array([], type=pa.int64())}))
    predicate = (pl.col("a") > 1) & ((pl.col("a") & 1) == 1)
    pushed, residual = decompose_predicate(predicate, scope)
    assert pushed is not None
    assert pushed.serialize() == (ve.column("a") > 1).serialize()
    assert residual is not None
    assert residual.meta.eq((pl.col("a") & 1) == 1)


@pytest.mark.parametrize(
    "predicate",
    [
        (pl.col("x") & 1) == 1,
        # Polars rewrites out-of-range comparisons to when(x.is_not_null()).then(true).otherwise(null).
        pl.col("small") > -1,
        pl.col("small") < 300,
    ],
)
def test_to_polars_with_predicate_vortex_rejects(tmp_path, predicate):
    table = pa.table(
        {
            "id": list(range(6)),
            "x": pa.array([0, 1, 2, None, 4, 5], type=pa.int64()),
            "small": pa.array([0, 1, None, 3, 4, 255], type=pa.uint8()),
        }
    )
    path = tmp_path / "rejected.vortex"
    vx.io.write(vx.array(table), str(path))
    expected = pl.DataFrame(table).lazy().filter(predicate).collect()
    actual = vx.open(str(path)).to_polars().filter(predicate).collect()
    assert_frame_equal(actual, expected)


# `vortex.enum`, which keeps the order of a Polars `Enum`, is in the unstable edition.
UNSTABLE_EDITION = "unstable2026.10.0"
ENUM = pl.Enum(["d", "c", "b", "a"])
_POLARS_ENUM_ARROW_TYPE = pl.Series("e", ["d"], dtype=ENUM).to_arrow().type
_NEEDS_ORDERED_POLARS_ENUM = pytest.mark.skipif(
    not isinstance(_POLARS_ENUM_ARROW_TYPE, pa.DictionaryType) or not _POLARS_ENUM_ARROW_TYPE.ordered,
    reason="Polars before 2.x exports Enum as an unordered Arrow dictionary",
)


def enum_frame() -> pl.DataFrame:
    # "b" is an unused variant.
    e = pl.Series("e", ["c", "a", None, "d", "a"], dtype=ENUM)
    return pl.DataFrame([e]).with_columns(struct=pl.struct("e"), list=pl.concat_list("e"))


@_NEEDS_ORDERED_POLARS_ENUM
def test_polars_enum_round_trip(tmp_path):
    path = str(tmp_path / "enum.vortex")
    frame = enum_frame()
    vx.io.write(frame.to_arrow(), path, edition=UNSTABLE_EDITION)

    lazy = vx.open(path).to_polars()
    assert lazy.collect_schema() == frame.schema
    assert_frame_equal(lazy.collect(), frame)
    assert lazy.sort("e", nulls_last=True).collect()["e"].to_list() == ["d", "c", "a", "a", None]


@_NEEDS_ORDERED_POLARS_ENUM
def test_polars_enum_projection_across_batches():
    frame = enum_frame()
    array = vx.array(frame.to_arrow())
    arrow = array.to_arrow_array(arrow_type=array.dtype.to_arrow_type(), combine_chunks=True)
    assert isinstance(arrow, pa.StructArray)
    table = pa.Table.from_batches([pa.RecordBatch.from_struct_array(arrow)])

    def read(columns: list[str] | None, _predicate: ve.Expr | None, _limit: int | None) -> pa.RecordBatchReader:
        projected = table if columns is None else table.select(columns)
        return projected.to_reader(max_chunksize=2)

    actual = lazy_frame(array.dtype, read).select("list", "e").collect()
    assert_frame_equal(actual, frame.select("list", "e"))


@_NEEDS_ORDERED_POLARS_ENUM
def test_polars_enum_in_map_round_trip(tmp_path):
    path = str(tmp_path / "map.vortex")
    items = pl.Series(["b", "a"], dtype=pl.Enum(["b", "a"])).to_arrow()
    column = pa.MapArray.from_arrays(pa.array([0, 1, 2]), pa.array(["k1", "k2"]), items)
    vx.io.write(pa.table({"m": column}), path, edition=UNSTABLE_EDITION)

    frame = vx.open(path).to_polars().collect()
    assert frame.schema["m"] == pl.Map(pl.String, pl.Enum(["b", "a"]))


@_NEEDS_ORDERED_POLARS_ENUM
def test_enum_predicate_is_evaluated_by_polars(tmp_path):
    path = str(tmp_path / "enum.vortex")
    frame = enum_frame()
    vx.io.write(frame.to_arrow(), path, edition=UNSTABLE_EDITION)
    file = vx.open(path)

    # Vortex cannot compare an enum with a string yet.
    predicate = pl.col("e") == "a"
    scope = vx.ArrayIterator.from_iter(file.dtype, iter([])).read_all()
    pushed, residual = decompose_predicate(predicate, scope)
    assert pushed is None
    assert residual is not None and residual.meta.eq(predicate)
    assert_frame_equal(file.to_polars().filter(predicate).collect(), frame.filter(predicate))


def test_pandas_ordered_categorical_round_trip(tmp_path):
    path = str(tmp_path / "categorical.vortex")
    column = pd.Categorical(["z", None, "x"], categories=["z", "y", "x"], ordered=True)
    vx.io.write(pa.table({"c": pa.array(column)}), path, edition=UNSTABLE_EDITION)

    actual = vx.open(path).to_arrow().read_all().to_pandas()["c"]
    pd.testing.assert_series_equal(actual, pd.Series(column, name="c"))


@_NEEDS_ORDERED_POLARS_ENUM
def test_write_enum_needs_unstable_edition(tmp_path):
    path = tmp_path / "enum.vortex"
    with pytest.raises(RuntimeError, match="vortex.enum not permitted by enabled editions"):
        vx.io.write(enum_frame().to_arrow(), str(path))
    assert not path.exists()


@_NEEDS_ORDERED_POLARS_ENUM
@pytest.mark.parametrize("variants", [["d", "é;z", ""], []], ids=["with-variants", "no-variants"])
def test_polars_empty_enum_round_trip(tmp_path, variants):
    path = str(tmp_path / "enum.vortex")
    column = pl.Series("e", ["d"] if variants else [None], dtype=pl.Enum(variants))
    frame = pl.DataFrame([column]).with_columns(struct=pl.struct("e"), list=pl.concat_list("e")).head(0)
    table = frame.to_arrow()
    assert table.to_batches() == []

    vx.io.write(table, path, edition=UNSTABLE_EDITION)

    file = vx.open(path)
    assert b"_PL_ENUM_VALUES2" not in (file.to_arrow().schema.field("e").metadata or {})
    lazy = file.to_polars()
    assert lazy.collect_schema() == frame.schema
    assert_frame_equal(lazy.collect(), frame)
    assert_frame_equal(lazy.select("list", "e").collect(), frame.select("list", "e"))


@pytest.mark.parametrize("metadata", [None, b"1;\xc3\xa9"], ids=["missing", "mid-code-point"])
def test_write_empty_ordered_dictionary_requires_valid_enum_metadata(tmp_path, metadata):
    field = pa.field("e", pa.dictionary(pa.uint8(), pa.string(), ordered=True))
    if metadata is not None:
        field = field.with_metadata({b"_PL_ENUM_VALUES2": metadata})
    reader = pa.RecordBatchReader.from_batches(pa.schema([field]), [])
    path = tmp_path / "enum.vortex"

    with pytest.raises(ValueError, match="_PL_ENUM_VALUES2"):
        vx.io.write(reader, str(path), edition=UNSTABLE_EDITION)
    assert not path.exists()


def test_write_uses_dictionary_values_when_stream_has_an_empty_batch(tmp_path):
    path = str(tmp_path / "enum.vortex")
    column = pa.DictionaryArray.from_arrays(pa.array([], type=pa.uint8()), pa.array(["z", "a"]), ordered=True)
    field = pa.field("e", column.type, metadata={b"_PL_ENUM_VALUES2": b"invalid"})
    schema = pa.schema([field])
    batch = pa.RecordBatch.from_arrays([column], schema=schema)
    reader = pa.RecordBatchReader.from_batches(schema, [batch])

    vx.io.write(reader, path, edition=UNSTABLE_EDITION)

    actual = vx.open(path).to_polars().collect()
    expected = pl.DataFrame(schema={"e": pl.Enum(["z", "a"])})
    assert_frame_equal(actual, expected)


@_NEEDS_ORDERED_POLARS_ENUM
def test_write_enum_batches_with_different_variants_fails(tmp_path):
    first = pa.table({"e": pl.Series(["d"], dtype=pl.Enum(["d", "c"])).to_arrow()})
    second = pa.table({"e": pl.Series(["c"], dtype=pl.Enum(["c", "d"])).to_arrow()})
    reader = pa.RecordBatchReader.from_batches(first.schema, [*first.to_batches(), *second.to_batches()])
    with pytest.raises(RuntimeError, match="same dictionary values in every batch"):
        vx.io.write(reader, str(tmp_path / "enum.vortex"), edition=UNSTABLE_EDITION)
