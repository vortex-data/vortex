# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Coverage for the expression builders exposed by :mod:`vortex.expr`."""

import datetime
import pickle
from collections.abc import Callable
from typing import cast

import pyarrow as pa
import pytest

import vortex as vx
import vortex.expr as ve
from vortex.expr import Expr


@pytest.fixture(scope="module")
def people(tmp_path_factory: pytest.TempPathFactory) -> vx.VortexFile:
    path = tmp_path_factory.mktemp("expr") / "people.vortex"
    array = vx.array(
        pa.array(
            [
                {"name": "Alice", "age": 30, "scores": [1, 2, 3], "nested": {"city": "Paris"}},
                {"name": "Bob", "age": 25, "scores": [4], "nested": {"city": "Berlin"}},
                {"name": "alfred", "age": None, "scores": [], "nested": {"city": "Paris"}},
                {"name": "Charlie", "age": 57, "scores": [5, 6], "nested": {"city": "Lima"}},
            ]
        )
    )
    vx.io.write(array, str(path))
    return vx.open(str(path))


def names(vxf: vx.VortexFile, expr: Expr) -> list[str | None]:
    rows = cast(list[dict[str, object]], vxf.scan(["name"], expr=expr).read_all().to_arrow_table().to_pylist())
    return [cast("str | None", row["name"]) for row in rows]


def column_values(vxf: vx.VortexFile, projection: Expr) -> list[object]:
    table = vxf.scan(ve.pack({"value": projection})).read_all().to_arrow_table()
    return table.column("value").to_pylist()


# --------------------------------------------------------------------------------------
# Every builder is reachable and produces an expression
# --------------------------------------------------------------------------------------

BUILDERS: dict[str, Callable[[], Expr]] = {
    "root": ve.root,
    "column": lambda: ve.column("age"),
    "literal": lambda: ve.literal(vx.int_(), 42),
    "get_item": lambda: ve.get_item("city", ve.column("nested")),
    "get_item_default_child": lambda: ve.get_item("age"),
    "not_": lambda: ve.not_(ve.is_null(ve.column("age"))),
    "and_": lambda: ve.and_(ve.is_null(ve.column("age")), ve.is_not_null(ve.column("name"))),
    "or_": lambda: ve.or_(ve.is_null(ve.column("age")), ve.is_not_null(ve.column("name"))),
    "eq": lambda: ve.eq(ve.column("age"), 30),
    "not_eq": lambda: ve.not_eq(ve.column("age"), 30),
    "gt": lambda: ve.gt(ve.column("age"), 30),
    "gt_eq": lambda: ve.gt_eq(ve.column("age"), 30),
    "lt": lambda: ve.lt(ve.column("age"), 30),
    "lt_eq": lambda: ve.lt_eq(ve.column("age"), 30),
    "add": lambda: ve.add(ve.column("age"), 1),
    "sub": lambda: ve.sub(ve.column("age"), 1),
    "mul": lambda: ve.mul(ve.column("age"), 2),
    "div": lambda: ve.div(ve.column("age"), 2),
    "between": lambda: ve.between(ve.column("age"), 26, 40),
    "between_strict": lambda: ve.between(ve.column("age"), 26, 40, lower_strict=True, upper_strict=True),
    "is_null": lambda: ve.is_null(ve.column("age")),
    "is_not_null": lambda: ve.is_not_null(ve.column("age")),
    "fill_null": lambda: ve.fill_null(ve.column("age"), 0),
    "like": lambda: ve.like(ve.column("name"), "A%"),
    "ilike": lambda: ve.ilike(ve.column("name"), "a%"),
    "not_like": lambda: ve.not_like(ve.column("name"), "A%"),
    "not_ilike": lambda: ve.not_ilike(ve.column("name"), "a%"),
    "byte_length": lambda: ve.byte_length(ve.column("name")),
    "select": lambda: ve.select(["name", "age"]),
    "select_str": lambda: ve.select("name"),
    "select_exclude": lambda: ve.select_exclude(["scores"]),
    "pack_dict": lambda: ve.pack({"n": ve.column("name"), "constant": 7}),
    "pack_pairs": lambda: ve.pack([("n", ve.column("name"))]),
    "pack_nullable": lambda: ve.pack({"n": ve.column("name")}, nullable=True),
    "merge": lambda: ve.merge([ve.select(["name"]), ve.select(["age"])]),
    "merge_rightmost": lambda: ve.merge([ve.select(["name"]), ve.select(["name"])], duplicate_handling="rightmost"),
    "list_contains": lambda: ve.list_contains(ve.column("scores"), 5),
    "list_contains_sql": lambda: ve.list_contains(ve.column("scores"), 5, sql_null_semantics=True),
    "in_list": lambda: ve.in_list(ve.column("age"), [25, 30]),
    "list_length": lambda: ve.list_length(ve.column("scores")),
    "list_sum": lambda: ve.list_sum(ve.column("scores")),
    "change_time_unit": lambda: ve.change_time_unit(ve.column("ts"), "ms"),
    "date_at_time": lambda: ve.date_at_time(ve.column("date"), ve.column("time"), "ms"),
    "list_sum_nans": lambda: ve.list_sum(ve.column("scores"), skip_nans=False),
    "case_when": lambda: ve.case_when([(ve.gt(ve.column("age"), 30), "old")], else_value="young"),
    "case_when_no_else": lambda: ve.case_when([(ve.gt(ve.column("age"), 30), "old")]),
    "zip_": lambda: ve.zip_(ve.is_null(ve.column("age")), 0, ve.column("age")),
    "mask": lambda: ve.mask(ve.column("age"), ve.is_null(ve.column("age"))),
    "cast": lambda: ve.cast(ve.column("age"), vx.int_(32, nullable=True)),
    "and_collect": lambda: cast(Expr, ve.and_collect([ve.is_null(ve.column("age")), ve.gt(ve.column("age"), 1)])),
    "or_collect": lambda: cast(Expr, ve.or_collect([ve.is_null(ve.column("age")), ve.gt(ve.column("age"), 1)])),
}


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_builder_returns_expr(name: str) -> None:
    assert isinstance(BUILDERS[name](), Expr)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_builder_round_trips_through_proto(name: str) -> None:
    expr = BUILDERS[name]()
    assert str(ve.deserialize(expr.serialize())) == str(expr)


def test_variant_get_paths() -> None:
    # Variant columns are not exercised here; this only checks the path coercions are accepted.
    assert isinstance(ve.variant_get(ve.column("payload"), "user"), Expr)
    assert isinstance(ve.variant_get(ve.column("payload"), 0), Expr)
    assert isinstance(ve.variant_get(ve.column("payload"), ["user", 1, "id"]), Expr)
    assert isinstance(ve.variant_get(ve.column("payload"), "user", vx.int_(64, nullable=True)), Expr)


def test_variant_get_rejects_bad_path() -> None:
    with pytest.raises(TypeError):
        _ = ve.variant_get(ve.column("payload"), [1.5])  # ty: ignore[invalid-argument-type]


def test_temporal_expressions_reject_unknown_options() -> None:
    date, time = ve.column("date"), ve.column("time")
    with pytest.raises(ValueError, match="unit"):
        ve.date_at_time(date, time, "fortnight")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="unit"):
        ve.date_at_time(date, time, "days")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="rounding"):
        ve.change_time_unit(ve.column("ts"), "ms", rounding="nearest")  # ty: ignore[invalid-argument-type]


def test_date_at_time_combines_temporal_columns() -> None:
    dates = pa.array([-1, 0, None, 2], type=pa.date32())
    times = pa.array([1_500_000, 0, 0, None], type=pa.time64("us"))
    rows = vx.array(pa.StructArray.from_arrays([dates, times], names=["date", "time"]))

    expr = ve.date_at_time(ve.column("date"), ve.column("time"), "ms")
    timestamps = rows.apply(expr).to_arrow_array()
    assert timestamps.type == pa.timestamp("ms")
    assert timestamps.cast(pa.int64()).to_pylist() == [-86_398_500, 0, None, None]


def test_date_at_time_accepts_time_literals() -> None:
    dates = vx.array(pa.array([0, 86_400_000, None], type=pa.date64()))
    time = datetime.time(9, 30, 0, 125_000)
    timestamps = dates.apply(ve.date_at_time(ve.root(), time, "ms")).to_arrow_array()
    assert timestamps.cast(pa.int64()).to_pylist() == [34_200_125, 120_600_125, None]


def test_temporal_expression_execution() -> None:
    seconds = vx.array(pa.array([1, -2], type=pa.timestamp("s")))
    milliseconds = seconds.apply(ve.change_time_unit(ve.root(), "ms", rounding="exact")).to_arrow_array()
    assert milliseconds.type == pa.timestamp("ms")
    assert milliseconds.cast(pa.int64()).to_pylist() == [1000, -2000]

    nanoseconds = vx.array(pa.array([1_500_000_000, -1_500_000_000], type=pa.timestamp("ns")))
    rounded = nanoseconds.apply(ve.change_time_unit(ve.root(), "s", rounding="floor")).to_arrow_array()
    assert rounded.type == pa.timestamp("s")
    assert rounded.cast(pa.int64()).to_pylist() == [1, -2]


def test_temporal_literal_uses_scalar_conversion() -> None:
    literal = ve.literal(vx.timestamp("ms"), datetime.date(1970, 1, 2))
    timestamp = vx.array([0]).apply(literal).to_arrow_array()
    assert timestamp.type == pa.timestamp("ms")
    assert timestamp.cast(pa.int64()).to_pylist() == [86_400_000]


def test_ext_storage_returns_expr() -> None:
    expr = ve.ext_storage(ve.column("ts"))
    assert isinstance(expr, Expr)
    source = vx.array(pa.table({"ts": pa.array([42, None, -1], type=pa.timestamp("us"))}))
    assert source.apply(expr).to_arrow_array(combine_chunks=True) == pa.array([42, None, -1], type=pa.int64())


def test_merge_rejects_unknown_duplicate_handling() -> None:
    with pytest.raises(ValueError):
        _ = ve.merge([ve.select(["name"])], duplicate_handling="nonsense")  # ty: ignore[invalid-argument-type]


def test_case_when_requires_a_pair() -> None:
    with pytest.raises(ValueError):
        _ = ve.case_when([])


def test_collect_returns_none_when_empty() -> None:
    assert ve.and_collect([]) is None
    assert ve.or_collect([]) is None
    assert ve.and_collect(expr for expr in ()) is None
    assert ve.or_collect(expr for expr in ()) is None


def test_functions_taking_an_iterable_accept_a_generator() -> None:
    # Building the expressions in a comprehension is the natural way to call these, so a generator
    # has to work and not just a sequence.
    columns = ["age", "id"]
    assert str(ve.and_collect(ve.column(name) > 1 for name in columns)) == str(
        ve.and_collect([ve.column("age") > 1, ve.column("id") > 1])
    )
    assert str(ve.or_collect(ve.column(name) > 1 for name in columns)) == str(
        ve.or_collect([ve.column("age") > 1, ve.column("id") > 1])
    )
    assert str(ve.merge(ve.select([name]) for name in columns)) == str(
        ve.merge([ve.select(["age"]), ve.select(["id"])])
    )
    assert str(ve.case_when((ve.column(name) > 1, name) for name in columns)) == str(
        ve.case_when([(ve.column("age") > 1, "age"), (ve.column("id") > 1, "id")])
    )


def test_case_when_rejects_an_empty_generator() -> None:
    with pytest.raises(ValueError):
        _ = ve.case_when(pair for pair in ())


# --------------------------------------------------------------------------------------
# Semantics
# --------------------------------------------------------------------------------------


def test_like_and_ilike(people: vx.VortexFile) -> None:
    assert names(people, ve.like(ve.column("name"), "A%")) == ["Alice"]
    assert names(people, ve.ilike(ve.column("name"), "a%")) == ["Alice", "alfred"]
    assert names(people, ve.not_like(ve.column("name"), "A%")) == ["Bob", "alfred", "Charlie"]
    assert names(people, ve.not_ilike(ve.column("name"), "a%")) == ["Bob", "Charlie"]


def test_between(people: vx.VortexFile) -> None:
    assert names(people, ve.between(ve.column("age"), 25, 30)) == ["Alice", "Bob"]
    assert names(people, ve.between(ve.column("age"), 25, 30, lower_strict=True)) == ["Alice"]
    assert names(people, ve.between(ve.column("age"), 25, 30, upper_strict=True)) == ["Bob"]


def test_or_and_is_null(people: vx.VortexFile) -> None:
    assert names(people, ve.is_null(ve.column("age"))) == ["alfred"]
    assert names(people, ve.or_(ve.eq(ve.column("age"), 25), ve.eq(ve.column("age"), 57))) == ["Bob", "Charlie"]


def test_arithmetic_and_list_functions(people: vx.VortexFile) -> None:
    assert column_values(people, ve.add(ve.column("age"), 1)) == [31, 26, None, 58]
    assert column_values(people, ve.list_length(ve.column("scores"))) == [3, 1, 0, 2]
    assert column_values(people, ve.list_sum(ve.column("scores"))) == [6, 4, None, 11]
    assert column_values(people, ve.list_contains(ve.column("scores"), 5)) == [False, False, False, True]
    assert column_values(people, ve.byte_length(ve.column("name"))) == [5, 3, 6, 7]
    assert column_values(people, ve.fill_null(ve.column("age"), 0)) == [30, 25, 0, 57]
    assert column_values(people, ve.get_item("city", ve.column("nested"))) == ["Paris", "Berlin", "Paris", "Lima"]


@pytest.mark.parametrize(
    "values,default,sql",
    [
        ([30, 57], [True, False, None, True], [True, False, None, True]),
        ([30, None], [True, False, None, False], [True, None, None, None]),
        ([None, 30], [True, False, None, False], [True, None, None, None]),
        ([None], [False, False, None, False], [None, None, None, None]),
        ([], [False, False, False, False], [False, False, None, False]),
        (None, [None, None, None, None], [None, None, None, None]),
    ],
)
def test_list_membership_null_semantics(
    people: vx.VortexFile,
    values: list[int | None] | None,
    default: list[bool | None],
    sql: list[bool | None],
):
    members = ve.literal(vx.list_(vx.int_(64, nullable=True), nullable=True), values)
    age = ve.column("age")
    assert column_values(people, ve.list_contains(members, age)) == default
    assert column_values(people, ve.list_contains(members, age, sql_null_semantics=True)) == sql
    expr = ve.in_list(age, members)
    assert column_values(people, expr) == sql
    assert column_values(people, ve.deserialize(expr.serialize())) == sql
    assert column_values(people, ~expr) == [None if value is None else not value for value in sql]


@pytest.mark.parametrize("members", [[30, None], [None, 30]])
def test_in_list_python_list_filter(people: vx.VortexFile, members: list[int | None]):
    expr = ve.in_list(ve.column("age"), members)
    assert names(people, expr) == ["Alice"]
    assert names(people, ~expr) == []
    assert names(people, ~ve.in_list(ve.column("age"), [30])) == ["Bob", "Charlie"]


def test_in_list_large_set_and_strings(people: vx.VortexFile):
    assert names(people, ve.in_list(ve.column("age"), list(range(1000)))) == ["Alice", "Bob", "Charlie"]
    assert names(people, ve.in_list(ve.column("name"), ["Alice", "Charlie"])) == ["Alice", "Charlie"]


@pytest.mark.parametrize("else_value", ["junior", None])
def test_case_when_semantics(people: vx.VortexFile, else_value: str | None) -> None:
    expr = ve.case_when([(ve.gt(ve.column("age"), 40), "senior"), (ve.gt(ve.column("age"), 26), "mid")], else_value)
    for restored in (expr, ve.deserialize(expr.serialize()), cast(Expr, pickle.loads(pickle.dumps(expr)))):
        assert column_values(people, restored) == ["mid", else_value, else_value, "senior"]


def test_select_exclude(people: vx.VortexFile) -> None:
    table = people.scan(ve.select_exclude(["scores", "nested"])).read_all().to_arrow_table()
    assert table.column_names == ["name", "age"]
    assert table.to_pylist() == [
        {"name": "Alice", "age": 30},
        {"name": "Bob", "age": 25},
        {"name": "alfred", "age": None},
        {"name": "Charlie", "age": 57},
    ]


# --------------------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------------------


def test_invert_operator(people: vx.VortexFile) -> None:
    assert names(people, ~ve.is_null(ve.column("age"))) == ["Alice", "Bob", "Charlie"]


def test_reflected_operators(people: vx.VortexFile) -> None:
    # `5 < expr` falls back to `expr.__gt__(5)`; `1 + expr` needs `__radd__`.
    assert names(people, 26 < ve.column("age")) == ["Alice", "Charlie"]
    assert column_values(people, 1 + ve.column("age")) == [31, 26, None, 58]
    assert column_values(people, 100 - ve.column("age")) == [70, 75, None, 43]
    assert column_values(people, 2 * ve.column("age")) == [60, 50, None, 114]


def test_bool_literals_are_boolean(people: vx.VortexFile) -> None:
    # A Python bool is a subclass of int, so it must be checked before the int coercion.
    assert names(people, ve.is_not_null(ve.column("age")) & True) == ["Alice", "Bob", "Charlie"]


# --------------------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------------------


def test_pickle_round_trip_preserves_filter(people: vx.VortexFile) -> None:
    expr = (ve.column("age") > 26) & ve.ilike(ve.column("name"), "a%")
    restored = cast(Expr, pickle.loads(pickle.dumps(expr)))
    assert names(people, restored) == names(people, expr) == ["Alice"]


def test_deserialize_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        _ = ve.deserialize(b"\xff\xff\xff\xff\xff\xff")


def test_serialize_is_stable() -> None:
    expr = ve.column("age") > 21
    assert expr.serialize() == expr.serialize()


@pytest.mark.parametrize("value", [1_705_320_000_000_000_123, None])
@pytest.mark.parametrize(("target", "offset_seconds"), [("America/New_York", 18_000), ("+05:30", -19_800)])
def test_replace_time_zone_constant(value, target, offset_seconds):
    timestamp = vx.array(pa.array([value], type=pa.timestamp("ns")))
    expression = ve.replace_time_zone(ve.literal(timestamp.dtype, timestamp.scalar_at(0)), target)
    expected_value = None if value is None else value + offset_seconds * 1_000_000_000
    expected = pa.array([expected_value] * 3, type=pa.timestamp("ns", tz=target))
    actual = vx.array(pa.array([0, 1, 2])).apply(expression).to_arrow_array()
    assert actual.equals(expected)


@pytest.mark.parametrize(
    ("source", "target", "offset_seconds"),
    [
        ("+01:00", None, 3_600),
        ("-05:30", None, -19_800),
        (None, "+05:30", -19_800),
        ("+01:00", "-05:30", 23_400),
        ("+01:00", "America/New_York", 21_600),
        ("America/New_York", "+01:00", -21_600),
        ("+00:00", None, 0),
    ],
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_replace_time_zone_fixed_offsets(source, target, offset_seconds, unit):
    scale = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[unit]
    values = [0, scale // 2, -scale - scale // 2, None]
    array = vx.array(pa.array(values, type=pa.timestamp(unit, tz=source)))
    actual = array.apply(ve.replace_time_zone(ve.root(), target)).to_arrow_array()
    expected = pa.array(
        [None if value is None else value + offset_seconds * scale for value in values],
        type=pa.timestamp(unit, tz=target),
    )
    assert actual.equals(expected)
