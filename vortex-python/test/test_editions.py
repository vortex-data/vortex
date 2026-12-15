# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import io

import pyarrow as pa
import pytest

import vortex as vx

# Readers before the `vortex.zoned` layout, for example Vortex 0.73, can read this edition.
OLD_READER_EDITION = "core2025.10.0"
UNSTABLE_EDITION = "unstable"


def table() -> pa.Table:
    n = 50_000
    return pa.table(
        {
            "int": pa.array(range(n), type=pa.int32()),
            "bigint": pa.array([None if i % 5 == 0 else i * 1_000_003 for i in range(n)], type=pa.int64()),
            "bool": pa.array([None if i % 11 == 0 else i % 2 == 0 for i in range(n)]),
            "double": pa.array([None if i % 13 == 0 else i * 0.5 for i in range(n)]),
            "string": pa.array([None if i % 7 == 0 else f"row-{i:06}" for i in range(n)]),
            "list": pa.array([[f"item-{i}", None] for i in range(n)], type=pa.list_(pa.string())),
            "nested": pa.array([{"a": i, "b": f"n{i}"} for i in range(n)]),
        }
    )


def layout_ids(path: str) -> set[bytes]:
    with open(path, "rb") as f:
        data = f.read()
    return {name for name in (b"vortex.stats", b"vortex.zoned") if name in data}


@pytest.mark.parametrize("compact", [False, True])
def test_write_options_with_edition_writes_legacy_zone_maps(tmp_path, compact):
    path = str(tmp_path / "old.vortex")
    options = vx.io.VortexWriteOptions.compact() if compact else vx.io.VortexWriteOptions.default()

    options.with_edition(OLD_READER_EDITION).write(table(), path)

    assert layout_ids(path) == {b"vortex.stats"}
    assert vx.open(path).scan().read_all().to_arrow_table().to_pylist() == table().to_pylist()


def test_write_with_edition_writes_legacy_zone_maps(tmp_path):
    path = str(tmp_path / "old.vortex")

    vx.io.write(table(), path, edition=OLD_READER_EDITION)

    assert layout_ids(path) == {b"vortex.stats"}
    assert vx.open(path).scan().read_all().to_arrow_table().to_pylist() == table().to_pylist()


@pytest.mark.parametrize("use_options", [False, True])
def test_write_combines_editions(tmp_path, use_options):
    path = str(tmp_path / "mixed.vortex")
    source = pa.table({"id": range(50_000), "elapsed": pa.array(range(50_000), type=pa.duration("us"))})
    editions = [OLD_READER_EDITION, UNSTABLE_EDITION]

    if use_options:
        vx.io.VortexWriteOptions.compact().with_edition(editions).write(source, path)
    else:
        vx.io.write(source, path, edition=editions)

    # The legacy layout requires the older core selection and duration requires unstable.
    assert layout_ids(path) == {b"vortex.stats"}
    assert vx.open(path).to_arrow().read_all().equals(source)
    with pytest.raises(RuntimeError, match="vortex.duration not permitted"):
        vx.io.write(source, path)


def test_write_to_combines_editions():
    source = pa.table({"elapsed": pa.array([1, None], type=pa.duration("us"))})
    editions = (UNSTABLE_EDITION, "preview")
    with io.BytesIO() as output:
        vx.io.write_to(source, output, edition=editions)
        assert vx.open_readable(output).to_arrow().read_all().equals(source)

    options = vx.io.VortexWriteOptions.default().with_edition(editions[0])
    with io.BytesIO() as output:
        options.with_edition(editions[1]).write_to(source, output)
        assert vx.open_readable(output).to_arrow().read_all().equals(source)


def test_write_without_edition_uses_zoned_layout(tmp_path):
    path = str(tmp_path / "new.vortex")

    vx.io.write(table(), path)

    assert b"vortex.zoned" in layout_ids(path)


@pytest.mark.parametrize("existing", [False, True])
def test_rejected_edition_write_leaves_target_untouched(tmp_path, existing):
    path = tmp_path / "out.vortex"
    if existing:
        path.write_bytes(b"keep me")
    # The default edition does not include `vortex.duration`.
    durations = pa.table({"d": pa.array([1, 2, 3], type=pa.duration("us"))})

    with pytest.raises(RuntimeError, match="vortex.duration not permitted"):
        vx.io.write(durations, str(path))

    if existing:
        assert path.read_bytes() == b"keep me"
    else:
        assert not path.exists()


def test_preview_keeps_default_core_formats(tmp_path):
    path = str(tmp_path / "preview.vortex")

    vx.io.write(table(), path, edition="preview")

    assert b"vortex.zoned" in layout_ids(path)


@pytest.mark.parametrize("edition", ["core1999.01.0", [UNSTABLE_EDITION, "core1999.01.0"]])
def test_unknown_edition_is_rejected(edition):
    with pytest.raises(ValueError, match=r"Unknown Vortex edition: core1999\.01\.0"):
        vx.io.VortexWriteOptions.default().with_edition(edition)
