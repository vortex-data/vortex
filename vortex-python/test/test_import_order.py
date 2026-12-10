# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Regression test for https://github.com/vortex-data/vortex/issues/7760.

Importing vortex after pyarrow.dataset must not corrupt pyarrow's runtime.
This test runs in a subprocess because import-order bugs and allocator
conflicts only manifest in a fresh process with specific load ordering.
"""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.parametrize(
    "script",
    [
        # Issue #7760: pyarrow.dataset before vortex
        "import pyarrow.dataset; import vortex; import pyarrow as pa; pa.array([1])",
        # Reverse order should also be fine
        "import vortex; import pyarrow.dataset; import pyarrow as pa; pa.array([1])",
    ],
    ids=["pyarrow_first", "vortex_first"],
)
def test_import_order_no_crash(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"Process crashed (exit code {result.returncode}).\n"
        f"stdout: {result.stdout.decode()}\n"
        f"stderr: {result.stderr.decode()}"
    )


def test_arrow_filter_uses_private_decoder(tmp_path: Path) -> None:
    script = dedent("""\
        import sys

        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.substrait
        from substrait import proto

        # PyArrow itself imports substrait. Only disable the parser Vortex used to use.
        proto.ExtendedExpression = None
        import vortex as vx

        path = sys.argv[1]
        table = pa.table({"id": [1, 2, 3, 4], "value": [None, "yes", "no", "yes"]})
        vx.io.write(vx.array(table), path)
        dataset = vx.open(path).to_dataset()
        selected = dataset.to_table(filter=(pc.field("id") > 1) & (pc.field("value") == "yes"))
        assert selected.column("id").to_pylist() == [2, 4]
    """)
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "rows.vortex")], check=True, timeout=30)
