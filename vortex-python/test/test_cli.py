# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import sys
from importlib.metadata import distribution

import pytest


@pytest.mark.parametrize("command", ["vortex-data", "vx"])
def test_cli_help(command: str, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]):
    entry_point = distribution("vortex-data").entry_points.select(group="console_scripts")[command]
    monkeypatch.setattr(sys, "argv", [command, "--help"])

    entry_point.load()()

    captured = capfd.readouterr()
    assert f"Usage: {command} " in captured.out
    assert captured.err == ""
