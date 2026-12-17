# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Check the Linux CUDA cdylib against the base and CUDA C headers."""

import argparse
import re
import subprocess
from pathlib import Path


def declared_symbols() -> set[str]:
    crate = Path(__file__).resolve().parents[1]
    headers = ["vortex.h", "vortex_host_read_borrow.h", "vortex_cuda.h", "vortex_cuda_host_read.h"]
    source = "".join(f'#include "{name}"\n' for name in headers)
    declarations = subprocess.check_output(
        ["cc", "-E", "-P", "-x", "c", "-I", crate / "cinclude", "-I", crate.parents[1] / "vortex-ffi/cinclude", "-"],
        input=source,
        text=True,
    )
    # Preprocessing removes examples and function-like macros. Header-only functions have bodies.
    return set(re.findall(r"\b(vx_\w+)\s*\([^;{}]*\)\s*;", declarations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="path to the built libvortex_cuda_ffi.so")
    library = parser.parse_args().library
    table = subprocess.check_output(["nm", "-D", "--defined-only", "--extern-only", "-P", library], text=True)
    exported = {line.split()[0].split("@")[0] for line in table.splitlines()}
    unexpected = sorted(symbol for symbol in exported if not symbol.startswith("vx_"))
    missing = sorted(declared_symbols() - exported)
    if unexpected or missing:
        raise SystemExit(f"Unexpected exported symbols: {unexpected}\nMissing C API symbols: {missing}")


if __name__ == "__main__":
    main()
