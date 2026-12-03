#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Print a nextest filterset that selects every `#[hegel::test]` in the workspace.

The nightly Hegel workflow passes the output to `cargo nextest run -E`, so that each round
reruns only the randomized property tests, not the deterministic tests that share their crates.
With `--packages`, print instead the `-p` arguments for the packages that hold those tests.

A test is matched by its package and function name. A non-Hegel test with the same name in the
same package is selected too, which costs a little time but never skips a Hegel test.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# `#[hegel::test]`, then the first function after it. Further attributes and comments may sit
# between them, and attribute arguments may hold brackets or strings, so match lazily up to `fn`.
HEGEL_TEST = re.compile(r"#\[hegel::test\b.*?\bfn\s+(\w+)\s*[<(]", re.DOTALL)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packages", action="store_true", help="print `-p <package>` arguments")
    args = parser.parse_args()

    metadata = json.loads(
        subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"])
    )
    packages = {Path(p["manifest_path"]).parent: p["name"] for p in metadata["packages"]}

    tests: dict[str, set[str]] = {}
    for root, name in packages.items():
        for path in root.rglob("*.rs"):
            # A file belongs to the closest package directory above it.
            owner = next(p for p in [path.parent, *path.parent.parents] if p in packages)
            if owner != root or "target" in path.relative_to(root).parts:
                continue
            for fn_name in HEGEL_TEST.findall(path.read_text(encoding="utf-8")):
                tests.setdefault(name, set()).add(fn_name)

    if not tests:
        print("no #[hegel::test] functions found", file=sys.stderr)
        return 1

    if args.packages:
        print(" ".join(f"-p {pkg}" for pkg in sorted(tests)))
        return 0

    # The outer parentheses let callers combine the output with other filters, as in `(...) & ...`.
    terms = (f"(package(={pkg}) & test(/(^|::)({'|'.join(sorted(fns))})$/))" for pkg, fns in sorted(tests.items()))
    print(f"({' | '.join(terms)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
