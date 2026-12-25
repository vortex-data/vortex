# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Compares binned versions' encode and decode speed through Vortex, as Markdown."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

VERSIONS = ("base", "nofix", "head")


def geomean(values: list[float]) -> float:
    return math.exp(sum(map(math.log, values)) / len(values)) if values else math.nan


def table(title: str, unit: str, data: dict[str, dict[str, list[float]]], higher: bool) -> None:
    print(f"**{title}**, {unit}\n")
    print("| Input | unstable.3 | unstable.4 without fix | unstable.4 | vs unstable.3 | vs without fix |")
    print("|---|--:|--:|--:|--:|--:|")
    gains = defaultdict(list)
    for name, runs in data.items():
        if any(not runs[v] for v in VERSIONS):
            print(f"| {name} | missing runs | | | | |")
            continue
        mid = {v: median(runs[v]) for v in VERSIONS}
        row = []
        for old in ("base", "nofix"):
            gain = mid["head"] / mid[old] if higher else mid[old] / mid["head"]
            gains[old].append(gain)
            pairs = list(zip(runs["head"], runs[old]))
            agree = sum((h > o) == ((gain > 1) == higher) for h, o in pairs)
            mark = "" if abs(gain - 1) < 0.02 or agree < len(pairs) - 1 else ("🟢 " if gain > 1 else "🔴 ")
            row.append(f"{mark}{gain - 1:+.1%}")
        print(f"| {name} | " + " | ".join(f"{mid[v]:.1f}" for v in VERSIONS) + f" | {row[0]} | {row[1]} |")
    print(f"| **Geomean** | | | | {geomean(gains['base']) - 1:+.1%} | {geomean(gains['nofix']) - 1:+.1%} |\n")


def main() -> None:
    root = Path(sys.argv[1])
    print("# binned encode and decode through Vortex\n")
    print("Positive changes are faster. Colour needs 2%, in the same direction in all but one pair of runs.")
    for arch in ("x86-64", "x86-64-v3", "arm64"):
        folder = root / arch
        print(f"\n## {arch}\n")
        if not list(folder.glob("*.tsv")):
            print("No results.")
            continue
        columns = {"encode": defaultdict(lambda: defaultdict(list)), "decode": defaultdict(lambda: defaultdict(list))}
        files = {"encode": defaultdict(lambda: defaultdict(list)), "decode": defaultdict(lambda: defaultdict(list))}
        sizes = defaultdict(set)
        for version in VERSIONS:
            for path in sorted(folder.glob(f"{version}-*.tsv")):
                for line in path.read_text().splitlines():
                    name, size, encode, decode = line.split("\t")
                    sizes[name].add(size)
                    columns["encode"][name][version].append(float(encode))
                    columns["decode"][name][version].append(float(decode))
            for path in sorted(folder.glob(f"{version}-*.jsonl")):
                for line in path.read_text().splitlines():
                    record = json.loads(line)
                    if record.get("op") in files and "vortex" in record.get("format", ""):
                        files[record["op"]][record["dataset"]][version].append(record["value_ns"] / 1e6)
        table("Encode one `vortex.binned` column", "million values/s", columns["encode"], True)
        table("Compress whole datasets that use binned", "ms on one thread", files["encode"], False)
        print("<details><summary>Decode</summary>\n")
        table("Decode one `vortex.binned` column", "million values/s", columns["decode"], True)
        table("Decompress whole datasets", "ms on one thread", files["decode"], False)
        print("</details>\n")
        changed = [name for name, seen in sizes.items() if len(seen) > 1]
        print(f"Column sizes differ between versions for: {', '.join(changed)}." if changed else "Column sizes match.")


if __name__ == "__main__":
    main()
