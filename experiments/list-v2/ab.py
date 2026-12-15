#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Compare gh-json results whose runs are noisy, as they are on the simulated S3.

    ab.py [--shapes] name=file[,file...] name=file[,file...] ...

Each name is one configuration; its files are repeated runs, whose iterations are pooled. The
first configuration is the base. Prints each query's minimum and median in ms and each
configuration's ratio to the base for both, then the geomean. With --shapes, listbench queries
are grouped by their shape (the query number modulo 100) and only the group geomeans print.
"""
import json
import math
import statistics
import sys

SHAPES = {0: "everything", 1: "1% range", 2: "one row", 3: "filter 1%", 4: "filter 10%",
          5: "filter 50%", 7: "filter + lengths", 9: "limit 10"}


def load(files):
    out = {}
    for path in files.split(","):
        for line in open(path):
            d = json.loads(line)
            out.setdefault(d["name"].split("/")[0], []).extend(x / 1e6 for x in d["all_runtimes"])
    return out


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


args = [a for a in sys.argv[1:] if not a.startswith("--")]
shapes = "--shapes" in sys.argv
names = [a.split("=", 1)[0] for a in args]
runs = [load(a.split("=", 1)[1]) for a in args]
base = runs[0]
ratios = {}
if not shapes:
    print("query".ljust(20) + "".join(f"{n[:22]:>24}" for n in names) + "   (min / median ms; ratios min, median)")
for q in sorted(base):
    row = q.ljust(20) + f"{min(base[q]):14.1f} /{statistics.median(base[q]):7.1f}"
    for i, r in enumerate(runs[1:]):
        if q not in r:
            row += "-".rjust(24)
            continue
        lo, med = min(r[q]) / min(base[q]), statistics.median(r[q]) / statistics.median(base[q])
        group = int(q.rsplit("q", 1)[-1]) % 100 if shapes else 0
        ratios.setdefault((group, i), []).append((lo, med))
        row += f"{min(r[q]):9.1f} ({lo:4.2f}, {med:4.2f})"
    if not shapes:
        print(row)
for group in sorted({g for g, _ in ratios}):
    label = SHAPES.get(group, str(group)) if shapes else "geomean"
    row = label.ljust(20) + " " * 24
    for i in range(len(runs) - 1):
        rs = ratios.get((group, i), [])
        row += f"{'':9} ({geomean([a for a, _ in rs]):4.2f}, {geomean([b for _, b in rs]):4.2f})"
    print(row)
