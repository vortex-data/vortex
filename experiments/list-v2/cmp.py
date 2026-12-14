#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Compare datafusion-bench gh-json outputs: cmp.py base.jsonl cand.jsonl [cand2.jsonl ...].

Prints the median per query in ms and each candidate's ratio to the base, with the geomean.
"""
import json
import math
import sys


def load(path):
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out[d["name"].split("/")[0]] = d["value"] / 1e6
    return out


runs = [load(p) for p in sys.argv[1:]]
base = runs[0]
print("query".ljust(22) + "".join(p.split("/")[-1][:24].rjust(26) for p in sys.argv[1:]))
logs = [[] for _ in runs[1:]]
for q in sorted(base):
    row = q.ljust(22) + f"{base[q]:26.2f}"
    for i, r in enumerate(runs[1:]):
        if q in r:
            ratio = r[q] / base[q]
            logs[i].append(math.log(ratio))
            row += f"{r[q]:17.2f} ({ratio:5.2f}x)"
        else:
            row += "-".rjust(26)
    print(row)
if logs:
    print("geomean".ljust(48) + "".join(f"{math.exp(sum(l) / len(l)):18.3f}x".ljust(26) if l else "" for l in logs))
