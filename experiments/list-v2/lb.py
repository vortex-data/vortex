#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Summarize listbench runs: lb.py base.jsonl cand.jsonl [cand2.jsonl ...].

Prints one grid per candidate of its ratio to the base, tables across and query shapes down,
with the base's medians in ms first.
"""
import json
import math
import sys

TABLES = ["short", "fixed_long", "vectors", "heavy_tail", "structs", "strings", "sparse", "deep", "events"]


def load(path):
    out = {}
    for line in open(path):
        d = json.loads(line)
        q = int(d["name"].split("/")[0].split("_q")[1])
        out[q] = d["value"] / 1e6
    return out


def grid(title, cell):
    print(f"\n{title}")
    print("shape".ljust(7) + "".join(t[:10].rjust(11) for t in TABLES))
    for shape in sorted({q % 100 for q in base}):
        print(str(shape).ljust(7) + "".join(cell(100 * i + shape).rjust(11) for i in range(len(TABLES))))


base = load(sys.argv[1])
grid(f"base ms: {sys.argv[1]}", lambda q: f"{base[q]:.1f}" if q in base else "")
for path in sys.argv[2:]:
    cand = load(path)
    grid(f"ratio to base: {path}", lambda q: f"{cand[q] / base[q]:.2f}x" if q in base and q in cand else "")
    logs = [math.log(cand[q] / base[q]) for q in base if q in cand]
    print(f"geomean {math.exp(sum(logs) / len(logs)):.3f}x over {len(logs)} queries")
