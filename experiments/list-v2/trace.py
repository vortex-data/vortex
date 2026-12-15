#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Summarizes a simulator GET trace (S3_SIMULATE_TRACE) into the rounds of each query run.

A run is a burst of GETs separated from the next by more than --gap ms. Within a run, a round
is a set of GETs that start before the earliest outstanding one finishes.
"""
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("trace")
parser.add_argument("--gap", type=float, default=150.0)
parser.add_argument("--runs", type=int, default=2, help="how many of the last runs to print")
args = parser.parse_args()

gets = []
for line in open(args.trace):
    start, key, lo, hi, cost, active = line.rstrip("\n").split("\t")
    gets.append((int(start) / 1000, int(cost) / 1000, int(hi) - int(lo), int(lo), key))
gets.sort()
runs, current, end = [], [], None
for get in gets:
    if current and get[0] > end + args.gap:
        runs.append(current)
        current = []
    current.append(get)
    end = max(end or 0, get[0] + get[1]) if current[:-1] else get[0] + get[1]
if current:
    runs.append(current)
print(f"{len(gets)} GETs in {len(runs)} runs")
for run in runs[-args.runs:]:
    t0 = run[0][0]
    total = max(g[0] + g[1] for g in run) - t0
    print(f"run: {len(run)} GETs, {sum(g[2] for g in run) / 1e6:.1f} MB, {total:.0f} ms")
    rounds, horizon = [], None
    for get in run:
        if horizon is None or get[0] >= horizon:
            rounds.append([])
            horizon = get[0] + get[1]
        rounds[-1].append(get)
        horizon = min(horizon, get[0] + get[1])
    for r in rounds:
        costs = sorted(g[1] for g in r)
        print(
            f"  +{r[0][0] - t0:6.0f} ms  {len(r):4d} GETs  {sum(g[2] for g in r) / 1e6:7.2f} MB"
            f"  cost p50 {costs[len(costs) // 2]:5.0f} max {costs[-1]:5.0f} ms"
            f"  sizes {min(g[2] for g in r)}..{max(g[2] for g in r)}"
        )
