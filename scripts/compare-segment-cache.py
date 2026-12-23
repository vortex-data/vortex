# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Compares two builds' SQL times with and without an in-memory segment cache, as Markdown."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def geomean(values: list[float]) -> float:
    return math.exp(sum(map(math.log, values)) / len(values)) if values else float("nan")


def load(path: Path) -> dict[tuple[str, int], float]:
    """Hot time per (target, query): the median of the runs after the first."""
    out = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        runs = record.get("all_runtimes_ns")
        if "query_idx" in record and runs and len(runs) > 1:
            out[f"{record['engine']}:{record['format']}", record["query_idx"]] = median(runs[1:]) / 1e6
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--codec", required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()

    rows, outliers, notes = [], [], []
    totals = defaultdict(list)
    hot_misses = hits = queries_missing = processes = 0
    suites = sorted(p for p in args.results.iterdir() if p.is_dir())
    for suite in suites:
        name = (suite / "name").read_text().strip() if (suite / "name").exists() else suite.name
        runs = {p.stem: load(p) for p in suite.glob("*.jsonl")}
        need = ["base-cached-1", "head-cached-1", "head-cached-2", "base-cached-2", "base-file-1", "head-file-1"]
        if missing := [n for n in need if not runs.get(n)]:
            notes.append(f"{name}: no results for {', '.join(missing)}")
            continue
        for stats in suite.glob("*cached*.stats"):
            for line in stats.read_text().splitlines():
                hit, _, hot = map(int, line.split("\t")[-3:])
                hits += hit
                hot_misses += hot
                processes += 1
                queries_missing += hot > 0
        keys = set.intersection(*(set(runs[n]) for n in need))
        dropped = len(set.union(*(set(runs[n]) for n in need))) - len(keys)
        if dropped:
            notes.append(f"{name}: {dropped} queries are missing from some runs and are left out")
        for target in sorted({t for t, _ in keys}):
            queries = sorted(q for t, q in keys if t == target)
            cached, noise, uncached, gain = [], [], [], []
            for query in queries:
                b1, h1, h2, b2, bf, hf = (runs[n][target, query] for n in need)
                base = math.sqrt(b1 * b2)
                ratio = math.sqrt(h1 * h2) / base
                cached.append(ratio)
                noise.append(b2 / b1)
                uncached.append(hf / bf)
                gain.append(base / bf)
                sides = (max(h1, h2) < min(b1, b2) * 0.95, min(h1, h2) > max(b1, b2) * 1.05)
                if any(sides):
                    outliers.append((ratio, name, target, query, base, base * ratio))
            for key, values in zip(("cached", "noise", "uncached", "gain"), (cached, noise, uncached, gain)):
                totals[key] += values
            rows.append(
                f"| {name} | `{target}` | {len(queries)} | **{geomean(cached):.3f}** | {geomean(noise):.3f} "
                f"| {geomean(uncached):.3f} | {geomean(gain):.2f} |"
            )

    print(f"# SQL with every segment cached in memory: {args.codec}\n")
    if len(suites) < args.expected:
        print(f"⚠️ {args.expected - len(suites)} of {args.expected} suites did not report.\n")
    for note in notes:
        print(f"⚠️ {note}\n")
    if not rows:
        print("No complete results.")
        return
    print(
        f"Hot runs, new ÷ old: below 1 means **{args.codec}** is faster. Both builds read the same files on the "
        "same machine, and differ only in the codec version.\n"
    )
    print("| Suite | Target | N | Cached new ÷ old | Noise old ÷ old | Uncached new ÷ old | Old cached ÷ uncached |")
    print("|---|---|--:|--:|--:|--:|--:|")
    print("\n".join(rows))
    total = " | ".join(
        (
            f"**{geomean(totals['cached']):.3f}**",
            f"{geomean(totals['noise']):.3f}",
            f"{geomean(totals['uncached']):.3f}",
            f"{geomean(totals['gain']):.2f}",
        )
    )
    print(f"| **All queries** | | {len(totals['cached'])} | {total} |")
    print(
        f"\n**Cache check:** {queries_missing} of {processes} query runs read any segment from a file after the "
        f"first iteration ({hot_misses:,} hot misses, {hits:,} hits)."
    )
    print(
        "\nUncached hot runs read files through the OS page cache. Cached runs alternate old, new, new, old; the "
        "noise column compares the two old runs."
    )
    outliers.sort(key=lambda o: abs(math.log(o[0])), reverse=True)
    print(
        f"\n<details><summary>{len(outliers)} queries where both new runs differ from both old runs by over 5%</summary>\n"
    )
    print("| Suite | Target | Query | Old ms | New ms | New ÷ old |\n|---|---|--:|--:|--:|--:|")
    for ratio, name, target, query, old, new in outliers[:60]:
        print(f"| {name} | `{target}` | {query} | {old:.2f} | {new:.2f} | {ratio:.2f} |")
    print("\n</details>")


if __name__ == "__main__":
    main()
