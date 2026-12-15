#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""The split experiment of s3_request_size.py on ranges S3 has already served: the same bytes
read `--reps` times in each cut, so every repetition after the first is warm.

    s3_request_size_warm.py <url of a large object> <out.tsv> [--total-mib 352] [--base-mib N]

The url may be real S3 (https) or the simulator (http://127.0.0.1:<port>/<bucket>/<key>).
Rows: piece MiB (or 2x2: two rounds of 2 MiB, the second sent when the first has arrived),
rep, wall ms, headers p50 and p90, transfer p50 and p90, slowest request ms.
"""
import argparse
import multiprocessing
import os
import random
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3_request_size as probe  # noqa: E402

MIB = 1 << 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("--total-mib", type=int, default=352)
    parser.add_argument("--base-mib", type=int, default=77 << 10)
    parser.add_argument("--reps", type=int, default=6)
    args = parser.parse_args()
    multiprocessing.set_start_method("fork")
    url = urllib.parse.urlparse(args.url)
    out = open(args.out, "w")
    pipes = []
    for _ in range(probe.WORKERS):
        ours, theirs = multiprocessing.Pipe()
        multiprocessing.Process(target=probe.work, args=(url, theirs), daemon=True).start()
        pipes.append(ours)

    def burst(ranges):
        n = min(len(ranges), probe.WORKERS)
        use = pipes[:n]
        for i, pipe in enumerate(use):
            pipe.send(ranges[i::n])
        for pipe in use:
            assert pipe.recv() == "ready"
        go = time.monotonic() + 0.05
        for pipe in use:
            pipe.send(go)
        res = [r for pipe in use for r in pipe.recv()]
        return [((b - a) * 1e3, (c - b) * 1e3, (c - a) * 1e3) for a, b, c in res], (
            max(c for _, _, c in res) - go
        ) * 1e3

    base, total = args.base_mib * MIB, args.total_mib
    variants = [v for v in (1, 2, 4, 8, 16, 32, 64) if v <= 16 or total <= 64] + ["2x2"]
    rng = random.Random(7)
    half = total // 4
    for rep in range(args.reps):
        rng.shuffle(variants)
        for v in variants:
            if v == "2x2":
                r1, w1 = burst([(base + i * 2 * MIB, 2 * MIB) for i in range(half)])
                r2, w2 = burst([(base + (half + i) * 2 * MIB, 2 * MIB) for i in range(half)])
                res, wall = r1 + r2, w1 + w2
            else:
                res, wall = burst([(base + i * v * MIB, v * MIB) for i in range(total // v)])
            h, t, tot = (sorted(x[k] for x in res) for k in range(3))
            n = len(res)
            out.write(f"{v}\t{rep}\t{wall:.1f}\t{h[n // 2]:.1f}\t{h[9 * n // 10]:.1f}\t"
                      f"{t[n // 2]:.1f}\t{t[9 * n // 10]:.1f}\t{tot[-1]:.1f}\n")
            out.flush()
    for pipe in pipes:
        pipe.send(None)


if __name__ == "__main__":
    main()
