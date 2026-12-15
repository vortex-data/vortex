#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""The split experiment of s3_request_size.py on ranges S3 has already served: the same 352 MiB
read six times in each cut, so every repetition after the first is warm.

    s3_request_size_warm.py <https url of a large public object> <out.tsv>

Rows: piece MiB (or 2x2), rep, wall ms, headers p50 and p90, transfer p50 and p90, slowest ms.
The 64 MiB run in the log is this script with 64 in place of 352 and rounds of 16 requests.
"""
import sys, time, multiprocessing, urllib.parse, statistics, random
sys.path.insert(0, __import__('os').path.dirname(__file__))
import s3_request_size as m
MIB = 1 << 20
def main():
    multiprocessing.set_start_method("fork")
    url = urllib.parse.urlparse(sys.argv[1]); out = open(sys.argv[2], "w")
    pipes = []
    for _ in range(192):
        a, b = multiprocessing.Pipe(); multiprocessing.Process(target=m.work, args=(url, b), daemon=True).start(); pipes.append(a)
    def burst(ranges):
        n = min(len(ranges), 192); use = pipes[:n]
        for i, p in enumerate(use): p.send(ranges[i::n])
        for p in use: assert p.recv() == "ready"
        go = time.monotonic() + 0.05
        for p in use: p.send(go)
        res = [r for p in use for r in p.recv()]
        return [((b - a) * 1e3, (c - b) * 1e3, (c - a) * 1e3) for a, b, c in res], (max(c for _, _, c in res) - go) * 1e3
    base = 77 * (1 << 30)
    variants = [1, 2, 4, 8, 16, "2x2"]; rng = random.Random(7)
    for rep in range(6):
        rng.shuffle(variants)
        for v in variants:
            if v == "2x2":
                r1, w1 = burst([(base + i * 2 * MIB, 2 * MIB) for i in range(88)])
                r2, w2 = burst([(base + (88 + i) * 2 * MIB, 2 * MIB) for i in range(88)])
                res, wall = r1 + r2, w1 + w2
            else:
                res, wall = burst([(base + i * v * MIB, v * MIB) for i in range(352 // v)])
            h = sorted(x[0] for x in res); t = sorted(x[1] for x in res); tot = sorted(x[2] for x in res)
            out.write(f"{v}\t{rep}\t{wall:.1f}\t{h[len(h)//2]:.1f}\t{h[9*len(h)//10]:.1f}\t{t[len(t)//2]:.1f}\t{t[9*len(t)//10]:.1f}\t{tot[-1]:.1f}\n"); out.flush()
    for p in pipes: p.send(None)
if __name__ == "__main__": main()
