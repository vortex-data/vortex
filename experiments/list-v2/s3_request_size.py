#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Measures, on real S3, what a ranged GET costs by size and how long a fixed read takes when
it is cut into requests of different sizes.

    s3_request_size.py <https url of a large public object> <out.tsv> [--reps N]

Anonymous HTTPS GETs on kept-alive connections, one a worker process (threads share the GIL
and cap the client near 600 MB/s), each warmed by a 1 KiB GET just before it is timed. Every
request reads a range no other request reads. Two experiments:

  grid   requests of 1, 4 and 16 MiB at 1, 16, 64 and 192 at a time.
  split  352 MiB read at once as requests of 1, 2, 4, 8 or 16 MiB (at most 192 in flight), and
         as two rounds of 2 MiB requests, the second sent when the first has arrived ("2x2").

Rows: experiment, piece bytes, in flight, rep, ordinal, headers ms, transfer ms, total ms. A
split also writes one row with ordinal -1: slowest request in the transfer column, wall time
in the total column.
"""
import argparse
import http.client
import multiprocessing
import random
import time
import urllib.parse

MIB = 1 << 20
WORKERS = 192


def work(url, pipe):
    connect = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = connect(url.netloc, timeout=120)
    buf = memoryview(bytearray(MIB))

    def get(start, nbytes):
        t0 = time.monotonic()
        conn.request("GET", url.path, headers={"Range": f"bytes={start}-{start + nbytes - 1}"})
        resp = conn.getresponse()
        t1 = time.monotonic()
        left = nbytes
        while left:
            n = resp.readinto(buf[: min(left, MIB)])
            if not n:
                raise IOError("short read")
            left -= n
        return t0, t1, time.monotonic()

    while True:
        ranges = pipe.recv()
        if ranges is None:
            return
        for attempt in range(3):
            try:
                get(0, 1024)
                break
            except (http.client.HTTPException, OSError):
                conn.close()
        pipe.send("ready")
        go = pipe.recv()
        time.sleep(max(0.0, go - time.monotonic()))
        pipe.send([get(start, nbytes) for start, nbytes in ranges])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--object-bytes", type=int, default=160 << 30)
    args = parser.parse_args()
    url = urllib.parse.urlparse(args.url)
    rng = random.Random(20261215)
    cursor = [rng.randrange(0, 16) * (1 << 30)]

    def fresh(nbytes):
        start = cursor[0]
        cursor[0] += nbytes + MIB
        if cursor[0] > args.object_bytes:
            cursor[0], start = nbytes + MIB, 0
        return start

    pipes = []
    for _ in range(WORKERS):
        ours, theirs = multiprocessing.Pipe()
        multiprocessing.Process(target=work, args=(url, theirs), daemon=True).start()
        pipes.append(ours)

    def burst(ranges, concurrency):
        """Runs the requests on `concurrency` warmed connections; returns timings and wall ms."""
        n = min(concurrency, len(ranges), WORKERS)
        use = pipes[:n]
        for i, pipe in enumerate(use):
            pipe.send(ranges[i::n])
        for pipe in use:
            assert pipe.recv() == "ready"
        go = time.monotonic() + 0.05
        for pipe in use:
            pipe.send(go)
        results = [r for pipe in use for r in pipe.recv()]
        return [((b - a) * 1e3, (c - b) * 1e3, (c - a) * 1e3) for a, b, c in results], (
            max(c for _, _, c in results) - go
        ) * 1e3

    out = open(args.out, "w")
    cells = [(size * MIB, c) for size in (1, 4, 16) for c in (1, 16, 64, 192)]
    splits = [1, 2, 4, 8, 16, "2x2"]
    for rep in range(args.reps):
        rng.shuffle(splits)
        for piece in splits:
            base = fresh(352 * MIB)
            if piece == "2x2":
                first = [(base + i * 2 * MIB, 2 * MIB) for i in range(88)]
                second = [(base + (88 + i) * 2 * MIB, 2 * MIB) for i in range(88)]
                r1, w1 = burst(first, WORKERS)
                r2, w2 = burst(second, WORKERS)
                results, wall, inflight, nbytes = r1 + r2, w1 + w2, 88, 0
            else:
                ranges = [(base + i * piece * MIB, piece * MIB) for i in range(352 // piece)]
                results, wall = burst(ranges, WORKERS)
                inflight, nbytes = min(WORKERS, len(ranges)), piece * MIB
            for i, (h, t, total) in enumerate(results):
                out.write(f"split\t{nbytes}\t{inflight}\t{rep}\t{i}\t{h:.2f}\t{t:.2f}\t{total:.2f}\n")
            slowest = max(r[2] for r in results)
            out.write(f"split\t{nbytes}\t{inflight}\t{rep}\t-1\t0\t{slowest:.2f}\t{wall:.2f}\n")
        if rep < 2:
            rng.shuffle(cells)
            for size, c in cells:
                results, _ = burst([(fresh(size), size) for _ in range(max(c, 8))], c)
                for i, (h, t, total) in enumerate(results):
                    out.write(f"grid\t{size}\t{c}\t{rep}\t{i}\t{h:.2f}\t{t:.2f}\t{total:.2f}\n")
        out.flush()
        print("rep", rep, "done", flush=True)
    for pipe in pipes:
        pipe.send(None)


if __name__ == "__main__":
    main()
