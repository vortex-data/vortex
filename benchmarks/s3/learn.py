# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Learn size/concurrency-specific joint S3 response phases from real request observations."""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import measure

SIZE_LIMITS = (4096, 65536, 262144, 1048576, 8388608, 2**64 - 1)
INFLIGHT_LIMITS = (1, 4, 16, 64, 2**64 - 1)
STEADY_INFLIGHT_LIMITS = (1, 4, 8, 16, 24, 32, 64, 2**64 - 1)


def limit(value: int, limits: tuple[int, ...]) -> int:
    return next(upper for upper in limits if value <= upper)


def compress(samples: list[tuple[int, ...]], buckets: int) -> list[list[int]]:
    """Keep actual phase tuples, exact integer mass, and every observation in the sparse upper tail."""
    values = sorted(samples, key=lambda sample: (sum(sample[:3]), sample))
    tail = max(1, math.ceil(len(values) * 0.001))
    bulk = len(values) - tail
    count = min(buckets, bulk)
    result = []
    for index in range(count):
        start, end = bulk * index // count, bulk * (index + 1) // count
        value = values[(start + end - 1) // 2]
        result.append([*value[:4], end - start, *value[4:]])
    result.extend([*sample[:4], 1, *sample[4:]] for sample in values[bulk:])
    return result


def normalise(request: dict) -> tuple[int, ...]:
    size = request["bytes"]
    if (
        type(size) is not int
        or size <= 0
        or type(request["inflight_at_start"]) is not int
        or not 1 <= request["inflight_at_start"] < 2**64
    ):
        raise ValueError("A real GET needs positive consumed bytes and in-flight count")
    chunk = request.get("first_chunk_bytes", 0)
    if type(chunk) is not int or not 0 <= chunk <= size:
        raise ValueError("Invalid first chunk length")
    header, first, end = request["response_ms"], request["first_byte_ms"], request["duration_ms"]
    return round(header * 1000), round((first - header) * 1000), round((end - first) * 1000), size, chunk


def learn(
    paths: list[Path],
    buckets: int = 256,
    minimum_samples: int = 32,
    *,
    steady_state: bool = False,
    inflight_limits: tuple[int, ...] = INFLIGHT_LIMITS,
) -> dict:
    if buckets < 1 or minimum_samples < 1:
        raise ValueError("Bucket and minimum sample counts must be positive")
    sizes, loads = defaultdict(list), defaultdict(list)
    sources, hashes, windows, memories, hardware = [], set(), set(), [], set()
    metadata = {"HEAD": [], "LIST": []}
    metadata_count = None
    setup_deltas = []
    trial_count = None
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate training file")
        hashes.add(digest)
        environment, _, records = measure.read_trace(path)
        if (
            environment.get("local_smoke") is not False
            or environment.get("endpoint_override") is not False
            or not environment.get("source", "").startswith("s3://")
            or any(
                not environment.get(key)
                for key in ("ci_run_id", "sha", "region", "cpus", "total_memory", "instance_id", "measurement_id")
            )
        ):
            raise ValueError("Training requires real S3 CI traces with hardware provenance")
        if steady_state and environment["requests_per_cell"] < 4 * max(environment["concurrency"]):
            raise ValueError("Steady-state training requires at least four waves per cell")
        observations, excluded = [], 0
        for request in records:
            if request.get("kind") != "request" or request["phase"] != "measure":
                continue
            if environment["schema_version"] == 2 and not request.get("first_chunk_bytes"):
                raise ValueError("Missing first chunk measurement")
            if request["operation"] != "GET" or request["inflight_at_start"] > request["requested_concurrency"]:
                raise ValueError("Expected a GET within the declared concurrency limit")
            # Both ramp-up and drain change the load during a request's lifetime.
            width = request["requested_concurrency"]
            if steady_state and not width <= request["ordinal"] < environment["requests_per_cell"] - width:
                excluded += 1
            else:
                observations.append(request)
        if not observations:
            raise ValueError("No real GET observations in training input")
        count = environment.get("metadata_requests", 0)
        if type(count) is not int or count < 0 or metadata_count not in (None, count):
            raise ValueError("Inconsistent metadata coverage across windows")
        metadata_count = count
        if count:
            samples = {"HEAD": {}, "LIST": {}}
            for row in records:
                if row.get("phase") != "metadata":
                    continue
                op, ordinal, value = row["operation"], row["ordinal"], row["duration_ms"]
                if op not in samples or ordinal in samples[op] or row["status"] != "complete":
                    raise ValueError("Invalid metadata sample")
                if not math.isfinite(value) or not 0 <= value <= 3_600_000:
                    raise ValueError("Invalid metadata latency")
                samples[op][ordinal] = round(value * 1000)
            for op, values in samples.items():
                if set(values) != set(range(count)):
                    raise ValueError(f"Incomplete {op} calibration")
                metadata[op].extend(values.values())
        count = environment.get("behavior_samples", 0)
        if type(count) is not int or count < 0 or trial_count not in (None, count):
            raise ValueError("Inconsistent client trials across windows")
        trial_count = count
        if count:
            trials = [row for row in records if row.get("kind") == "behavior"]
            if len(trials) != count or {r.get("trial") for r in trials} != set(range(count)):
                raise ValueError("Incomplete client trials")
            for row in trials:
                fresh, reused = row.get("fresh_ms"), row.get("reused_ms")
                if not all(type(ms) in (int, float) and 0 < ms <= 600_000 for ms in (fresh, reused)):
                    raise ValueError("Invalid client timing")
                setup_deltas.append(fresh - reused)
        window = (
            str(environment["ci_run_id"]),
            str(environment.get("ci_run_attempt", "unknown")),
            str(environment["measurement_id"]),
        )
        if window in windows:
            raise ValueError("Duplicate measurement window")
        windows.add(window)
        hardware.add(
            (
                environment["region"],
                environment.get("availability_zone"),
                environment["cpus"],
                environment.get("instance_type"),
                environment["sha"],
                environment.get("client"),
                environment.get("allocator"),
            )
        )
        memories.append(environment["total_memory"])
        source = {key: value for key, value in environment.items() if key not in ("objects", "kind", "scope")}
        source.update(input=path.name, sha256=digest, real_gets=len(observations), excluded_transient_gets=excluded)
        sources.append(source)
        for request in observations:
            sample = normalise(request)
            size = limit(sample[3], SIZE_LIMITS)
            concurrency = limit(request["inflight_at_start"], inflight_limits)
            sizes[size].append(sample)
            loads[(size, concurrency)].append(sample)
    if len(windows) < 2:
        raise ValueError("Use at least two distinct real S3 measurement windows")
    if len(hardware) != 1 or max(memories) > min(memories) * 1.01:
        raise ValueError(
            "Train separate profiles for different regions, availability zones, runner hardware or commits"
        )
    bands = []
    for size, samples in sorted(sizes.items()):
        bands.append(
            {
                "max_bytes": size,
                "observations": len(samples),
                "samples": compress(samples, buckets),
                "concurrency": [
                    {
                        "max_inflight": upper,
                        "observations": len(loads[(size, upper)]),
                        "samples": compress(loads[(size, upper)], buckets),
                    }
                    for upper in inflight_limits
                    if len(loads[(size, upper)]) >= minimum_samples
                ],
            }
        )
    region, zone, cpus, instance_type, sha, client, allocator = next(iter(hardware))
    model = {
        "profile_version": 2,
        "steady_state": steady_state,
        "seed": 20261027,
        "head_us": sorted(metadata["HEAD"]),
        "list_us": sorted(metadata["LIST"]),
        "bands": bands,
        "training": {
            "region": region,
            "availability_zone": zone,
            "cpus": cpus,
            "instance_type": instance_type,
            "client": client,
            "allocator": allocator,
            "sha": sha,
            "total_memory": round(statistics.median(memories)),
            "measurement_windows": [list(w) for w in sorted(windows)],
            "real_gets": sum(len(values) for values in sizes.values()),
            "sample_fields": [
                "headers_us",
                "first_byte_gap_us",
                "remaining_transfer_us",
                "source_bytes",
                "weight",
                "first_chunk_bytes",
            ],
            "collection_scope": "single_host" if len({s["instance_id"] for s in sources}) == 1 else "multi_host",
            "sources": sources,
        },
    }
    if setup_deltas:
        # Keep negative pairs until after the median so noise cannot bias it upward.
        model["connection_setup_ms"] = max(0, round(statistics.median(setup_deltas)))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--buckets", type=int, default=256)
    parser.add_argument(
        "--steady-state", action="store_true", help="Fit the warm concurrency bands used by the SQL comparison"
    )
    args = parser.parse_args()
    profile = learn(
        args.inputs,
        buckets=args.buckets,
        steady_state=args.steady_state,
        inflight_limits=STEADY_INFLIGHT_LIMITS if args.steady_state else INFLIGHT_LIMITS,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Compact sample tuples keep the measured data reviewable without a line per scalar.
    args.output.write_text(json.dumps(profile, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "real_gets": profile["training"]["real_gets"],
                "windows": profile["training"]["measurement_windows"],
                "bands": len(profile["bands"]),
            }
        )
    )


if __name__ == "__main__":
    main()
