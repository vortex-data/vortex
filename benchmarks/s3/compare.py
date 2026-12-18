# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Run the standard DataFusion TPC-H harness and fit a profile from independent S3 probes."""

import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import learn
import measure

OUTPUT = Path("comparison")
BIN = Path("target/release")
QUERIES = (1, 6, 14, 19)


def probe(source: str, window: int, label: str = "", profile: Path | None = None) -> Path:
    trace = OUTPUT / f"probe-{label or window}.jsonl"
    env = os.environ.copy()
    if profile:
        config = OUTPUT / "validation-config.json"
        config.write_text(json.dumps({"mode": "empirical", "profile": str(profile)}))
        env["VORTEX_SIM_S3_CONFIG"] = str(config)
    subprocess.run(
        [
            BIN / "s3-measure",
            "--source",
            source + "vortex-file-compressed/",
            "--output",
            trace,
            "--measurement-id",
            f"tpch-{window}",
            "--sizes",
            "4096,65536,262144,1048576,8388608",
            "--concurrency",
            "1,8,32" if label else "1,4,8,16,24,32,64",
            "--requests",
            "96" if label else "256",
            "--rounds",
            "3" if label else "1",
            "--seed",
            str(20261028 + window),
            "--warmup-seconds",
            "3",
            "--timeout-seconds",
            "60",
            "--metadata-requests",
            "48",
            "--behavior-samples",
            "24",
        ],
        env=env,
        check=True,
    )
    return trace


def benchmark(label: str, source: str, profile: Path | None = None, seed: int = 20261027) -> dict[int, float]:
    env = os.environ.copy()
    env.pop("VORTEX_SIM_S3_CONFIG", None)
    if source.startswith("sim-s3://"):
        config = OUTPUT / f"{label}-config.json"
        config.write_text(json.dumps({"mode": "empirical", "profile": str(profile) if profile else None, "seed": seed}))
        env["VORTEX_SIM_S3_CONFIG"] = str(config)
        env["VORTEX_SIM_S3_METRICS"] = "1"
    timing = OUTPUT / f"{label}.jsonl"
    results = OUTPUT / f"{label}.txt"
    with results.open("w") as out, (OUTPUT / f"{label}.metrics").open("w") as metrics:
        process = subprocess.run(
            [
                BIN / "datafusion-bench",
                "tpch",
                "--formats",
                "vortex",
                "--opt",
                "scale-factor=1.0",
                "--opt",
                f"remote-data-dir={source}",
                "--runner",
                os.environ["RUNS_ON_INSTANCE_TYPE"],
                "--queries",
                ",".join(map(str, QUERIES)),
                "--iterations",
                "8",
                "--hide-progress-bar",
                "--show-metrics",
                "--print-results",
                "--ingest-jsonl",
                timing,
                "-o",
                OUTPUT / f"{label}.table",
            ],
            stdout=out,
            stderr=metrics,
            env=env,
            check=False,
        )
    if process.returncode:
        print((OUTPUT / f"{label}.metrics").read_text()[-2000:])
        process.check_returncode()
    if source.startswith("sim-s3://"):
        prefix = "sim-s3-metrics "
        lines = (OUTPUT / f"{label}.metrics").read_text().splitlines()
        stats = [json.loads(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]
        frames = sum(m["frames"] for m in stats)
        if not frames or any(m["active"] for m in stats):
            raise ValueError(f"Missing or incomplete simulator metrics for {label}")
        late = sum(m["late_frames"] for m in stats) / frames
        worst = max(m["max_get_late_us"] for m in stats)
        print(
            f"- {label} woke late beyond the burst budget for {late:.2%} of frames. "
            f"Worst GET header overshoot was {worst / 1000:.2f} ms."
        )
    if not results.stat().st_size or results.read_bytes() != (OUTPUT / "before.txt").read_bytes():
        raise ValueError(f"{label} query results differ from S3")
    medians = {}
    for line in timing.read_text().splitlines():
        row = json.loads(line)
        times = row["all_runtimes_ns"]
        if len(times) != 8 or min(times) <= 0 or row["query_idx"] in medians:
            raise ValueError(f"Invalid timings for {label}")
        medians[row["query_idx"]] = statistics.median(times[1:]) / 1e6
    if set(medians) != set(QUERIES):
        raise ValueError(f"Incomplete query coverage for {label}")
    return medians


def calibrate(source: str, zone: str) -> None:
    traces = [probe(source, window) for window in (1, 2)]
    model = learn.learn(traces, steady_state=True, inflight_limits=learn.STEADY_INFLIGHT_LIMITS)
    training = model["training"]
    if training["availability_zone"] != zone:
        raise ValueError("Probe placement differs from requested zone")
    (OUTPUT / f"{zone}.json").write_text(json.dumps(model))
    print(f"Fitted {zone} using {training['real_gets']} steady-state GETs.")
    print(f"Fitted connection setup {model['connection_setup_ms']} ms from paired fresh and reused GETs.")
    for op in ["head", "list"]:
        print(f"Median {op.upper()} {statistics.median(model[op + '_us']) / 1000:.2f} ms.")


def profiles(zone: str, directory: Path = Path("profiles")) -> dict[str, Path | None]:
    models = {"bundled": None}
    inputs = sorted(directory.glob("*.json"))
    for path in inputs:
        model = json.loads(path.read_text())
        training = model["training"]
        frozen = os.environ.get("PROFILE_RUN")
        run = frozen or os.environ["GITHUB_RUN_ID"]
        if model.get("steady_state") is not True or (not frozen and training["sha"] != os.environ["GITHUB_SHA"]):
            raise ValueError(f"Expected a steady-state profile from the calibration commit for {path}")
        if {str(s["ci_run_id"]) for s in training["sources"]} != {run}:
            raise ValueError(f"Unexpected calibration run for {path}")
        if (
            training["availability_zone"] != path.stem
            or training["region"] != os.environ["RUNS_ON_AWS_REGION"]
            or training["instance_type"] != os.environ["RUNS_ON_INSTANCE_TYPE"]
        ):
            raise ValueError(f"Unexpected training location or hardware for {path}")
        if any(
            not s["instance_id"] or s["instance_id"] == os.environ["RUNS_ON_INSTANCE_ID"] for s in training["sources"]
        ):
            raise ValueError("Validation must run on a different instance from calibration")
        setup = model.get("connection_setup_ms", 0)
        print(f"- {path.stem} trained on run {run} at `{training['sha']}` with {setup} ms setup per new slot.")
        models[path.stem] = path
    if zone not in models or len(inputs) != 2:
        raise ValueError("Expected local and other-zone profiles")
    return models


def paired_errors(real: list[float], simulated: list[float]) -> tuple[float, float]:
    """Median signed error and median S3 spread relative to each round's bracketing midpoint."""
    changes, spreads = [], []
    for left, right, estimate in zip(real[:-1], real[1:], simulated, strict=True):
        midpoint = (left + right) / 2
        changes.append(estimate / midpoint - 1)
        spreads.append(abs(right - left) / midpoint)
    return statistics.median(changes), statistics.median(spreads)


def observed(path: Path) -> dict[str, float]:
    _, cells, records = measure.read_trace(path)
    trials = [row for row in records if row["kind"] == "behavior"]
    if len(trials) != 24 or {row["trial"] for row in trials} != set(range(24)):
        raise ValueError("Incomplete client trials")
    values = {key: statistics.median(r[key] for r in trials) for key in trials[0] if key.endswith("_ms")}
    values["body timeouts / 24"] = sum(r["timed_out"] for r in trials)
    for op in ("HEAD", "LIST"):
        times = [r["duration_ms"] for r in records if r.get("phase") == "metadata" and r["operation"] == op]
        values[f"{op} ms"] = statistics.median(times)
    small = [
        r for r in records if r.get("phase") == "measure" and r["bytes"] == 4096 and r["requested_concurrency"] == 1
    ]
    values["4 KiB first chunk bytes"] = statistics.median(r["first_chunk_bytes"] for r in small)
    values["4 KiB split responses"] = sum(r["first_chunk_bytes"] < 4096 for r in small)
    rounds = defaultdict(list)
    for cell in cells:
        key = f"{cell['bytes_per_request'] // 1024} KiB × {cell['concurrency']}"
        for field in (
            "headers_median_ms",
            "first_byte_median_ms",
            "total_median_ms",
            "total_p90_ms",
            "aggregate_mib_per_second",
        ):
            rounds[f"{key} {field}"].append(cell[field])
    values.update({key: statistics.median(samples) for key, samples in rounds.items()})
    return values


def compare_requests(source: str, profile: Path) -> None:
    # Identical ranges and concurrency, using a seed excluded from calibration.
    real = observed(probe(source, 3, "real"))
    sim = observed(probe("sim-s3://local/", 3, "sim", profile))
    if real.keys() != sim.keys():
        raise ValueError("Request coverage differs")
    print("\n### Held-out requests with the same-zone profile")
    print("Range metrics are medians of three sweeps of 96 GETs per size and concurrency.")
    print("Client timings are medians. Paused GET measures a second key while the first body stays open.")
    print("| Measurement | S3 | Sim | Error |\n|---|---:|---:|---:|")
    for key, reference in real.items():
        error = f"{sim[key] / reference - 1:+.1%}" if reference else "n/a"
        print(f"| {key} | {reference:.4f} | {sim[key]:.4f} | {error} |")


def check_q6(output: bytes, formats: list[str], baseline: bytes | None) -> bytes:
    """Require the same printed answer for every format, order, trial and backend."""
    parts = output.split(b"Q6 ")
    if parts[0] or len(parts) != len(formats) + 1:
        raise ValueError("Expected one Q6 answer per format")
    for fmt, part in zip(formats, parts[1:], strict=True):
        label, _, answer = part.partition(b"\n")
        if label != fmt.encode() or not answer.strip():
            raise ValueError("Missing or mislabelled Q6 answer")
        if baseline is None:
            baseline = answer
        elif answer != baseline:
            raise ValueError("Q6 format-order answers differ")
    if baseline is None:
        raise ValueError("Missing Q6 baseline")
    return baseline


def format_order(source: str) -> None:
    print("\n### First Q6 per format in ms, median of three fresh processes")
    baseline = None
    for order in ("vortex,parquet", "parquet,vortex"):
        formats = order.replace("vortex", "vortex-file-compressed").split(",")
        times = []
        for trial in range(3):
            for name, url in [("real", source), ("sim", "sim-s3://local/")]:
                label = f"q6-{order}-{trial}-{name}"
                timing = OUTPUT / f"{label}.jsonl"
                with (OUTPUT / f"{label}.metrics").open("w") as metrics:
                    result = subprocess.run(
                        [
                            BIN / "datafusion-bench",
                            "tpch",
                            "--formats",
                            order,
                            "--runner",
                            os.environ["RUNS_ON_INSTANCE_TYPE"],
                            "--opt",
                            "scale-factor=1.0",
                            "--opt",
                            f"remote-data-dir={url}",
                            "--queries",
                            "6",
                            "--iterations",
                            "1",
                            "--hide-progress-bar",
                            "--print-results",
                            "--ingest-jsonl",
                            timing,
                            "-o",
                            OUTPUT / f"{label}.table",
                        ],
                        stdout=subprocess.PIPE,
                        stderr=metrics,
                        check=True,
                        env={
                            **os.environ,
                            "VORTEX_SIM_S3_CONFIG": str(OUTPUT / "validation-config.json"),
                            "VORTEX_SIM_S3_METRICS": "1",
                        },
                    )
                (OUTPUT / f"{label}.txt").write_bytes(result.stdout)
                baseline = check_q6(result.stdout, formats, baseline)
                if name == "sim":
                    lines = (OUTPUT / f"{label}.metrics").read_text().splitlines()
                    if sum(line.startswith("sim-s3-metrics ") for line in lines) != 2:
                        raise ValueError("Expected one independent client per format")
                rows = [json.loads(line) for line in timing.read_text().splitlines()]
                if [r["format"] for r in rows] != formats:
                    raise ValueError("Unexpected format order")
                times.append([r["value_ns"] / 1e6 for r in rows])
        for i, fmt in enumerate(order.split(",")):
            real = statistics.median(pair[i] for pair in times[::2])
            sim = statistics.median(pair[i] for pair in times[1::2])
            print(f"- {order} position {i + 1} ({fmt}) S3 {real:.2f}, sim {sim:.2f} ({sim / real - 1:+.1%})")


def validate(source: str, zone: str) -> None:
    models = profiles(zone)
    names = list(models)
    runs = {name: [] for name in names}
    real = [benchmark("before", source)]
    # Rotate the order so each profile runs first and last once. Pair the draw seeds.
    for i in range(len(names)):
        for name in names[i:] + names[:i]:
            runs[name].append(benchmark(f"{name}-{i}", "sim-s3://local/", models[name], 20261027 + i))
        real.append(benchmark(f"real-{i}", source))
    print()
    print(f"### DataFusion TPC-H SF1 in {zone} on {os.environ['RUNS_ON_INSTANCE_TYPE']}")
    print(f"All SQL results matched across {len(names)} rounds. Times are warm medians in ms.")
    print(
        "Percentages show median signed error against adjacent S3 runs and the median difference between those S3 runs."
    )
    print()
    print("| Query | S3 | " + " | ".join(names) + " | S3 spread |")
    print("|---|---:|" + "---:|" * (len(names) + 1))
    for q in QUERIES:
        refs = [r[q] for r in real]
        reference = statistics.median(refs)
        cells = []
        for name in names:
            simulated = [r[q] for r in runs[name]]
            error, spread = paired_errors(refs, simulated)
            cells.append(f"{statistics.median(simulated):.2f} ({error:+.1%})")
        print(f"| Q{q} | {reference:.2f} | {' | '.join(cells)} | {spread:.1%} |")

    local = models[zone]
    if local is None:
        raise ValueError("Missing same-zone profile")
    compare_requests(source, local)
    format_order(source)


def main():
    source = os.environ["REMOTE_ROOT"] + "/"
    zone = os.environ["RUNS_ON_AWS_AZ"]
    OUTPUT.mkdir()
    placement = {
        key: os.environ[key]
        for key in (
            "RUNS_ON_AWS_REGION",
            "RUNS_ON_AWS_AZ",
            "RUNS_ON_INSTANCE_ID",
            "RUNS_ON_INSTANCE_TYPE",
            "GITHUB_SHA",
        )
    }
    (OUTPUT / "runner.json").write_text(json.dumps(placement))
    {"calibrate": calibrate, "validate": validate}[sys.argv[1]](source, zone)


if __name__ == "__main__":
    main()
