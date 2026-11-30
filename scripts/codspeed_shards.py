#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Plan CodSpeed benchmark jobs and simulation shards.

CodSpeed rejects an upload with too many benchmarks and recommends fewer than 1,000 per upload, so
the simulation benchmarks are split into shards of at most `CAP` benchmarks each. Use the available
slots to balance recorded target runtimes, including setup inside each benchmark binary. On pull
requests without a full-suite label, `plan --mode selective --changed-files <file>` scopes
simulation shards, bare-metal `#[cpu_features]` targets, Python benchmarks, and CUDA benchmarks to
the crates with non-test changes and their workspace dependents. The plan reads manifests,
benchmark counts, and durations, so it needs no Rust toolchain.

    python3 scripts/codspeed_shards.py plan [--mode MODE] [--changed-files FILE] >> "$GITHUB_OUTPUT"
    python3 scripts/codspeed_shards.py counts job-log.txt [...] > scripts/codspeed_bench_counts.json
    python3 scripts/codspeed_shards.py durations --source <run-url> --commit <sha> job-log.txt [...]

The latter commands regenerate counts and durations from completed simulation job logs. Save the
durations output to `scripts/codspeed_bench_durations.json`.
"""

import argparse
import collections
import datetime
import itertools
import json
import math
import re
import statistics
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[1]
COUNTS_PATH = REPO_ROOT / "scripts" / "codspeed_bench_counts.json"
DURATIONS_PATH = REPO_ROOT / "scripts" / "codspeed_bench_durations.json"

# Most benchmarks per shard, leaving headroom under CodSpeed's recommended 1,000.
CAP = 800

# Shard slots in the `bench-codspeed` matrix of `.github/workflows/codspeed.yml`. The slots are fixed
# so that each one can be a required check; slots the plan does not use succeed without running.
MAX_SHARDS = 5

# Benchmarks measured for a target missing from the counts file, until the file is regenerated.
DEFAULT_COUNT = 100

# A new target starts with a five-second estimate until simulation logs record its runtime.
DEFAULT_SECONDS = 5.0

# On selective PR runs, stop splitting into additional shards once a pool's average estimated
# execution time per shard is at or below this threshold, avoiding extra VM boot and build overhead
# for small single-crate changes.
MIN_SELECTIVE_SHARD_SECONDS = 60.0

# Every workspace package with `[[bench]]` targets runs in simulation, except these. Each entry gives
# the reason, so that a new benchmark package is measured by default instead of skipped silently.
EXCLUDED_PACKAGES: dict[str, str] = {
    "vortex-btrblocks": "its benchmarks are compiled out under `cfg(codspeed)`",
    "vortex-cuda": "its benchmarks need a GPU and run in the `bench-codspeed-cuda` jobs",
    "vortex-duckdb": "its build script downloads or builds DuckDB",
}

# The features that a package builds its benchmarks with, if it needs any.
PACKAGE_FEATURES: dict[str, tuple[str, ...]] = {
    "vortex-array": ("_test-harness",),
    "vortex-fastlanes": ("_test-harness",),
    "vortex-fsst": ("_test-harness",),
    "vortex-layout": ("_test-harness",),
    "vortex-spatial": ("_test-harness",),
}

# Workspace packages whose non-test changes trigger the Python or CUDA CodSpeed jobs.
PYTHON_BENCH_PACKAGES = frozenset({"vortex-python", "vortex-python-abi", "vortex-scan"})
CUDA_BENCH_PACKAGES = frozenset(
    {
        "vortex-cuda",
        "vortex-cub",
        "vortex-cuda-driver",
        "vortex-cuda-ffi",
        "vortex-cuda-macros",
        "vortex-nvcomp",
    }
)

# Shared benchmark infrastructure paths that upgrade a selective PR run to the full CPU/Python suite.
FULL_SUITE_EXACT_PATHS = frozenset(
    {
        ".cargo/config.toml",
        ".github/workflows/codspeed.yml",
        ".github/workflows/pr-bench-dispatch.yml",
        "Cargo.lock",
        "Cargo.toml",
        "rust-toolchain.toml",
        "scripts/bench-taskset.sh",
        "scripts/codspeed_bench_counts.json",
        "scripts/codspeed_bench_durations.json",
        "scripts/codspeed_shards.py",
        "scripts/setup-benchmark.sh",
    }
)
FULL_SUITE_PREFIXES = ("benchmarks/bench-support/",)
CUDA_INFRA_PATHS = frozenset({".github/workflows/codspeed.yml"})

# Top-level directories and dedicated test filenames that never alter benchmarked code.
IGNORED_TOP_LEVEL_PREFIXES = (
    ".agents/",
    ".config/",
    "docs/",
    "fuzz/",
    "lang/",
    "vortex-sqllogictest/",
    "xtask/",
)
IGNORED_ROOT_FILES = frozenset(
    {
        ".clang-format",
        ".gitignore",
        ".yamllint.yaml",
        "REUSE.toml",
        "_typos.toml",
    }
)
IGNORED_SUFFIXES = (".md", ".pyi", ".rst", ".slt")
IGNORED_TEST_FILENAMES = frozenset(
    {
        "arrow_properties.rs",
        "golden.rs",
        "prop_tests.rs",
        "soundness_tests.rs",
        "test.rs",
        "tests.rs",
    }
)
IGNORED_TEST_SEGMENTS = frozenset({"tests"})

CPU_FEATURES_ATTR = "#[vortex_bench_support::cpu_features"

# vortex-array targets measured without allocator time: deferred allocator cleanup dominates them.
# CodSpeed only compares a benchmark against a base measured with the same setting, so these must
# never share a shard with other benchmarks.
EXCLUDE_ALLOCATIONS_PREFIXES = ("dict_", "chunked_dict_", "patches_", "take_", "filter_", "piecewise_sequence_")

Target = tuple[str, str]  # (package, bench target)

# One entry of the GitHub Actions matrix.
Shard = TypedDict(
    "Shard",
    {
        "shard": int,
        "benchmarks": int,
        "seconds": float,
        "packages": str,
        "build-args": str,
        "exclude-allocations": bool,
    },
)


def excludes_allocations(target: Target) -> bool:
    package, name = target
    return package == "vortex-array" and name.startswith(EXCLUDE_ALLOCATIONS_PREFIXES)


def discover_workspace_packages(root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """Return `(relative_dir, package_name)` for every workspace member, longest path prefix first."""
    members = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]
    entries: list[tuple[str, str]] = []
    for member in members:
        for manifest_dir in sorted(root.glob(member)):
            manifest_path = manifest_dir / "Cargo.toml"
            if not manifest_path.is_file():
                continue
            manifest = tomllib.loads(manifest_path.read_text())
            package = manifest.get("package", {}).get("name")
            if package:
                rel_dir = manifest_dir.relative_to(root).as_posix()
                entries.append((rel_dir, package))
    return sorted(entries, key=lambda item: (-len(item[0]), item[0]))


def discover_targets(root: Path = REPO_ROOT) -> list[Target]:
    """Return the `[[bench]]` targets of every workspace package not in `EXCLUDED_PACKAGES`."""
    members = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]
    targets = []
    for member in members:
        for manifest_dir in sorted(root.glob(member)):
            manifest_path = manifest_dir / "Cargo.toml"
            if not manifest_path.is_file():
                continue
            manifest = tomllib.loads(manifest_path.read_text())
            package = manifest.get("package", {}).get("name")
            targets.extend((package, bench["name"]) for bench in manifest.get("bench", []))

    benchmarked = {package for package, _ in targets}
    stale = (set(EXCLUDED_PACKAGES) | set(PACKAGE_FEATURES)) - benchmarked
    if stale:
        raise SystemExit(f"no benchmark targets found for {sorted(stale)}")

    excluded_with_features = set(EXCLUDED_PACKAGES) & set(PACKAGE_FEATURES)
    if excluded_with_features:
        raise SystemExit(f"excluded packages must not set features: {sorted(excluded_with_features)}")

    simulated = sorted(target for target in targets if target[0] not in EXCLUDED_PACKAGES)

    # A shard selects targets with `--bench <name>`, which Cargo matches in every selected package.
    packages_by_name = collections.defaultdict(list)
    for package, name in simulated:
        packages_by_name[name].append(package)
    shared = {name: packages for name, packages in packages_by_name.items() if len(packages) > 1}
    if shared:
        raise SystemExit(f"benchmark target names must be unique across packages: {shared}")

    return simulated


def discover_cpu_feature_targets(root: Path = REPO_ROOT) -> list[Target]:
    """Return `(package, bench_name)` for every `[[bench]]` carrying `#[cpu_features]`."""
    members = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]
    tagged: list[Target] = []
    for member in members:
        for manifest_dir in sorted(root.glob(member)):
            manifest_path = manifest_dir / "Cargo.toml"
            if not manifest_path.is_file():
                continue
            manifest = tomllib.loads(manifest_path.read_text())
            package = manifest.get("package", {}).get("name")
            for bench in manifest.get("bench", []):
                src_path = manifest_dir / bench.get("path", f"benches/{bench['name']}.rs")
                if src_path.is_file() and CPU_FEATURES_ATTR in src_path.read_text():
                    tagged.append((package, bench["name"]))
    return sorted(tagged)


def cpu_feature_build_args(targets: Iterable[Target]) -> str:
    """Format `-p <package> ... --bench <bench> ...` for `cargo codspeed build -m walltime`."""
    selected = sorted(targets)
    if not selected:
        return ""
    packages = [f"-p {name}" for name in sorted({package for package, _ in selected})]
    benches = [f"--bench {name}" for name in sorted({bench for _, bench in selected})]
    return " ".join(packages + benches)


def simulated_packages(root: Path = REPO_ROOT) -> set[str]:
    """Return the packages whose targets `discover_targets` returns."""
    return {package for package, _ in discover_targets(root)}


def _normalize_rel_path(raw_path: str) -> str:
    path = raw_path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path.removeprefix("./")
    return path.lstrip("/")


def discover_workspace_dependents(root: Path = REPO_ROOT) -> dict[str, set[str]]:
    """Return `{package: direct_dependents}` from workspace `[dependencies]` and `[build-dependencies]`."""
    members = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["members"]
    manifests: dict[str, dict[str, object]] = {}
    for member in members:
        for manifest_dir in sorted(root.glob(member)):
            manifest_path = manifest_dir / "Cargo.toml"
            if not manifest_path.is_file():
                continue
            manifest = tomllib.loads(manifest_path.read_text())
            package = manifest.get("package", {}).get("name")
            if package:
                manifests[package] = manifest

    workspace_packages = set(manifests)
    dependents: dict[str, set[str]] = {package: set() for package in workspace_packages}
    for package, manifest in manifests.items():
        sections: list[object] = [manifest.get("dependencies"), manifest.get("build-dependencies")]
        targets = manifest.get("target")
        if isinstance(targets, dict):
            for target_cfg in targets.values():
                if isinstance(target_cfg, dict):
                    sections.extend((target_cfg.get("dependencies"), target_cfg.get("build-dependencies")))
        for section in sections:
            if not isinstance(section, dict):
                continue
            for dep_key, dep_spec in section.items():
                dep_name = dep_spec.get("package", dep_key) if isinstance(dep_spec, dict) else dep_key
                if dep_name in workspace_packages and dep_name != package:
                    dependents[dep_name].add(package)
    return dependents


def expand_workspace_dependents(packages: Iterable[str], root: Path = REPO_ROOT) -> set[str]:
    """Return `packages` plus all workspace packages that transitively depend on them."""
    dependents = discover_workspace_dependents(root)
    expanded: set[str] = set()
    stack = list(packages)
    while stack:
        current = stack.pop()
        if current in expanded:
            continue
        expanded.add(current)
        stack.extend(dependents.get(current, ()))
    return expanded


def _is_bench_source_path(path: str) -> bool:
    return path.startswith(("vortex-python/benchmark/", "benchmarks/")) or "/benches/" in f"/{path}"


def is_non_benchmark_path(raw_path: str) -> bool:
    """Return True when `raw_path` is a test, doc, or metadata file that cannot affect benchmarks."""
    path = _normalize_rel_path(raw_path)
    if not path:
        return True
    if _is_bench_source_path(path):
        return False
    if path in IGNORED_ROOT_FILES or path.startswith(("LICENSE", *IGNORED_TOP_LEVEL_PREFIXES)):
        return True
    if path.endswith(IGNORED_SUFFIXES):
        return True
    parts = path.split("/")
    filename = parts[-1]
    if filename in IGNORED_TEST_FILENAMES:
        return True
    if any(segment in IGNORED_TEST_SEGMENTS for segment in parts[:-1]):
        return True
    return False


def is_full_suite_path(raw_path: str) -> bool:
    path = _normalize_rel_path(raw_path)
    return path in FULL_SUITE_EXACT_PATHS or path.startswith(FULL_SUITE_PREFIXES)


def is_cuda_infra_path(raw_path: str) -> bool:
    return _normalize_rel_path(raw_path) in CUDA_INFRA_PATHS


def _classify_touched_packages(changed_paths: Iterable[str], root: Path = REPO_ROOT) -> tuple[set[str], set[str]]:
    """Return `(all_touched, lib_touched)` workspace packages for changed non-test paths."""
    workspace_packages = discover_workspace_packages(root)
    all_touched: set[str] = set()
    lib_touched: set[str] = set()
    for raw_path in changed_paths:
        path = _normalize_rel_path(raw_path)
        if not path or is_non_benchmark_path(path):
            continue
        for rel_dir, package in workspace_packages:
            if path == rel_dir or path.startswith(f"{rel_dir}/"):
                all_touched.add(package)
                if not _is_bench_source_path(path):
                    lib_touched.add(package)
                break
    return all_touched, lib_touched


def touched_workspace_packages(changed_paths: Iterable[str], root: Path = REPO_ROOT) -> set[str]:
    """Map changed repository paths to workspace packages, ignoring test-only and doc files."""
    all_touched, _ = _classify_touched_packages(changed_paths, root)
    return all_touched


def load_counts(path: Path = COUNTS_PATH) -> dict[Target, int]:
    raw = json.loads(path.read_text())
    return {(package, name): count for package, benches in raw.items() for name, count in benches.items()}


def load_durations(path: Path = DURATIONS_PATH) -> dict[Target, float]:
    raw = json.loads(path.read_text())["seconds"]
    return {(package, name): seconds for package, benches in raw.items() for name, seconds in benches.items()}


def plan(
    counts: dict[Target, int],
    cap: int = CAP,
    durations: dict[Target, float] | None = None,
    max_shards: int = MAX_SHARDS,
    min_shard_seconds: float = 0.0,
) -> list[Shard]:
    """Balance target runtimes across available slots, with at most `cap` benchmarks per shard.

    Allocation modes stay separate. Keep small packages together to limit repeated builds, but
    split a package above the per-shard runtime budget or count cap at target boundaries. Keep
    each target intact because its benchmarks share process state.
    """
    for target, count in counts.items():
        if count > cap:
            raise SystemExit(f"{target[0]}::{target[1]} alone has {count} benchmarks; split it below {cap}")

    durations = durations or {}
    seconds = {target: durations.get(target, DEFAULT_SECONDS) for target in counts}
    pools: dict[bool, list[Target]] = collections.defaultdict(list)
    for target in sorted(counts):
        pools[excludes_allocations(target)].append(target)

    slots = {exclude: max(1, math.ceil(sum(counts[t] for t in targets) / cap)) for exclude, targets in pools.items()}
    if sum(slots.values()) > max_shards:
        raise SystemExit(f"benchmark counts require more than {max_shards} shard slots")
    while sum(slots.values()) < max_shards:
        candidates = [
            exclude
            for exclude in sorted(pools)
            if slots[exclude] < len(pools[exclude])
            and sum(seconds[t] for t in pools[exclude]) / slots[exclude] > min_shard_seconds
        ]
        if not candidates:
            break
        exclude = max(candidates, key=lambda mode: sum(seconds[t] for t in pools[mode]) / slots[mode])
        slots[exclude] += 1

    shards: list[Shard] = []
    for exclude in sorted(pools):
        budget = sum(seconds[t] for t in pools[exclude]) / slots[exclude]
        items = []
        for _, group in itertools.groupby(pools[exclude], key=lambda t: t[0]):
            targets = list(group)
            if sum(seconds[t] for t in targets) <= budget and sum(counts[t] for t in targets) <= cap:
                items.append(targets)
            else:
                items.extend([target] for target in targets)
        bins: list[list[Target]] = [[] for _ in range(slots[exclude])]
        for item in sorted(items, key=lambda ts: (-sum(seconds[t] for t in ts), -sum(counts[t] for t in ts), ts)):
            count = sum(counts[t] for t in item)
            candidates = [b for b in bins if sum(counts[t] for t in b) + count <= cap]
            if not candidates:
                raise SystemExit(f"cannot pack benchmarks into {max_shards} shard slots under the {cap}-benchmark cap")
            lightest = min(candidates, key=lambda b: sum(seconds[t] for t in b))
            lightest.extend(item)
        for targets in bins:
            if not targets:
                continue
            targets = sorted(targets)
            packages = sorted({package for package, _ in targets})
            features = sorted(
                f"{package}/{feature}" for package in packages for feature in PACKAGE_FEATURES.get(package, ())
            )
            args = [f"--features {','.join(features)}"] if features else []
            args += [f"-p {package}" for package in packages]
            args += [f"--bench {name}" for name in sorted({name for _, name in targets})]
            shards.append(
                {
                    "shard": len(shards) + 1,
                    "benchmarks": sum(counts[t] for t in targets),
                    "seconds": round(sum(seconds[t] for t in targets), 3),
                    "packages": " ".join(packages),
                    "build-args": " ".join(args),
                    "exclude-allocations": exclude,
                }
            )
    return shards


def github_outputs(shards: list[Shard]) -> dict[str, str]:
    """Return the `plan-codspeed` job outputs: the used slots, and each slot's shard by number."""
    by_slot = {str(shard["shard"]): shard for shard in shards}
    return {
        "active": json.dumps([shard["shard"] for shard in shards]),
        "shards": json.dumps(by_slot, separators=(",", ":")),
    }


def _target_counts_and_durations(
    targets: Iterable[Target],
    known: dict[Target, int],
    durations: dict[Target, float],
    warn_missing: bool = False,
) -> dict[Target, int]:
    counts: dict[Target, int] = {}
    for target in targets:
        if warn_missing and target not in known:
            print(
                f"::warning::{target[0]}::{target[1]} is missing from {COUNTS_PATH.name}; assuming "
                f"{DEFAULT_COUNT} benchmarks. Regenerate the counts with `codspeed_shards.py counts`.",
                file=sys.stderr,
            )
        counts[target] = known.get(target, DEFAULT_COUNT)
        if warn_missing and target not in durations:
            print(
                f"::warning::{target[0]}::{target[1]} is missing from {DURATIONS_PATH.name}; "
                f"assuming {DEFAULT_SECONDS}s. Regenerate durations from simulation job logs.",
                file=sys.stderr,
            )
    return counts


def plan_workflow(
    mode: str = "full",
    changed_paths: Iterable[str] = (),
    enable_cuda: bool = True,
    root: Path = REPO_ROOT,
    counts_path: Path = COUNTS_PATH,
    durations_path: Path = DURATIONS_PATH,
) -> dict[str, str]:
    """Compute all `plan-codspeed` outputs across simulation, CPU walltime, Python, and CUDA."""
    paths = [p for p in changed_paths if p.strip()]
    known = load_counts(counts_path)
    durations = load_durations(durations_path)
    all_sim_targets = discover_targets(root)
    all_cpu_targets = discover_cpu_feature_targets(root)
    if not all_cpu_targets:
        raise SystemExit("no benchmark carries `#[cpu_features]`; CPU walltime job has nothing to measure")

    touched, lib_touched = _classify_touched_packages(paths, root) if mode != "full" else (set(), set())
    cuda_touched = bool(touched & CUDA_BENCH_PACKAGES) or any(is_cuda_infra_path(p) for p in paths)
    full_cpu_suite = mode in ("full", "full-cpu") or any(is_full_suite_path(p) for p in paths)

    if full_cpu_suite:
        counts = _target_counts_and_durations(all_sim_targets, known, durations, warn_missing=True)
        shards = plan(counts, durations=durations)
        cpu_targets = all_cpu_targets
        run_python = True
        run_cuda = enable_cuda if mode == "full" else (enable_cuda and cuda_touched)
    else:
        expanded = touched | expand_workspace_dependents(lib_touched, root)
        sim_targets = [target for target in all_sim_targets if target[0] in expanded]
        counts = _target_counts_and_durations(sim_targets, known, durations, warn_missing=True)
        shards = plan(counts, durations=durations, min_shard_seconds=MIN_SELECTIVE_SHARD_SECONDS)
        cpu_targets = [target for target in all_cpu_targets if target[0] in expanded]
        run_python = bool(touched & PYTHON_BENCH_PACKAGES)
        run_cuda = enable_cuda and cuda_touched

    for shard in shards:
        print(
            f"shard {shard['shard']}: {shard['benchmarks']} benchmarks, "
            f"{shard['seconds']:.1f}s estimated execution, {shard['packages']}",
            file=sys.stderr,
        )

    outputs = github_outputs(shards)
    outputs["run-python"] = "true" if run_python else "false"
    outputs["run-cpu-features"] = "true" if cpu_targets else "false"
    outputs["cpu-build-args"] = cpu_feature_build_args(cpu_targets)
    outputs["run-cuda"] = "true" if run_cuda else "false"
    return outputs


def counts_from_logs(paths: list[Path]) -> dict[str, dict[str, int]]:
    """Count the `Measured:` lines per target in CodSpeed simulation job logs."""
    packages = simulated_packages()
    counts: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for path in paths:
        current = None
        run_count = 0
        for line in path.read_text(errors="replace").splitlines():
            if match := re.search(r"\bRunning (\S+) (\S+)$", line):
                current = (match.group(1), match.group(2))
                run_count = 0
                if current[0] in packages:
                    counts[current[0]].setdefault(current[1], 0)
                else:
                    current = None
            elif "Done running" in line:
                current = None
            elif current and "Measured: " in line:
                run_count += 1
                counts[current[0]][current[1]] = max(counts[current[0]][current[1]], run_count)
    return {package: dict(sorted(benches.items())) for package, benches in sorted(counts.items())}


def durations_from_logs(paths: list[Path]) -> dict[str, dict[str, float]]:
    """Measure complete target executions, including startup and untimed fixture construction."""
    packages = simulated_packages()
    samples: dict[Target, list[float]] = collections.defaultdict(list)
    for path in paths:
        current = None
        started = None
        for line in path.read_text(errors="replace").splitlines():
            if match := re.search(r"\bRunning (\S+) (\S+)$", line):
                current = (match.group(1), match.group(2)) if match.group(1) in packages else None
                if current:
                    started = datetime.datetime.fromisoformat(line.split()[0])
            elif current and started is not None and re.search(rf"\bDone running {re.escape(current[1])}$", line):
                ended = datetime.datetime.fromisoformat(line.split()[0])
                samples[current].append((ended - started).total_seconds())
                current = None
    durations: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for (package, target), values in sorted(samples.items()):
        durations[package][target] = round(statistics.median(values), 3)
    return dict(durations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan", help="print the CodSpeed job and shard plan as GITHUB_OUTPUT lines")
    plan_parser.add_argument(
        "--mode",
        choices=("full", "full-cpu", "selective"),
        default="full",
        help="run the full suite, full CPU/Python suite (CUDA if touched), or selective PR crate subset",
    )
    plan_parser.add_argument(
        "--changed-files",
        type=Path,
        default=None,
        help="newline-separated file of changed repository paths for selective or CUDA detection",
    )
    plan_parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="disable CUDA benchmarks even in full mode",
    )
    counts_parser = sub.add_parser("counts", help="regenerate benchmark counts from CodSpeed job logs")
    counts_parser.add_argument("logs", nargs="+", type=Path)
    durations_parser = sub.add_parser("durations", help="record target runtimes from completed simulation job logs")
    durations_parser.add_argument("--source", required=True, help="workflow run URL")
    durations_parser.add_argument("--commit", required=True, help="measured commit SHA")
    durations_parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()

    if args.command == "counts":
        json.dump(counts_from_logs(args.logs), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    if args.command == "durations":
        json.dump(
            {"source": args.source, "commit": args.commit, "seconds": durations_from_logs(args.logs)},
            sys.stdout,
            indent=2,
        )
        sys.stdout.write("\n")
        return

    changed_paths = args.changed_files.read_text().splitlines() if args.changed_files else ()
    outputs = plan_workflow(
        mode=args.mode,
        changed_paths=changed_paths,
        enable_cuda=not args.no_cuda,
    )
    for name, value in outputs.items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
