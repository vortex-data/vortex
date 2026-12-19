#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Minimize disjoint corpus shards in parallel, then merge their coverage union."""

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

TARGET = os.environ["FUZZ_TARGET"]
BINARY = Path("fuzz-binaries", TARGET)
CORPUS = Path("fuzz/corpus", TARGET)
WORK = Path("fuzz/minimize", TARGET)
ARTIFACTS = WORK / "artifacts"
SHARDS = int(os.environ["MINIMIZE_SHARDS"])
RSS_LIMIT_MB = int(os.environ["RSS_LIMIT_MB"])
MAX_FAILED_FRACTION = float(os.environ["MAX_FAILED_FRACTION"])
MAX_CORPUS_FILES = int(os.environ.get("MAX_CORPUS_FILES", "0"))
UNIT_TIMEOUT = int(os.environ.get("UNIT_TIMEOUT", "10"))
STARTED = time.monotonic()
DEADLINE = STARTED + float(os.environ.get("MINIMIZE_DEADLINE", "inf"))
ENV = os.environ | dict(
    assignment.split("=", 1) for assignment in os.environ.get("EXTRA_ENV", "").split()
)
CRASH_ARTIFACT_PREFIXES = ("crash-", "leak-", "timeout-", "oom-")
ARTIFACT_PREFIXES = (*CRASH_ARTIFACT_PREFIXES, "slow-unit-")


def corpus_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file())


def fail(message: str) -> None:
    sys.exit(f"::error::{message}")


class Merge:
    def __init__(self, name: str, inputs: list[Path], total: int) -> None:
        self.name = name
        self.total = total
        self.output = WORK / name / "output"
        self.control = WORK / name / "merge.txt"
        self.log = WORK / name / "merge.log"
        self.output.mkdir(parents=True)
        self.started = time.monotonic()
        self.lines: list[str] = []
        self.started_inputs = 0
        self.processed = 0
        print(f"Starting {name}: {total} inputs", flush=True)
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(
                [
                    BINARY,
                    "-merge=1",
                    self.output,
                    *inputs,
                    f"-merge_control_file={self.control}",
                    f"-artifact_prefix={ARTIFACTS}/",
                    f"-rss_limit_mb={RSS_LIMIT_MB}",
                    f"-timeout={UNIT_TIMEOUT}",
                    "--corruption-files=fuzz/corruption_files",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=ENV,
                start_new_session=True,
            )

    def read_control(self) -> None:
        # Count complete records only. libFuzzer flushes COV after each input;
        # its console pulses become very infrequent on million-input corpora.
        text = self.control.read_text() if self.control.exists() else ""
        self.lines = text[: text.rfind("\n") + 1].splitlines()
        self.started_inputs = sum(line.startswith("STARTED ") for line in self.lines)
        self.processed = sum(line.startswith("COV ") for line in self.lines)

    def failed(self) -> int:
        if self.process.poll() is None:
            return max(0, self.started_inputs - self.processed - 1)
        return self.total - self.processed

    def report(self) -> None:
        self.read_control()
        elapsed = time.monotonic() - self.started
        rate = self.processed / elapsed if elapsed else 0
        eta = f"{max(0, self.total - self.processed) / rate:.0f}s" if rate else "unknown"
        print(
            f"{self.name}: {self.processed}/{self.total} inputs, "
            f"{rate:.1f} inputs/s, elapsed {elapsed:.0f}s, ETA {eta}",
            flush=True,
        )


def drop_failing_inputs() -> None:
    dropped = 0
    for artifact in ARTIFACTS.iterdir():
        path = CORPUS / artifact.name.rpartition("-")[2]
        if artifact.name.startswith(ARTIFACT_PREFIXES) and path.is_file():
            path.unlink()
            dropped += 1
    print(f"Merge is incomplete, dropped {dropped} failing inputs", flush=True)
    if MAX_CORPUS_FILES:
        aged = sorted(corpus_files(CORPUS), key=lambda path: path.stat().st_mtime)
        oldest = MAX_CORPUS_FILES // 2
        for path in aged[oldest : max(oldest, len(aged) - (MAX_CORPUS_FILES - oldest))]:
            path.unlink()
            dropped += 1
    sys.exit(0 if dropped and corpus_files(CORPUS) else 1)


def run(merges: list[Merge], max_failed: int) -> int:
    try:
        while running := [merge for merge in merges if merge.process.poll() is None]:
            if any(merge.process.returncode for merge in merges):
                break
            if time.monotonic() > DEADLINE:
                crashes = sum(
                    artifact.name.startswith(CRASH_ARTIFACT_PREFIXES)
                    for artifact in ARTIFACTS.iterdir()
                )
                failed = max(crashes, sum(merge.failed() for merge in merges))
                if failed > max_failed:
                    fail(f"{failed} inputs failed, the limit is {max_failed}")
                drop_failing_inputs()
            try:
                running[0].process.wait(min(30, max(0, DEADLINE - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
            for merge in running:
                merge.report()
    finally:
        for merge in merges:
            if merge.process.poll() is None:
                os.killpg(merge.process.pid, signal.SIGKILL)
                merge.process.wait()
            for line in merge.log.read_text(errors="replace").splitlines():
                if "MERGE-OUTER:" in line or "ERROR:" in line:
                    print(f"[{merge.name}] {line}", flush=True)
    for merge in merges:
        merge.read_control()
        if merge.process.returncode:
            fail(f"{merge.name} failed, see {merge.log}")
    failed = sum(merge.failed() for merge in merges)
    if failed > max_failed:
        fail(f"{failed} inputs failed, the limit is {max_failed}")
    return failed


def cap_corpus(merge: Merge, limit: int, hashed: bool) -> None:
    names = [Path(name) for name in merge.lines[2 : 2 + int(merge.lines[0])]]
    features = {}
    for line in merge.lines[2 + len(names) :]:
        if line.startswith("FT "):
            _, index, *found = line.split()
            name = names[int(index)]
            key = name.name if hashed else hashlib.sha1(name.read_bytes()).hexdigest()
            features[key] = len(found)
    for path in sorted(corpus_files(merge.output), key=lambda path: -features.get(path.name, 0))[
        limit:
    ]:
        path.unlink()


files = sorted(corpus_files(CORPUS), key=lambda path: (path.stat().st_size, path))
if not files:
    print("Corpus is empty")
    sys.exit()
original_bytes = sum(path.stat().st_size for path in files)
if MAX_CORPUS_FILES:
    files = files[: 4 * MAX_CORPUS_FILES]
max_failed = int(len(files) * MAX_FAILED_FRACTION)

shutil.rmtree(WORK, ignore_errors=True)
ARTIFACTS.mkdir(parents=True)
shards = [WORK / f"shard-{index}" for index in range(min(SHARDS, len(files)))]
for shard in shards:
    (shard / "inputs").mkdir(parents=True)
for index, path in enumerate(files):
    os.link(path, shards[index % len(shards)] / "inputs" / str(index))

merges = [
    Merge(shard.name, [shard / "inputs"], len(files[index :: len(shards)]))
    for index, shard in enumerate(shards)
]
failed = run(merges, max_failed)
final = merges[0]
if len(merges) > 1:
    outputs = [merge.output for merge in merges]
    total = sum(len(corpus_files(output)) for output in outputs)
    if not total:
        fail("All shards are empty")
    final = Merge("final", outputs, total)
    failed += run([final], max_failed - failed)
if MAX_CORPUS_FILES:
    cap_corpus(final, MAX_CORPUS_FILES, len(merges) > 1)
minimized = corpus_files(final.output)
if not minimized:
    fail("Refusing to replace a non-empty corpus with an empty corpus")

summary = (
    f"Minimized {len(files)} inputs ({original_bytes} bytes) to {len(minimized)} "
    f"({sum(path.stat().st_size for path in minimized)} bytes) "
    f"in {time.monotonic() - STARTED:.0f}s using {len(merges)} shards, "
    f"dropped {failed} failing inputs"
)
print(summary, flush=True)
if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
    with Path(summary_path).open("a") as output:
        output.write(f"### {CORPUS.name} corpus minimization\n\n{summary}\n")
CORPUS.rename(WORK / "old")
final.output.rename(CORPUS)
