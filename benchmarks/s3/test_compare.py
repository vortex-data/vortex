# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import TextIO
from unittest.mock import patch

import compare


class ComparisonTests(unittest.TestCase):
    @patch.dict(os.environ, RUNS_ON_INSTANCE_TYPE="test")
    def test_benchmark_checks_sql_answers_and_warm_timings(self):
        answers = "Q1, Q6, Q14, Q19 results"
        rows = [
            {"query_idx": query, "all_runtimes_ns": [ms * 1_000_000 for ms in (100, 1, 2, 3, 4, 5, 6, 7)]}
            for query in compare.QUERIES
        ]

        def run(args: list[str | Path], *, stdout: TextIO, **kwargs: object) -> subprocess.CompletedProcess[str]:
            stdout.write(answers)
            timing = Path(args[args.index("--ingest-jsonl") + 1])
            timing.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return subprocess.CompletedProcess(args, 0)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(compare, "OUTPUT", Path(directory)),
            patch.object(compare.subprocess, "run", side_effect=run),
        ):
            baseline = compare.OUTPUT / "before.txt"
            baseline.write_text(answers)
            source = "s3://bucket/prefix/"
            self.assertEqual(compare.benchmark("after", source), dict.fromkeys(compare.QUERIES, 4.0))
            baseline.write_text("different answer")
            with self.assertRaisesRegex(ValueError, "query results differ"):
                compare.benchmark("after", source)
            baseline.write_text(answers)
            last = rows.pop()
            with self.assertRaisesRegex(ValueError, "Incomplete query coverage"):
                compare.benchmark("after", source)
            rows.append(last)
            last["all_runtimes_ns"] = [1] * 7
            with self.assertRaisesRegex(ValueError, "Invalid timings"):
                compare.benchmark("after", source)

    def test_q6_checks_each_format_against_one_reference(self):
        formats = ["vortex-file-compressed", "parquet"]
        a, b = b"Q6 vortex-file-compressed\n123\n", b"Q6 parquet\n123\n"
        baseline = compare.check_q6(a + b, formats, None)
        self.assertEqual(compare.check_q6(b + a, formats[::-1], baseline), baseline)
        with self.assertRaisesRegex(ValueError, "answers differ"):
            compare.check_q6(a + b.replace(b"123", b"456"), formats, None)
        with self.assertRaisesRegex(ValueError, "answers differ"):
            compare.check_q6((a + b).replace(b"123", b"456"), formats, baseline)
        with self.assertRaisesRegex(ValueError, "one Q6 answer"):
            compare.check_q6(a, formats, baseline)

    def test_held_out_measurements_take_the_median_across_rounds(self):
        trials = [{"kind": "behavior", "trial": i, "timed_out": False, "fresh_ms": 45} for i in range(24)]
        metadata = [
            {"kind": "request", "phase": "metadata", "operation": op, "duration_ms": 12} for op in ("HEAD", "LIST")
        ]
        small = {
            "kind": "request",
            "phase": "measure",
            "bytes": 4096,
            "requested_concurrency": 1,
            "first_chunk_bytes": 4096,
        }
        cells = [
            dict(
                bytes_per_request=4096,
                concurrency=1,
                headers_median_ms=20,
                first_byte_median_ms=21,
                total_median_ms=22,
                total_p90_ms=25,
                aggregate_mib_per_second=rate,
            )
            for rate in (80, 84, 5)
        ]
        with patch.object(compare.measure, "read_trace", return_value=({}, cells, [*trials, *metadata, small])):
            values = compare.observed(Path("validation.jsonl"))
            self.assertEqual(values["4 KiB × 1 aggregate_mib_per_second"], 80)
            trials[0]["trial"] = 1
            with self.assertRaisesRegex(ValueError, "Incomplete client trials"):
                compare.observed(Path("validation.jsonl"))

    def test_error_uses_each_rounds_bracketing_measurements(self):
        error, spread = compare.paired_errors([10, 30, 50, 150], [22, 40, 110])
        self.assertAlmostEqual(error, 0.1)
        self.assertAlmostEqual(spread, 1.0)

    @patch.dict(
        os.environ,
        GITHUB_SHA="abc",
        GITHUB_RUN_ID="123",
        PROFILE_RUN="",
        RUNS_ON_INSTANCE_ID="held-out",
        RUNS_ON_INSTANCE_TYPE="test",
        RUNS_ON_AWS_REGION="us-east-1",
    )
    def test_replay_requires_both_zones_and_independent_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for zone in ("us-east-1a", "us-east-1b"):
                training = {
                    "region": "us-east-1",
                    "availability_zone": zone,
                    "instance_type": "test",
                    "sha": "abc",
                    "sources": [{"instance_id": f"trainer-{zone}", "ci_run_id": "123"}],
                }
                (root / f"{zone}.json").write_text(json.dumps({"steady_state": True, "training": training}))
            models = compare.profiles("us-east-1a", root)
            self.assertEqual(set(models), {"bundled", "us-east-1a", "us-east-1b"})
            with self.assertRaisesRegex(ValueError, "other-zone"):
                compare.profiles("us-east-1c", root)
            with patch.dict(
                os.environ,
                GITHUB_SHA="abc",
                GITHUB_RUN_ID="123",
                PROFILE_RUN="",
                RUNS_ON_INSTANCE_ID="trainer-us-east-1b",
            ):
                with self.assertRaisesRegex(ValueError, "different instance"):
                    compare.profiles("us-east-1a", root)
            with patch.dict(os.environ, RUNS_ON_INSTANCE_TYPE="other"):
                with self.assertRaisesRegex(ValueError, "hardware"):
                    compare.profiles("us-east-1a", root)

            with patch.dict(os.environ, GITHUB_SHA="new"):
                with self.assertRaisesRegex(ValueError, "commit"):
                    compare.profiles("us-east-1a", root)
                with patch.dict(os.environ, PROFILE_RUN="123"):
                    self.assertEqual(compare.profiles("us-east-1a", root), models)
                with patch.dict(os.environ, PROFILE_RUN="456"):
                    with self.assertRaisesRegex(ValueError, "calibration run"):
                        compare.profiles("us-east-1a", root)
