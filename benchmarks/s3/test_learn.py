# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import json
import tempfile
import unittest
from pathlib import Path

import learn


class LearningTests(unittest.TestCase):
    def write(self, root: Path, run: str, **changes: object) -> Path:
        environment = {
            "kind": "environment",
            "schema_version": 1,
            "measurement_id": f"{run}-1",
            "ci_run_id": run,
            "ci_run_attempt": "1",
            "sha": "abc",
            "region": "us-east-1",
            "availability_zone": "us-east-1a",
            "cpus": 64,
            "total_memory": 128000000000,
            "instance_id": f"i-{run}",
            "source": "s3://bucket/prefix/",
            "rounds": 1,
            "sizes": [4096],
            "concurrency": [1],
            "requests_per_cell": 2,
            "local_smoke": False,
            "endpoint_override": False,
            **changes,
        }
        records = [environment]
        for ordinal in range(2):
            records.append(
                {
                    "kind": "request",
                    "phase": "measure",
                    "operation": "GET",
                    "round": 0,
                    "ordinal": ordinal,
                    "bytes": 4096,
                    "range": {"start": 0, "end": 4096},
                    "requested_concurrency": 1,
                    "inflight_at_start": 1,
                    "status": "complete",
                    "response_ms": 10,
                    "first_byte_ms": 11,
                    "first_chunk_bytes": 1024,
                    "duration_ms": 12,
                }
            )
        records.extend(
            [
                {
                    "kind": "cell_summary",
                    "round": 0,
                    "range_bytes": 4096,
                    "requested_concurrency": 1,
                    "requests": 2,
                    "bytes": 8192,
                    "errors": 0,
                    "seconds": 0.02,
                    "peak_inflight": 1,
                    "avg_inflight": 1,
                },
                {"kind": "complete", "errors": 0},
            ]
        )
        path = root / f"{run}.jsonl"
        path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
        return path

    def test_real_windows_generate_integer_weighted_joint_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = learn.learn([self.write(root, "123"), self.write(root, "456")])
            self.assertEqual(model["training"]["real_gets"], 4)
            self.assertEqual(model["training"]["availability_zone"], "us-east-1a")
            self.assertEqual(model["bands"][0]["concurrency"], [])
            self.assertEqual(model["profile_version"], 2)
            samples = model["bands"][0]["samples"]
            self.assertTrue(all(sample[:4] == [10000, 1000, 1000, 4096] for sample in samples))
            self.assertEqual(sum(sample[4] for sample in samples), 4)
            self.assertEqual(len(model["training"]["measurement_windows"]), 2)

    def test_steady_state_requires_four_waves_and_excludes_ramp_and_drain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [self.write(root, run) for run in ("100", "101")]
            with self.assertRaisesRegex(ValueError, "four waves"):
                learn.learn(paths, steady_state=True)
            for path in paths:
                env, first, second, cell, complete = map(json.loads, path.read_text().splitlines())
                env["requests_per_cell"] = 4
                cell.update(requests=4, bytes=16384)
                first["duration_ms"] = 500
                data = [
                    env,
                    first,
                    second,
                    dict(second, ordinal=2),
                    dict(second, ordinal=3, duration_ms=400),
                    cell,
                    complete,
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in data))
            model = learn.learn(paths, steady_state=True)
            self.assertTrue(model["steady_state"])
            self.assertEqual(model["training"]["collection_scope"], "multi_host")
            self.assertEqual(model["training"]["real_gets"], 4)
            self.assertTrue(all(row[2] == 1000 for row in model["bands"][0]["samples"]))

    def test_one_window_duplicates_and_simulated_sources_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.write(root, "123")
            with self.assertRaisesRegex(ValueError, "two distinct"):
                learn.learn([first])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                learn.learn([first, first])
            incomplete = self.write(root, "456", schema_version=2)
            incomplete.write_text(incomplete.read_text().replace('"first_chunk_bytes": 1024', '"first_chunk_bytes": 0'))
            with self.assertRaisesRegex(ValueError, "first chunk"):
                learn.learn([first, incomplete])
            for changes in (
                {"local_smoke": True},
                {"endpoint_override": True},
                {"source": "file:///tmp/"},
                {"source": "sim-s3://local/prefix/"},
            ):
                with self.subTest(changes=changes):
                    second = self.write(root, "456", **changes)
                    with self.assertRaisesRegex(ValueError, "real S3"):
                        learn.learn([first, second])

    def test_mixed_hardware_and_regions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.write(root, "123")
            for changes in (
                {"cpus": 32},
                {"region": "eu-west-1"},
                {"availability_zone": "us-east-1b"},
                {"availability_zone": None},
                {"total_memory": 64000000000},
                {"instance_type": "other"},
                {"sha": "xyz"},
            ):
                with self.subTest(changes=changes):
                    with self.assertRaisesRegex(ValueError, "separate profiles"):
                        learn.learn([first, self.write(root, "456", **changes)])

    def test_independent_metadata_distributions_require_complete_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            traces = [self.write(root, run, metadata_requests=1, schema_version=2) for run in ("123", "456")]
            for path in traces:
                lines = path.read_text().splitlines()
                for op, latency in (("HEAD", 11), ("LIST", 53)):
                    lines.insert(
                        1,
                        json.dumps(
                            {
                                "kind": "request",
                                "operation": op,
                                "phase": "metadata",
                                "ordinal": 0,
                                "status": "complete",
                                "duration_ms": latency,
                            }
                        ),
                    )
                path.write_text("\n".join(lines) + "\n")
            profile = learn.learn(traces)
            self.assertEqual(profile["head_us"], [11000, 11000])
            self.assertEqual(profile["list_us"], [53000, 53000])
            with self.assertRaisesRegex(ValueError, "metadata coverage"):
                learn.learn([traces[0], self.write(root, "789")])
            traces[1].write_text("\n".join(line for line in lines if '"LIST"' not in line))
            with self.assertRaisesRegex(ValueError, "Incomplete LIST"):
                learn.learn(traces)

    def test_client_setup_uses_paired_reads_and_requires_complete_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [self.write(root, run, behavior_samples=3) for run in ("123", "456")]
            for path in paths:
                lines = path.read_text().splitlines()
                for trial, (fresh, reused) in enumerate([(48, 24), (44, 22), (250, 25)]):
                    lines.insert(1, json.dumps(dict(kind="behavior", trial=trial, fresh_ms=fresh, reused_ms=reused)))
                path.write_text("\n".join(lines))
            self.assertEqual(learn.learn(paths)["connection_setup_ms"], 24)
            paths[1].write_text("\n".join(lines[:1] + lines[2:]))
            with self.assertRaisesRegex(ValueError, "client trials"):
                learn.learn(paths)

    def test_sparse_tail_retains_its_observed_mass(self):
        values = [(10000, 100, 1000, 4096)] * 9999 + [(23000000, 100, 1000, 4096)]
        samples = learn.compress(values, 100)
        self.assertEqual(sum(sample[4] for sample in samples), 10000)
        self.assertEqual(samples[-1], [23000000, 100, 1000, 4096, 1])


if __name__ == "__main__":
    unittest.main()
