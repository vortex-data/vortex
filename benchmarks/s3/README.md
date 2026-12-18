<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# S3 measurements

`s3-measure` collects real S3 request observations independently of query engines and simulators.
The CI workflow sweeps 4 KiB, 64 KiB, 256 KiB, 1 MiB and 8 MiB ranges at concurrency 1, 4, 16
and 64. Three rounds use 64 requests per size/concurrency cell, with shuffled cell order and
seeded object/range selection. Each concurrency uses identical ranges so load is the changed input.

```bash
cargo build -p vortex-bench --bin s3-measure --release
python3 benchmarks/s3/measure.py --source s3://bucket/prefix/ --count 4 --interval-seconds 10800 \
  --seed 20261028 -- --sizes 4096,65536,262144,1048576,8388608 --concurrency 1,4,16,64 \
  --requests 64 --rounds 3 --warmup-seconds 20 --timeout-seconds 60
```

Objects must already exist; the collector never writes to S3. At least one must be 8 MiB or larger
for this sweep. The collector requires explicit sizes, concurrency, request count, rounds, seed,
warmup and deadline; callers choose these for their hardware. For a 192-core runner, for example,
extend the concurrency list to `1,4,16,64,192` and use at least `--requests 192` so the probe can
reach that load. The wrapper forwards arguments after `--` and supplies `--seed` separately.
The wrapper anchors four windows to 0, 3, 6 and 9 hours, then stops. It
retains a SHA-256 for each trace and the binary, checks identical runner/object/probe identities,
and preserves partial evidence on failure. Each request has a deadline; a window has a 30-minute
budget. Starts over five minutes late are failures, without silently shifting the remaining schedule.

The manual `S3 Measurements` workflow keeps one on-demand `c8gd.16xlarge` in `us-east-1` for the
whole study. It creates four seeded 16 MiB fixtures in a unique prefix, verifies bucket/runner
region, collects one to four windows, uploads evidence and removes only its fixtures. Branch pushes
run one window to exercise the collector. Authentication uses the same pinned
`aws-actions/configure-aws-credentials` action as the S3 benchmarks. CI waits for each fixed start,
then obtains fresh credentials before collecting that window. Python inherits the configured
credentials; it does not fetch tokens, assume roles or write credential files. Standalone multi-window
runs use the caller's standard AWS credential provider, which must remain valid for the study.

Each JSONL starts with a **schema version 1 environment**: actual CI run/attempt and commit,
measurement window ID, source, hardware/region/availability zone, CPU/memory, seed, probe configuration,
and the complete object size/ETag/version manifest. It also identifies local smoke tests and custom
endpoints so a learner can reject them as real-S3 training inputs. Credentials are excluded.

Request records contain operation, object/range, observed identity, monotonic and wall-clock start,
configured/actual in-flight concurrency, consumed bytes, response-header time, first-body-byte time,
completion time, status and errors. A 20-second source warmup is explicitly labelled and excluded
from the measured sweep. GET headers and body completion are separate observations; a learner can
estimate size-dependent transfer cost, latency tails and concurrency effects without query runtimes.
Partial/failed/timed-out reads remain visible and must not become latency samples.

Cell summaries retain duration, bytes, errors, peak/time-averaged concurrency and achieved aggregate
throughput. `measurements.csv` adds per-round median/p90 header, first-byte, body and total timings.
Every successful window has a terminal completion record and exact declared cell/request coverage.
Object replacement is an error, guarded by ETag preconditions and response metadata checks.

Counts and timings cover **SDK operations**. The SDK may retry internally; those delays appear in
the operation duration, while individual HTTP attempts and recovered 503s are not separately counted.
The catalog LIST record covers the listing stream, including pagination. HEAD/LIST catalog setup is
labelled separately. The measured workload issues no PUTs. These files provide request-level model
inputs; they do not establish accuracy for SQL, random-access or decompression benchmarks.

Local harness exercise, explicitly ineligible as S3 training data:

```bash
target/release/s3-measure --source "file://$PWD/fixtures/" --allow-local \
  --output /tmp/local-s3-measure.jsonl --measurement-id local \
  --sizes 4096,65536 --concurrency 1,4 --requests 8 --rounds 1 --seed 20261028 \
  --warmup-seconds 0 --timeout-seconds 60
```

## Local S3 simulation

The [`s3-sim` crate](../s3-sim/) provides the local object store. The existing
benchmark binaries share [one URL resolver](../../vortex-bench/src/utils/s3.rs).
Keep the same DataFusion query and change only the remote directory.

```text
--opt remote-data-dir=s3://bucket/prefix/
--opt remote-data-dir=sim-s3://local/prefix/
```

To use the Rust library in another project, export it from the repository root.

```bash
dest=$(mktemp -d)
git archive HEAD:benchmarks/s3-sim | tar -x -C "$dest"
cargo test --manifest-path "$dest/Cargo.toml"
```

Use a dedicated directory containing one bucket’s keys. Set
`VORTEX_SIM_S3_ROOT=/path/to/bucket` and pass `--opt remote-data-dir=sim-s3://local/prefix/` as the
benchmark data URL. A key such as `prefix/vortex/part.vortex` resolves relative
to that directory. The URL host names the store in DataFusion. The default
backing is disk. Set `VORTEX_SIM_S3_BACKING=memory` to load the **entire**
directory into RAM before timing. No AWS credentials are needed.

With a matching benchmark data layout, run the same binaries as for real S3.

```bash
export VORTEX_SIM_S3_ROOT="$PWD/vortex-bench/data"

datafusion-bench tpch --formats vortex --opt scale-factor=1.0 \
  --opt remote-data-dir=sim-s3://local/tpch/1.0/ --queries 1,6,14,19
random-access-bench --datasets nested-lists --formats vortex,parquet \
  --remote-data-dir sim-s3://local/
```

Prepare the random-access fixtures once with `random-access-bench --prepare-data
--datasets nested-lists --formats vortex,parquet`. For `s3-measure`, use
`--source sim-s3://local/prefix/` with the usual sweep options. Simulated
traces are marked local and cannot train an S3 profile.

Set `VORTEX_SIM_S3_CONFIG` to a JSON file to change the timing model.
The fixed defaults are 26 ms per request, 125 MiB/s per stream and 128 slots.
For example, to bound the shared link and add correlated jitter by key prefix,

```json
{
  "mode": "fixed", "latency_ms": 20, "head_latency_ms": 10, "list_latency_ms": 40,
  "connection_mib_s": 125, "total_mib_s": 1024, "max_connections": 32,
  "network": {"shards": 8, "prefix_depth": 1, "shard_jitter_ms": 5, "shard_window_ms": 100}
}
```

`distribution` samples the S3 Standard timing table from DataFusion, or a
custom JSON file of the same shape specified by `profile`. Use `local` alone
to disable pacing. See [Config and Network](../s3-sim/src/config.rs) for tuning options.
Logical connections and prefix groups let you test sensitivity to contention.
They do not identify real S3 partitions. Writes pass through to the backing store.
