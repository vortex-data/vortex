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

Each JSONL starts with a version 2 environment record containing the CI run, attempt, commit,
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

### Learning and replay

The default `empirical` mode samples GET header delay, first-byte gap and
remaining transfer time together by range size and concurrent GET count.
The [bundled profile](../s3-sim/profiles/ci-us-east-1-c8gd16.json) comes from Vortex
experiments [#10975](https://github.com/vortex-data/vortex/pull/10975) and
[#10976](https://github.com/vortex-data/vortex/pull/10976) in us-east-1.
It has no HEAD or LIST observations, so those use the S3 Standard table.
Specify `{"mode":"fixed"}` to use the fixed defaults above.

To train on two or more distinct real S3 measurement windows from the
same hardware, region, runner availability zone and commit, use the JSONL files from S3 Measurements.

```bash
python3 benchmarks/s3/learn.py window1.jsonl window2.jsonl --output profile.json
echo '{"mode":"empirical","profile":"profile.json"}' > simulation.json
export VORTEX_SIM_S3_CONFIG=$PWD/simulation.json
```

For a profile that includes connection setup, pass `--behavior-samples 24`
to each `s3-measure` run on a flat prefix with two or more objects of at
least 1 MiB each. The learner takes the median of the paired first and
second 4 KiB GET time differences. This includes SDK initialization.
Replay charges it once per new pool slot. Set `network.connection_setup_ms`
to override the fitted cost, or to zero to disable it. Older profiles and
the bundled baseline have no setup cost.

Trace version 2 records first-chunk size and mixes the round into the high
bits of the range seed. Version 1 remains readable. The learner keeps joint
phase timings, weighted by completed GET count, including the slowest 0.1%
of requests individually. These include SDK overhead and any retries.
The simulator samples requests independently, so it cannot reproduce
correlated stalls. Each profile records whether sweeps shared a host.

Keep evaluation scans out of training. A per-stream limit in empirical mode
caps the sampled transfer rate. Extra jitter and cold penalties are opt-in.

### Checking SQL accuracy

**Compare S3 and simulated S3** runs the regular `datafusion-bench tpch`
harness at SF1 on Vortex files generated with the S3 row group size.
Q1 aggregates, Q6 filters and Q14 and Q19 join lineitem with part.

The calibration jobs pin one c8gd.16xlarge to each of `us-east-1a` and
`us-east-1b` in the benchmark runner account. Each job fits a separate
profile from two consecutive S3 sweeps on that host. Each sweep includes
24 fresh-client trials to fit the one-time delay for new pool slots. The learner excludes
the first and last waves at each concurrency and retains bands at 1, 4, 8, 16, 24, 32 and
64 active GETs. To reproduce the fit from a calibration artifact, run
`python3 benchmarks/s3/learn.py --steady-state comparison/probe-{1,2}.jsonl --output profile.json`.

Leave `profile_run` empty to train both profiles. Enter the run ID of an
earlier two-zone calibration to reuse its profile artifacts unchanged
while they are retained. This skips the calibration jobs.

Validation runs on a different instance in each zone. It replays both frozen
profiles and the bundled baseline against the same SQL. The order rotates
across rounds with paired seeds. Every SQL answer must match the first S3
run. Each round excludes one warmup and reports the median of seven runs.
The table gives median times and the median signed percentage error
relative to the midpoint of the two S3 measurements bracketing each round.
S3 spread is the median absolute difference between those measurements
divided by the same midpoint. A small difference between zones within
that spread cannot establish a placement effect. The summary also reports
late frames and worst GET header overshoot. Each simulator metrics file
includes request counts, peak concurrency, bytes and load bands. Each job removes its own S3 prefix. Download
the per-zone profiles, traces, answers and I/O metrics within 30 days.

Validation also compares a held-out sweep against the same-zone profile.
It uses identical ranges on both stores at 1, 8 and 32 concurrent GETs.
Each size and concurrency pair gets 96 GETs in each of three rounds. The
report takes the median of the three values for each metric. The raw traces
retain individual stalls that can dominate a single throughput measurement.
The 24 client trials compare the first two 4 KiB reads on a new client and
time a second key while a 1 MiB response remains open after a 1 ms body poll.
The timeout count distinguishes pending streams from immediately readable ones.
On a warmed client the trials measure a GET alongside LIST, a GET between
two entries, and a delimiter listing. These timings include SDK overhead.
They cannot isolate TCP setup or reveal S3's internal concurrency limits.
The single-page fixtures exercise buffering. Paused-clock tests cover page
boundaries and explicit connection and bandwidth limits.

The final Q6 comparison runs Vortex and Parquet in both orders, with three
fresh processes per order and backend. It includes the first timed query
after table registration and checks for independent simulator instances.

Zone names describe runner placement in the benchmark account. AWS can map
the same name to different physical zones in other accounts. A zone may
contain several data centers. These measurements cannot identify the
facility serving an individual S3 request.

For local replay, set `VORTEX_SIM_S3_ROOT` to your TPC-H data directory
containing `vortex-file-compressed/`. Extract a profile artifact into
the repository root and choose the runner zone you want to model.

```bash
echo '{"mode":"empirical","profile":"us-east-1a.json"}' > simulation.json
export VORTEX_SIM_S3_CONFIG=$PWD/simulation.json
target/release/datafusion-bench tpch --formats vortex --opt scale-factor=1.0 \
  --opt remote-data-dir=sim-s3://local/ --queries 1,6,14,19 --iterations 8
```
