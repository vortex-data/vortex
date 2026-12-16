#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
#
# Runs one DataFusion suite for the list layout experiments and writes gh-json results.
#
#   bench.sh <label> <suite> <nvme|s3> <v1|v2> [datafusion-bench arguments...]
#
# DATA=<name> reads the copies in /data/bench-<name>, such as DATA=flat for the ones written
# without the list layout (VORTEX_BENCH_LIST_LAYOUT=0); the default, DATA=list, reads
# vortex-bench/data.
#
# Results go to $OUT (default /data/results) as <label>-<suite>-<storage>-<scan>.jsonl. On s3 the
# data is served by the latency simulator from RAM with the profile learned from CI's S3 traces,
# and a manifest with the GET count and bytes read is written beside the results.
set -euo pipefail
label=$1 suite=$2 storage=$3 scan=$4
shift 4
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=${CARGO_TARGET_DIR:-$root/target}/release_debug
out=${OUT:-/data/results}
data=${DATA:-list}
name=$label-$suite-$storage-$scan-$data
if [ "$data" != list ]; then export VORTEX_BENCH_DATA_DIR=/data/bench-$data; fi
mkdir -p "$out"
rm -f "$out/$name.jsonl" "$out/$name.manifest.json" "$out/$name.manifest.md"
case $scan in v1) v1=true ;; v2) v1=false ;; *) echo "scan must be v1 or v2" >&2; exit 2 ;; esac
# BENCH_BIN=<path> runs another build of datafusion-bench, such as another branch's.
# CORES=<n> confines the benchmark, not the simulator, to the first n cores. The peak resident
# memory of the benchmark process goes to stderr as `maxrss_kb <n>`.
pin=()
if [ -n "${CORES:-}" ]; then pin=(taskset -c "0-$((CORES - 1))"); fi
# The benchmark process alone runs under a memory limit (MEM, default 45G), so that one that
# grows without bound is killed and the machine is not. Files warmed beforehand stay cached.
cmd=(systemd-run --user --scope -q -p "MemoryMax=${MEM:-45G}" -p MemorySwapMax=0
  /usr/bin/time -f "maxrss_kb %M" "${pin[@]}" "${BENCH_BIN:-$bin/datafusion-bench}" "$suite" --formats "${FORMATS:-vortex}" --scan-v1 "$v1"
  -i "${ITERATIONS:-5}" --hide-progress-bar -d gh-json -o "$out/$name.jsonl" "$@")
cd "$root"
case $storage in
  nvme) "${cmd[@]}" ;;
  s3)
    python3 benchmarks/s3/run.py --profile "${PROFILE:-benchmarks/s3/profiles/ci-us-east-1-c8gd16.json}" \
      --server "$bin/s3-simulate" --kind sql --data-root "${S3_ROOT:-/data/s3root}/$data/$suite" \
      --output "$out/$name.manifest.json" -- "${cmd[@]}"
    ;;
  *) echo "storage must be nvme or s3" >&2; exit 2 ;;
esac
