#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
#
# Runs the cross-engine comparison on local disk: DataFusion on Vortex (scan V1), Parquet and
# Lance, and DuckDB on Parquet and its own format. Run it periodically, not for every experiment.
#
#   engines.sh <label> <suite> [suite arguments...]
#
# Results go to $OUT (default /data/results) as <label>-<suite>-nvme-<engine>-<format>.jsonl.
set -uo pipefail
label=$1 suite=$2
shift 2
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=${CARGO_TARGET_DIR:-$root/target}/release_debug
out=${OUT:-/data/results}
iters=${ITERATIONS:-5}
mkdir -p "$out"
cd "$root"
run() {
  local name=$label-$suite-nvme-$1
  shift
  rm -f "$out/$name.jsonl"
  "$@" -i "$iters" -d gh-json -o "$out/$name.jsonl" >"$out/$name.log" 2>&1 || echo "$name failed: see $out/$name.log"
}
run df-vortex-v1 "$bin/datafusion-bench" "$suite" --formats vortex --scan-v1 true --hide-progress-bar "$@"
run df-parquet "$bin/datafusion-bench" "$suite" --formats parquet --hide-progress-bar "$@"
run df-lance "$bin/lance-bench" "$suite" "$@"
run duckdb-parquet "$bin/duckdb-bench" "$suite" --formats parquet --hide-progress-bar "$@"
run duckdb-duckdb "$bin/duckdb-bench" "$suite" --formats duckdb --hide-progress-bar "$@"
