#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail
shopt -s nullglob

# The workflow accepts space-separated KEY=VALUE pairs.
read -r -a FUZZ_ENV <<< "$EXTRA_ENV"

ARTIFACTS="fuzz/artifacts/$FUZZ_NAME"
REPRODUCED=$(mktemp)
mkdir -p fuzz_repro

reproduce() {
  local name
  name=$(basename "$1")
  if env "${FUZZ_ENV[@]}" RUST_BACKTRACE=1 timeout --kill-after=10 600 \
    "$GITHUB_WORKSPACE/fuzz-binaries/$FUZZ_TARGET" "$1" "-rss_limit_mb=${RSS_LIMIT_MB:-2048}" \
    --corruption-files=fuzz/corruption_files > "fuzz_repro/$name.log" 2>&1; then
    echo "::warning::$name did not reproduce"
  else
    echo "$name" >> "$REPRODUCED"
  fi
}

CRASHES=("$ARTIFACTS"/crash-* "$ARTIFACTS"/leak-* "$ARTIFACTS"/timeout-* "$ARTIFACTS"/oom-*)
for crash in "${CRASHES[@]:0:21}"; do
  while [ "$(jobs -rp | wc -l)" -ge "${REPRO_JOBS:-1}" ]; do
    wait -n
  done
  reproduce "$crash" &
done
wait
tail -n +1 fuzz_repro/*.log
[ ! -s "$REPRODUCED" ]
