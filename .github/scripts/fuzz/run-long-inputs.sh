#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

CORPUS_DIR="fuzz/corpus/${FUZZ_NAME}"
ARTIFACTS="fuzz/artifacts/${FUZZ_NAME}"
SCRATCH=$(mktemp -d)
mkdir -p "$ARTIFACTS"

RUST_BACKTRACE=1 \
  timeout --signal=INT --kill-after=60 "$((LONG_INPUTS_TIME + 480))" \
  "$GITHUB_WORKSPACE/fuzz-binaries/$FUZZ_TARGET" "$SCRATCH" "$CORPUS_DIR" \
  "-fork=$FUZZ_JOBS" -ignore_crashes=1 -ignore_timeouts=1 -ignore_ooms=1 \
  -len_control=0 -max_len=16384 "-max_total_time=$LONG_INPUTS_TIME" \
  "-rss_limit_mb=${RSS_LIMIT_MB:-2048}" -print_final_stats=1 -print_funcs=0 \
  --corruption-files=fuzz/corruption_files -artifact_prefix="$ARTIFACTS/" \
  2>&1 | tee -a fuzz_output.log
