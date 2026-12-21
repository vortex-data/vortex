#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

timeout --signal=INT --kill-after=60 "$((LONG_INPUTS_TIME + 480))" \
  "fuzz-binaries/$FUZZ_TARGET" "$(mktemp -d)" "fuzz/corpus/$FUZZ_TARGET" \
  "-fork=$FUZZ_JOBS" -ignore_crashes=1 -ignore_timeouts=1 -ignore_ooms=1 \
  -len_control=0 -max_len=16384 "-max_total_time=$LONG_INPUTS_TIME" \
  -print_funcs=0 \
  "-artifact_prefix=fuzz/artifacts/$FUZZ_TARGET/" 2>&1 | tee -a fuzz_output.log
