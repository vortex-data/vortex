#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

read -r -a FUZZ_ENV <<< "$EXTRA_ENV"
read -r -a FUZZ_FLAGS <<< "${EXTRA_FLAGS:-}"
FUZZ_FLAGS+=(--corruption-files=fuzz/corruption_files)

CORPUS_DIR="fuzz/corpus/${FUZZ_NAME}"
CORPUS_KEY="${FUZZ_NAME}_corpus.tar.zst"
CORPUS_ETAG_FILE="$RUNNER_TEMP/${FUZZ_NAME}.etag"
ARTIFACTS="fuzz/artifacts/${FUZZ_NAME}"
mkdir -p "$ARTIFACTS"

corpus_size() {
  find "$CORPUS_DIR" -type f | wc -l
}

checkpoint_loop() {
  local saved current
  saved=$(corpus_size)
  while sleep 900; do
    current=$(corpus_size)
    [ "$current" -eq "$saved" ] && continue
    echo "Checkpointing $current corpus entries for $FUZZ_NAME"
    if .github/scripts/checkpoint-fuzz-corpus.sh \
      "$CORPUS_DIR" "$CORPUS_KEY" "$CORPUS_ETAG_FILE"; then
      saved=$current
    else
      echo "::warning::Unable to checkpoint the $FUZZ_NAME corpus"
    fi
  done
}
checkpoint_loop &
trap "kill $! 2>/dev/null || true" EXIT

# A scheduled run must finish before the next cron slot, however late GitHub
# started it, so cap the budget at the time left until 10 minutes before that slot.
# libFuzzer treats -max_total_time=0 as unlimited, so the budget stays at least 60.
if [ "${CYCLE_HOURS:-0}" -gt 0 ]; then
  CYCLE_SECS=$((CYCLE_HOURS * 3600))
  NOW=$(date -u +%s)
  NEXT_SLOT=$(((NOW / CYCLE_SECS + 1) * CYCLE_SECS))
  REMAINING=$((NEXT_SLOT - NOW - 600))
  if [ "$REMAINING" -lt "$MAX_TIME" ]; then
    MAX_TIME=$((REMAINING > 60 ? REMAINING : 60))
    echo "Capping fuzz time at ${MAX_TIME}s to finish before the next scheduled run"
  fi
fi

# Fork mode replays the saved corpus to establish coverage, then replaces failed
# workers without ending exploration. Artifacts still fail the job after the budget.
FORK_FLAGS=("-fork=$FUZZ_JOBS" -ignore_crashes=1 -ignore_timeouts=1 -ignore_ooms=1)

start_fuzzer() {
  local budget=$1
  shift
  env "${FUZZ_ENV[@]}" RUST_BACKTRACE=1 \
    timeout --signal=INT --kill-after=60 "$((budget + 480))" \
    "$GITHUB_WORKSPACE/fuzz-binaries/$FUZZ_TARGET" "$CORPUS_DIR" \
    "${FORK_FLAGS[@]}" "-max_total_time=$budget" "-rss_limit_mb=${RSS_LIMIT_MB:-2048}" \
    -print_final_stats=1 "${FUZZ_FLAGS[@]}" \
    -artifact_prefix="$ARTIFACTS/" \
    "$@" > >(tee -a fuzz_output.log) 2>&1 &
  FUZZ_PID=$!
}

# Fuzzer occasionally generates slow inputs (>10s execution for each).
# Retain them in corpus but don't count in MAX_ERRORS.
failing_inputs() {
  find "$ARTIFACTS" -type f \( -name "crash-*" -o -name "leak-*" -o -name "timeout-*" -o -name "oom-*" \)
}

MAX_ERRORS=20
: > fuzz_output.log
start_fuzzer "$MAX_TIME"
if [ "${SEED_MERGE_TIMEOUT:-0}" -gt 0 ]; then
  sleep "$SEED_MERGE_TIMEOUT"
  if kill -0 "$FUZZ_PID" 2>/dev/null && ! grep -q "starting to fuzz" fuzz_output.log; then
    echo "Corpus processing timeout. Restarting without processing the corpus"
    kill -KILL -- "-$FUZZ_PID" || true
    RESTART_BUDGET=$((MAX_TIME - SEED_MERGE_TIMEOUT > 60 ? MAX_TIME - SEED_MERGE_TIMEOUT : 60))
    start_fuzzer "$RESTART_BUDGET" -keep_seed=1
  fi
fi

while kill -0 "$FUZZ_PID" 2>/dev/null; do
  if [ "$(failing_inputs | wc -l)" -gt "$MAX_ERRORS" ]; then
    echo "Found $MAX_ERRORS errors, stopping"
    kill -INT -- "-$FUZZ_PID" || true
    break
  fi
  sleep 5
done

FUZZ_STATUS=0
wait "$FUZZ_PID" || FUZZ_STATUS=$?

find "$ARTIFACTS" -name "slow-unit-*" -printf "::error::Slow input %f\n"
failing_inputs | sed "s|.*-|$CORPUS_DIR/|" | xargs -r rm -f
exit "$FUZZ_STATUS"
