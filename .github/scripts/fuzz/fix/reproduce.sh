#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

SANITIZER=none
[[ "$TARGET" != file_corruption* ]] || SANITIZER=address

RUST_BACKTRACE=full timeout 120s \
  cargo +$NIGHTLY_TOOLCHAIN fuzz run --dev "--sanitizer=$SANITIZER" \
  "$TARGET" "$CRASH_FILE_PATH" -- -runs=1 \
  "-rss_limit_mb=$RSS_LIMIT_MB" \
  --corruption-files=fuzz/corruption_files \
  2>&1 | tee "$WORK_DIR/crash_reproduction.log"
exit_code=${PIPESTATUS[0]}

if [ "$exit_code" -eq 0 ]; then
  echo "::notice::Can't reproduce crash"
  echo "crash_reproduced=false" >> "$GITHUB_OUTPUT"
  exit 0
fi

echo "crash_reproduced=true" >> "$GITHUB_OUTPUT"
if [ "$exit_code" -eq 124 ]; then
  echo "Input hangs: no result within 120 seconds"
  echo "repro_summary=did not finish within 120 seconds," \
    "so this is a hang, not a panic" >> "$GITHUB_OUTPUT"
else
  echo "Crash reproduced (exit code $exit_code)"
  echo "repro_summary=crashed with exit code $exit_code" >> "$GITHUB_OUTPUT"
fi
