#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

BODY_FILE="$WORK_DIR/issue.md"

META=$(grep -oP '<!-- fuzz \K\{.*\}(?= -->)' "$BODY_FILE" | tail -n 1 || true)
field() {
  jq -r --arg name "$1" '.[$name] // empty' <<< "$META" 2> /dev/null || true
}
TARGET=$(field target)
CRASH_FILE=$(field file)
ARTIFACT_ID=$(field artifact)

if [[ ! "$TARGET" =~ ^[a-z0-9_]+$ ]] ||
  [[ ! -f "fuzz/fuzz_targets/$TARGET.rs" ]]; then
  echo "::error::The issue has no target," \
    "or the target is not a fuzz target of this repository"
  exit 1
fi

# libFuzzer names a crash file <kind>-<hash>
if [[ ! "$CRASH_FILE" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "::error::The issue has no crash file name, or the name is not valid"
  exit 1
fi

if [[ ! "$ARTIFACT_ID" =~ ^[0-9]+$ ]]; then
  echo "::error::The issue has no artifact number"
  exit 1
fi

RSS_LIMIT_MB=0
if [[ "$CRASH_FILE" == oom-* ]]; then
  RSS_LIMIT_MB=2048
fi

SANITIZER=none
[[ "$TARGET" != file_corruption* ]] || SANITIZER=address
echo "SANITIZER=$SANITIZER" >> "$GITHUB_ENV"

{
  echo "target=$TARGET"
  echo "crash_file=$CRASH_FILE"
  echo "artifact_id=$ARTIFACT_ID"
  echo "rss_limit_mb=$RSS_LIMIT_MB"
} >> "$GITHUB_OUTPUT"
echo "Extracted: target=$TARGET, crash_file=$CRASH_FILE," \
  "artifact=$ARTIFACT_ID, rss_limit_mb=$RSS_LIMIT_MB"
