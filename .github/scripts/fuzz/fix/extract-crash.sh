#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

BODY_FILE="$WORK_DIR/issue.md"

# Use only the first match
TARGET=$(printf '%s\n' "$ISSUE_TITLE" |
  sed -n 's/^Fuzzing Crash: .* in \([a-z0-9_]*\)$/\1/p' |
  head -n 1)
CRASH_FILE=$(grep -oP '(\*\*)?Crash File(\*\*)?: `\K[^`]+' \
  "$BODY_FILE" | head -n 1 || true)
ARTIFACT_URL=$(grep -oP 'https://[^\s)]+/artifacts/[0-9]+' "$BODY_FILE" |
  head -n 1 || true)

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

URL_PREFIX="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/"
URL_SUFFIX="${ARTIFACT_URL#"$URL_PREFIX"}"

if [[ "$ARTIFACT_URL" != "$URL_PREFIX"* ]] ||
  [[ ! "$URL_SUFFIX" =~ ^([0-9]+)/artifacts/([0-9]+)$ ]]; then
  echo "::error::The issue has no artifact URL," \
    "or the URL is not an artifact of this repository"
  exit 1
fi

RUN_ID="${BASH_REMATCH[1]}"
ARTIFACT_ID="${BASH_REMATCH[2]}"
RSS_LIMIT_MB=0
if [[ "$CRASH_FILE" == oom-* ]]; then
  RSS_LIMIT_MB=2048
fi

{
  echo "target=$TARGET"
  echo "crash_file=$CRASH_FILE"
  echo "artifact_id=$ARTIFACT_ID"
  echo "rss_limit_mb=$RSS_LIMIT_MB"
} >> "$GITHUB_OUTPUT"
echo "Extracted: target=$TARGET, crash_file=$CRASH_FILE, run=$RUN_ID," \
  "artifact=$ARTIFACT_ID, rss_limit_mb=$RSS_LIMIT_MB"
