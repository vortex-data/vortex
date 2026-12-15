#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

# Use artifact ID instead of name because a fuzz workflow rerun uploads another
# artifact with same name
gh api "repos/$REPO/actions/artifacts/$ARTIFACT_ID/zip" \
  > "$WORK_DIR/crash-artifact.zip"

mkdir -p "$WORK_DIR/crash"
crash_path=""
for member in "$TARGET/$CRASH_FILE" "$CRASH_FILE"; do
  if unzip -q -n "$WORK_DIR/crash-artifact.zip" "$member" \
    -d "$WORK_DIR/crash" 2> /dev/null; then
    crash_path="$WORK_DIR/crash/$member"
    break
  fi
done
rm "$WORK_DIR/crash-artifact.zip"

# crash file can't be a symbolic link
if [ -z "$crash_path" ] || [ ! -f "$crash_path" ] || [ -L "$crash_path" ]; then
  echo "missing_in_artifact=true" >> "$GITHUB_OUTPUT"
  echo "::error::Crash file $CRASH_FILE not found in artifact $ARTIFACT_ID"
  exit 1
fi

echo "crash_file_path=$crash_path" >> "$GITHUB_OUTPUT"
