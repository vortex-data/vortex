#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

if [[ ! "$ISSUE_NUMBER" =~ ^[0-9]+$ ]]; then
  echo "::error::The issue number must contain only digits"
  exit 1
fi

mkdir -p "$WORK_DIR"
echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$GITHUB_OUTPUT"

gh issue view "$ISSUE_NUMBER" --repo "$REPO" --json title,body,labels \
  > "$WORK_DIR/issue.json"

jq -r '.body // ""' "$WORK_DIR/issue.json" > "$WORK_DIR/issue.md"

if ! jq -e '[.labels[].name] | index("fuzzer")' "$WORK_DIR/issue.json" \
  > /dev/null; then
  echo "::error::Issue #$ISSUE_NUMBER does not have the 'fuzzer' label"
  exit 1
fi

# Step output must be one line
ISSUE_TITLE=$(jq -r '.title // ""' "$WORK_DIR/issue.json" | tr -d '\r\n')
echo "issue_title=$ISSUE_TITLE" >> "$GITHUB_OUTPUT"
rm "$WORK_DIR/issue.json"
