#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

# claude-code-action only auto-creates a branch when it has an issue/PR event
git config user.name "vortex-claude[bot]"
git config user.email "274007616+vortex-claude[bot]@users.noreply.github.com"

branch="fuzzer-fix/issue-${ISSUE_NUMBER}"
git checkout -b "$branch"

pr_title="$(jq -r '(.title | strings // "") | gsub("^\\s+|\\s+$"; "")
  | split("\n")[0] // ""' "$WORK_DIR/review.json" | tr -d '\r\n')"
if [[ -z "$pr_title" ]]; then
  crash_desc="${ISSUE_TITLE#Fuzzing Crash: }"
  pr_title="Fix $crash_desc (#$ISSUE_NUMBER)"
fi
git commit -s \
  -m "$pr_title" \
  -m "Tracking Issue: #$ISSUE_NUMBER"

git push --force \
  "https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git" \
  "HEAD:refs/heads/$branch"

echo "branch=$branch" >> "$GITHUB_OUTPUT"
echo "title=$pr_title" >> "$GITHUB_OUTPUT"
