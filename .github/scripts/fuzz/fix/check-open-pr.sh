#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

url=$(gh pr list --repo "$REPO" --head "fuzzer-fix/issue-$ISSUE_NUMBER" \
  --state open --json url --jq '.[0].url // ""')
if [ -n "$url" ]; then
  echo "::notice::Issue #$ISSUE_NUMBER already has an open fix pull request:" \
    "$url"
  echo "exists=true" >> "$GITHUB_OUTPUT"
  echo "url=$url" >> "$GITHUB_OUTPUT"
else
  echo "exists=false" >> "$GITHUB_OUTPUT"
fi
