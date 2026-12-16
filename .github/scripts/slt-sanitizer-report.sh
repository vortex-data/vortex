#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

title="Nightly SLT failures with sanitizer"
run_url="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
body="[Run]($run_url) failed on \`$GITHUB_SHA\`."

existing=$(gh issue list --state open --search "in:title \"$title\"" \
    --json number --jq '.[0].number // empty')
if [ -n "$existing" ]; then
    gh issue comment "$existing" --body "$body"
else
    gh issue create --title "$title" --label bug --body "$body"
fi
