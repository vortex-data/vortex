#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

count=$(
  gh api --paginate "repos/$REPO/issues/$ISSUE_NUMBER/comments?since=$SINCE" \
    | jq -s --arg login "$BOT_LOGIN" \
      '[.[][] | select(.user.login == $login)] | length'
)
if [ "$count" -eq 0 ]; then
  echo "::warning::Claude posted no comment on issue #$ISSUE_NUMBER" \
    "during this run."
fi
