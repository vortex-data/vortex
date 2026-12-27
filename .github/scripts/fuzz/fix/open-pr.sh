#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

existing_pr="$(
  gh pr list --repo "$REPO" --head "$BRANCH_NAME" --state open \
    --json url --jq '.[0].url // ""'
)"

if [[ -n "$existing_pr" ]]; then
  echo "Pull request already exists: $existing_pr"
  echo "url=$existing_pr" >> "$GITHUB_OUTPUT"
  exit 0
fi

# Don't use "Closes" because a nightly fuzzer run will close the issue
# if it's not reproduced
summary="$(jq -r '(.summary | strings // "") | gsub("^\\s+|\\s+$"; "")' \
  "$WORK_DIR/review.json")"
{
  echo "- Tracking Issue: #$ISSUE_NUMBER"
  if [[ -n "$summary" ]]; then
    echo
    echo "$summary"
  fi
  echo
  echo "AI assistance: Claude ([run]($RUN_URL))."
} > "$WORK_DIR/pr-body.md"

gh label create "fuzzer-fix" --repo "$REPO" \
  --color "b60205" \
  --description "A fix auto-generated from a fuzzer issue" \
  2>/dev/null || true

pr_url="$(
  gh pr create \
    --repo "$REPO" \
    --draft \
    --base "$BASE_BRANCH" \
    --head "$BRANCH_NAME" \
    --title "$PR_TITLE" \
    --body-file "$WORK_DIR/pr-body.md" \
    --label "fuzzer-fix" \
    --label "changelog/fix"
)"
echo "Created draft pull request: $pr_url"
echo "url=$pr_url" >> "$GITHUB_OUTPUT"

findings="$(jq -r "$FINDINGS_JQ" "$WORK_DIR/review.json")"
if [[ -n "$findings" ]]; then
  {
    echo "Review nits from \`fuzz-fix-review\`:"
    echo
    echo "$findings"
  } > "$WORK_DIR/pr-nits.md"
  gh pr comment "$pr_url" --repo "$REPO" --body-file "$WORK_DIR/pr-nits.md" \
    || echo "::warning::Could not post review findings on $pr_url"
fi
