#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

verdict=missing
if [ -s "$REVIEW_FILE" ] &&
  jq -e 'type == "object"' "$REVIEW_FILE" > /dev/null 2>&1; then
  if jq -e '.verdict == "approve" and
    ((.checks // {}) | length > 0 and all(.[]; . == true))' \
    "$REVIEW_FILE" > /dev/null; then
    verdict=approve
  elif jq -e '.verdict == "approve"' "$REVIEW_FILE" > /dev/null; then
    verdict=checks_failed
  else
    verdict=request_changes
  fi

  if [ "$verdict" = approve ]; then
    while IFS= read -r -d '' file; do
      if [ -e "$file" ] && [ "$file" -nt "$REVIEW_FILE" ]; then
        echo "::warning::$file changed after the last review"
        verdict=stale
      fi
    done < <(git diff --cached --name-only -z)
  fi
fi
echo "verdict=$verdict" >> "$GITHUB_OUTPUT"

{
  echo "### Fuzz fix review: \`$verdict\`"
  if [ -s "$REVIEW_FILE" ]; then
    echo
    jq -r '.summary // ""' "$REVIEW_FILE" 2> /dev/null || true
    echo
    jq -r "$FINDINGS_JQ" "$REVIEW_FILE" 2> /dev/null || true
  fi
} >> "$GITHUB_STEP_SUMMARY"
echo "Review verdict: $verdict"
