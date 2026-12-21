#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

verdict=missing
if [ -s "$WORK_DIR/review.json" ] &&
  jq -e 'type == "object"' "$WORK_DIR/review.json" > /dev/null 2>&1; then
  if jq -e '.verdict == "approve" and
    ((.checks // {}) | length > 0 and all(.[]; . == true))' \
    "$WORK_DIR/review.json" > /dev/null; then
    verdict=approve
  elif jq -e '.verdict == "approve"' "$WORK_DIR/review.json" > /dev/null; then
    verdict=checks_failed
  else
    verdict=request_changes
  fi

  if [ "$verdict" = approve ]; then
    while IFS= read -r -d '' file; do
      if [ -e "$file" ] && [ "$file" -nt "$WORK_DIR/review.json" ]; then
        echo "::warning::$file changed after the last review"
        verdict=stale
      fi
    done < <(git diff --cached --name-only -z)
  fi
fi
echo "verdict=$verdict" >> "$GITHUB_OUTPUT"

{
  echo "### Fuzz fix review: \`$verdict\`"
  if [ -s "$WORK_DIR/review.json" ]; then
    echo
    jq -r '.summary // ""' "$WORK_DIR/review.json" 2> /dev/null || true
    echo
    jq -r "$FINDINGS_JQ" "$WORK_DIR/review.json" 2> /dev/null || true
  fi
} >> "$GITHUB_STEP_SUMMARY"
echo "Review verdict: $verdict"
