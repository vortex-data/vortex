#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

shopt -s nullglob
status=0
fix_issue=""
# GitHub's issue listing lags issue creation by several seconds, so a listing made
# right after this run opens an issue misses it, and the parallel fuzzing jobs'
# copies of one crash would each open their own issue. Issues this run opens are
# kept here and always take part in the duplicate check.
echo '[]' > created_issues.json
for log in logs/fuzz_repro/*.log; do
  crash=$(basename "$log" .log)
  python3 -m fuzz_report extract "$log" \
    --crash-dir crash_artifacts --crash-name "$crash" -o crash_info.json
  jq -e '.error_variant != "unknown" or .panic_message != "unknown"' crash_info.json \
    > /dev/null || continue
  gh issue list --repo "$REPO" --label fuzzer --state open \
    --json number,title,body,url --limit 100 > open_issues.json
  jq -s 'add' open_issues.json created_issues.json > fuzzer_issues.json
  GITHUB_OUTPUT=/dev/null python3 -m fuzz_report check-duplicate \
    crash_info.json fuzzer_issues.json -o dedup_result.json
  : > report_output
  GITHUB_OUTPUT=report_output python3 -m fuzz_report report crash_info.json \
    --repo "$REPO" --dedup-result dedup_result.json \
    -v "FUZZ_TARGET=$FUZZ_TARGET" -v "FUZZ_NAME=$FUZZ_NAME" \
    -v "EXTRA_CARGO_ARGS=${EXTRA_CARGO_ARGS:-}" -v "CRASH_FILE=$crash" \
    -v "BRANCH=$BRANCH" -v "COMMIT=$COMMIT" -v "ARTIFACT_URL=$ARTIFACT_URL" || status=1
  if grep -q "^issue_created=true" report_output; then
    jq --argjson number "$(sed -n 's/^issue_number=//p' report_output)" \
      --rawfile body issue_body.md \
      '. + [{number: $number, title: "", body: $body, url: ""}]' \
      created_issues.json > created_issues.json.tmp
    mv created_issues.json.tmp created_issues.json
    if [ ! -f new_crash_info.json ]; then
      cp crash_info.json new_crash_info.json
      cat report_output >> "$GITHUB_OUTPUT"
    fi
  fi
  if [ -z "$fix_issue" ] && grep -q "^needs_fix=true" report_output; then
    fix_issue=$(sed -n 's/^issue_number=//p' report_output)
    if [ -n "$fix_issue" ]; then
      echo "fix_issue_number=$fix_issue" >> "$GITHUB_OUTPUT"
    fi
  fi
  grep -E "^(validation_failed|missing_variables)=" report_output >> "$GITHUB_OUTPUT" || true
done
exit "$status"
