#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

mkdir -p "$WORK_DIR"
out="$WORK_DIR/status.md"
fix_state=done

if [ "$JOB_STATUS" = cancelled ]; then
  state="cancelled"
  fix_state=retry
  detail="The run was cancelled before it finished, so it opened no pull"
  detail+=" request."
elif [ -n "$OPEN_PR_URL" ]; then
  state="skipped"
  detail="This issue already has an open fix pull request, $OPEN_PR_URL,"
  detail+=" so no new attempt was made."
elif [ "$EXTRACT_OUTCOME" = failure ]; then
  state="failed"
  detail=$(cat <<'EOF'
The attempt could not start, because this issue does not have the crash details
it needs. It reads them from the line that the fuzz pipeline's report adds to
the end of the issue body:

```
<!-- fuzz {"key": .., "target": .., "file": .., "run": .., "artifact": ..} -->
```

Only a pipeline run produces this artifact, so a crash found outside the
pipeline (for example, a local `cargo fuzz` run) cannot be fixed here. Please
investigate and fix it directly.
EOF
  )
elif [ "$MISSING_IN_ARTIFACT" = true ]; then
  state="failed"
  detail="The crash file \`$CRASH_FILE\` was not found in artifact"
  detail+=" \`$ARTIFACT_ID\`, so no fix could be attempted."
elif [ "$CRASH_REPRODUCED" = false ]; then
  state="no fix needed"
  detail=$(cat <<EOF
The crash input \`$CRASH_FILE\` no longer crashes the \`$TARGET\` fuzz target at
\`$GITHUB_SHA\`, so no fix was attempted. It was probably fixed by a recent
commit.

\`\`\`bash
cargo +$NIGHTLY_TOOLCHAIN fuzz run --dev --sanitizer=$SANITIZER $TARGET \\
  <crash file> -- -runs=1 -rss_limit_mb=$RSS_LIMIT_MB \\
  --corruption-files=fuzz/corruption_files
\`\`\`

The nightly retest closes this issue if the input keeps passing. If the crash is
non-deterministic, it needs a person to investigate.
EOF
  )
elif [ -n "$PR_URL" ]; then
  state="succeeded"
  detail="The fix passed the \`fuzz-fix-review\` skill, and a draft pull"
  detail+=" request is open: $PR_URL"
elif [ "$HAS_CHANGES" = true ] && [ "$VERDICT" != approve ]; then
  case "$VERDICT" in
    request_changes)
      reason="The reviewer requested changes that were not resolved."
      ;;
    checks_failed)
      reason="The reviewer approved, but reported a failed or skipped check."
      ;;
    stale)
      reason="Files changed after the last review, so the approval no longer"
      reason+=" applies."
      ;;
    *)
      reason="No review verdict was written, so the fix was never reviewed."
      ;;
  esac
  state="failed"
  fix_state=retry
  detail="No pull request was opened for the proposed fix"
  detail+=" (verdict: \`${VERDICT:-missing}\`). $reason The patch and any"
  detail+=" review are in the [run artifacts](${UNAPPROVED_URL:-$RUN_URL})."
elif [ "$CLAUDE_OUTCOME" = failure ] && [ "$HAS_CHANGES" != true ]; then
  state="failed"
  fix_state=retry
  detail="The fix session failed before it changed any code. The run has the"
  detail+=" cause; its summary lists the session's turns and any denied tool"
  detail+=" calls."
elif [ "$CLAUDE_OUTCOME" = success ] && [ "$CRASH_REPRODUCED" = true ] &&
  [ "$HAS_CHANGES" = false ]; then
  state="no fix"
  detail="The session changed no code. Its summary below explains why a person"
  detail+=" needs to fix the crash."
else
  state="failed"
  fix_state=retry
  detail="A step of the run failed. The run log has the cause."
fi

summary="$WORK_DIR/comment.md"
if [ -n "$CLAUDE_OUTCOME" ] && [ "$CLAUDE_OUTCOME" != skipped ] &&
  [ ! -s "$summary" ]; then
  echo "::warning::Claude wrote no summary for issue #$ISSUE_NUMBER."
fi

{
  echo "## Fuzzer fix: $state"
  echo
  echo "$detail"
  echo
  if [ -s "$summary" ]; then
    head -c 60000 "$summary" | sed 's/<!--//g'
    echo
  fi
  echo "[Run $GITHUB_RUN_ID, attempt $GITHUB_RUN_ATTEMPT]($RUN_URL) ·" \
    "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo
  echo "<!-- fuzzer-fix-state: $fix_state -->"
} > "$out"
echo "file=$out" >> "$GITHUB_OUTPUT"
