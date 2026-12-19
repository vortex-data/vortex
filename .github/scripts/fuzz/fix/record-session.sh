#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

if [ -z "$EXECUTION_FILE" ] || [ ! -s "$EXECUTION_FILE" ]; then
  echo "### Claude session: no execution log" >> "$GITHUB_STEP_SUMMARY"
  exit 0
fi
echo "execution_file=$EXECUTION_FILE" >> "$GITHUB_OUTPUT"
jq -r '
  ([.[] | select(.type == "result")] | last // {}) as $r
  | "### Claude session",
    "",
    "- Result: \($r.subtype // "unknown")"
      + "\(if $r.is_error then " (error)" else "" end)",
    "- Turns: \($r.num_turns // "?")",
    "- Duration: \((($r.duration_ms // 0) / 60000 | floor)) min",
    "- Permission denials: \($r.permission_denials // [] | length)",
    ($r.permission_denials // [] | .[]
      | "  - `\(.tool_name)`: `\(.tool_input | tostring | .[0:200])`")
' "$EXECUTION_FILE" >> "$GITHUB_STEP_SUMMARY" ||
  echo "Could not summarize $EXECUTION_FILE"
