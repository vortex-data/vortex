#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

SANITIZER=none
[[ "$TARGET" != file_corruption* ]] || SANITIZER=address

prompt=$(< "$(dirname "$0")/prompt.md")
names="ISSUE_NUMBER TARGET CRASH_FILE_PATH RSS_LIMIT_MB REPRO_SUMMARY WORK_DIR SANITIZER"
for name in $names; do
  prompt=${prompt//"\${$name}"/${!name}}
done

delimiter="PROMPT_$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
{
  echo "text<<$delimiter"
  printf '%s\n' "$prompt"
  echo "$delimiter"
} >> "$GITHUB_OUTPUT"
