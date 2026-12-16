#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

COUNT=$(
  find fuzz/artifacts -type f \
    \( -name "crash-*" -o -name "leak-*" \
    -o -name "timeout-*" -o -name "oom-*" \) \
    2>/dev/null | wc -l
)
echo "Found $COUNT crashes"
if [ "$COUNT" -gt 0 ]; then
  echo "crashes_found=true" >> "$GITHUB_OUTPUT"
else
  echo "crashes_found=false" >> "$GITHUB_OUTPUT"
fi
