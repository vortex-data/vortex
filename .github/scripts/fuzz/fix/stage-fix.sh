#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

git add -A
git reset -q -- '*Cargo.lock' 2> /dev/null || true

if git diff --cached --quiet; then
  echo "has_changes=false" >> "$GITHUB_OUTPUT"
else
  git diff --cached --stat
  echo "has_changes=true" >> "$GITHUB_OUTPUT"
fi
