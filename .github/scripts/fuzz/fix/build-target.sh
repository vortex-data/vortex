#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

[[ "$TARGET" != file_corruption* ]] ||
  curl -fsSL https://ci.vortex.dev/file_corruption_files.tar.zst |
  tar --zstd -x
SANITIZER=none
[[ "$TARGET" != file_corruption* ]] || SANITIZER=address
# debug is faster to compile, debug assertions catch more errors
if ! cargo +$NIGHTLY_TOOLCHAIN fuzz build --dev "--sanitizer=$SANITIZER" "$TARGET" \
  2>&1 | tee "$WORK_DIR/fuzzer_build.log"; then
  echo "::error::Fuzz target $TARGET failed to build"
  tail -50 "$WORK_DIR/fuzzer_build.log"
  exit 1
fi
