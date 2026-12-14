#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

RUST_SYSROOT="$(rustc +$NIGHTLY_TOOLCHAIN --print sysroot)"
RUST_HOST="$(rustc +$NIGHTLY_TOOLCHAIN --print host-tuple)"
LLVM_TOOLS_BIN="${RUST_SYSROOT}/lib/rustlib/${RUST_HOST}/bin"
# cargo-fuzz needs this to merge coverage
LLVM_PROFDATA="${LLVM_TOOLS_BIN}/llvm-profdata"
if [ ! -f "$LLVM_PROFDATA" ]; then
  echo "::error::llvm-profdata not found at $LLVM_PROFDATA"
  echo "Listing bin directory:"
  ls -la "$LLVM_TOOLS_BIN" || echo "Directory does not exist"
  exit 1
fi
echo "Found llvm-profdata at $LLVM_PROFDATA"
