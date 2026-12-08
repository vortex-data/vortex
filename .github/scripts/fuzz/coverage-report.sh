#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -e

COVERAGE_DIR="fuzz/coverage/$FUZZ_TARGET"
RUST_SYSROOT="$(rustc +$NIGHTLY_TOOLCHAIN --print sysroot)"
RUST_HOST="$(rustc +$NIGHTLY_TOOLCHAIN --print host-tuple)"
LLVM_TOOLS_BIN="${RUST_SYSROOT}/lib/rustlib/${RUST_HOST}/bin"
FUZZ_BIN="target/${RUST_HOST}/coverage/${RUST_HOST}/release/$FUZZ_TARGET"

if [ ! -f "$FUZZ_BIN" ]; then
  echo "::error::Fuzz binary not found at $FUZZ_BIN"
  echo "Searching for binary in target directories..."
  find target -name "$FUZZ_TARGET" -type f 2>/dev/null || true
  exit 1
fi

echo "Using fuzz binary: $FUZZ_BIN"

"$LLVM_TOOLS_BIN/llvm-cov" show "$FUZZ_BIN" \
  --format=html \
  --instr-profile="$COVERAGE_DIR/coverage.profdata" \
  --ignore-filename-regex='(\.cargo|rustc|registry)' \
  --output-dir=coverage_html/

"$LLVM_TOOLS_BIN/llvm-cov" report "$FUZZ_BIN" \
  --instr-profile="$COVERAGE_DIR/coverage.profdata" \
  --ignore-filename-regex='(\.cargo|rustc|registry)'
