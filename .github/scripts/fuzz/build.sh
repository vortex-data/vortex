#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

mkdir -p fuzz-binaries

FEATURES_FLAG=()
if [ -n "${EXTRA_FEATURES:-}" ]; then
  FEATURES_FLAG=(--features "$EXTRA_FEATURES")
fi
TARGET_FLAG=(--bins)
if [ -n "${FUZZ_TARGET:-}" ]; then
  TARGET_FLAG=(--bin "$FUZZ_TARGET")
fi

# Instrumenting only workspace crates makes fuzzer ~30% faster
HOST=$(rustc "+$NIGHTLY_TOOLCHAIN" -vV | sed -n 's/^host: //p')
SANCOV=(
  -Cpasses=sancov-module
  -Cllvm-args=-sanitizer-coverage-level=4
  -Cllvm-args=-sanitizer-coverage-inline-8bit-counters
  -Cllvm-args=-sanitizer-coverage-pc-table
  -Cllvm-args=-sanitizer-coverage-trace-compares
)
if [[ "$HOST" == *-linux-* ]]; then
  SANCOV+=(-Cllvm-args=-sanitizer-coverage-stack-depth)
fi
SANCOV_TOML=$(printf '"%s",' "${SANCOV[@]}")

BUILD_START=$SECONDS
RUSTFLAGS="--cfg fuzzing -Cllvm-args=-simplifycfg-branch-fold-threshold=0 \
-Zsanitizer=address -Cdebug-assertions -Ccodegen-units=1 ${RUSTFLAGS:-}" \
  cargo "+$NIGHTLY_TOOLCHAIN" build -Zprofile-rustflags --release \
  --manifest-path fuzz/Cargo.toml --target "$HOST" \
  --config 'profile.release.debug="line-tables-only"' \
  --config "profile.release.rustflags=[${SANCOV_TOML%,}]" \
  --config 'profile.release.package."*".rustflags=[]' \
  --config 'profile.release.build-override.rustflags=[]' \
  "${FEATURES_FLAG[@]}" "${TARGET_FLAG[@]}"
echo "Fuzzer compilation took $((SECONDS - BUILD_START))s"

find "target/$HOST/release" -maxdepth 1 -type f -perm -u+x \
  -exec install -m 755 -t fuzz-binaries {} +
