#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

WASM=target/wasm32-wasip1/release_size/array_ops_wasm.wasm

RUSTFLAGS="-Zwasi-exec-model=reactor -Clink-arg=--export=malloc" \
  cargo "+$NIGHTLY_TOOLCHAIN" build \
  --manifest-path fuzz/Cargo.toml \
  --target wasm32-wasip1 \
  --no-default-features \
  --features wasmfuzz \
  --profile release_size \
  --bin array_ops_wasm

EXPORTS=$(wasm-objdump -x -j Export "$WASM")
for symbol in LLVMFuzzerTestOneInput malloc _initialize; do
  if ! grep -qF "\"$symbol\"" <<< "$EXPORTS"; then
    echo "::error::$WASM does not export $symbol"
    exit 1
  fi
done

if [ "$#" -gt 0 ]; then
  wasmfuzz run-input "$WASM" "$@"
else
  mkdir -p corpus-wasm
  wasmfuzz fuzz "--timeout=$FUZZ_TIMEOUT" --dir corpus-wasm/ "$WASM"
fi
