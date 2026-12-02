#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

export CUDA_HOME=/opt/cudf/.pixi/envs/default
export CUDA_PATH="$CUDA_HOME"
if [[ ! -x "$CUDA_HOME/bin/nvcc" || ! -x "$CUDA_HOME/bin/compute-sanitizer" ]]; then
  echo "Missing nvcc or compute-sanitizer in $CUDA_HOME/bin" >&2
  return 1
fi

# Don't put Pixi's cc on Cargo's PATH: host Python must link with the host libc.
# nvcc locates nvcc.profile relative to its invocation path, so it needs an exec, not a symlink.
cuda_bin=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/vortex-cuda.XXXXXXXX") || return
printf '%s\n' '#!/bin/sh' 'exec "$CUDA_HOME/bin/nvcc" "$@"' > "$cuda_bin/nvcc"
chmod +x "$cuda_bin/nvcc"
ln -s "$CUDA_HOME/bin/compute-sanitizer" "$cuda_bin/compute-sanitizer"
export PATH="$cuda_bin:$PATH"

# Use CUDA's runtime directory without overriding a Python wheel's libcudf or Arrow.
cudart=$(realpath -e "$CUDA_HOME/lib/libcudart.so") || return
export LD_LIBRARY_PATH="${cudart%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ -n ${GITHUB_ENV:-} ]]; then
  echo "$cuda_bin" >> "$GITHUB_PATH"
  printf '%s\n' "CUDA_HOME=$CUDA_HOME" "CUDA_PATH=$CUDA_PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
fi
