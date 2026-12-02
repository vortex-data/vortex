#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

source_cuda_pixi_env() {
  local activation exports tool cudart key delimiter
  activation=$(pixi shell-hook --as-is --json --manifest-path /opt/cudf/pixi.toml) || return
  exports=$(jq -er '.environment_variables | to_entries[] | "export \(.key)=\(.value | @sh)"' <<< "$activation") || return
  eval "$exports" || return

  for tool in nvcc compute-sanitizer; do
    if [[ ! -x "$CONDA_PREFIX/bin/$tool" ]]; then
      echo "GPU runner image is missing $CONDA_PREFIX/bin/$tool" >&2
      return 1
    fi
  done
  export CUDA_HOME="$CONDA_PREFIX" CUDA_PATH="$CONDA_PREFIX"
  # Expose CUDA runtime libraries, not Pixi's libcudf or Arrow in place of a Python wheel's.
  cudart=$(realpath -e "$CONDA_PREFIX/lib/libcudart.so") || return
  export LD_LIBRARY_PATH="${cudart%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  # Actions starts a new process for each step, including steps inside composite actions.
  if [[ -n ${GITHUB_ENV:-} ]]; then
    echo "$CONDA_PREFIX/bin" >> "$GITHUB_PATH"
    delimiter=$(cat /proc/sys/kernel/random/uuid)
    while IFS= read -r key; do
      printf '%s<<%s\n%s\n%s\n' "$key" "$delimiter" "${!key}" "$delimiter"
    done < <(jq -r '.environment_variables | del(.PATH) | keys[]' <<< "$activation"; printf '%s\n' CUDA_HOME CUDA_PATH LD_LIBRARY_PATH) >> "$GITHUB_ENV"
  fi
}

source_cuda_pixi_env
