#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

source_cuda_pixi_env() {
  local activation exports tool cudart key delimiter
  activation=$(pixi shell-hook --as-is --json --manifest-path /opt/cudf/pixi.toml) || return
  # The CUDA prefix has no Python. Preserve the runner's Python environment for PyO3 and uv.
  activation=$(jq -ce '.environment_variables | .CUDA_HOME = .CONDA_PREFIX | .CUDA_PATH = .CUDA_HOME
    | del(.CONDA_PREFIX, .CONDA_DEFAULT_ENV, .CONDA_SHLVL)' <<< "$activation") || return
  exports=$(jq -er 'to_entries[] | "export \(.key)=\(.value | @sh)"' <<< "$activation") || return
  eval "$exports" || return

  for tool in nvcc compute-sanitizer; do
    if [[ ! -x "$CUDA_HOME/bin/$tool" ]]; then
      echo "GPU runner image is missing $CUDA_HOME/bin/$tool" >&2
      return 1
    fi
  done

  # Expose CUDA runtime libraries, not Pixi's libcudf or Arrow in place of a Python wheel's.
  cudart=$(realpath -e "$CUDA_HOME/lib/libcudart.so") || return
  export LD_LIBRARY_PATH="${cudart%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  # Actions starts a new process for each step, including steps inside composite actions.
  if [[ -n ${GITHUB_ENV:-} ]]; then
    echo "$CUDA_HOME/bin" >> "$GITHUB_PATH"
    delimiter=$(cat /proc/sys/kernel/random/uuid)
    while IFS= read -r key; do
      printf '%s<<%s\n%s\n%s\n' "$key" "$delimiter" "${!key}" "$delimiter"
    done < <(jq -r 'del(.PATH) | keys[]' <<< "$activation"; echo LD_LIBRARY_PATH) >> "$GITHUB_ENV"
  fi
}

source_cuda_pixi_env
