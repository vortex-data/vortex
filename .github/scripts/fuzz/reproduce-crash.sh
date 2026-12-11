#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail
shopt -s nullglob

read -r -a FUZZ_ENV <<< "$EXTRA_ENV"
[ "${#FUZZ_ENV[@]}" -eq 0 ] || export "${FUZZ_ENV[@]}"

ARTIFACTS="fuzz/artifacts/$FUZZ_NAME"
SEEN=$(mktemp)
REPRODUCED=$(mktemp)
mkdir -p fuzz_repro

run() {
  timeout --kill-after=10 "$1" \
    "$GITHUB_WORKSPACE/fuzz-binaries/$FUZZ_TARGET" "$2" \
    "-rss_limit_mb=${RSS_LIMIT_MB:-2048}" \
    --corruption-files=fuzz/corruption_files 2>&1
}

reproduce() {
  local name=${1##*/} error=""
  if [[ "$name" == crash-* ]]; then
    error=$(
      ASAN_OPTIONS="${ASAN_OPTIONS:-}:symbolize=0" RUST_BACKTRACE=0 \
        run 60 "$1" |
        grep -m1 -A1 -e "panicked at" -e "ERROR: " |
        sed -E "s/0x[0-9a-f]+|[0-9]+/N/g" |
        tr "\n" " "
    ) || true
  fi
  { # we want to track unique errors, so create a file under flock
    flock 9
    if grep -qxF -e "${error:=${name%%-*}}" "$SEEN" ||
      [ "$(wc -l < "$SEEN")" -ge 50 ]; then
      return 0
    fi
    echo "$error" >&9
  } 9>> "$SEEN"
  if RUST_BACKTRACE=1 run 600 "$1" > "fuzz_repro/$name.log"; then
    echo "::warning::$name did not reproduce"
  else
    echo "$name" >> "$REPRODUCED"
  fi
}

DEADLINE=$((SECONDS + 600))
for artifact in "$ARTIFACTS"/{leak,timeout,oom,crash}-*; do
  if [ "$SECONDS" -gt "$DEADLINE" ]; then break; fi
  while [ "$(jobs -rp | wc -l)" -ge "${REPRO_JOBS:-1}" ]; do wait -n; done
  reproduce "$artifact" &
done
wait
tail -n +1 fuzz_repro/*.log
[ ! -s "$REPRODUCED" ]
