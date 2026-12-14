#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

FIXED="Crash no longer reproduces at $GITHUB_SHA"
UNAVAILABLE="Artifact Unavailable"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

close() {
  if [ "${DRY_RUN:-}" = true ]; then
    echo "dry run"
    return
  fi
  gh issue close "$1" --reason completed --comment "$2" > /dev/null
  echo closed
}

retest() {
  local issue=$1 target=$2 file=$3 artifact=$4
  local dir="$WORK/$issue" rss=0 status=0
  mkdir "$dir"
  if ! gh api "repos/$GH_REPO/actions/artifacts/$artifact/zip" \
    > "$dir/artifact.zip" 2> "$dir/error"; then
    if ! grep -qE 'HTTP (404|410)' "$dir/error" "$dir/artifact.zip"; then
      echo "#$issue: artifact download failed"
    elif gh issue view "$issue" --json comments --jq '.comments[].body' |
      grep -qF "$UNAVAILABLE"; then
      echo "#$issue: reopened after this job closed it, left open"
    else
      echo "#$issue: artifact unavailable, $(close "$issue" "$UNAVAILABLE")"
    fi
    return
  fi
  local crash="$dir/$target/$file"
  unzip -q "$dir/artifact.zip" "$target/$file" -d "$dir" 2> /dev/null || true
  if [ ! -f "$crash" ] || [ -L "$crash" ]; then
    echo "#$issue: crash file is not in the artifact"
    return
  fi
  [[ "$file" != oom-* ]] || rss=2048
  timeout --kill-after=10 600 "fuzz-binaries/$target" "$crash" -runs=1 \
    "-rss_limit_mb=$rss" --corruption-files=fuzz/corruption_files \
    < /dev/null || status=$?
  case "$status" in
    0) echo "#$issue: no longer crashes, $(close "$issue" "$FIXED")" ;;
    124 | 137) echo "#$issue: timed out" ;;
    *) echo "#$issue: still crashes" ;;
  esac
}

# this outputs <issue>,<target>,<file>,<artifact> per issue
issues=$(gh issue list -l fuzzer -s open -L 500 --json number,body --jq '
  .[]
  | .number as $number
  | [(.body // "") | scan("<!-- fuzz (\\{.*\\}) -->")]
  | last
  | select(.)
  | (.[0] | fromjson?)
  | [$number, .target // "", .file // "", .artifact // ""]
  | @tsv')

while IFS=$'\t' read -r -u 3 issue target file artifact; do
  [ -n "$issue" ] || continue
  if [[ ! "$target" =~ ^[a-z0-9_]+$ ]] ||
    [[ ! "$file" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
    [[ ! "$artifact" =~ ^[0-9]+$ ]]; then
    echo "::error::#$issue: target, crash file or artifact not valid"
    continue
  fi
  [ -f "fuzz-binaries/$target" ] || continue
  echo "#$issue: retesting $file on $target"
  retest "$issue" "$target" "$file" "$artifact"
done 3<<< "$issues"
