#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

CORPUS_KEY="${FUZZ_TARGET}_corpus.tar.zst"
CORPUS_DIR="fuzz/corpus/${FUZZ_TARGET}"
CORPUS_ETAG_FILE="$RUNNER_TEMP/${FUZZ_TARGET}.etag"

if python3 scripts/s3-download.py \
  "s3://vortex-fuzz-corpus/$CORPUS_KEY" "$CORPUS_KEY" \
  --etag-output "$CORPUS_ETAG_FILE"; then
  tar -xf "$CORPUS_KEY"
else
  echo "Corpus unavailable"
  mkdir -p "$CORPUS_DIR"
  printf 'CREATE_ONLY\n' > "$CORPUS_ETAG_FILE"
fi

[[ "$FUZZ_TARGET" != file_corruption* ]] ||
  curl -fsSL https://ci.vortex.dev/file_corruption_files.tar.zst | tar --zstd -x
rm -f "$CORPUS_KEY"
du -sh "$CORPUS_DIR"
