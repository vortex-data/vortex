#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -eo pipefail

CORPUS_KEY="${FUZZ_TARGET}_corpus.tar.zst"
CORPUS_DIR="fuzz/corpus/$FUZZ_TARGET"

if python3 scripts/s3-download.py \
  "s3://vortex-fuzz-corpus/$CORPUS_KEY" "$CORPUS_KEY"; then
  tar -xf "$CORPUS_KEY"
else
  echo "::warning::No corpus found for $FUZZ_TARGET"
  mkdir -p "$CORPUS_DIR"
fi
[ "$FUZZ_TARGET" != file_corruption ] ||
  curl -fsSL https://ci.vortex.dev/file_corruption_files.tar.zst |
  tar --zstd -x
