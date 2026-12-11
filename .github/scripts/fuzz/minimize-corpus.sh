#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

python3 -u scripts/minimize_fuzz_corpus.py \
  --binary "fuzz-binaries/$FUZZ_TARGET" \
  --corpus "fuzz/corpus/$FUZZ_NAME" \
  --work-dir "fuzz/minimize/$FUZZ_NAME" \
  --artifacts "fuzz/minimize/$FUZZ_NAME/artifacts" \
  --shards "${MINIMIZE_SHARDS:-8}" \
  --rss-limit-mb "${RSS_LIMIT_MB:-2048}" \
  --max-failed-fraction "${MAX_FAILED_FRACTION:-0.01}" \
  2>&1 | tee fuzz-minimize.log
