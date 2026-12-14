#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

python3 -u scripts/minimize_fuzz_corpus.py \
  --binary "fuzz-binaries/$FUZZ_TARGET" \
  --corpus "fuzz/corpus/$FUZZ_TARGET" \
  --shards "$MINIMIZE_SHARDS" \
  --rss-limit-mb "$RSS_LIMIT_MB" \
  --max-failed-fraction "$MAX_FAILED_FRACTION" \
  2>&1 | tee fuzz-minimize.log
