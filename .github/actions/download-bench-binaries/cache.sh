#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

set -euo pipefail

# Use the runner's instance role for its stack bucket. The benchmark assumes a separate
# role for datasets in us-east-1 in a parallel setup step.
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_REGION="${RUNS_ON_AWS_REGION:?}" AWS_DEFAULT_REGION="$RUNS_ON_AWS_REGION"
bucket="${RUNS_ON_S3_BUCKET_CACHE:?}"
archive=bench-binaries.tar.zst
[[ "$ARCHIVE_SHA256" =~ ^[0-9a-f]{64}$ ]]
key="${RUNS_ON_S3_CACHE_REPO_PREFIX:?}/bench-binaries/$GITHUB_RUN_ID/$ARCHIVE_SHA256/$archive"
uri="s3://$bucket/$key"
# A rerun can reuse the completed object even if the original publisher lost its spot host.
claim="$key.$GITHUB_RUN_ATTEMPT.pending"

case "$1" in
  restore)
    partial="$archive.partial"
    trap 'rm -f -- "$partial"' EXIT
    # Remote artifact downloads have taken up to five minutes. If the publisher disappears,
    # fall back to GitHub so this job can still use the binaries from its build.
    while (( SECONDS < 360 )); do
      started=$SECONDS
      if error=$(aws s3api head-object --bucket "$bucket" --key "$key" 2>&1); then
        aws s3 cp --only-show-errors "$uri" "$partial"
        if ! sha256sum --check --status <<< "$ARCHIVE_SHA256  $partial"; then
          echo "::warning::Regional benchmark archive failed its build checksum. Refreshing from GitHub."
          echo "source=refill" >> "$GITHUB_OUTPUT"
          exit 0
        fi
        mv -- "$partial" "$archive"
        echo "source=s3" >> "$GITHUB_OUTPUT"
        echo "Downloaded and verified benchmark binaries from $AWS_REGION in $((SECONDS - started))s after waiting ${started}s."
        exit 0
      elif [[ "$error" != *"(404)"* && "$error" != *"(NoSuchKey)"* ]]; then
        echo "::warning::Regional benchmark cache is unavailable. Downloading from GitHub."
        exit 0
      fi

      if modified=$(aws s3api head-object --bucket "$bucket" --key "$claim" --query LastModified --output text 2>/dev/null); then
        # Later jobs should not wait another six minutes for the same lost publisher.
        if (( $(date +%s) - $(date -d "$modified" +%s) >= 360 )); then
          break
        fi
      elif error=$(aws s3api put-object --bucket "$bucket" --key "$claim" --if-none-match '*' 2>&1); then
        echo "source=seed" >> "$GITHUB_OUTPUT"
        echo "Seeding benchmark binaries in $AWS_REGION."
        exit 0
      elif [[ "$error" != *"(PreconditionFailed)"* && "$error" != *"(ConditionalRequestConflict)"* ]]; then
        echo "::warning::Could not claim the regional benchmark upload. Downloading from GitHub."
        exit 0
      fi
      sleep 5
    done
    echo "::warning::Timed out waiting for the regional benchmark archive. Refreshing from GitHub."
    echo "source=refill" >> "$GITHUB_OUTPUT"
    ;;
  publish)
    aws s3 cp --only-show-errors "$archive" "$uri"
    ;;
  release)
    aws s3api delete-object --bucket "$bucket" --key "$claim" > /dev/null
    ;;
esac
