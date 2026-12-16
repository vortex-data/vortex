#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
set -euo pipefail

sanitizer=${1:-}
case "$sanitizer" in
    address | thread) shift ;;
    *)
        echo "usage: $0 address|thread [...]" >&2
        exit 2
        ;;
esac

root=$(cd "$(dirname "$0")/../.." && pwd)
toolchain=${NIGHTLY_TOOLCHAIN:-nightly}
target=$(rustc "+$toolchain" --print host-tuple)

export CC=clang
export CXX=clang++
export ASAN_OPTIONS=symbolize=1:check_initialization_order=1:detect_leaks=1:leak_check_at_exit=1
export LSAN_OPTIONS=report_objects=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
export TSAN_OPTIONS=symbolize=1:suppressions=$root/vortex-ffi/tsan_suppressions.txt
export RUST_LIB_BACKTRACE=0
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1
export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
export RUSTFLAGS="-A warnings -Cunsafe-allow-abi-mismatch=sanitizer -C force-frame-pointers=yes -Zsanitizer=$sanitizer"

cd "$root"
exec cargo "+$toolchain" nextest run --cargo-profile release --locked \
    --target "$target" -Zbuild-std \
    -p vortex-sqllogictest --no-default-features --profile sanitizer "$@"
