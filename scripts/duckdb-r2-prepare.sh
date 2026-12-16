#!/bin/sh

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
#
# Produce $ARCHIVE for upload to R2: either download DuckDB release for
# $REF_DIR or build DuckDB from source at commit $REF_DIR and pack
# libraries and headers.
#
# Required env vars: ARCHIVE, REF_DIR, RELEASE, PLATFORM_OS

set -eu

sanitizer="${SANITIZER:-}"

if [ "$RELEASE" = "true" ] && [ -z "$sanitizer" ]; then
    suffix="${ARCHIVE#libduckdb-}"
    suffix="${suffix%.zip}"
    case "$suffix" in
        windows-*) upstream="duckdb-static-libs-${suffix%-static}.tar.gz" ;;
        *) upstream="duckdb-shared-libs-${suffix}.tar.gz" ;;
    esac

    echo "Mirroring DuckDB release ${REF_DIR}/${upstream} as ${ARCHIVE}"
    curl -fSL --retry 3 -o "$upstream" \
        "https://github.com/duckdb/duckdb/releases/download/${REF_DIR}/${upstream}"

    stage="stage"
    mkdir -p "$stage"
    tar -xzf "$upstream" -C "$stage"
    ( cd "$stage" && zip -r "../${ARCHIVE}" . )
    ls -la "$ARCHIVE"
    exit 0
fi

echo "Building DuckDB commit ${REF_DIR} from source"

curl -fSL --retry 3 -o duckdb-src.zip \
    "https://github.com/duckdb/duckdb/archive/${REF_DIR}.zip"

# macos zip extract error: cannot create
# <...>/issue2628_������.csv Illegal byte sequence
if [ "$PLATFORM_OS" = "osx" ]; then
    7z x duckdb-src.zip
else
    unzip -q duckdb-src.zip
fi

src_dir="duckdb-${REF_DIR#v}"
extra=""
extensions="parquet;tpch;tpcds;icu"
export DISABLE_SHELL=1
export DISABLE_CPP_UNITTESTS=1
export EXTRA_CMAKE_VARIABLES="-DBUILD_UNITTESTS=0"

case "$sanitizer" in
    address)
        sanitizer_args="RELEASE_SANITIZER=1 DISABLE_UBSAN=1 THREADSAN=0"
        export CXXFLAGS="-fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=all"
        ;;
    thread)
        sanitizer_args="DISABLE_SANITIZER=1 THREADSAN=1"
        export CXXFLAGS="-fsanitize=thread"
        ;;
    "") sanitizer_args="DISABLE_SANITIZER=1 THREADSAN=0" ;;
    *)
        echo "Unknown sanitizer ${sanitizer}" >&2
        exit 1
        ;;
esac

if [ -n "$sanitizer" ]; then
    export CC=clang
    export CXX=clang++
    export EXTRA_CMAKE_VARIABLES="$EXTRA_CMAKE_VARIABLES -DENABLE_JEMALLOC=0"
elif [ "$PLATFORM_OS" = "osx" ]; then
    extra="OSX_BUILD_UNIVERSAL=1"
else
    make -C "$src_dir" setup-vcpkg
    VCPKG_TOOLCHAIN_PATH="$PWD/${src_dir}/vcpkg/scripts/buildsystems/vcpkg.cmake"
    export VCPKG_TOOLCHAIN_PATH
    extensions="$extensions;httpfs"
fi

if [ "$RELEASE" = "true" ]; then
    export OVERRIDE_GIT_DESCRIBE="$REF_DIR"
fi

make -C "$src_dir" \
    GEN=ninja \
    $sanitizer_args \
    BUILD_EXTENSIONS="$extensions" \
    LINK_CORE_EXTENSIONS=1 \
    $extra

lib_dir="${src_dir}/build/release/src"
stage="stage"
mkdir -p "$stage"

cp -a "${lib_dir}/libduckdb.so" "$stage/" 2>/dev/null || true
cp -a "${lib_dir}/libduckdb.dylib" "$stage/" 2>/dev/null || true
if [ -z "$sanitizer" ]; then
    cp -a "${lib_dir}/libduckdb_static.a" "$stage/"
fi
cp -a "${src_dir}/src/include/duckdb.h" "$stage/" 2>/dev/null || true
cp -a "${src_dir}/src/include/duckdb.hpp" "$stage/" 2>/dev/null || true

( cd "$stage" && zip -r "../${ARCHIVE}" . )
ls -la "$ARCHIVE"
