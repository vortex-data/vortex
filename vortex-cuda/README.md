# vortex-cuda

`vortex-cuda` provides CUDA execution and Arrow C Device export support for Vortex arrays.

## Environment

The Pixi environment provides locked CUDA/cuDF and C++ build/test dependencies
for Linux x86-64 and AArch64. Requires Pixi 0.84.2 and a driver supporting CUDA 13.0.
See the [Pixi installation instructions](https://pixi.sh/latest/installation/#installer-script-options),
using `PIXI_VERSION=v0.84.2` with the installer.

From the repository root:

```sh
pixi shell --locked --manifest-path vortex-cuda/pixi.toml
```

Run CMake/CTest commands inside that shell. GPU AMI provisioning uses the same manifest and
lockfile. After changing dependencies, run `pixi lock --manifest-path vortex-cuda/pixi.toml`
with Pixi 0.84.2.

## Benchmark clocks

`filter_cuda`, `offsets_cuda`, `arrow_binary_cuda`, `list_view_cuda`, `fsst_cuda`, and
`onpair_cuda` keep their original Criterion IDs and kernel timing by default. To measure
an entire operation, set `VORTEX_CUDA_BENCH_CLOCK` to `device_span` (elapsed time on the
active stream, including idle gaps) or `wall_sync` (caller latency until output is ready).
These modes have distinct benchmark IDs. Both start after fixture setup and stream drain,
use the normal launch strategy, and stop before the caller releases the result. Transfers,
allocations, and required host readbacks performed by the operation itself remain inside.
For example:

```sh
VORTEX_CUDA_BENCH_CLOCK=wall_sync cargo bench -p vortex-cuda --bench offsets_cuda
```

## Arrow Device export

Key files:

- `vortex-cuda/src/arrow/mod.rs`: Arrow C Device ABI, export traits, and lifetime management.
- `vortex-cuda/src/arrow/canonical.rs`: canonical-array export to `ArrowDeviceArray`.
- `vortex-test/e2e-cuda/src/lib.rs`: cuDF interop harness.

## CUDA file scans

Local pooled file reads use fixed 8 MiB chunks with concurrency 32. These are physical
file-read/H2D chunks, independent of logical row ranges or scan batch sizes.

## Building cuDF for Arrow Device interop

The `cudf-test-harness` repository provides prebuilt cuDF binaries for Arrow Device interop testing on
x86_64 and aarch64.

From the cuDF repository root, compile the Arrow Device interop target locally without exporting additional
environment variables:

```sh
cmake -E rm -rf cpp/build

cmake -S cpp -B cpp/build \
  -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DCMAKE_CUDA_ARCHITECTURES=NATIVE \
  -DBUILD_TESTS=ON \
  -DDISABLE_DEPRECATION_WARNINGS=ON \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCUDF_BUILD_STATIC_DEPS=OFF \
  -DCUDF_BUILD_STREAMS_TEST_UTIL=OFF \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  # In large AArch64 Debug links, CALL26/JUMP26 relocations can exceed their branch range.
  # Use 1 MiB stub groups so GNU ld emits veneers close enough to each relocation site.
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--stub-group-size=1048576" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--stub-group-size=1048576" \
  -GNinja && cmake --build cpp/build --target INTEROP_TEST --parallel
```

## Running the cuDF test harness

```sh
cargo build -p vortex-test-e2e-cuda
cmake --build /path/to/cudf-test-harness/build --target cudf-test-harness --parallel

LD_LIBRARY_PATH=/usr/local/cuda-13.1/compat \
  target/debug/cudf_harness_runner \
  /path/to/cudf-test-harness/build/cudf-test-harness \
  target/debug/libvortex_test_e2e_cuda.so
```
