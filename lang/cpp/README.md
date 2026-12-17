# Vortex C++ bindings

A C++20 API for reading and writing Vortex files. See the
[C++ quickstart](../../docs/getting-started/cpp.rst) for API examples.

## Build

Requires CMake 3.25+, C/C++ compilers, and Cargo/rustc 1.95+ on `PATH`.

From a Vortex checkout:

```sh
cmake -S lang/cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --parallel
```

CMake runs Cargo for you. Configuration and builds download uncached dependencies.

**Native builds only:** GNU/Linux x86_64 and aarch64, plus macOS arm64 for standalone development.
Cross-compilation, universal binaries, Windows, and musl are unsupported.

## Embed in a CMake project

Vendor or fetch a pinned, complete checkout:

```cmake
add_subdirectory(path/to/vortex vortex)
target_link_libraries(my_cpp_target PRIVATE Vortex::cpp)
target_link_libraries(my_c_target PRIVATE Vortex::ffi)
```

Vortex leaves parent build settings unchanged. Its archives are position-independent.

`Vortex::cpp` and `Vortex::ffi` follow `BUILD_SHARED_LIBS` when Vortex is configured:
`OFF` selects static linkage; `ON` selects shared linkage. Set it before adding Vortex.
The explicit `Vortex::cpp_static`, `Vortex::cpp_shared`, `Vortex::ffi_static`, and
`Vortex::ffi_shared` targets remain available regardless of the option.

## Build options

Pass `-D<OPTION>=<VALUE>` or set options before `add_subdirectory`. Both bindings share these
options. Defaults below are for standalone builds.

| Option                      | Default  | Purpose                                                     |
| --------------------------- | -------- | ----------------------------------------------------------- |
| `BUILD_SHARED_LIBS`         | `OFF`    | Select shared linkage for default targets.                  |
| `VORTEX_BUILD_TESTS`        | `OFF`    | C API and C++23 wrapper tests.                              |
| `VORTEX_BUILD_EXAMPLES`     | `OFF`    | C/C++ examples.                                             |
| `VORTEX_WARNINGS_AS_ERRORS` | `ON`     | Warnings as errors for Vortex targets only.                 |
| `VORTEX_CARGO_PROFILE`      | Inferred | Override the mapping below.                                 |
| `VORTEX_RUSTUP_TOOLCHAIN`   | Inferred | [Rust toolchain override](#toolchain-and-build-behavior).   |
| `VORTEX_SANITIZER`          | Empty    | [Sanitizers](#sanitizers): `asan`, `lsan`, `ubsan`, `tsan`. |
| `VORTEX_SANITIZE_RUST_STD`  | `OFF`    | Also instrument Rust's standard library.                    |
| `VORTEX_DEBUG_INFO`         | `2`      | C/C++ and Rust debug info: `0` none, `1` limited, `2` full. |
| `VORTEX_ENABLE_CUDA`        | `OFF`    | Linux-only [CUDA build](#cuda).                             |
| `VORTEX_BUILD_CUDF`         | `OFF`    | [cuDF integration](#cudf), requires CUDA.                    |

Tests and examples use the selected Vortex linkage and Nanoarrow's corresponding
`nanoarrow::nanoarrow` target. Catch2 also follows `BUILD_SHARED_LIBS`; header-only
dependencies have no linkage choice. Dependencies already configured by a parent keep
their existing configuration, so set the option consistently before fetching dependencies.

The Rust implementation is always built as a position-independent static archive,
embedded into the shared FFI library when shared linkage is selected. `BUILD_SHARED_LIBS=OFF`
does not request a fully static executable or change system/CUDA runtime linkage.

Embedded builds default `VORTEX_WARNINGS_AS_ERRORS` to `OFF`. Parents must call
`enable_testing()` to register tests.

### Cargo profiles

Standalone builds default to `Debug`. Unless overridden, Cargo uses:

| `CMAKE_BUILD_TYPE` | Cargo profile         |
| ------------------ | --------------------- |
| `Debug` or empty   | `dev`                 |
| `Release`          | `release`             |
| `RelWithDebInfo`   | `release_debug`       |
| `MinSizeRel`       | `release_size`        |
| Other              | `dev`, with a warning |

Cargo's `test` and `bench` profiles are unsupported.

### Toolchain and build behavior

- On first configuration, `VORTEX_RUSTUP_TOOLCHAIN` defaults to `RUSTUP_TOOLCHAIN`, otherwise
  `nightly` for Rust sanitizers or the workspace `rust-toolchain.toml`. CMake caches this choice.
  Set it explicitly to change toolchains. An empty value selects the workspace toolchain.
- Cargo/rustc are found on `PATH`. Override them with `VORTEX_CARGO_EXECUTABLE` and
  `VORTEX_RUSTC_EXECUTABLE`. CMake replaces environment/configuration Rust flags and builds with
  the lockfile and no optional FFI features.
- Cargo's native dependencies use CMake's compilers, archiver, SDK, and C/C++ flags, except
  warning-as-error flags. Global flags can override dependency choices, including language standards.
  Prefer target-scoped flags or Vortex options.
- Cargo caches under the FFI build directory (`ffi/cargo-target` in C++/root builds).
  `clean` removes this cache and staged headers, not checkout headers.
- Nightly builds without Rust sanitizers may regenerate `vortex.h`.
  Nightly and CUDA builds need a writable checkout for generated sources.

### Linker selection

`-DCMAKE_LINKER_TYPE=MOLD` (or `LLD`; CMake 3.29+) also selects rustc's linker for build scripts
and proc macros; CMake links the Rust archive itself. Vortex forwards the
[C driver mapping](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_USING_LINKER_TYPE.html)
verbatim: `LINKER:`/`SHELL:` prefixes are rejected, and an empty mapping (`SYSTEM` on Linux)
forwards nothing. `CMAKE_LINKER` and per-target overrides are not forwarded.

## Development

### Tests and examples

```sh
cmake -S lang/cpp -B build/cpp-dev -DVORTEX_BUILD_TESTS=ON -DVORTEX_BUILD_EXAMPLES=ON
cmake --build build/cpp-dev --parallel
ctest --test-dir build/cpp-dev --output-on-failure
```

Examples appear in `build/cpp-dev/examples/` (C++) and `build/cpp-dev/ffi/examples/` (C).

Build-system regressions require Python 3.11+, CMake, Ninja, Make, Rust, Clang, and `nm`.
They compile a tiny Cargo/C/C++ fixture, not Vortex:

```sh
cargo fetch --locked
python3 -m unittest discover -s vortex-ffi/cmake/tests -v
```

Missing tools fail the tests rather than skipping them; the real-link check is Linux-only.
These checks cover embedding, compiler flags, linker selection, rebuilds, generated headers,
and CUDA architecture forwarding; the C/C++ CI jobs build and test Vortex itself.

### Sanitizers

Use `Debug`. `asan`, `lsan`, and `tsan` require nightly Rust and upstream LLVM Clang.
`ubsan` is native-only and also supports stable Rust and AppleClang.

```sh
rustup toolchain install nightly

cmake -S lang/cpp -B build/cpp-asan \
    -DCMAKE_BUILD_TYPE=Debug -DVORTEX_RUSTUP_TOOLCHAIN=nightly \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DVORTEX_SANITIZER=asan,ubsan -DVORTEX_BUILD_TESTS=ON
cmake --build build/cpp-asan --parallel
ctest --test-dir build/cpp-asan --output-on-failure
```

Set the nightly explicitly when reusing a stable build tree. To instrument Rust's standard library,
install `rust-src` for that nightly and add `-DVORTEX_SANITIZE_RUST_STD=ON` alongside a Rust sanitizer.

Flags instrument Vortex, targets linking it, and Cargo's native library dependencies—not Cargo's
build tools or FetchContent dependencies. CUDA device code and nvCOMP are excluded.

### Coverage

Requires gcov/LCOV and, for HTML output, `genhtml`. Reports C++ coverage only.

```sh
cd lang/cpp
./gcov-report.sh html
```

Omit `html` for `coverage.info` only. `CMAKE_BUILD_PARALLEL_LEVEL` overrides the online CPU count.
Coverage instrumentation stays off Cargo's build tools.

## CUDA

`VORTEX_ENABLE_CUDA=ON` selects `vortex-cuda-ffi` and adds `vortex_cuda.h` to the existing targets.
Requires Linux, a CUDA toolkit (`CUDAToolkit_ROOT` if needed), and libclang.
The build downloads the pinned CUDA 12 nvCOMP SDK if uncached.

`CMAKE_CUDA_ARCHITECTURES` selects the architectures for Vortex kernels. For example:

```sh
cmake -S lang/cpp -B build/cpp-cuda -DVORTEX_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80-real;90-virtual"
```

- `80-real` emits only machine code for `sm_80`.
- `80-virtual` emits only PTX with compute capability 8.0 as its baseline (`compute_80`).
  The driver JIT-compiles it for GPUs with compute capability 8.0 or newer, not older GPUs.
- `80` emits both machine code and PTX. The driver uses compatible machine code when available,
  otherwise it JIT-compiles the PTX automatically.

The `80` is a GPU capability baseline, not a PTX ISA version. The driver must support the PTX
ISA version emitted by the CUDA toolkit. Architecture-specific (`a`) and family-specific (`f`)
PTX targets have narrower compatibility than ordinary numeric targets.

`native` (the default) targets the GPUs visible at build time without PTX fallback.
`all` and `all-major` use NVCC's corresponding architecture selection; `OFF` leaves selection
to NVCC's defaults. Explicit targets allow GPU-less builds; GPU and toolkit compatibility
still apply. With `native`, clean the build cache when switching GPU hosts.
This does not retarget the prebuilt nvCOMP SDK.

**Deployment limits:**

- Kernel sources are generated in the checkout. Compiled kernels live in Cargo's build directory
  and are embedded in the archive as fat binaries.
- CMake does not stage `libnvcomp.so`; it is loaded from its original Cargo build path.
- CUDA operations require a compatible NVIDIA driver and an accessible GPU.

GPU execution requires testing on a GPU host. A build on a host without a GPU only verifies
compilation and linking. GCC 14 and glibc 2.28 remain unvalidated.

## cuDF

`VORTEX_BUILD_CUDF=ON` requires `VORTEX_ENABLE_CUDA=ON` and a cuDF CMake package.
The API uses cuDF’s stream type and RMM resource references. Set `CMAKE_PREFIX_PATH` to the cuDF
installation or Conda environment and use its C/C++ compilers and CUDA toolkit.

```sh
cmake -S lang/cpp -B build/cudf -DCMAKE_BUILD_TYPE=Release \
    -DVORTEX_ENABLE_CUDA=ON -DVORTEX_BUILD_CUDF=ON -DVORTEX_BUILD_TESTS=ON \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
    -DCMAKE_C_COMPILER="$CONDA_PREFIX/bin/gcc" \
    -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/g++" \
    -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/g++" \
    -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build/cudf --parallel 2
ctest --test-dir build/cudf -LE gpu --output-on-failure
ctest --test-dir build/cudf -L gpu --output-on-failure
```

The `cpu` CTest label selects only the cuDF tests that run without a GPU.
Use `-LE gpu` to include both those tests and the core C/C++ tests.

Choose an architecture matching your GPU. GPU tests are labelled `gpu`. Fixtures supported
by the C++ writer are written at test runtime; the checked-in fixtures have generators in
[`vortex-ffi/examples`](../../vortex-ffi/examples). Configuration and compilation do not
generate Vortex files.

For Compute Sanitizer memcheck, use the Catch2 filter `"[gpu]~[ordering-failure]~[sanitizer-unsafe]"`.
The `ordering-failure` test deliberately triggers CUDA API errors to test owner retention;
the `sanitizer-unsafe` test uses host callbacks that can deadlock under memcheck.
Both still run in the normal GPU CTest suite. Run one sanitizer process per test because
host callbacks can serialize across tests in one process. Set `VORTEX_CUDF_TEST_TIMEOUT_SCALE=20`
to extend the tests' bounded waits for sanitizer runs.

Link the `Vortex::cudf` alias, which follows `BUILD_SHARED_LIBS`.
`Vortex::cudf_static` and `Vortex::cudf_shared` select linkage explicitly. These targets use
the same CUDA-enabled Rust FFI as `Vortex::cpp`; do not also link a separate CPU FFI library.
When the option is OFF, CMake does not find cuDF or build these targets.
GPU validation so far covers Release with static linkage; Debug and shared linkage remain
unvalidated on a GPU.

```cpp
#include <vortex/cudf.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

auto session = vortex::cudf::make_session(); // reusable session, currently device 0
rmm::cuda_stream stream;
rmm::mr::cuda_async_memory_resource mr;
auto batches = vortex::cudf::scan_partition(
    session,
    {.path = "lineitem.vortex",
     .row_range = {{0, 10000}},
     .projection = {"l_orderkey", "l_extendedprice"},
     .filter = vortex::expr::gt(vortex::expr::col("l_orderkey"), vortex::expr::lit<int64_t>(100))},
    stream.view(), mr);
for (auto &batch : batches) {
    auto view = batch.view(); // queue work with this view on stream
    auto table = batch.to_table(stream.view(), mr); // optional independent copy
}
```

Literal types must match the column dtype; this example assumes `l_orderkey` is int64.

The scan, error, footer-cache, stream, and batch lifetime contracts are documented in
[`cudf.hpp`](cudf/include/vortex/cudf.hpp). Use `supported(session, dtype)` to reuse a
session's Arrow conversion registry when checking cuDF admission. The shared CPU
projection check `vortex::readable(dtype)` is declared in
[`dtype.hpp`](include/vortex/dtype.hpp), and `vortex::local_file_path(path)` in
[`data_source.hpp`](include/vortex/data_source.hpp) resolves one local file before opening it.

A consumer with an owner-plus-view constructor can retain a batch without copying:

```cpp
if (!batches.empty()) {
    auto owner = std::move(batches.front());
    auto view = owner.view();
    // Pass std::move(owner) and view to the consumer's owner-plus-view constructor.
}
```
