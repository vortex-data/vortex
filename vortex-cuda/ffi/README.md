# vortex-cuda-ffi

CUDA-specific C FFI helpers for cuDF interop.

This crate keeps CUDA out of the base `vortex-ffi` crate. Its public C API exports a borrowed `vx_array` as an `ArrowSchema + ArrowDeviceArray` pair.

The Rust FFI does not create cuDF objects itself. The caller imports the exported Arrow Device
structs into cuDF and retains the device arrays until all GPU work using their buffers completes.

Use this crate as the CUDA-enabled FFI artifact. Include both headers:

```c
#include "vortex.h"
#include "vortex_cuda.h"
```

and link the CUDA FFI library (`vortex_cuda_ffi`). Do not pass Vortex handles between independently linked Rust FFI libraries.

On Linux, the CUDA-enabled CMake target `vortex_ffi_shared` links the base and CUDA APIs with a
`vx_*` export allowlist. CMake stages `libvortex_cuda_ffi.so` as a symlink to that library. For a
direct Cargo build, check rustc's linked shared library before distributing it:

```sh
cargo build --release -p vortex-cuda-ffi
python3 vortex-cuda/ffi/tests/check_exports.py target/release/libvortex_cuda_ffi.so
```

The check requires each function declared by the base and CUDA C headers to be exported and
rejects dynamic symbols outside the `vx_*` API.

Use `vx_cuda_session_new_on_device` to initialize independent CUDA sessions for selected device
ordinals and reuse each across exports. `vx_cuda_session_new` remains the device-0 convenience.
Construction restores the caller's current CUDA context on success and failure.
`vx_cuda_session_validate_stream` checks an existing session, selected ordinal, current context,
and a live explicit borrowed stream without binding a context or taking ownership of the stream.
It rejects same-device streams from a different context and never lazily inserts CUDA state.

Use `vx_cuda_array_sink_open_file` to open a standard Vortex file sink configured to produce CUDA-readable files.
Push host-resident arrays and close the sink using the standard `vx_array_sink_*` APIs.

Use `vx_cuda_scan_path_arrow_device_stream` to read such a local file through pinned host buffers
and receive an Arrow C Device stream. Reuse the same CUDA session across scans so the pinned buffer
pool and CUDA state are reused as well.

Pooled data reads use fixed 8 MiB chunks and concurrency 32;
scan row ranges and batch sizes are unchanged.

Use `vx_cuda_partition_scan_arrow_device_stream_with_options` to export a partition from the
standard scan API. It defaults to decoding dictionaries, including when options are null or
zero-initialized. The legacy `vx_cuda_partition_scan_arrow_device_stream` inherits the session's
dictionary policy, which defaults to Preserve and fails on mixed dictionary/plain chunks when
their Arrow schemas differ. The export flags are `VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE`,
`VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE`, `VX_CUDA_SCAN_FLAG_VARBIN`,
`VX_CUDA_SCAN_FLAG_VARBIN_VIEW`, and `VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE`.
DECODE and PRESERVE conflict, as do VARBIN and VARBIN_VIEW. Without a VarBin flag, the
session's layout is inherited. REQUIRE_GPU_DECODE rejects CPU decompression fallback
while allowing host predicates, metadata and Arrow representation work. Partition entry
points reject `batch_rows` and `VX_CUDA_SCAN_FLAG_DIRECT_IO`.

On Linux, use `vx_cuda_scan_path_arrow_device_stream_with_options` with
`vx_cuda_scan_options.flags = VX_CUDA_SCAN_FLAG_DIRECT_IO` to bypass the operating system page
cache for pooled data-plane reads. Footer and zone-map reads remain buffered on the host.

## Dictionary-preserving batches

Use `vx_cuda_scan_path_device_batches` to preserve dictionaries with a schema per batch.
Physical encodings and dictionary index widths may differ between batches; import each batch
with its own schema. The existing fixed-schema stream API continues to decode dictionaries.
See `vortex_cuda.h` for ownership, synchronization, and error contracts.

## Late string expansion with cuDF

The optional C++ header `vortex_cudf_dictionary.hpp` combines string dictionary batches before
expanding them into owned cuDF output. It accepts differing dictionary keys and uses a numeric
payload fast path for non-null strings with uniform 1/2/4/8-byte widths. Compression and file
size are unchanged; the Rust FFI does not depend on cuDF.

Callers handle unsupported types separately and retain input buffers until GPU work completes.
See the header for contracts and `tests/` for standalone C++ tests targeting libcudf 26.06.

## Generated header

`build.rs` generates `cinclude/vortex_cuda.h` with cbindgen. Edit the Rust declarations in `src/`
or `cbindgen.toml` and commit the regenerated header. It skips clang-format; CUDA CI checks for
header drift.
