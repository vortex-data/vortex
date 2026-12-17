// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include "vortex.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Optional host reader extension; vx_host_read_source retains its original ABI. */
typedef struct {
    /** Immutable, non-NULL bytes with the requested alignment. */
    const uint8_t *data;
    /** Opaque token transferred only on a successful borrow. */
    void *token;
} vx_host_borrowed_range;

typedef struct {
    /** Same context, immutable generation and concurrency bound as the base reader.
     * Return 1 to transfer length bytes and a token, 0 to decline, negative to fail.
     * Failure/decline transfers no token. Errors use the bounded NUL-terminated buffer.
     * Provider must account storage capacity until every token is released.
     */
    int32_t (*try_borrow)(void *context,
                          uint64_t offset,
                          size_t length,
                          size_t alignment,
                          vx_host_borrowed_range *out,
                          char *error,
                          size_t error_capacity);
    /** Exactly once per successful token, after the last clone/slice, on any thread.
     * The context remains alive through this call. Callbacks must not unwind.
     */
    void (*release_borrow)(void *context, void *token);
} vx_host_read_borrowing;

/** Adopt source as in vx_data_source_new_read_source, with optional borrowing, assembly
 * limits and detached metadata (NULL metadata reads a fresh footer). Both borrow callbacks
 * must be present or both absent. Borrowed buffers obey logical and concurrency limits,
 * but use neither writable destination nor live assembly allocation budgets. Vortex tracks
 * live logical borrowed bytes separately; providers account actual retained storage.
 * The configured segment cache is disabled. With detached metadata the initial segment
 * cache is empty too; without metadata the fresh footer read can retain tail segments.
 * The descriptor and extension are copied at entry.
 */
const vx_data_source *
vx_data_source_new_read_source_borrowed(const vx_session *session,
                                        const vx_host_read_source *source,
                                        const vx_host_read_assembly_limits *assembly_limits,
                                        const vx_host_read_borrowing *borrowing,
                                        const vx_file_metadata *metadata,
                                        vx_error **err);

#ifdef __cplusplus
}
#endif
