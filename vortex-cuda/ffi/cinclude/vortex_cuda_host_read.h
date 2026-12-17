// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include "vortex.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Metadata-backed CUDA opener with batched assembly and independent logical width.
 * Ownership follows vx_cuda_data_source_new_read_source_with_metadata, including failure.
 * Width 0 preserves max_batch_ranges; 1..63 requires non-NULL assembly limits.
 */
const vx_data_source *
vx_cuda_data_source_new_read_source_scheduled(const vx_session *session,
                                              const vx_host_read_source *source,
                                              const vx_host_read_assembly_limits *assembly_limits,
                                              const vx_file_metadata *metadata,
                                              uint32_t concurrency,
                                              vx_error **error_out);

/** Final device destination; only bytes_read and destination contents may be modified. */
typedef struct vx_cuda_device_read_range {
    uint64_t offset;
    uint8_t *destination;
    size_t length;
    size_t bytes_read;
} vx_cuda_device_read_range;

/** Metadata-backed host control / device data reader. Host ownership transfers at entry,
 * including failure. Device callback shares source.context; assembly limits are required.
 * All callbacks share host transport permits/bytes and live serialized storage budget.
 * Device callback must preserve the retained generation, respect the supplied device and
 * stream (opaque cudaStream_t), never unwind, and finish ALL transfers before returning on
 * success or failure. This includes DMA reading cache pins. Destinations cannot escape.
 */
const vx_data_source *vx_cuda_data_source_new_device_read_source(
    const vx_session *session,
    const vx_host_read_source *source,
    const vx_host_read_assembly_limits *assembly_limits,
    const vx_file_metadata *metadata,
    uint32_t concurrency,
    int32_t (*read_device)(void *, vx_cuda_device_read_range *, size_t, int32_t, void *, char *, size_t),
    vx_error **error_out);

/** Submission-only counterpart. Callback submits every copy to the supplied stream before
 * returning, including failure, and retains external sources until completion. Vortex records
 * a completion event and tracked writers after callbacks; destinations, context, admission
 * permits and budget charges remain owned through confirmed completion. Fragmented reads wait between
 * transport groups before reusing their admission budget. The final event is retired asynchronously.
 * The async callback adopts stream_owner at entry, even
 * on failure. Before return it records any events needed to retire external sources. Deferred retirement must
 * use those events or provider-owned streams, never query, synchronize or record on the supplied stream.
 * release_stream runs after completion; retaining the lease does not relax this rule.
 */
const vx_data_source *
vx_cuda_data_source_new_device_read_source_async(const vx_session *session,
                                                 const vx_host_read_source *source,
                                                 const vx_host_read_assembly_limits *assembly_limits,
                                                 const vx_file_metadata *metadata,
                                                 uint32_t concurrency,
                                                 int32_t (*read_device)(void *,
                                                                        vx_cuda_device_read_range *,
                                                                        size_t,
                                                                        int32_t,
                                                                        void *,
                                                                        void *stream_owner,
                                                                        void (*release_stream)(void *),
                                                                        char *,
                                                                        size_t),
                                                 vx_error **error_out);

#ifdef __cplusplus
}
#endif
