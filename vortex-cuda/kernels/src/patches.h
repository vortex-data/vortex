// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Type tag for chunk_offsets pointer.
typedef enum { CO_U8 = 0, CO_U16 = 1, CO_U32 = 2, CO_U64 = 3 } ChunkOffsetType;

/// GPU-resident patches for fused CUDA exception patching.
///
/// Patches are stored in sorted order within each chunk. The chunk_offsets
/// array maps each chunk to the start of its range in the indices/values arrays.
/// The array is kept unsliced so entry 0 plus offset_within_chunk always gives
/// the base index into indices/values; first_chunk and n_chunks define the
/// active chunk window. The final offset is implicit and equals num_patches.
///
/// A NULL chunk_offsets pointer indicates no patches are present.
typedef struct {
    // Unsliced: entry 0 + offset_within_chunk is the base of `indices`/`values`.
    void *chunk_offsets;
    ChunkOffsetType chunk_offset_type;
    uint32_t *indices;
    void *values;
    uint32_t offset;
    uint32_t offset_within_chunk;
    uint32_t num_patches;
    // Index into `chunk_offsets` of this view's chunk 0.
    uint32_t first_chunk;
    uint32_t n_chunks;
} GPUPatches;

#ifdef __cplusplus
}
#endif
