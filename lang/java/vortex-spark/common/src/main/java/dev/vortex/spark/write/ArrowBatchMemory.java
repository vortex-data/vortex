// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.write;

import dev.vortex.relocated.org.apache.arrow.memory.AllocationListener;
import dev.vortex.relocated.org.apache.arrow.memory.ArrowBuf;
import dev.vortex.relocated.org.apache.arrow.memory.ReferenceManager;
import dev.vortex.relocated.org.apache.arrow.vector.BaseFixedWidthVector;
import dev.vortex.relocated.org.apache.arrow.vector.BaseVariableWidthVector;
import dev.vortex.relocated.org.apache.arrow.vector.FieldVector;
import dev.vortex.relocated.org.apache.arrow.vector.VectorSchemaRoot;
import dev.vortex.relocated.org.apache.arrow.vector.complex.ListVector;
import dev.vortex.relocated.org.apache.arrow.vector.complex.StructVector;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Tells whether the open batch's buffers hold at least a threshold of bytes, counting only the vectors' own buffers,
 * not older batches that native code still holds. Listens to the batch's allocator so that it only walks the vectors
 * once new allocations might have reached the threshold.
 */
final class ArrowBatchMemory implements AllocationListener {
    private final long threshold;
    private final AtomicLong allocatedBytes = new AtomicLong();
    private FieldVector[] vectors = new FieldVector[0];
    private long measuredBytes;
    private long allocatedBytesAtMeasure;

    ArrowBatchMemory(long threshold) {
        this.threshold = threshold;
    }

    @Override
    public void onAllocation(long size) {
        allocatedBytes.addAndGet(size);
    }

    /** Measures the vectors of {@code root}, which keeps the same vectors across batches. */
    void track(VectorSchemaRoot root) {
        List<FieldVector> flattened = new ArrayList<>();
        for (FieldVector vector : root.getFieldVectors()) {
            flatten(vector, flattened);
        }
        vectors = flattened.toArray(FieldVector[]::new);
    }

    /**
     * Whether the open batch holds at least the threshold. Buffers only grow through allocations, so the batch holds at
     * most the last measurement plus what was allocated since, doubled in case an allocation manager holds more than it
     * reports.
     */
    boolean reached() {
        long allocated = allocatedBytes.get();
        if (measuredBytes + 2 * (allocated - allocatedBytesAtMeasure) < threshold) {
            return false;
        }
        measuredBytes = bytes();
        allocatedBytesAtMeasure = allocated;
        return measuredBytes >= threshold;
    }

    /** Whether the open batch holds at least the threshold, measured now. */
    boolean full() {
        return bytes() >= threshold;
    }

    long bytes() {
        long total = 0;
        for (FieldVector vector : vectors) {
            total += bytes(vector);
        }
        return total;
    }

    /** Starts the next batch, once the root has released the last one's buffers. */
    void reset() {
        measuredBytes = 0;
        allocatedBytesAtMeasure = allocatedBytes.get();
    }

    private static void flatten(FieldVector vector, List<FieldVector> vectors) {
        vectors.add(vector);
        for (FieldVector child : vector.getChildrenFromFields()) {
            flatten(child, vectors);
        }
    }

    /**
     * The allocations {@code vector}'s own buffers hold. Arrow slices a fixed-width vector's validity and data, and a
     * variable-width vector's validity and offsets, from one allocation, so a buffer sharing the validity's is counted
     * once. Buffers never share an allocation across vectors.
     */
    private static long bytes(FieldVector vector) {
        // getFieldBuffers() finalizes variable-width offsets using valueCount, which is still zero mid-batch.
        ReferenceManager validity = vector.getValidityBuffer().getReferenceManager();
        long total = validity.getSize();
        if (vector instanceof BaseFixedWidthVector) {
            total += unlessShared(vector.getDataBuffer(), validity);
        } else if (vector instanceof BaseVariableWidthVector) {
            total += unlessShared(vector.getDataBuffer(), validity);
            total += unlessShared(vector.getOffsetBuffer(), validity);
        } else if (vector instanceof ListVector) {
            total += unlessShared(vector.getOffsetBuffer(), validity);
        } else if (!(vector instanceof StructVector)) {
            throw new IllegalArgumentException(
                    "Unsupported writer vector: " + vector.getClass().getName());
        }
        return total;
    }

    private static long unlessShared(ArrowBuf buffer, ReferenceManager validity) {
        ReferenceManager manager = buffer.getReferenceManager();
        return manager == validity ? 0 : manager.getSize();
    }
}
