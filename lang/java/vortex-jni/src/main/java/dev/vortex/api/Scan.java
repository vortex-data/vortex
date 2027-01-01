// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import dev.vortex.VortexCleaner;
import dev.vortex.jni.NativePartition;
import dev.vortex.jni.NativeScan;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.util.Iterator;
import java.util.NoSuchElementException;
import java.util.concurrent.atomic.AtomicLong;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.types.pojo.Schema;

/**
 * A lazy handle to a set of {@link Partition partitions}.
 *
 * <p>Call {@link #close()} to release the scan and any partition prefetched by {@link #hasNext()} but not yet returned
 * by {@link #next()}. Partitions already returned remain valid. {@link VortexCleaner} releases an unclosed scan when it
 * becomes unreachable.
 *
 * <p>Native calls are synchronized with {@code close()} to prevent another thread from freeing the handle during an
 * operation.
 */
public final class Scan implements Iterator<Partition>, AutoCloseable {
    private final Session session;
    private final long pointer;

    private final AtomicLong nextPartitionPointer = new AtomicLong();
    private final Cleaner.Cleanable cleanable;
    private boolean primed;
    private boolean closed;

    private Scan(Session session, long pointer) {
        if (pointer == 0 || pointer == -1) {
            throw new IllegalArgumentException("invalid scan pointer");
        }
        this.session = session;
        this.pointer = pointer;
        AtomicLong pending = nextPartitionPointer;
        cleanable = VortexCleaner.register(this, () -> {
            try {
                long partition = pending.getAndSet(0);
                if (partition != 0) {
                    NativePartition.free(partition);
                }
            } finally {
                NativeScan.free(pointer);
            }
        });
    }

    static Scan fromPointer(Session session, long pointer) {
        return new Scan(session, pointer);
    }

    /**
     * Arrow schema produced by this scan. Must be called before the first call to {@link #hasNext()}/{@link #next()}.
     *
     * <p>Unprojected scans over a single-file {@link DataSource} preserve its field IDs on both this schema and each
     * partition's Arrow stream. Projected scans and multi-file data sources omit unverified field IDs.
     */
    public synchronized Schema arrowSchema(BufferAllocator allocator) {
        if (closed) {
            throw new IllegalStateException("scan is closed");
        }
        try (ArrowSchema schema = ArrowSchema.allocateNew(allocator)) {
            NativeScan.arrowSchema(session.nativePointer(), pointer, schema.memoryAddress());
            return Data.importSchema(allocator, schema, null);
        } finally {
            Reference.reachabilityFence(session);
            Reference.reachabilityFence(this);
        }
    }

    /**
     * {@inheritDoc}
     *
     * @throws IllegalStateException if this scan has been closed
     */
    @Override
    public synchronized boolean hasNext() {
        if (closed) {
            throw new IllegalStateException("scan is closed");
        }
        try {
            if (!primed) {
                nextPartitionPointer.set(NativeScan.nextPartition(pointer));
                primed = true;
            }
            long nextPtr = nextPartitionPointer.get();
            return nextPtr != 0 && nextPtr != -1;
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    /**
     * {@inheritDoc}
     *
     * @throws IllegalStateException if this scan has been closed
     */
    @Override
    public synchronized Partition next() {
        if (!hasNext()) {
            throw new NoSuchElementException();
        }
        long ptr = nextPartitionPointer.getAndSet(0);
        primed = false;
        return Partition.fromPointer(session, ptr);
    }

    /** Releases this scan once, without closing partitions already returned to the caller. */
    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            cleanable.clean();
        }
    }
}
