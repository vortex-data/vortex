// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.arrow.ArrowAllocation;
import dev.vortex.io.NativeReadable;
import dev.vortex.jni.NativeDataSource;
import dev.vortex.jni.NativeExpression;
import dev.vortex.jni.NativePartition;
import dev.vortex.jni.NativeRuntime;
import dev.vortex.jni.NativeScan;
import dev.vortex.jni.NativeSession;
import java.io.IOException;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.OptionalLong;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.arrow.memory.AllocationListener;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.OutOfMemoryException;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

final class ReadLifecycleTest {
    private static int previousWorkers;
    private final BufferAllocator allocator = ArrowAllocation.rootAllocator();
    private final Session session = Session.create();

    @TempDir
    Path directory;

    private String uri;

    @BeforeAll
    static void driveCleanupTasks() {
        // Canceled I/O drivers must be polled to drop their futures, as Spark's worker pool does.
        previousWorkers = NativeRuntime.workerCount();
        NativeRuntime.setWorkerThreads(1);
    }

    @AfterAll
    static void restoreWorkers() {
        NativeRuntime.setWorkerThreads(previousWorkers);
    }

    @BeforeEach
    void writeFile() throws IOException {
        uri = directory.resolve("values.vortex").toString();
        Schema schema = new Schema(List.of(Field.notNullable("value", new ArrowType.Int(32, true))));
        try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
                VortexWriter writer =
                        VortexWriter.builder(session, uri, schema, allocator).build()) {
            IntVector values = (IntVector) root.getVector(0);
            values.allocateNew(3);
            for (int row = 0; row < 3; row++) {
                values.set(row, row + 10);
            }
            root.setRowCount(3);
            writer.writeBatch(root, allocator);
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {0L, -1L})
    void nativeEntryPointsAndConstructorsRejectInvalidPointers(long invalidPointer) {
        NativeSession.free(invalidPointer);
        NativeDataSource.free(invalidPointer);
        NativeExpression.free(invalidPointer);
        NativeScan.free(invalidPointer);
        NativePartition.free(invalidPointer);

        assertThrows(IllegalArgumentException.class, () -> Scan.fromPointer(session, invalidPointer));
        assertThrows(IllegalArgumentException.class, () -> Partition.fromPointer(session, invalidPointer));

        long[] out = new long[2];
        assertThrows(RuntimeException.class, () -> NativeSession.enableEdition(invalidPointer, "core2025.10.0"));
        String[] editions = {"core2025.10.0", "unstable2026.10.0"};
        assertThrows(RuntimeException.class, () -> NativeSession.enableEditions(invalidPointer, editions));
        assertThrows(RuntimeException.class, () -> NativeSession.newWriteSession(invalidPointer, editions));
        assertThrows(RuntimeException.class, () -> NativeDataSource.rowCount(invalidPointer, out));
        assertThrows(RuntimeException.class, () -> NativeDataSource.byteSize(invalidPointer, out));
        assertThrows(RuntimeException.class, () -> NativeExpression.not(invalidPointer));
        assertThrows(RuntimeException.class, () -> NativeExpression.isNull(invalidPointer));
        assertThrows(RuntimeException.class, () -> NativeExpression.isNotNull(invalidPointer));
        assertThrows(RuntimeException.class, () -> NativeExpression.mask(invalidPointer, invalidPointer));
        assertThrows(RuntimeException.class, () -> NativeExpression.like(invalidPointer, invalidPointer, false, false));
        assertThrows(RuntimeException.class, () -> NativeExpression.binary((byte) 0, invalidPointer, invalidPointer));
        assertThrows(RuntimeException.class, () -> NativeScan.nextPartition(invalidPointer));
        assertThrows(RuntimeException.class, () -> NativePartition.rowCount(invalidPointer, out));
        assertThrows(RuntimeException.class, () -> NativePartition.scanArrow(invalidPointer, invalidPointer, 0L));
    }

    @Test
    void sourceCloseIsIdempotentAndRejectsFurtherUse() {
        DataSource source = DataSource.open(session, uri);
        source.close();
        source.close();
        assertThrows(IllegalStateException.class, source::rowCount);
        assertThrows(IllegalStateException.class, source::byteSize);
        assertThrows(IllegalStateException.class, () -> source.arrowSchema(allocator));
        assertThrows(IllegalStateException.class, () -> source.scan(ScanOptions.of()));
    }

    @Test
    void sourceCloseReleasesItsNativeReadableWhileTheWrapperRemainsReachable() throws Exception {
        NativeInput input = openNativeInput();
        input.source().close();
        assertReadableReleased(input);
    }

    @Test
    void primedScanCloseReleasesThePartitionItHasNotReturned() throws Exception {
        NativeInput input = openNativeInput();
        Scan scan = input.source().scan(ScanOptions.of());
        assertTrue(scan.hasNext());
        input.source().close();
        assertFalse(input.readable().refersTo(null));
        scan.close();
        try {
            assertReadableReleased(input);
        } finally {
            Reference.reachabilityFence(scan);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2})
    void failedStreamAllocationOrImportReleasesTheConsumedPartition(int failingAllocation) throws Exception {
        NativeInput input = openNativeInput();
        Scan scan = input.source().scan(ScanOptions.of());
        Partition partition = scan.next();
        scan.close();
        input.source().close();
        assertFalse(input.readable().refersTo(null));
        AtomicInteger allocations = new AtomicInteger();
        AllocationListener listener = new AllocationListener() {
            @Override
            public void onPreAllocation(long size) {
                if (allocations.incrementAndGet() == failingAllocation) {
                    throw new OutOfMemoryException("injected allocation failure");
                }
            }
        };
        try (BufferAllocator limited = new RootAllocator(listener, Long.MAX_VALUE)) {
            assertThrows(OutOfMemoryException.class, () -> partition.scanArrow(limited));
            assertEquals(failingAllocation, allocations.get());
            assertEquals(0, limited.getAllocatedMemory());
            assertThrows(IllegalStateException.class, () -> partition.scanArrow(allocator));
            assertReadableReleased(input);
        } finally {
            Reference.reachabilityFence(partition);
            Reference.reachabilityFence(scan);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void closingUnusedOrPrimedScanMakesItTerminal(boolean prime) {
        try (DataSource source = DataSource.open(session, uri)) {
            Scan scan = source.scan(ScanOptions.of());
            if (prime) {
                assertTrue(scan.hasNext());
            }
            scan.close();
            scan.close();
            assertThrows(IllegalStateException.class, scan::hasNext);
            assertThrows(IllegalStateException.class, scan::next);
            assertThrows(IllegalStateException.class, () -> scan.arrowSchema(allocator));
            try (Scan another = source.scan(ScanOptions.of())) {
                assertTrue(another.hasNext());
            }
        }
    }

    @Test
    void exhaustedOpenScanRetainsIteratorSemantics() throws IOException {
        try (DataSource source = DataSource.open(session, uri);
                Scan scan = source.scan(ScanOptions.of())) {
            try (ArrowReader reader = scan.next().scanArrow(allocator)) {
                assertValues(reader);
            }
            assertFalse(scan.hasNext());
            assertFalse(scan.hasNext());
            assertThrows(NoSuchElementException.class, scan::next);
        }
    }

    @Test
    void scanSurvivesItsSourceAndReturnedPartitionSurvivesItsScan() throws IOException {
        DataSource source = DataSource.open(session, uri);
        Scan scan = source.scan(ScanOptions.of());
        source.close();
        Partition partition = scan.next();
        scan.close();
        assertEquals(3, partition.rowCount().orElseThrow());
        try (ArrowReader reader = partition.scanArrow(allocator)) {
            assertValues(reader);
        }
        assertThrows(IllegalStateException.class, partition::rowCount);
    }

    @Test
    void partitionRowCountAndScanArrowSerializeOwnership() throws Exception {
        var executor = Executors.newFixedThreadPool(2);
        try (DataSource source = DataSource.open(session, uri)) {
            for (int iteration = 0; iteration < 16; iteration++) {
                try (Scan scan = source.scan(ScanOptions.of())) {
                    Partition partition = scan.next();
                    CyclicBarrier start = new CyclicBarrier(2);
                    var metadata = executor.submit(() -> {
                        start.await();
                        try {
                            assertEquals(OptionalLong.of(3L), partition.rowCount());
                        } catch (IllegalStateException consumed) {
                            assertTrue(consumed.getMessage().contains("consumed"));
                        }
                        return null;
                    });
                    var transfer = executor.submit(() -> {
                        start.await();
                        try (ArrowReader reader = partition.scanArrow(allocator)) {
                            assertValues(reader);
                        }
                        return null;
                    });
                    metadata.get(10, TimeUnit.SECONDS);
                    transfer.get(10, TimeUnit.SECONDS);
                    assertThrows(IllegalStateException.class, partition::rowCount);
                }
            }
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    void nullNativePointersRejected() {
        assertThrows(RuntimeException.class, () -> NativePartition.rowCount(0L, new long[2]));
        assertThrows(RuntimeException.class, () -> NativePartition.scanArrow(0L, 0L, 0L));
        assertThrows(RuntimeException.class, () -> NativeSession.enableEdition(0L, "core2025.10.0"));
    }

    @Test
    void closedArrowReaderLeavesNothingAllocated() throws IOException {
        try (DataSource source = DataSource.open(session, uri);
                Scan scan = source.scan(ScanOptions.of());
                BufferAllocator tracked = new RootAllocator()) {
            try (ArrowReader reader = scan.next().scanArrow(tracked)) {
                assertValues(reader);
            }
            assertEquals(0, tracked.getAllocatedMemory());
        }
    }

    @Test
    void loadedBatchSurvivesClosingItsParentHandles() throws IOException {
        DataSource source = DataSource.open(session, uri);
        Scan scan = source.scan(ScanOptions.of());
        try (ArrowReader reader = scan.next().scanArrow(allocator)) {
            assertTrue(reader.loadNextBatch());
            scan.close();
            source.close();
            IntVector values = (IntVector) reader.getVectorSchemaRoot().getVector(0);
            assertEquals(3, values.getValueCount());
            assertEquals(10, values.get(0));
            assertEquals(12, values.get(2));
            assertFalse(reader.loadNextBatch());
        }
    }

    private record ExportedArrowReader(ArrowReader reader, WeakReference<Session> sessionRef) {}

    private ExportedArrowReader exportArrowReaderFromStandaloneSession() {
        Session standalone = Session.create();
        WeakReference<Session> sessionRef = new WeakReference<>(standalone);
        try (DataSource source = DataSource.open(standalone, uri);
                Scan scan = source.scan(ScanOptions.of())) {
            return new ExportedArrowReader(scan.next().scanArrow(allocator), sessionRef);
        }
    }

    @Test
    void arrowReaderSurvivesCollectedSession() throws Exception {
        ExportedArrowReader exported = exportArrowReaderFromStandaloneSession();
        try (ArrowReader reader = exported.reader()) {
            for (int attempt = 0; attempt < 100 && !exported.sessionRef().refersTo(null); attempt++) {
                System.gc();
                Thread.sleep(10);
            }
            assertTrue(exported.sessionRef().refersTo(null), "standalone session should be collectible after export");
            assertValues(reader);
        }
    }

    @Test
    void scanOptionsDistinguishZeroAndOpenEndedBounds() throws IOException {
        try (DataSource source = DataSource.open(session, uri)) {
            assertEquals(List.of(10, 11, 12), collectValues(source, ScanOptions.of()));
            assertEquals(
                    List.of(),
                    collectValues(source, ScanOptions.builder().limit(0).build()));
            assertEquals(
                    List.of(10),
                    collectValues(source, ScanOptions.builder().limit(1).build()));
            assertEquals(
                    List.of(),
                    collectValues(source, ScanOptions.builder().rowRangeEnd(0).build()));
            assertEquals(
                    List.of(10, 11),
                    collectValues(source, ScanOptions.builder().rowRangeEnd(2).build()));
            assertEquals(
                    List.of(10, 11, 12),
                    collectValues(source, ScanOptions.builder().rowRangeBegin(0).build()));
            assertEquals(
                    List.of(11, 12),
                    collectValues(source, ScanOptions.builder().rowRangeBegin(1).build()));
            assertEquals(
                    List.of(11, 12),
                    collectValues(
                            source,
                            ScanOptions.builder()
                                    .rowRangeBegin(1)
                                    .rowRangeEnd(3)
                                    .build()));
            assertEquals(
                    List.of(),
                    collectValues(source, ScanOptions.builder().rowRangeBegin(5).build()));
        }
    }

    private List<Integer> collectValues(DataSource source, ScanOptions options) throws IOException {
        List<Integer> out = new ArrayList<>();
        try (Scan scan = source.scan(options)) {
            while (scan.hasNext()) {
                try (ArrowReader reader = scan.next().scanArrow(allocator)) {
                    while (reader.loadNextBatch()) {
                        IntVector values =
                                (IntVector) reader.getVectorSchemaRoot().getVector(0);
                        for (int i = 0; i < values.getValueCount(); i++) {
                            out.add(values.get(i));
                        }
                    }
                }
            }
        }
        return out;
    }

    private static void assertValues(ArrowReader reader) throws IOException {
        int row = 0;
        while (reader.loadNextBatch()) {
            IntVector values = (IntVector) reader.getVectorSchemaRoot().getVector(0);
            for (int i = 0; i < values.getValueCount(); i++) {
                assertEquals(row + 10, values.get(i));
                row++;
            }
        }
        assertEquals(3, row);
    }

    private NativeInput openNativeInput() throws IOException {
        NativeReadable readable = new ByteArrayReadable(uri, Files.readAllBytes(Path.of(uri)));
        return new NativeInput(DataSource.open(session, readable), new WeakReference<>(readable));
    }

    private static void assertReadableReleased(NativeInput input) throws InterruptedException {
        try {
            for (int attempt = 0; attempt < 100 && !input.readable().refersTo(null); attempt++) {
                System.gc();
                Thread.sleep(10);
            }
            assertTrue(input.readable().refersTo(null), "native handles still own the readable");
        } finally {
            // GC observes release of native global references, not Cleaner release of these wrappers.
            Reference.reachabilityFence(input);
        }
    }

    private record NativeInput(DataSource source, WeakReference<NativeReadable> readable) {}

    private static final class ByteArrayReadable implements NativeReadable {
        private final String name;
        private final byte[] bytes;

        private ByteArrayReadable(String name, byte[] bytes) {
            this.name = name;
            this.bytes = bytes;
        }

        @Override
        public String name() {
            return name;
        }

        @Override
        public long length() {
            return bytes.length;
        }

        @Override
        public void readFully(long position, ByteBuffer buffer) {
            buffer.put(bytes, Math.toIntExact(position), buffer.remaining());
        }

        @Override
        public void close() {}
    }
}
