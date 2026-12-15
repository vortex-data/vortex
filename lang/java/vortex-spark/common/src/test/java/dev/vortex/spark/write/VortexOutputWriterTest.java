// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.write;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.api.DataSource;
import dev.vortex.api.Scan;
import dev.vortex.api.ScanOptions;
import dev.vortex.io.NativeWritable;
import dev.vortex.jni.NativeFiles;
import dev.vortex.relocated.org.apache.arrow.memory.ArrowBuf;
import dev.vortex.relocated.org.apache.arrow.memory.BufferAllocator;
import dev.vortex.relocated.org.apache.arrow.memory.RootAllocator;
import dev.vortex.relocated.org.apache.arrow.vector.FieldVector;
import dev.vortex.relocated.org.apache.arrow.vector.VectorSchemaRoot;
import dev.vortex.relocated.org.apache.arrow.vector.complex.StructVector;
import dev.vortex.relocated.org.apache.arrow.vector.ipc.ArrowReader;
import dev.vortex.spark.VortexOptions;
import dev.vortex.spark.VortexSparkSession;
import dev.vortex.spark.io.HadoopWritable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;
import org.apache.hadoop.conf.Configuration;
import org.apache.spark.sql.catalyst.InternalRow;
import org.apache.spark.sql.catalyst.expressions.GenericInternalRow;
import org.apache.spark.sql.catalyst.expressions.UnsafeProjection;
import org.apache.spark.sql.catalyst.expressions.UnsafeRow;
import org.apache.spark.sql.catalyst.util.ArrayBasedMapData;
import org.apache.spark.sql.catalyst.util.GenericArrayData;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.apache.spark.unsafe.Platform;
import org.apache.spark.unsafe.types.UTF8String;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

final class VortexOutputWriterTest {
    private static final int DEFAULT = 2048;

    @TempDir
    Path tempDir;

    @Test
    void batchBytesMatchesExportedNestedVectors() {
        StructType nested = new StructType()
                .add("name", DataTypes.StringType, true)
                .add("price", DataTypes.createDecimalType(9, 2), true)
                .add("tags", DataTypes.createArrayType(DataTypes.StringType, true), true)
                .add("counts", DataTypes.createMapType(DataTypes.StringType, DataTypes.LongType), true);
        StructType schema = new StructType().add("nested", nested, true);
        try (BufferAllocator allocator = new RootAllocator();
                VectorSchemaRoot root = VectorSchemaRoot.create(SparkToArrowSchema.convert(schema), allocator)) {
            root.allocateNew();
            FieldVector vector = root.getVector(0);
            ArrowFieldWriter<?> writer = ArrowFieldWriter.create(vector, nested);
            VortexOutputWriter output = writer("nested-summary.vortex", schema, Map.of());
            for (int i = 0; i < 11; i++) {
                UTF8String value = UTF8String.fromString("value-" + i);
                GenericInternalRow row = new GenericInternalRow(new Object[] {
                    i % 3 == 1 ? null : value,
                    org.apache.spark.sql.types.Decimal.apply(new java.math.BigDecimal("12.34")),
                    new GenericArrayData(new Object[] {value, null}),
                    new ArrayBasedMapData(
                            new GenericArrayData(new Object[] {value}), new GenericArrayData(new long[] {i}))
                });
                GenericInternalRow input = new GenericInternalRow(new Object[] {i < 9 ? row : null});
                writer.write(input, 0);
                output.write(input);
            }
            root.setRowCount(11);
            output.close();
            assertEquals(vector.getBufferSize(), output.summary().orElseThrow().peakBatchBytes());
        }
    }

    @Test
    void anUnsetBatchSizeFallsBackToTheDefault() {
        assertEquals(DEFAULT, VortexOutputWriter.configuredBatchSize(VortexOptions.empty()));
    }

    @Test
    void theGenericBatchSizeIsHonoured() {
        assertEquals(4096, VortexOutputWriter.configuredBatchSize(options(Map.of("batch.size", "4096"))));
    }

    @Test
    void theVortexBatchSizeOverridesTheGenericOne() {
        VortexOptions options = options(Map.of("batch.size", "4096", "vortex.write.batch.size", "512"));

        // A job that sets one batch size across formats can still say something different for Vortex.
        assertEquals(512, VortexOutputWriter.configuredBatchSize(options));
    }

    @Test
    void theOverrideStandsEvenWhenTheGenericValueIsUnusable() {
        VortexOptions options = options(Map.of("batch.size", "lots", "vortex.write.batch.size", "512"));

        assertEquals(512, VortexOutputWriter.configuredBatchSize(options));
    }

    @Test
    void eitherNameIsFoundUnderAnyCasing() {
        assertEquals(64, VortexOutputWriter.configuredBatchSize(options(Map.of("BATCH.SIZE", "64"))));
        assertEquals(64, VortexOutputWriter.configuredBatchSize(options(Map.of("Vortex.Write.Batch.Size", "64"))));
    }

    @Test
    void aBatchSizeOfTheWrongShapeNamesItsOption() {
        VortexOptions options = options(Map.of("vortex.write.batch.size", "lots"));

        assertTrue(assertThrows(IllegalArgumentException.class, () -> VortexOutputWriter.configuredBatchSize(options))
                .getMessage()
                .contains("vortex.write.batch.size"));
    }

    @Test
    void batchBytesAreOptional() {
        assertEquals(0, VortexOutputWriter.configuredBatchBytes(VortexOptions.empty()));
        assertEquals(1, VortexOutputWriter.configuredBatchBytes(options(Map.of("vortex.write.batch.bytes", "1"))));
    }

    @Test
    void theRowLimitStillFlushesWithAByteLimit() {
        StructType schema = new StructType().add("id", DataTypes.LongType, false);
        VortexOutputWriter writer = writer(
                "row-limit.vortex",
                schema,
                Map.of("batch.size", "3", "vortex.write.batch.bytes", Long.toString(Long.MAX_VALUE)));
        try {
            for (long i = 0; i < 7; i++) {
                writer.write(new GenericInternalRow(new Object[] {i}));
                assertEquals((i + 1) % 3, writer.batchRowCount());
            }
        } finally {
            writer.close();
        }
        assertEquals(List.of("0", "1", "2", "3", "4", "5", "6"), readRows(writer.path()));
    }

    @Test
    void aByteLimitFlushesNestedAndOversizedRowsBeforeTheRowLimit() {
        StructType schema = new StructType()
                .add("id", DataTypes.LongType, false)
                .add("nested", new StructType().add("s", DataTypes.StringType, false), false);
        VortexOutputWriter writer = writer("byte-limit.vortex", schema, Map.of("vortex.write.batch.bytes", "1000000"));
        String large = "x".repeat(2_000_000);
        try {
            writer.write(new GenericInternalRow(
                    new Object[] {0L, new GenericInternalRow(new Object[] {UTF8String.fromString("small")})}));
            assertEquals(1, writer.batchRowCount());
            writer.write(new GenericInternalRow(
                    new Object[] {1L, new GenericInternalRow(new Object[] {UTF8String.fromString(large)})}));
            assertEquals(0, writer.batchRowCount());
            writer.write(new GenericInternalRow(
                    new Object[] {2L, new GenericInternalRow(new Object[] {UTF8String.fromString("tail")})}));
            assertEquals(1, writer.batchRowCount());
            writer.write(new GenericInternalRow(
                    new Object[] {3L, new GenericInternalRow(new Object[] {UTF8String.fromString("last")})}));
            assertEquals(2, writer.batchRowCount());
        } finally {
            writer.close();
        }
        assertEquals(2, writer.summary().orElseThrow().batchCount());
        assertTrue(writer.summary().orElseThrow().peakBatchBytes() >= large.length());
        assertEquals(
                List.of(
                        "0\t{\"s\":\"small\"}",
                        "1\t{\"s\":\"" + large + "\"}",
                        "2\t{\"s\":\"tail\"}",
                        "3\t{\"s\":\"last\"}"),
                readRows(writer.path()));
    }

    @Test
    void aBatchThatOnlyReachesTheByteLimitWhenItsNullsAreAllocatedDoesNotShrinkTheNext() {
        StructType nested = new StructType();
        for (int i = 0; i < 8; i++) {
            nested = nested.add("v" + i, DataTypes.LongType);
        }
        StructType schema = new StructType().add("nested", nested);
        VortexOutputWriter writer = writer(
                "null-structs.vortex", schema, Map.of("batch.size", "4096", "vortex.write.batch.bytes", "65536"));
        try {
            for (int i = 1; i <= 4098; i++) {
                writer.write(new GenericInternalRow(new Object[] {null}));
                assertEquals(i % 4096, writer.batchRowCount());
            }
        } finally {
            writer.close();
        }
        assertEquals(4098, readRows(writer.path()).size());
    }

    @Test
    void aThresholdSmallerThanOneRowsAllocationStillMakesProgress() {
        StructType schema = new StructType().add("id", DataTypes.LongType, false);
        VortexOutputWriter writer =
                writer("single-row-batches.vortex", schema, Map.of("vortex.write.batch.bytes", "1"));
        try {
            for (long i = 0; i < 4; i++) {
                writer.write(new GenericInternalRow(new Object[] {i}));
                assertEquals(0, writer.batchRowCount());
            }
        } finally {
            writer.close();
        }
        assertEquals(List.of("0", "1", "2", "3"), readRows(writer.path()));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void fixedWidthFieldsKeepTheirCapacityWhileStringsBesideThemShrink(boolean inStruct) {
        StructType fields = new StructType().add("n", DataTypes.LongType, false).add("s", DataTypes.StringType, false);
        StructType schema = inStruct ? new StructType().add("value", fields, false) : fields;
        VortexOutputWriter writer = writer("fixed-width-capacity.vortex", schema, Map.of("batch.size", "1024"));
        Function<String, InternalRow> row = text -> {
            InternalRow values = new GenericInternalRow(new Object[] {7L, UTF8String.fromString(text)});
            return inStruct ? new GenericInternalRow(new Object[] {values}) : values;
        };
        try {
            for (String text : new String[] {"x".repeat(128), "a"}) {
                for (int i = 0; i < 1024; i++) {
                    writer.write(row.apply(text));
                }
            }
            writer.write(row.apply("a"));
            VectorSchemaRoot root = writer.vectorSchemaRoot();
            FieldVector parent = inStruct ? root.getVector("value") : null;
            FieldVector n = inStruct ? (FieldVector) ((StructVector) parent).getChild("n") : root.getVector("n");
            FieldVector s = inStruct ? (FieldVector) ((StructVector) parent).getChild("s") : root.getVector("s");
            assertTrue(n.getValueCapacity() >= 1024, "n kept " + n.getValueCapacity() + " values");
            long sBytes = s.getDataBuffer().capacity();
            assertTrue(sBytes < 16384, "s kept " + sBytes + " bytes");
        } finally {
            writer.close();
        }
        assertEquals(2049, readRows(writer.path()).size());
    }

    @ParameterizedTest
    @ValueSource(strings = {"string", "binary", "list", "map", "struct"})
    void variableWidthCapacityIsKeptWhileUsedAndShrinksAfterValuesGetSmaller(String shape) {
        CapacityValue large = capacityValue(shape, 128);
        CapacityValue small = capacityValue(shape, 1);
        StructType schema = new StructType().add("value", large.type(), true);
        GenericInternalRow largeRow = new GenericInternalRow(new Object[] {large.value()});
        GenericInternalRow smallRow = new GenericInternalRow(new Object[] {small.value()});
        VortexOutputWriter writer = writer("adaptive-capacity.vortex", schema, Map.of("batch.size", "256"));
        try {
            for (int i = 0; i < 256; i++) {
                writer.write(largeRow);
            }
            long afterFull = bytesAllocatedByWrite(writer, smallRow);
            assertTrue(afterFull >= 16384, "after a full batch, the next batch allocated " + afterFull + " bytes");
            for (int i = 1; i < 256; i++) {
                writer.write(smallRow);
            }
            long afterSparse = bytesAllocatedByWrite(writer, smallRow);
            assertTrue(afterSparse < 16384, "after a sparse batch, the next batch allocated " + afterSparse + " bytes");
        } finally {
            writer.close();
        }
        List<String> expected = new ArrayList<>(Collections.nCopies(256, large.expected()));
        expected.addAll(Collections.nCopies(257, small.expected()));
        assertEquals(expected, readRows(writer.path()));
    }

    @Test
    void sparseMapValuesShrinkWhileTheirKeysStayDense() {
        StructType schema = new StructType()
                .add("m", DataTypes.createMapType(DataTypes.StringType, DataTypes.StringType, false), false);
        VortexOutputWriter writer = writer("map-values.vortex", schema, Map.of("batch.size", "256"));
        try {
            for (int i = 0; i < 256; i++) {
                writer.write(mapRow(128));
            }
            for (int i = 0; i < 256; i++) {
                writer.write(mapRow(1));
            }
            // Four 256-byte keys a row fill about 256 KiB; values kept from the first batch would add 128 KiB.
            long allocated = bytesAllocatedByWrite(writer, mapRow(1));
            assertTrue(allocated < 320 << 10, "the next batch allocated " + allocated + " bytes");
        } finally {
            writer.close();
        }
        assertEquals(513, readRows(writer.path()).size());
    }

    private static InternalRow mapRow(int valueLength) {
        Object[] keys = new Object[4];
        Object[] values = new Object[4];
        for (int i = 0; i < 4; i++) {
            keys[i] = UTF8String.fromString(i + "k".repeat(255));
            values[i] = UTF8String.fromString("v".repeat(valueLength));
        }
        return new GenericInternalRow(
                new Object[] {new ArrayBasedMapData(new GenericArrayData(keys), new GenericArrayData(values))});
    }

    /** The bytes the open batch's vectors hold after writing {@code row}, which starts a batch. */
    private static long bytesAllocatedByWrite(VortexOutputWriter writer, InternalRow row) {
        writer.write(row);
        ArrowBatchMemory memory = new ArrowBatchMemory(Long.MAX_VALUE);
        memory.track(writer.vectorSchemaRoot());
        return memory.bytes();
    }

    private record CapacityValue(DataType type, Object value, String expected) {}

    private static CapacityValue capacityValue(String shape, int size) {
        long[] values = new long[size];
        Arrays.setAll(values, i -> i);
        String text = "x".repeat(size);
        return switch (shape) {
            case "string" -> new CapacityValue(DataTypes.StringType, UTF8String.fromString(text), text);
            case "binary" -> new CapacityValue(DataTypes.BinaryType, new byte[size], Arrays.toString(new byte[size]));
            case "list" ->
                new CapacityValue(
                        DataTypes.createArrayType(DataTypes.LongType, false),
                        new GenericArrayData(values),
                        Arrays.toString(values).replace(" ", ""));
            case "map" -> {
                List<String> entries = new ArrayList<>();
                for (long value : values) {
                    entries.add("{\"key\":" + value + ",\"value\":" + value + "}");
                }
                yield new CapacityValue(
                        DataTypes.createMapType(DataTypes.LongType, DataTypes.LongType, false),
                        new ArrayBasedMapData(new GenericArrayData(values), new GenericArrayData(values)),
                        "[" + String.join(",", entries) + "]");
            }
            case "struct" ->
                new CapacityValue(
                        new StructType().add("text", DataTypes.StringType, true),
                        new GenericInternalRow(new Object[] {UTF8String.fromString(text)}),
                        "{\"text\":\"" + text + "\"}");
            default -> throw new IllegalArgumentException(shape);
        };
    }

    @Test
    void aMalformedCompactOptionFailsWhenSparkBuildsTheFactory() {
        StructType schema = new StructType().add("id", DataTypes.LongType, false);
        VortexOptions options = options(Map.of("vortex.write.compact", "maybe"));

        // Spark builds the factory on the driver, so a malformed value fails before any task starts.
        assertTrue(assertThrows(IllegalArgumentException.class, () -> new VortexOutputWriterFactory(schema, options))
                .getMessage()
                .contains("vortex.write.compact"));
    }

    @Test
    void closeSummarizesTheFile() throws IOException {
        StructType schema =
                new StructType().add("id", DataTypes.LongType, false).add("s", DataTypes.StringType, true);
        VortexOutputWriter writer = writer("summary.vortex", schema, Map.of("vortex.write.batch.size", "100"));
        assertTrue(writer.summary().isEmpty());
        int rows = 250;
        for (long i = 0; i < rows; i++) {
            writer.write(new GenericInternalRow(new Object[] {i, UTF8String.fromString("row-" + i)}));
        }
        writer.close();

        VortexOutputWriteSummary summary = writer.summary().orElseThrow();
        assertEquals(rows, summary.rowCount());
        assertEquals(Files.size(tempDir.resolve("summary.vortex")), summary.fileSize());
        assertEquals(3, summary.batchCount());
        assertTrue(summary.peakBatchBytes() > 0, summary.toString());
        assertTrue(summary.peakBufferedBytes() >= 0, summary.toString());
        assertEquals(2, summary.fileSummary().columnStatistics().size());
    }

    @Test
    void aFailedWriteLeavesNoSummary() {
        StructType schema = new StructType().add("s", DataTypes.StringType, true);
        VortexOutputWriter writer = writer("no-summary.vortex", schema, Map.of());
        // A java.lang.String is not a UTF8String.
        assertThrows(ClassCastException.class, () -> writer.write(new GenericInternalRow(new Object[] {"a"})));
        writer.close();

        assertTrue(writer.summary().isEmpty());
    }

    /**
     * The native writer keeps every batch it receives until a row block is complete, so the memory each batch takes
     * must be proportional to its rows, not to Arrow's default vector capacity of a few thousand values.
     */
    @Test
    void memoryGrowsWithRowsNotBatches() {
        StructType schema = new StructType()
                .add("id", DataTypes.LongType, false)
                .add("s", DataTypes.StringType, true)
                .add("a", DataTypes.createArrayType(DataTypes.LongType, false), true);

        VortexOutputWriter writer = writer("tiny-batches.vortex", schema, Map.of("vortex.write.batch.size", "1"));
        int rows = 400;
        for (long i = 0; i < rows; i++) {
            writer.write(new GenericInternalRow(
                    new Object[] {i, UTF8String.fromString("row-" + i), new GenericArrayData(new long[] {i, i + 1})}));
        }
        // Measured before close, while the native writer still holds the batches.
        long held = writer.allocator().getAllocatedMemory();
        writer.close();

        assertTrue(held < 4L << 20, "the writer holds " + (held >> 10) + " KiB for " + rows + " rows");
        assertEquals(rows, readRows(writer.path()).size());
    }

    /** Nothing is written below a null struct, so its leaves keep their initial capacity however many rows arrive. */
    @Test
    void nullStructsAllocateNothingBelowThem() {
        StructType leaves = new StructType();
        for (int i = 0; i < 32; i++) {
            leaves = leaves.add("l" + i, DataTypes.LongType, true);
        }
        StructType schema =
                new StructType().add("id", DataTypes.LongType, false).add("st", leaves, true);
        VortexOutputWriter writer = writer("null-structs.vortex", schema, Map.of("vortex.write.batch.size", "4096"));
        int rows = 4000;
        for (long i = 0; i < rows; i++) {
            writer.write(new GenericInternalRow(new Object[] {i, null}));
        }
        long held = writer.allocator().getAllocatedMemory();
        writer.close();

        assertTrue(held < 256 << 10, "the writer holds " + (held >> 10) + " KiB for " + rows + " rows");
        assertEquals(rows, readRows(writer.path()).size());
    }

    /** A row that fails part-way leaves the batch misaligned, so the writer refuses later rows and drops the batch. */
    @Test
    void aRowThatFailsPartWayDiscardsTheBatch() {
        StructType schema =
                new StructType().add("id", DataTypes.LongType, false).add("s", DataTypes.StringType, true);
        VortexOutputWriter writer = writer("failed.vortex", schema, Map.of());
        BufferAllocator allocator = writer.allocator();
        writer.write(new GenericInternalRow(new Object[] {1L, UTF8String.fromString("a")}));
        // id is appended, then s fails: a java.lang.String is not a UTF8String.
        assertThrows(ClassCastException.class, () -> writer.write(new GenericInternalRow(new Object[] {2L, "b"})));
        assertThrows(
                IllegalStateException.class,
                () -> writer.write(new GenericInternalRow(new Object[] {3L, UTF8String.fromString("c")})));
        writer.close();

        assertEquals(0, allocator.getAllocatedMemory());
        assertThrows(RuntimeException.class, () -> DataSource.open(VortexSparkSession.get(), writer.path()));
    }

    @Test
    void constructorFailureClosesWritableOnRuntimeAndIoErrors() {
        StructType unsupportedSchema = new StructType().add("interval", DataTypes.CalendarIntervalType, true);
        AtomicBoolean closedOnRuntime = new AtomicBoolean(false);
        NativeWritable runtimeSink = trackingWritable(closedOnRuntime);
        assertThrows(
                UnsupportedOperationException.class,
                () -> new VortexOutputWriter(
                        tempDir.resolve("unsupported.vortex").toUri().toString(),
                        unsupportedSchema,
                        VortexOptions.empty(),
                        runtimeSink));
        assertTrue(closedOnRuntime.get(), "writable should be closed when constructor throws RuntimeException");

        StructType validSchema = new StructType().add("id", DataTypes.LongType, false);
        AtomicBoolean closedOnIo = new AtomicBoolean(false);
        NativeWritable ioSink = trackingWritable(closedOnIo);
        assertThrows(
                UncheckedIOException.class,
                () -> new VortexOutputWriter(
                        tempDir.resolve("bad-meta.vortex").toUri().toString(),
                        validSchema,
                        VortexOptions.empty(),
                        ioSink,
                        Map.of("k".repeat(1024), new byte[] {1})));
        assertTrue(closedOnIo.get(), "writable should be closed when constructor throws IOException");
    }

    private static NativeWritable trackingWritable(AtomicBoolean closed) {
        return new NativeWritable() {
            @Override
            public void write(byte[] buffer, int offset, int length) {}

            @Override
            public void flush() {}

            @Override
            public void close() {
                closed.set(true);
            }
        };
    }

    /**
     * Spark hands the writer one UnsafeRow object, rewritten in place for every row, so the writer has to consume each
     * row before write() returns, including nulls and nested values, and across batch boundaries. The row's memory may
     * be off-heap, and a byte[] behind a binary value may be overwritten by the caller afterwards.
     */
    @Test
    void consumesReusedRowsAtWriteTime() {
        StructType schema = new StructType()
                .add("id", DataTypes.LongType, false)
                .add("s", DataTypes.StringType, true)
                .add(
                        "st",
                        new StructType().add("a", DataTypes.LongType, false).add("b", DataTypes.StringType, true),
                        true)
                .add("arr", DataTypes.createArrayType(DataTypes.LongType, false), true)
                .add("m", DataTypes.createMapType(DataTypes.StringType, DataTypes.LongType, false), true)
                .add("bin", DataTypes.BinaryType, false);
        UnsafeProjection projection = UnsafeProjection.create(schema);

        VortexOutputWriter writer = writer("reused-rows.vortex", schema, Map.of("vortex.write.batch.size", "4"));
        List<String> expected = new ArrayList<>();
        byte[] bin = new byte[2];
        for (long i = 0; i < 12; i++) {
            boolean odd = i % 2 == 1;
            long[] arr = new long[(int) (i % 3)];
            Arrays.setAll(arr, k -> k);
            bin[0] = (byte) i;
            bin[1] = (byte) -i;
            GenericInternalRow generic = new GenericInternalRow(new Object[] {
                i,
                odd ? null : UTF8String.fromString("s" + i),
                odd ? null : new GenericInternalRow(new Object[] {i, UTF8String.fromString("b" + i)}),
                new GenericArrayData(arr),
                odd
                        ? null
                        : new ArrayBasedMapData(
                                new GenericArrayData(new Object[] {UTF8String.fromString("k" + i)}),
                                new GenericArrayData(new long[] {i})),
                bin,
            });
            UnsafeRow unsafeRow = projection.apply(generic);
            switch ((int) (i % 3)) {
                case 0 -> writer.write(unsafeRow);
                case 1 -> {
                    // The same row in off-heap memory, overwritten and freed as soon as write() returns.
                    int size = unsafeRow.getSizeInBytes();
                    long address = Platform.allocateMemory(size);
                    try {
                        Platform.copyMemory(unsafeRow.getBaseObject(), unsafeRow.getBaseOffset(), null, address, size);
                        UnsafeRow offHeap = new UnsafeRow(schema.length());
                        offHeap.pointTo(null, address, size);
                        writer.write(offHeap);
                        Platform.setMemory(address, (byte) 0x5a, size);
                    } finally {
                        Platform.freeMemory(address);
                    }
                }
                default -> writer.write(generic);
            }
            Arrays.fill(bin, (byte) 0x5a);
            expected.add(String.join(
                    "\t",
                    Long.toString(i),
                    odd ? "null" : "s" + i,
                    odd ? "null" : "{\"a\":" + i + ",\"b\":\"b" + i + "\"}",
                    Arrays.toString(arr).replace(" ", ""),
                    odd ? "null" : "[{\"key\":\"k" + i + "\",\"value\":" + i + "}]",
                    "[" + i + ", " + -i + "]"));
        }
        writer.close();

        assertEquals(expected, readRows(writer.path()));
    }

    /** A buffer released after close stands in for a late native release: close succeeds and the memory is freed. */
    @Test
    void aLateReleaseDoesNotFailCloseAndIsStillFreed() {
        StructType schema = new StructType().add("id", DataTypes.LongType, false);
        VortexOutputWriter writer = writer("late-release.vortex", schema, Map.of());
        BufferAllocator allocator = writer.allocator();
        writer.write(new GenericInternalRow(new Object[] {1L}));
        ArrowBuf held = allocator.buffer(64);
        writer.close();
        held.close();

        assertEquals(0, allocator.getAllocatedMemory());
        assertEquals(1, readRows(writer.path()).size());
    }

    @Test
    void storesFooterMetadata(@TempDir Path tempDir) {
        StructType schema = new StructType().add("id", DataTypes.LongType, false);
        String path = tempDir.resolve("metadata.vortex").toUri().toString();
        byte[] value = "v1".getBytes(StandardCharsets.UTF_8);
        VortexOutputWriter writer = new VortexOutputWriter(
                path,
                schema,
                VortexOptions.empty(),
                HadoopWritable.create(new Configuration(), path),
                Map.of("app.version", value));
        writer.write(new GenericInternalRow(new Object[] {7L}));
        writer.close();

        Map<String, byte[]> metadata = NativeFiles.readMetadata(VortexSparkSession.get(), path, Map.of());
        assertArrayEquals(value, metadata.get("app.version"));
    }

    private VortexOutputWriter writer(String name, StructType schema, Map<String, String> values) {
        String path = tempDir.resolve(name).toUri().toString();
        return new VortexOutputWriter(path, schema, options(values), HadoopWritable.create(new Configuration(), path));
    }

    private static List<String> readRows(String fileUri) {
        List<String> rows = new ArrayList<>();
        try (BufferAllocator allocator = new RootAllocator()) {
            Scan scan = DataSource.open(VortexSparkSession.get(), fileUri)
                    .scan(ScanOptions.builder().ordered(true).build());
            while (scan.hasNext()) {
                try (ArrowReader reader = scan.next().scanArrow(allocator)) {
                    while (reader.loadNextBatch()) {
                        VectorSchemaRoot root = reader.getVectorSchemaRoot();
                        for (int i = 0; i < root.getRowCount(); i++) {
                            StringBuilder line = new StringBuilder();
                            for (FieldVector vector : root.getFieldVectors()) {
                                if (line.length() > 0) {
                                    line.append('\t');
                                }
                                Object value = vector.getObject(i);
                                line.append(value instanceof byte[] bytes ? Arrays.toString(bytes) : value);
                            }
                            rows.add(line.toString());
                        }
                    }
                } catch (IOException e) {
                    throw new AssertionError(e);
                }
            }
        }
        return rows;
    }

    private static VortexOptions options(Map<String, String> values) {
        return VortexOptions.of(values);
    }
}
