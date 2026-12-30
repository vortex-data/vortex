// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.jni;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.api.DataSource;
import dev.vortex.api.Partition;
import dev.vortex.api.Scan;
import dev.vortex.api.ScanOptions;
import dev.vortex.api.Session;
import dev.vortex.api.VortexColumnStatistics;
import dev.vortex.api.VortexWriteSummary;
import dev.vortex.api.VortexWriter;
import dev.vortex.arrow.ArrowAllocation;
import dev.vortex.io.NativeWritable;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.DurationVector;
import org.apache.arrow.vector.FixedSizeBinaryVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarBinaryVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ViewVarBinaryVector;
import org.apache.arrow.vector.ViewVarCharVector;
import org.apache.arrow.vector.complex.MapVector;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.complex.impl.UnionMapWriter;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

public final class JNIWriterTest {
    private static final String ARROW_EXTENSION_NAME = "ARROW:extension:name";
    private static final String PARQUET_VARIANT_EXTENSION_NAME = "arrow.parquet.variant";
    private static final byte[] VARIANT_METADATA = new byte[] {0x01, 0x00};
    private static final byte[] VARIANT_INT8_42 = new byte[] {0x0c, 0x2a};
    private static final byte[] VARIANT_TRUE = new byte[] {0x04};
    private static final long PROSE_ROWS = 20_000;

    @TempDir
    Path tempDir;

    @BeforeAll
    public static void loadLibrary() {
        NativeLoader.loadJni();
    }

    private static Schema personSchema() {
        return new Schema(List.of(
                Field.notNullable("name", new ArrowType.Utf8()),
                Field.notNullable("age", new ArrowType.Int(32, true))));
    }

    private static Schema parquetVariantSchema() {
        Field variant = new Field(
                "variant",
                new FieldType(
                        true,
                        ArrowType.Struct.INSTANCE,
                        null,
                        Map.of(ARROW_EXTENSION_NAME, PARQUET_VARIANT_EXTENSION_NAME)),
                List.of(
                        Field.notNullable("metadata", new ArrowType.Binary()),
                        Field.nullable("value", new ArrowType.Binary())));
        return new Schema(List.of(variant));
    }

    private static Schema mapSchema() {
        Field key = Field.notNullable(MapVector.KEY_NAME, new ArrowType.Int(32, true));
        Field value = Field.nullable(MapVector.VALUE_NAME, new ArrowType.Int(64, true));
        Field entries = new Field("entries", FieldType.notNullable(ArrowType.Struct.INSTANCE), List.of(key, value));
        Field map = new Field("map", FieldType.nullable(new ArrowType.Map(false)), List.of(entries));
        return new Schema(List.of(map));
    }

    private static void populateMapRoot(VectorSchemaRoot root) {
        MapVector map = (MapVector) root.getVector("map");
        UnionMapWriter writer = map.getWriter();
        writer.allocate();

        writer.setPosition(0);
        writer.startMap();
        writer.startEntry();
        writer.key().integer().writeInt(1);
        writer.value().bigInt().writeBigInt(10L);
        writer.endEntry();
        writer.startEntry();
        writer.key().integer().writeInt(2);
        writer.value().bigInt().writeBigInt(20L);
        writer.endEntry();
        writer.endMap();

        // Position 1 remains null.
        writer.setPosition(2);
        writer.startMap();
        writer.endMap();

        map.setValueCount(3);
        root.setRowCount(3);
    }

    private static void populateParquetVariantRoot(VectorSchemaRoot root) {
        StructVector variant = (StructVector) root.getVector("variant");
        VarBinaryVector metadata = variant.getChild("metadata", VarBinaryVector.class);
        VarBinaryVector value = variant.getChild("value", VarBinaryVector.class);

        variant.allocateNew();
        metadata.allocateNew(3);
        value.allocateNew(3);

        metadata.setSafe(0, VARIANT_METADATA);
        metadata.setSafe(1, VARIANT_METADATA);
        metadata.setSafe(2, VARIANT_METADATA);
        value.setSafe(0, VARIANT_INT8_42);
        value.setSafe(1, VARIANT_TRUE);
        value.setNull(2);
        variant.setIndexDefined(0);
        variant.setIndexDefined(1);
        variant.setNull(2);

        metadata.setValueCount(3);
        value.setValueCount(3);
        variant.setValueCount(3);
        root.setRowCount(3);
    }

    @Test
    public void testWriterReleasesEveryExportedSchema(@TempDir Path dir) throws IOException {
        Session session = Session.create();
        Schema schema = new Schema(List.of(Field.notNullable("v", new ArrowType.Int(64, true))));
        // A dedicated allocator shows what the native writer still holds once the file is finished.
        try (RootAllocator allocator = new RootAllocator()) {
            try (VortexWriter writer = VortexWriter.builder(
                                    session, dir.resolve("released.vortex").toString(), schema, allocator)
                            .build();
                    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
                for (int batch = 0; batch < 5; batch++) {
                    BigIntVector values = (BigIntVector) root.getVector(0);
                    values.allocateNew(1024);
                    for (int i = 0; i < 1024; i++) {
                        values.set(i, i + batch);
                    }
                    root.setRowCount(1024);
                    try (ArrowArray array = ArrowArray.allocateNew(allocator);
                            ArrowSchema arrowSchema = ArrowSchema.allocateNew(allocator)) {
                        Data.exportVectorSchemaRoot(allocator, root, null, array, arrowSchema);
                        writer.writeBatch(array.memoryAddress(), arrowSchema.memoryAddress());
                    }
                    root.clear();
                }
                writer.finish();
            }
            // Native code is the consumer of every exported array and schema, so it must have released them all.
            assertEquals(0, allocator.getAllocatedMemory());
        }
    }

    @Test
    public void testCreateWriter() throws IOException {
        Path outputPath = tempDir.resolve("test_create.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Map<String, String> options = new HashMap<>();

        Session session = Session.create();
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .options(options)
                .build()) {
            assertNotNull(writer);
        }

        assertTrue(Files.exists(outputPath), "output file should exist");
        DataSource source = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(0L), source.rowCount());
        assertEquals(
                new Schema(List.of(
                        Field.notNullable("name", new ArrowType.Utf8View()),
                        Field.notNullable("age", new ArrowType.Int(32, true)))),
                source.arrowSchema(allocator));
    }

    @Test
    public void testCreateWriterReleasesSchemaExport() throws IOException {
        String writePath = tempDir.resolve("test_schema_release.vortex").toUri().toString();
        Session session = Session.create();
        try (BufferAllocator allocator = new RootAllocator()) {
            try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                    .build()) {
                assertEquals(0, allocator.getAllocatedMemory());
            }
        }
    }

    @Test
    public void testCreateWriterPlainLocalPath() throws IOException {
        Path outputPath = tempDir.resolve("test_create_plain_path.vortex");
        String writePath = outputPath.toAbsolutePath().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Map<String, String> options = new HashMap<>();

        Session session = Session.create();
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .options(options)
                .build()) {
            assertNotNull(writer);
        }

        assertTrue(Files.exists(outputPath), "output file should exist");
        DataSource source = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(0L), source.rowCount());
        assertEquals(
                new Schema(List.of(
                        Field.notNullable("name", new ArrowType.Utf8View()),
                        Field.notNullable("age", new ArrowType.Int(32, true)))),
                source.arrowSchema(allocator));
    }

    @Test
    public void testCreateWriterCreatesParentDirectories() throws IOException {
        Path outputPath = tempDir.resolve("nested/sub/dir/test_create_nested.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Map<String, String> options = new HashMap<>();

        Session session = Session.create();
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .options(options)
                .build()) {
            assertNotNull(writer);
        }

        assertTrue(Files.exists(outputPath), "output file should exist");
        DataSource source = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(0L), source.rowCount());
        assertEquals(
                new Schema(List.of(
                        Field.notNullable("name", new ArrowType.Utf8View()),
                        Field.notNullable("age", new ArrowType.Int(32, true)))),
                source.arrowSchema(allocator));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    public void testWriteBatch(boolean independentBuffers) throws IOException {
        Path outputPath = tempDir.resolve("test_ffi.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Schema schema = personSchema();

        Session session = Session.create();
        VortexWriteSummary summary;
        long bytesWhileOpen;
        try (VortexWriter writer = VortexWriter.builder(session, writePath, schema, allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            VarCharVector nameVec = (VarCharVector) root.getVector("name");
            IntVector ageVec = (IntVector) root.getVector("age");

            nameVec.allocateNew(3);
            ageVec.allocateNew(3);

            nameVec.setSafe(0, "Alice".getBytes(UTF_8));
            nameVec.setSafe(1, "Bob".getBytes(UTF_8));
            nameVec.setSafe(2, "Carol".getBytes(UTF_8));
            ageVec.setSafe(0, 30);
            ageVec.setSafe(1, 25);
            ageVec.setSafe(2, 40);

            root.setRowCount(3);

            if (independentBuffers) {
                writer.writeBatch(root, allocator);
            } else {
                try (ArrowArray arrowArray = ArrowArray.allocateNew(allocator);
                        ArrowSchema arrowSchemaFfi = ArrowSchema.allocateNew(allocator)) {
                    Data.exportVectorSchemaRoot(allocator, root, null, arrowArray, arrowSchemaFfi);
                    writer.writeBatch(arrowArray.memoryAddress(), arrowSchemaFfi.memoryAddress());
                }
            }
            root.clear();
            bytesWhileOpen = writer.bytesWritten();
            summary = writer.finish();
            assertEquals(summary.fileSize(), writer.bytesWritten());
        }

        assertTrue(Files.exists(outputPath), "output file should exist");
        assertTrue(bytesWhileOpen >= 0);
        assertTrue(bytesWhileOpen <= summary.fileSize());
        assertEquals(Files.size(outputPath), summary.fileSize());
        assertEquals(3L, summary.rowCount());
        assertEquals(2, summary.columnStatistics().size());
        assertEquals(0, summary.columnStatistics().get(0).columnIndex());
        assertTrue(summary.columnStatistics().get(0).compressedSize() > 0);
        assertEquals(3L, summary.columnStatistics().get(0).valueCount());
        assertEquals(0L, summary.columnStatistics().get(0).nullValueCount().orElseThrow());
        assertEquals("Alice", summary.columnStatistics().get(0).lowerBound().orElseThrow());
        assertEquals("Carol", summary.columnStatistics().get(0).upperBound().orElseThrow());
        assertEquals(25, summary.columnStatistics().get(1).lowerBound().orElseThrow());
        assertEquals(40, summary.columnStatistics().get(1).upperBound().orElseThrow());

        DataSource ds = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(3L), ds.rowCount());

        Scan scan = ds.scan(ScanOptions.of());
        List<String> names = new ArrayList<>();
        List<Integer> ages = new ArrayList<>();
        while (scan.hasNext()) {
            Partition p = scan.next();
            try (ArrowReader reader = p.scanArrow(allocator)) {
                while (reader.loadNextBatch()) {
                    VectorSchemaRoot resultRoot = reader.getVectorSchemaRoot();
                    ViewVarCharVector nameOut = (ViewVarCharVector) resultRoot.getVector("name");
                    IntVector ageOut = (IntVector) resultRoot.getVector("age");
                    for (int i = 0; i < resultRoot.getRowCount(); i++) {
                        names.add(nameOut.getObject(i).toString());
                        ages.add(ageOut.getObject(i));
                    }
                }
            }
        }
        assertEquals(List.of("Alice", "Bob", "Carol"), names);
        assertEquals(List.of(30, 25, 40), ages);
    }

    @Test
    public void testEstimatedSize() throws IOException {
        Path outputPath = tempDir.resolve("test_estimated_size.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Schema schema = personSchema();
        String[] names = {"Alice", "Bob", "Carol", "Dave"};
        int batchRows = 8192;
        int batches = 32;

        Session session = Session.create();
        VortexWriteSummary summary;
        long estimateWhileOpen;
        double ratioWhileOpen;
        try (VortexWriter writer = VortexWriter.builder(session, writePath, schema, allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            assertEquals(0L, writer.estimatedSize());

            VarCharVector nameVec = (VarCharVector) root.getVector("name");
            IntVector ageVec = (IntVector) root.getVector("age");
            for (int batch = 0; batch < batches; batch++) {
                nameVec.allocateNew(batchRows);
                ageVec.allocateNew(batchRows);
                for (int row = 0; row < batchRows; row++) {
                    nameVec.setSafe(row, names[row % names.length].getBytes(UTF_8));
                    ageVec.setSafe(row, row % 100);
                }
                root.setRowCount(batchRows);
                writer.writeBatch(root, allocator);
                root.clear();
            }

            estimateWhileOpen = writer.estimatedSize();
            ratioWhileOpen = writer.compressionRatio();
            assertTrue(estimateWhileOpen >= writer.bytesWritten() + writer.bufferedBytes());

            summary = writer.finish();
            assertEquals(summary.fileSize(), writer.estimatedSize());
        }

        // The data compresses well, so the writer measured a ratio below one and estimated a file
        // much smaller than the uncompressed input.
        long uncompressedInput = (long) batches * batchRows * (Integer.BYTES + 16);
        assertTrue(ratioWhileOpen > 0 && ratioWhileOpen < 1, "ratio " + ratioWhileOpen);
        assertTrue(estimateWhileOpen > 0);
        assertTrue(estimateWhileOpen < uncompressedInput / 2, "estimate " + estimateWhileOpen);
        assertEquals(Files.size(outputPath), summary.fileSize());
        assertEquals((long) batches * batchRows, summary.rowCount());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    public void testMapRoundTrip(boolean independentBuffers) throws IOException {
        Path outputPath = tempDir.resolve("test_map.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Schema schema = mapSchema();
        Session session = Session.create();

        try (VortexWriter writer = VortexWriter.builder(session, writePath, schema, allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            populateMapRoot(root);
            if (independentBuffers) {
                writer.writeBatch(root, allocator);
            } else {
                try (ArrowArray array = ArrowArray.allocateNew(allocator);
                        ArrowSchema ffi = ArrowSchema.allocateNew(allocator)) {
                    try {
                        Data.exportVectorSchemaRoot(allocator, root, null, array, ffi);
                        writer.writeBatch(array.memoryAddress(), ffi.memoryAddress());
                    } finally {
                        array.release();
                        ffi.release();
                    }
                }
            }
        }

        DataSource dataSource = DataSource.open(session, writePath);
        assertEquals(
                new ArrowType.Map(false),
                dataSource.arrowSchema(allocator).findField("map").getType());

        int rows = 0;
        Scan scan = dataSource.scan(ScanOptions.of());
        while (scan.hasNext()) {
            Partition partition = scan.next();
            try (ArrowReader reader = partition.scanArrow(allocator)) {
                while (reader.loadNextBatch()) {
                    rows += reader.getVectorSchemaRoot().getRowCount();
                    MapVector map = (MapVector) reader.getVectorSchemaRoot().getVector("map");
                    StructVector entries = (StructVector) map.getDataVector();
                    IntVector keys = entries.getChild(MapVector.KEY_NAME, IntVector.class);
                    BigIntVector values = entries.getChild(MapVector.VALUE_NAME, BigIntVector.class);

                    int firstOffset = map.getOffsetBuffer().getInt(0);
                    assertEquals(2, map.getInnerValueCountAt(0));
                    assertEquals(1, keys.get(firstOffset));
                    assertEquals(10L, values.get(firstOffset));
                    assertEquals(2, keys.get(firstOffset + 1));
                    assertEquals(20L, values.get(firstOffset + 1));
                    assertTrue(map.isNull(1));
                    assertFalse(map.isNull(2));
                    assertEquals(0, map.getInnerValueCountAt(2));
                }
            }
        }
        assertEquals(3, rows);
    }

    /** Write a single three-row batch of {@link #personSchema()} data. */
    @Test
    public void testUuidColumnStatisticsAreBytes() throws IOException {
        String writePath =
                tempDir.resolve("uuid_stats.vortex").toAbsolutePath().toUri().toString();
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Field uuid = new Field(
                "id",
                new FieldType(
                        false, new ArrowType.FixedSizeBinary(16), null, Map.of(ARROW_EXTENSION_NAME, "arrow.uuid")),
                null);
        Schema schema = new Schema(List.of(uuid));
        byte[] low = new byte[16];
        byte[] high = new byte[16];
        low[15] = 1;
        high[0] = 0x7F;

        Session session = Session.create();
        VortexWriteSummary summary;
        try (VortexWriter writer =
                VortexWriter.builder(session, writePath, schema, allocator).build()) {
            try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
                FixedSizeBinaryVector ids = (FixedSizeBinaryVector) root.getVector("id");
                ids.allocateNew(2);
                ids.setSafe(0, high);
                ids.setSafe(1, low);
                root.setRowCount(2);

                try (ArrowArray array = ArrowArray.allocateNew(allocator);
                        ArrowSchema arrowSchema = ArrowSchema.allocateNew(allocator)) {
                    Data.exportVectorSchemaRoot(allocator, root, null, array, arrowSchema);
                    writer.writeBatch(array.memoryAddress(), arrowSchema.memoryAddress());
                }
            }

            summary = writer.finish();
        }

        VortexColumnStatistics id = summary.columnStatistics().get(0);
        assertArrayEquals(low, (byte[]) id.lowerBound().orElseThrow());
        assertArrayEquals(high, (byte[]) id.upperBound().orElseThrow());
    }

    /**
     * Editions before the aggregates, such as {@code core2025.10.0}, do not permit {@code vortex.min}. The writer then
     * writes only the legacy file statistics, and these must still have the min, max and null count.
     */
    @Test
    public void testLegacyEditionWritesLegacyStatistics() throws IOException {
        Path outputPath = tempDir.resolve("legacy_stats.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();
        BufferAllocator allocator = ArrowAllocation.rootAllocator();

        Session session = Session.create();
        session.enableEdition("core2025.10.0");

        VortexWriteSummary summary;
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .build()) {
            writePeopleBatch(writer, allocator);
            summary = writer.finish();
        }

        assertEquals(3L, summary.rowCount());
        assertEquals(2, summary.columnStatistics().size());

        // The string column has the bounded min and max, which fill the legacy min and max.
        assertEquals(0L, summary.columnStatistics().get(0).nullValueCount().orElseThrow());
        assertEquals("Alice", summary.columnStatistics().get(0).lowerBound().orElseThrow());
        assertEquals("Carol", summary.columnStatistics().get(0).upperBound().orElseThrow());

        assertEquals(0L, summary.columnStatistics().get(1).nullValueCount().orElseThrow());
        assertEquals(25, summary.columnStatistics().get(1).lowerBound().orElseThrow());
        assertEquals(40, summary.columnStatistics().get(1).upperBound().orElseThrow());

        DataSource ds = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(3L), ds.rowCount());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    public void testWriterEditionsAreLocal(boolean toStream) throws IOException {
        final class Sink extends ByteArrayOutputStream implements NativeWritable {}

        Session session = Session.create();
        session.enableEdition("core2025.10.0");
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        String path = tempDir.resolve("mixed.vortex").toUri().toString();
        Sink sink = new Sink();
        // Map requires a newer core edition and duration requires unstable.
        Schema schema = new Schema(List.of(
                mapSchema().findField("map"), Field.nullable("elapsed", new ArrowType.Duration(TimeUnit.MICROSECOND))));
        VortexWriter.Builder builder = toStream
                ? VortexWriter.builder(session, sink, schema, allocator)
                : VortexWriter.builder(session, path, schema, allocator);
        try (VortexWriter writer = builder.editions("core2026.08.2", "unstable").build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            DurationVector elapsed = (DurationVector) root.getVector("elapsed");
            elapsed.allocateNew(3);
            elapsed.setSafe(0, 42L);
            elapsed.setSafe(1, 43L);
            elapsed.setSafe(2, 44L);
            populateMapRoot(root);
            writer.writeBatch(root, allocator);
            assertEquals(3L, writer.finish().rowCount());
        }
        if (toStream) {
            assertTrue(sink.size() > 0);
        } else {
            try (DataSource source = DataSource.open(session, path)) {
                assertEquals(new DataSource.RowCount.Exact(3L), source.rowCount());
            }
        }

        VortexWriter.Builder original = toStream
                ? VortexWriter.builder(session, new Sink(), schema, allocator)
                : VortexWriter.builder(session, path, schema, allocator);
        IOException rejected = assertThrows(IOException.class, original::build);
        assertTrue(rejected.getCause().getMessage().contains("Map DType not permitted"));
    }

    @Test
    public void testUnknownEditionLeavesSessionUnchanged() throws IOException {
        Session session = Session.create();
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        String path = tempDir.resolve("editions.vortex").toUri().toString();
        Schema schema = new Schema(List.of(Field.nullable("elapsed", new ArrowType.Duration(TimeUnit.MICROSECOND))));

        RuntimeException error =
                assertThrows(RuntimeException.class, () -> session.enableEditions("unstable", "unknown"));
        assertTrue(error.getMessage().contains("Unknown Vortex edition: unknown"));
        IOException rejected =
                assertThrows(IOException.class, () -> VortexWriter.builder(session, path, schema, allocator)
                        .build());
        assertTrue(rejected.getCause().getMessage().contains("vortex.duration not permitted"));

        session.enableEditions("unstable", "preview");
        try (VortexWriter writer = VortexWriter.builder(session, path, schema, allocator)
                .editions("core2026.08.3")
                .build()) {
            assertEquals(0L, writer.finish().rowCount());
        }
    }

    /** The compact strategy trades read throughput for size, and the file it writes reads like any other. */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    public void testCompactWritesASmallerFile(boolean toStream) throws IOException {
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        VortexWriteSummary standard = writeProse(allocator, "standard.vortex", false, toStream);
        VortexWriteSummary compact = writeProse(allocator, "compact.vortex", true, toStream);

        assertEquals(PROSE_ROWS, compact.rowCount());
        assertTrue(
                compact.fileSize() < standard.fileSize(),
                "compact " + compact.fileSize() + " bytes, standard " + standard.fileSize() + " bytes");
        assertEquals(
                standard.columnStatistics().get(0).lowerBound(),
                compact.columnStatistics().get(0).lowerBound());
        assertEquals(
                standard.columnStatistics().get(0).upperBound(),
                compact.columnStatistics().get(0).upperBound());

        DataSource ds = DataSource.open(
                Session.create(), tempDir.resolve("compact.vortex").toUri().toString());
        assertEquals(new DataSource.RowCount.Exact(PROSE_ROWS), ds.rowCount());
    }

    /** Writes rows of random words, text that a general-purpose compressor shrinks further than the default does. */
    private VortexWriteSummary writeProse(BufferAllocator allocator, String name, boolean compact, boolean toStream)
            throws IOException {
        Schema schema = new Schema(List.of(Field.notNullable("text", new ArrowType.Utf8())));
        Path path = tempDir.resolve(name);
        Random random = new Random(7);
        String[] words = new String[4096];
        for (int i = 0; i < words.length; i++) {
            words[i] = Long.toString(random.nextLong() & Long.MAX_VALUE, 36);
        }
        try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
                OutputStream out = Files.newOutputStream(path)) {
            VarCharVector text = (VarCharVector) root.getVector("text");
            text.allocateNew((int) PROSE_ROWS);
            for (int i = 0; i < PROSE_ROWS; i++) {
                StringBuilder row = new StringBuilder();
                for (int w = 0; w < 12; w++) {
                    row.append(words[random.nextInt(words.length)]).append(' ');
                }
                text.setSafe(i, row.toString().getBytes(UTF_8));
            }
            root.setRowCount((int) PROSE_ROWS);

            Session session = Session.create();
            NativeWritable sink = new NativeWritable() {
                @Override
                public void write(byte[] buffer, int offset, int length) throws IOException {
                    out.write(buffer, offset, length);
                }

                @Override
                public void flush() throws IOException {
                    out.flush();
                }

                @Override
                public void close() {}
            };
            VortexWriter.Builder builder = toStream
                    ? VortexWriter.builder(session, sink, schema, allocator)
                    : VortexWriter.builder(
                            session, path.toAbsolutePath().toUri().toString(), schema, allocator);
            try (VortexWriter writer = builder.compact(compact).build()) {
                writer.writeBatch(root, allocator);
                return writer.finish();
            }
        }
    }

    private static void writePeopleBatch(VortexWriter writer, BufferAllocator allocator) throws IOException {
        try (VectorSchemaRoot root = VectorSchemaRoot.create(personSchema(), allocator)) {
            VarCharVector nameVec = (VarCharVector) root.getVector("name");
            IntVector ageVec = (IntVector) root.getVector("age");
            nameVec.allocateNew(3);
            ageVec.allocateNew(3);
            nameVec.setSafe(0, "Alice".getBytes(UTF_8));
            nameVec.setSafe(1, "Bob".getBytes(UTF_8));
            nameVec.setSafe(2, "Carol".getBytes(UTF_8));
            ageVec.setSafe(0, 30);
            ageVec.setSafe(1, 25);
            ageVec.setSafe(2, 40);
            root.setRowCount(3);

            try (ArrowArray arrowArray = ArrowArray.allocateNew(allocator);
                    ArrowSchema arrowSchemaFfi = ArrowSchema.allocateNew(allocator)) {
                Data.exportVectorSchemaRoot(allocator, root, null, arrowArray, arrowSchemaFfi);
                writer.writeBatch(arrowArray.memoryAddress(), arrowSchemaFfi.memoryAddress());
            }
        }
    }

    @Test
    public void nestedFieldIdsRoundTrip() throws IOException {
        String path = tempDir.resolve("field-ids.vortex").toUri().toString();
        String key = "vortex:field_id";
        Field child = new Field("x", new FieldType(true, new ArrowType.Int(32, true), null, Map.of(key, "2")), null);
        Field parent = new Field(
                "point", new FieldType(true, ArrowType.Struct.INSTANCE, null, Map.of(key, "1")), List.of(child));
        Schema schema = new Schema(List.of(parent));
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        try (VortexWriter writer =
                        VortexWriter.builder(session, path, schema, allocator).build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            root.allocateNew();
            StructVector point = (StructVector) root.getVector("point");
            point.setIndexDefined(0);
            point.getChild("x", IntVector.class).setSafe(0, 7);
            root.setRowCount(1);
            writer.writeBatch(root, allocator);
        }
        try (DataSource source = DataSource.open(session, path)) {
            Schema sourceSchema = source.arrowSchema(allocator, true);
            Field loaded = sourceSchema.findField("point");
            assertEquals("1", loaded.getMetadata().get(key));
            assertEquals("2", loaded.getChildren().get(0).getMetadata().get(key));
            assertEquals(loaded, source.arrowSchema(allocator).findField("point"));

            // Unprojected scans and their Arrow streams must preserve the source schema's field IDs.
            try (Scan scan = source.scan(ScanOptions.of())) {
                assertEquals(sourceSchema, scan.arrowSchema(allocator));
                assertTrue(scan.hasNext());
                Partition partition = scan.next();
                try (ArrowReader reader = partition.scanArrow(allocator)) {
                    assertEquals(sourceSchema, reader.getVectorSchemaRoot().getSchema());
                    assertTrue(reader.loadNextBatch());
                    assertEquals(1, reader.getVectorSchemaRoot().getRowCount());
                }
            }
        }
    }

    @Test
    public void multiFileScanOmitsUnverifiedFieldIds() throws IOException {
        String key = "vortex:field_id";
        String firstPath = tempDir.resolve("part-0.vortex").toUri().toString();
        String secondPath = tempDir.resolve("part-1.vortex").toUri().toString();
        String thirdPath = tempDir.resolve("part-2.vortex").toUri().toString();

        Schema firstSchema = new Schema(List.of(new Field(
                "point",
                new FieldType(true, ArrowType.Struct.INSTANCE, null, Map.of(key, "1")),
                List.of(new Field(
                        "x", new FieldType(true, new ArrowType.Int(32, true), null, Map.of(key, "2")), null)))));
        Schema secondSchema = new Schema(List.of(new Field(
                "point",
                new FieldType(true, ArrowType.Struct.INSTANCE, null, Map.of(key, "10")),
                List.of(new Field(
                        "x", new FieldType(true, new ArrowType.Int(32, true), null, Map.of(key, "20")), null)))));
        Schema unannotatedSchema = new Schema(List.of(new Field(
                "point",
                FieldType.nullable(ArrowType.Struct.INSTANCE),
                List.of(Field.nullable("x", new ArrowType.Int(32, true))))));

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        writeSinglePointRow(session, allocator, firstPath, firstSchema, 7);
        writeSinglePointRow(session, allocator, secondPath, secondSchema, 11);
        writeSinglePointRow(session, allocator, thirdPath, unannotatedSchema, 13);

        try (DataSource multi = DataSource.open(session, List.of(firstPath, secondPath, thirdPath), Map.of());
                Scan scan = multi.scan(ScanOptions.of())) {
            Schema scanSchema = scan.arrowSchema(allocator);
            assertEquals(unannotatedSchema, scanSchema);

            List<Integer> values = new ArrayList<>();
            while (scan.hasNext()) {
                Partition partition = scan.next();
                try (ArrowReader reader = partition.scanArrow(allocator)) {
                    assertEquals(unannotatedSchema, reader.getVectorSchemaRoot().getSchema());
                    while (reader.loadNextBatch()) {
                        VectorSchemaRoot root = reader.getVectorSchemaRoot();
                        StructVector point = (StructVector) root.getVector("point");
                        IntVector x = point.getChild("x", IntVector.class);
                        for (int i = 0; i < root.getRowCount(); i++) {
                            values.add(x.get(i));
                        }
                    }
                }
            }
            assertEquals(Set.of(7, 11, 13), Set.copyOf(values));
            assertEquals(3, values.size());
        }

        // Opening each file individually still preserves its own field IDs on scan and partition schemas.
        try (DataSource single = DataSource.open(session, secondPath);
                Scan scan = single.scan(ScanOptions.of())) {
            assertEquals(secondSchema, single.arrowSchema(allocator, true));
            assertEquals(secondSchema, scan.arrowSchema(allocator));
            assertTrue(scan.hasNext());
            try (ArrowReader reader = scan.next().scanArrow(allocator)) {
                assertEquals(secondSchema, reader.getVectorSchemaRoot().getSchema());
            }
        }
    }

    private static void writeSinglePointRow(
            Session session, BufferAllocator allocator, String path, Schema schema, int xValue) throws IOException {
        try (VortexWriter writer =
                        VortexWriter.builder(session, path, schema, allocator).build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            root.allocateNew();
            StructVector point = (StructVector) root.getVector("point");
            point.setIndexDefined(0);
            point.getChild("x", IntVector.class).setSafe(0, xValue);
            root.setRowCount(1);
            writer.writeBatch(root, allocator);
        }
    }

    @Test
    public void unreadableFieldIdsAreOptionalForSchemaReads() throws IOException {
        Path file = tempDir.resolve("unknown-ids.vortex");
        String path = file.toUri().toString();
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        // Substitute an equal-length metadata name after writing to simulate an unreadable
        // field ID segment without exposing reserved metadata keys through the writer API.
        String alias = "custom:field_ids";
        try (VortexWriter writer = VortexWriter.builder(session, path, personSchema(), allocator)
                .metadata(Map.of(alias, new byte[] {1, 2, 3}))
                .build()) {
            writePeopleBatch(writer, allocator);
        }
        byte[] bytes = Files.readAllBytes(file);
        int offset = new String(bytes, java.nio.charset.StandardCharsets.ISO_8859_1).lastIndexOf(alias);
        assertTrue(offset >= 0);
        byte[] reserved = "vortex:field_ids".getBytes(UTF_8);
        System.arraycopy(reserved, 0, bytes, offset, reserved.length);
        Files.write(file, bytes);
        try (DataSource source = DataSource.open(session, path)) {
            assertEquals(
                    personSchema().getFields().size(),
                    source.arrowSchema(allocator).getFields().size());
            assertThrows(RuntimeException.class, () -> source.arrowSchema(allocator, true));
        }
    }

    @Test
    public void testFileMetadataRoundTrip() throws IOException {
        Path outputPath = tempDir.resolve("test_metadata.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        byte[] schemaJson = "{\"type\":\"struct\",\"fields\":[]}".getBytes(UTF_8);
        byte[] deleteType = "position".getBytes(UTF_8);
        Map<String, byte[]> metadata = Map.of("iceberg.schema", schemaJson, "delete-type", deleteType);

        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .metadata(metadata)
                .build()) {
            writePeopleBatch(writer, allocator);
        }

        Map<String, byte[]> read = NativeFiles.readMetadata(session, writePath, new HashMap<>());
        assertEquals(metadata.keySet(), read.keySet());
        assertArrayEquals(schemaJson, read.get("iceberg.schema"));
        assertArrayEquals(deleteType, read.get("delete-type"));

        // Metadata is stored out of band: the file still scans as usual.
        DataSource ds = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(3L), ds.rowCount());
    }

    @Test
    public void testFileWithoutMetadataReadsEmpty() throws IOException {
        Path outputPath = tempDir.resolve("test_no_metadata.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .build()) {
            writePeopleBatch(writer, allocator);
        }

        assertTrue(NativeFiles.readMetadata(session, writePath, new HashMap<>()).isEmpty());
    }

    @Test
    public void testFileStatisticsMatchWriteSummary() throws IOException {
        Path outputPath = tempDir.resolve("test_statistics.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        VortexWriteSummary summary;
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .build()) {
            writePeopleBatch(writer, allocator);
            summary = writer.finish();
        }

        List<VortexColumnStatistics> statistics = NativeFiles.readStatistics(session, writePath, new HashMap<>());
        assertEquals(2, statistics.size());

        VortexColumnStatistics name = statistics.get(0);
        assertEquals(0, name.columnIndex());
        assertEquals(summary.columnStatistics().get(0).compressedSize(), name.compressedSize());
        assertEquals(3L, name.valueCount());
        assertEquals(0L, name.nullValueCount().orElseThrow());
        assertTrue(name.nanValueCount().isEmpty());
        assertEquals("Alice", name.lowerBound().orElseThrow());
        assertEquals("Carol", name.upperBound().orElseThrow());

        VortexColumnStatistics age = statistics.get(1);
        assertEquals(1, age.columnIndex());
        assertEquals(summary.columnStatistics().get(1).compressedSize(), age.compressedSize());
        assertEquals(3L, age.valueCount());
        assertEquals(25, age.lowerBound().orElseThrow());
        assertEquals(40, age.upperBound().orElseThrow());
    }

    @Test
    public void testFinishWithMetadataMergesWithBuilderMetadata() throws IOException {
        Path outputPath = tempDir.resolve("test_finish_metadata.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        byte[] schemaJson = "{\"type\":\"struct\"}".getBytes(UTF_8);
        byte[] bloom = new byte[] {1, 2, 3, 4};
        byte[] minKey = "Alice".getBytes(UTF_8);

        VortexWriteSummary summary;
        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .putMetadata("schema", schemaJson)
                .putMetadata("bloom", "placeholder".getBytes(UTF_8))
                .build()) {
            writePeopleBatch(writer, allocator);

            // The finish-time value replaces the builder value for the same key.
            summary = writer.finish(Map.of("bloom", bloom, "min_key", minKey));
            assertEquals(3L, summary.rowCount());

            // Metadata after the first finish is rejected. The no-argument finish stays idempotent.
            assertThrows(IllegalStateException.class, () -> writer.finish(Map.of("late", new byte[] {1})));
            assertThrows(IllegalStateException.class, () -> writer.finish(Map.of()));
            assertSame(summary, writer.finish());
        }

        Map<String, byte[]> read = NativeFiles.readMetadata(session, writePath, new HashMap<>());
        assertEquals(Set.of("schema", "bloom", "min_key"), read.keySet());
        assertArrayEquals(schemaJson, read.get("schema"));
        assertArrayEquals(bloom, read.get("bloom"));
        assertArrayEquals(minKey, read.get("min_key"));

        DataSource ds = DataSource.open(session, writePath);
        assertEquals(new DataSource.RowCount.Exact(3L), ds.rowCount());
    }

    @Test
    public void testFinishWithMetadataToStream() throws IOException {
        Path outputPath = tempDir.resolve("test_finish_metadata_stream.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        byte[] bloom = new byte[] {9, 8, 7};

        try (OutputStream out = Files.newOutputStream(outputPath)) {
            NativeWritable sink = new NativeWritable() {
                @Override
                public void write(byte[] buffer, int offset, int length) throws IOException {
                    out.write(buffer, offset, length);
                }

                @Override
                public void flush() throws IOException {
                    out.flush();
                }

                @Override
                public void close() {}
            };
            try (VortexWriter writer = VortexWriter.builder(session, sink, personSchema(), allocator)
                    .build()) {
                writePeopleBatch(writer, allocator);
                writer.finish(Map.of("bloom", bloom));
            }
        }

        Map<String, byte[]> read = NativeFiles.readMetadata(session, writePath, new HashMap<>());
        assertEquals(Set.of("bloom"), read.keySet());
        assertArrayEquals(bloom, read.get("bloom"));
    }

    @Test
    public void testFinishWithInvalidMetadataFails() throws IOException {
        Path outputPath = tempDir.resolve("test_finish_bad_metadata.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();

        VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                .build();
        writePeopleBatch(writer, allocator);

        IOException thrown =
                assertThrows(IOException.class, () -> writer.finish(Map.of("k".repeat(1024), new byte[] {1})));
        Throwable cause = thrown.getCause();
        assertNotNull(cause, "native failure should be retained as the cause");
        assertTrue(
                cause.getMessage().contains("metadata key"),
                "error should identify the offending key, got: " + cause.getMessage());

        // The failed finish consumed the writer, so later calls fail too.
        assertThrows(IOException.class, writer::finish);
        assertThrows(IOException.class, writer::close);
        assertThrows(IllegalStateException.class, () -> writer.finish(Map.of()));
    }

    @Test
    public void testWriteBatchWithoutSchema() throws IOException {
        Path outputPath = tempDir.resolve("test_write_array.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        int batches = 4;

        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(personSchema(), allocator)) {
            VarCharVector nameVec = (VarCharVector) root.getVector("name");
            IntVector ageVec = (IntVector) root.getVector("age");

            for (int batch = 0; batch < batches; batch++) {
                nameVec.allocateNew(2);
                ageVec.allocateNew(2);
                for (int row = 0; row < 2; row++) {
                    nameVec.setSafe(row, ("p" + (batch * 2 + row)).getBytes(UTF_8));
                    ageVec.setSafe(row, batch * 2 + row);
                }
                root.setRowCount(2);

                // Export only the array. Native code takes and releases it.
                try (ArrowArray arrowArray = ArrowArray.allocateNew(allocator)) {
                    Data.exportVectorSchemaRoot(allocator, root, null, arrowArray);
                    writer.writeBatch(arrowArray.memoryAddress());
                }
                root.clear();
            }
        }

        List<String> names = new ArrayList<>();
        List<Integer> ages = new ArrayList<>();
        Scan scan = DataSource.open(session, writePath).scan(ScanOptions.of());
        while (scan.hasNext()) {
            Partition p = scan.next();
            try (ArrowReader reader = p.scanArrow(allocator)) {
                while (reader.loadNextBatch()) {
                    VectorSchemaRoot resultRoot = reader.getVectorSchemaRoot();
                    ViewVarCharVector nameOut = (ViewVarCharVector) resultRoot.getVector("name");
                    IntVector ageOut = (IntVector) resultRoot.getVector("age");
                    for (int i = 0; i < resultRoot.getRowCount(); i++) {
                        names.add(nameOut.getObject(i).toString());
                        ages.add(ageOut.getObject(i));
                    }
                }
            }
        }

        List<String> expectedNames = new ArrayList<>();
        List<Integer> expectedAges = new ArrayList<>();
        for (int i = 0; i < batches * 2; i++) {
            expectedNames.add("p" + i);
            expectedAges.add(i);
        }
        assertEquals(expectedNames, names);
        assertEquals(expectedAges, ages);
    }

    @Test
    public void testWriteBatchWithoutSchemaRejectsMismatchedArray() throws IOException {
        Path outputPath = tempDir.resolve("test_write_array_mismatch.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        Schema oneColumn = new Schema(List.of(Field.notNullable("age", new ArrowType.Int(32, true))));

        try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(oneColumn, allocator)) {
            IntVector ageVec = (IntVector) root.getVector("age");
            ageVec.allocateNew(1);
            ageVec.setSafe(0, 1);
            root.setRowCount(1);

            try (ArrowArray arrowArray = ArrowArray.allocateNew(allocator)) {
                Data.exportVectorSchemaRoot(allocator, root, null, arrowArray);
                IOException thrown =
                        assertThrows(IOException.class, () -> writer.writeBatch(arrowArray.memoryAddress()));
                assertTrue(
                        thrown.getCause().getMessage().contains("children"),
                        "error should name the child count, got: "
                                + thrown.getCause().getMessage());
            }

            // The writer stays usable after the rejected batch.
            writePeopleBatch(writer, allocator);
        }

        assertEquals(
                new DataSource.RowCount.Exact(3L),
                DataSource.open(session, writePath).rowCount());
    }

    @Test
    public void testInvalidMetadataKeyRejectedAtCreate() {
        Path outputPath = tempDir.resolve("test_bad_metadata.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Session session = Session.create();
        // Keys are capped well below this; the writer must reject the set before any bytes
        // are produced, rather than failing the first writeBatch with a send error.
        Map<String, byte[]> metadata = Map.of("k".repeat(1024), new byte[] {1});

        IOException thrown = assertThrows(
                IOException.class, () -> VortexWriter.builder(session, writePath, personSchema(), allocator)
                        .metadata(metadata)
                        .build());
        Throwable cause = thrown.getCause();
        assertNotNull(cause, "native failure should be retained as the cause");
        assertTrue(
                cause.getMessage().contains("metadata key"),
                "error should identify the offending key, got: " + cause.getMessage());
        // Rejected before the sink is touched, so no partial file is left behind.
        assertFalse(Files.exists(outputPath));
    }

    @Test
    public void testNullRawAddressesRejected() throws IOException {
        Path outputPath = tempDir.resolve("test_null_addrs.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();
        Session session = Session.create();

        try (RootAllocator allocator = new RootAllocator();
                VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                        .build()) {
            assertThrows(IOException.class, () -> writer.writeBatch(0L, 0L));
            assertThrows(IllegalArgumentException.class, () -> writer.writeBatch(0L));
            try (VectorSchemaRoot root = VectorSchemaRoot.create(personSchema(), allocator);
                    ArrowArray array = ArrowArray.allocateNew(allocator)) {
                root.setRowCount(0);
                Data.exportVectorSchemaRoot(allocator, root, null, array);
                assertThrows(IOException.class, () -> writer.writeBatch(array.memoryAddress(), 0L));
                assertEquals(0L, array.snapshot().release);
            }
            try (ArrowSchema schema = ArrowSchema.allocateNew(allocator)) {
                Data.exportSchema(allocator, personSchema(), null, schema);
                assertThrows(IOException.class, () -> writer.writeBatch(0L, schema.memoryAddress()));
                assertEquals(0L, schema.snapshot().release);
            }
        }
    }

    @Test
    public void testAbortLeavesNoValidFooterAndReleasesBuffers() throws IOException {
        Path outputPath = tempDir.resolve("test_abort.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();
        Session session = Session.create();

        try (RootAllocator allocator = new RootAllocator()) {
            try (VortexWriter writer = VortexWriter.builder(session, writePath, personSchema(), allocator)
                    .build()) {
                writePeopleBatch(writer, allocator);
                writer.abort();
                writer.abort();
                assertThrows(IllegalStateException.class, writer::finish);
                IllegalStateException finishWithMeta =
                        assertThrows(IllegalStateException.class, () -> writer.finish(Map.of("k", new byte[] {1})));
                assertTrue(finishWithMeta.getMessage().contains("aborted"));
                assertThrows(IllegalStateException.class, () -> writer.writeBatch(0L, 0L));
            }
            assertEquals(0L, allocator.getAllocatedMemory());
        }

        assertThrows(RuntimeException.class, () -> DataSource.open(session, writePath));
    }

    @Test
    @Disabled
    public void testParquetVariantRoundTrip() throws IOException {
        Path outputPath = tempDir.resolve("test_parquet_variant.vortex");
        String writePath = outputPath.toAbsolutePath().toUri().toString();

        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Schema schema = parquetVariantSchema();

        Session session = Session.create();
        try (VortexWriter writer = VortexWriter.builder(session, writePath, schema, allocator)
                        .build();
                VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
            populateParquetVariantRoot(root);

            try (ArrowArray arrowArray = ArrowArray.allocateNew(allocator);
                    ArrowSchema arrowSchemaFfi = ArrowSchema.allocateNew(allocator)) {
                Data.exportVectorSchemaRoot(allocator, root, null, arrowArray, arrowSchemaFfi);
                writer.writeBatch(arrowArray.memoryAddress(), arrowSchemaFfi.memoryAddress());
            }
        }

        assertTrue(Files.exists(outputPath), "output file should exist");

        DataSource ds = DataSource.open(session, writePath);
        Field dataSourceField = ds.arrowSchema(allocator).findField("variant");
        assertEquals(
                PARQUET_VARIANT_EXTENSION_NAME, dataSourceField.getMetadata().get(ARROW_EXTENSION_NAME));

        Scan scan = ds.scan(ScanOptions.of());
        Field scanField = scan.arrowSchema(allocator).findField("variant");
        assertEquals(PARQUET_VARIANT_EXTENSION_NAME, scanField.getMetadata().get(ARROW_EXTENSION_NAME));

        while (scan.hasNext()) {
            Partition p = scan.next();
            try (ArrowReader reader = p.scanArrow(allocator)) {
                assertTrue(reader.loadNextBatch());
                VectorSchemaRoot resultRoot = reader.getVectorSchemaRoot();
                StructVector variant = (StructVector) resultRoot.getVector("variant");
                // Binary columns cross the boundary as their native view types.
                ViewVarBinaryVector metadata = variant.getChild("metadata", ViewVarBinaryVector.class);
                ViewVarBinaryVector value = variant.getChild("value", ViewVarBinaryVector.class);

                assertArrayEquals(VARIANT_METADATA, metadata.get(0));
                assertArrayEquals(VARIANT_INT8_42, value.get(0));
                assertArrayEquals(VARIANT_METADATA, metadata.get(1));
                assertArrayEquals(VARIANT_TRUE, value.get(1));
                assertTrue(variant.isNull(2));
            }
        }
    }
}
