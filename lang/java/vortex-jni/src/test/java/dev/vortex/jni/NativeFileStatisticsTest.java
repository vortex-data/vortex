// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.jni;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.api.DataSource;
import dev.vortex.api.Session;
import dev.vortex.api.VortexColumnStatistics;
import dev.vortex.api.VortexWriteSummary;
import dev.vortex.api.VortexWriter;
import dev.vortex.arrow.ArrowAllocation;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

public final class NativeFileStatisticsTest {
    private static final Field LABEL = Field.nullable("label", new ArrowType.Utf8());
    private static final Schema SCHEMA = new Schema(List.of(
            Field.nullable("value", new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE)), LABEL));

    @TempDir
    Path tempDir;

    @Test
    public void mergesCountsSizesAndBounds() throws IOException {
        Session session = Session.create();
        String first = writeFile(
                session,
                "first",
                new Double[] {4.5, null, Double.NaN},
                new String[] {"zeta", null, "\uE000"});
        String second = writeFile(
                session,
                "second",
                new Double[] {-3.5, 9.0, Double.NaN},
                new String[] {"\uD800\uDC00", "alpha", null});

        List<VortexColumnStatistics> merged = NativeFiles.readStatistics(session, List.of(first, second), Map.of());
        List<VortexColumnStatistics> left = NativeFiles.readStatistics(session, first, Map.of());
        List<VortexColumnStatistics> right = NativeFiles.readStatistics(session, second, Map.of());
        assertEquals(2, merged.size());
        for (int i = 0; i < merged.size(); i++) {
            assertEquals(i, merged.get(i).columnIndex());
            assertEquals(6L, merged.get(i).valueCount());
            assertEquals(
                    left.get(i).compressedSize() + right.get(i).compressedSize(),
                    merged.get(i).compressedSize());
        }
        VortexColumnStatistics numbers = merged.get(0);
        assertEquals(1L, numbers.nullValueCount().orElseThrow());
        assertEquals(2L, numbers.nanValueCount().orElseThrow());
        assertEquals(-3.5, numbers.lowerBound().orElseThrow());
        assertEquals(9.0, numbers.upperBound().orElseThrow());
        VortexColumnStatistics labels = merged.get(1);
        assertEquals(2L, labels.nullValueCount().orElseThrow());
        assertTrue(labels.nanValueCount().isEmpty());
        assertEquals("alpha", labels.lowerBound().orElseThrow());
        // Vortex orders UTF-8 bytes, unlike Java's UTF-16 String.compareTo.
        assertEquals("\uD800\uDC00", labels.upperBound().orElseThrow());

        assertStatisticsEqual(merged, NativeFiles.readStatistics(session, List.of(second, first), Map.of()));
        assertStatisticsEqual(left, NativeFiles.readStatistics(session, List.of(first), Map.of()));
        VortexColumnStatistics repeated =
                NativeFiles.readStatistics(session, List.of(first, first), Map.of()).get(0);
        assertEquals(6L, repeated.valueCount());
        assertEquals(2L, repeated.nullValueCount().orElseThrow());
        assertEquals(2L, repeated.nanValueCount().orElseThrow());
    }

    @Test
    public void keepsIdenticalPathsInDifferentStoresSeparate() throws IOException {
        Session session = Session.create();
        String local = writeLabels(session, "same", "a");
        String memory = local.replaceFirst("^file:", "memory:");
        writeWithSummary(session, memory, null, new String[] {"y", "z"});

        // Warm the session cache through the scan path before reading either set of statistics.
        try (DataSource source = DataSource.open(session, local)) {
            assertEquals(new DataSource.RowCount.Exact(1L), source.rowCount());
        }
        VortexColumnStatistics merged =
                NativeFiles.readStatistics(session, List.of(local, memory), Map.of()).get(0);
        assertEquals(3L, merged.valueCount());
        assertEquals("a", merged.lowerBound().orElseThrow());
        assertEquals("z", merged.upperBound().orElseThrow());
        try (DataSource source = DataSource.open(session, memory)) {
            assertEquals(new DataSource.RowCount.Exact(2L), source.rowCount());
        }
    }

    @Test
    public void combinesAlignedColumnsAfterMergingRowFragments() throws IOException {
        Session session = Session.create();
        VortexWriteSummary base = writeWithSummary(
                session,
                tempDir.resolve("base.vortex").toUri().toString(),
                new Double[] {4.5, null, Double.NaN},
                new String[] {"0", "old", "zz"});
        String first = writeLabels(session, "labels1", "z", null);
        String second = writeLabels(session, "labels2", "a");

        VortexColumnStatistics value = base.columnStatistics().get(0);
        List<VortexColumnStatistics> labels = NativeFiles.readStatistics(session, List.of(first, second), Map.of());
        List<VortexColumnStatistics> group = VortexColumnStatistics.forFileGroup(List.of(value, labels.get(0)));
        assertEquals(2, group.size());
        assertEquals(3L, group.get(0).valueCount());
        assertEquals(1L, group.get(0).nanValueCount().orElseThrow());
        assertEquals(1, group.get(1).columnIndex());
        assertEquals(3L, group.get(1).valueCount());
        assertEquals(1L, group.get(1).nullValueCount().orElseThrow());
        assertEquals("a", group.get(1).lowerBound().orElseThrow());
        assertEquals("z", group.get(1).upperBound().orElseThrow());
        assertEquals(labels.get(0).compressedSize(), group.get(1).compressedSize());
        assertEquals(0, labels.get(0).columnIndex());

        VortexColumnStatistics partial = NativeFiles.readStatistics(session, first, Map.of()).get(0);
        assertThrows(
                IllegalArgumentException.class, () -> VortexColumnStatistics.forFileGroup(List.of(value, partial)));
    }

    @Test
    public void mergesAcrossFooterBatches() throws IOException {
        Session session = Session.create();
        String first = writeLabels(session, "first", "z", null);
        String last = writeLabels(session, "last", "a");
        List<String> files = new ArrayList<>(Collections.nCopies(16, first));
        files.add(last);

        VortexColumnStatistics column = NativeFiles.readStatistics(session, files, Map.of()).get(0);
        assertEquals(33L, column.valueCount());
        assertEquals(16L, column.nullValueCount().orElseThrow());
        assertEquals("a", column.lowerBound().orElseThrow());
        assertEquals("z", column.upperBound().orElseThrow());
    }

    @Test
    public void emptyAndAllNullFilesDoNotDiscardBounds() throws IOException {
        Session session = Session.create();
        String empty = writeFile(session, "empty", new Double[0], new String[0]);
        String allNull = writeFile(session, "null", new Double[] {null}, new String[] {null});
        String values = writeFile(session, "values", new Double[] {7.0}, new String[] {"known"});

        List<VortexColumnStatistics> merged =
                NativeFiles.readStatistics(session, List.of(empty, allNull, values), Map.of());
        assertEquals(2L, merged.get(0).valueCount());
        assertEquals(1L, merged.get(0).nullValueCount().orElseThrow());
        assertEquals(0L, merged.get(0).nanValueCount().orElseThrow());
        assertEquals(7.0, merged.get(0).lowerBound().orElseThrow());
        assertEquals(7.0, merged.get(0).upperBound().orElseThrow());
        assertEquals("known", merged.get(1).lowerBound().orElseThrow());
        assertEquals("known", merged.get(1).upperBound().orElseThrow());
        assertStatisticsEqual(merged, NativeFiles.readStatistics(session, List.of(values, allNull, empty), Map.of()));

        String noNumbers = writeFile(session, "noNumbers", new Double[] {null, Double.NaN}, new String[] {"x", "y"});
        VortexColumnStatistics numbers =
                NativeFiles.readStatistics(session, List.of(values, noNumbers), Map.of()).get(0);
        assertEquals(1L, numbers.nullValueCount().orElseThrow());
        assertEquals(1L, numbers.nanValueCount().orElseThrow());
        assertEquals(7.0, numbers.lowerBound().orElseThrow());
        assertEquals(7.0, numbers.upperBound().orElseThrow());

        VortexColumnStatistics nulls =
                NativeFiles.readStatistics(session, List.of(allNull, allNull), Map.of()).get(0);
        assertEquals(2L, nulls.nullValueCount().orElseThrow());
        assertTrue(nulls.lowerBound().isEmpty());
        assertTrue(nulls.upperBound().isEmpty());
        assertStatisticsEqual(
                NativeFiles.readStatistics(session, empty, Map.of()),
                NativeFiles.readStatistics(session, List.of(empty), Map.of()));
    }

    @Test
    public void emptyInputAndInvalidFiles() throws IOException {
        Session session = Session.create();
        assertTrue(NativeFiles.readStatistics(session, List.<String>of(), Map.of()).isEmpty());
        assertTrue(NativeFiles.readStatistics(session, List.of()).isEmpty());
        assertTrue(VortexColumnStatistics.forFileGroup(List.of()).isEmpty());

        String valid = writeFile(session, "valid", new Double[] {1.0}, new String[] {"one"});
        assertThrows(
                RuntimeException.class,
                () -> NativeFiles.readStatistics(
                        session, List.of(valid, tempDir.resolve("missing.vortex").toString()), Map.of()));

        Schema different = new Schema(List.of(
                Field.nullable("different", new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE)), LABEL));
        String incompatible = tempDir.resolve("incompatible.vortex").toUri().toString();
        try (VortexWriter writer = VortexWriter.builder(session, incompatible, different, ArrowAllocation.rootAllocator())
                .build()) {
            writer.finish();
        }
        RuntimeException error = assertThrows(
                RuntimeException.class,
                () -> NativeFiles.readStatistics(session, List.of(valid, incompatible), Map.of()));
        assertTrue(error.getMessage().contains("different schemas"));
    }

    private String writeLabels(Session session, String name, String... labels) throws IOException {
        return writeFile(session, name, null, labels);
    }

    private String writeFile(Session session, String name, Double[] values, String[] labels) throws IOException {
        String uri = tempDir.resolve(name + ".vortex").toUri().toString();
        writeWithSummary(session, uri, values, labels);
        return uri;
    }

    private static VortexWriteSummary writeWithSummary(Session session, String uri, Double[] values, String[] labels)
            throws IOException {
        BufferAllocator allocator = ArrowAllocation.rootAllocator();
        Schema schema = values == null ? new Schema(List.of(LABEL)) : SCHEMA;
        try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
                VortexWriter writer = VortexWriter.builder(session, uri, schema, allocator).build()) {
            root.allocateNew();
            if (values != null) {
                Float8Vector valueVector = (Float8Vector) root.getVector("value");
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null) {
                        valueVector.setNull(i);
                    } else {
                        valueVector.setSafe(i, values[i]);
                    }
                }
            }
            VarCharVector labelVector = (VarCharVector) root.getVector("label");
            for (int i = 0; i < labels.length; i++) {
                if (labels[i] == null) {
                    labelVector.setNull(i);
                } else {
                    labelVector.setSafe(i, labels[i].getBytes(UTF_8));
                }
            }
            root.setRowCount(labels.length);
            if (labels.length != 0) {
                writer.writeBatch(root, allocator);
            }
            return writer.finish();
        }
    }

    private static void assertStatisticsEqual(
            List<VortexColumnStatistics> expected, List<VortexColumnStatistics> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            VortexColumnStatistics left = expected.get(i);
            VortexColumnStatistics right = actual.get(i);
            assertEquals(left.columnIndex(), right.columnIndex());
            assertEquals(left.compressedSize(), right.compressedSize());
            assertEquals(left.valueCount(), right.valueCount());
            assertEquals(left.nullValueCount(), right.nullValueCount());
            assertEquals(left.nanValueCount(), right.nanValueCount());
            assertEquals(left.lowerBound(), right.lowerBound());
            assertEquals(left.upperBound(), right.upperBound());
        }
    }
}
