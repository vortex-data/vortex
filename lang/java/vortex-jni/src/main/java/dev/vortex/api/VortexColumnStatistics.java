// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;

/** Statistics and physical size of one top-level column, read from one or more Vortex file footers. */
public final class VortexColumnStatistics {
    private final int columnIndex;
    private final long compressedSize;
    private final long valueCount;
    private final long nullValueCount;
    private final long nanValueCount;
    private final Object lowerBound;
    private final Object upperBound;

    /**
     * Construct native column statistics.
     *
     * <p>This constructor is public so the JNI implementation can instantiate the value without reflective access.
     * Applications should obtain instances from {@link VortexWriteSummary#columnStatistics()} or
     * {@link dev.vortex.jni.NativeFiles#readStatistics(Session, String, java.util.Map)}.
     */
    public VortexColumnStatistics(
            int columnIndex,
            long compressedSize,
            long valueCount,
            long nullValueCount,
            long nanValueCount,
            Object lowerBound,
            Object upperBound) {
        this.columnIndex = columnIndex;
        this.compressedSize = compressedSize;
        this.valueCount = valueCount;
        this.nullValueCount = nullValueCount;
        this.nanValueCount = nanValueCount;
        this.lowerBound = lowerBound;
        this.upperBound = upperBound;
    }

    /**
     * Assemble the statistics of a file group whose columns cover the same rows. Pass one physical column per
     * logical column, in output order. The caller resolves column versions and row alignment using table metadata.
     * This method checks the row counts and assigns logical column indices without adding the counts together.
     *
     * <p>For example, a base file holds (id, label) and two successive files replace label for the same rows:
     * <pre>{@code
     * var base = NativeFiles.readStatistics(session, baseUri, options);
     * var labels = NativeFiles.readStatistics(session, List.of(part1, part2), options);
     * var group = VortexColumnStatistics.forFileGroup(List.of(base.get(0), labels.get(0)));
     * }</pre>
     *
     * <p>Columns from {@link VortexWriteSummary#columnStatistics()} can also be used without reopening their files.
     *
     * @throws IllegalArgumentException if the selected columns have different value counts
     */
    public static List<VortexColumnStatistics> forFileGroup(List<VortexColumnStatistics> columns) {
        if (columns.isEmpty()) {
            return List.of();
        }
        long rows = columns.get(0).valueCount;
        List<VortexColumnStatistics> result = new ArrayList<>(columns.size());
        for (VortexColumnStatistics column : columns) {
            int index = result.size();
            if (column.valueCount != rows) {
                throw new IllegalArgumentException(
                        "File group column " + index + " has " + column.valueCount + " rows, expected " + rows);
            }
            result.add(new VortexColumnStatistics(
                    index,
                    column.compressedSize,
                    rows,
                    column.nullValueCount,
                    column.nanValueCount,
                    column.lowerBound,
                    column.upperBound));
        }
        return List.copyOf(result);
    }

    /** Zero-based position in the file schema or the logical column order of a file group. */
    public int columnIndex() {
        return columnIndex;
    }

    /** Compressed bytes referenced by this column's physical layout. */
    public long compressedSize() {
        return compressedSize;
    }

    /** Number of values in this top-level column. */
    public long valueCount() {
        return valueCount;
    }

    /** Exact null count, or empty when Vortex did not compute one for this data type. */
    public OptionalLong nullValueCount() {
        return nullValueCount >= 0 ? OptionalLong.of(nullValueCount) : OptionalLong.empty();
    }

    /**
     * Exact NaN count, or empty for non-floating-point columns and when the count is unknown.
     *
     * <p>Vortex excludes NaNs from both bounds. Readers that order NaN above or below numbers should use
     * floating-point bounds for pruning only when this count is present and zero.
     */
    public OptionalLong nanValueCount() {
        return nanValueCount >= 0 ? OptionalLong.of(nanValueCount) : OptionalLong.empty();
    }

    /**
     * Lower bound represented using the corresponding Arrow scalar's Java type.
     *
     * <p>Integers use {@link Integer}, {@link Long}, or {@link java.math.BigInteger}; floating-point values use
     * {@link Float} or {@link Double}; decimal values use {@link java.math.BigDecimal}; strings use {@link String}; and
     * binary values use {@code byte[]}.
     */
    public Optional<Object> lowerBound() {
        return Optional.ofNullable(lowerBound);
    }

    /** Upper bound represented using the corresponding Arrow scalar's Java type. */
    public Optional<Object> upperBound() {
        return Optional.ofNullable(upperBound);
    }
}
