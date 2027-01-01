// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.jni;

import dev.vortex.api.Session;
import dev.vortex.api.VortexColumnStatistics;
import dev.vortex.io.NativeReadable;
import java.lang.ref.Reference;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Static utilities for discovering, deleting, and inspecting the metadata and statistics of Vortex files on an object
 * store. The caller supplies a {@link Session}; its runtime handle is forwarded to the underlying object store.
 */
public final class NativeFiles {
    static {
        NativeLoader.loadJni();
    }

    private NativeFiles() {}

    /** List all Vortex files reachable under {@code uri}. */
    public static List<String> listFiles(Session session, String uri, Map<String, String> options) {
        try {
            return listFiles(session.nativePointer(), uri, options);
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /** Delete files at the given URIs. Silently tolerates an empty list. */
    public static void delete(Session session, String[] uris, Map<String, String> options) {
        try {
            delete(session.nativePointer(), uris, options);
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read the user-defined metadata segments written into the Vortex file at {@code uri}, as opaque bytes keyed by the
     * names the {@code VortexWriter} builder was given. Returns an empty map for a file that carries no metadata.
     *
     * <p>This opens the file on its own. Metadata lives in dedicated segments that opening a file does not read by
     * default, so a segment that falls outside the file-tail read costs an extra round trip.
     */
    public static Map<String, byte[]> readMetadata(Session session, String uri, Map<String, String> options) {
        try {
            return readMetadata(session.nativePointer(), uri, options);
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read the user-defined metadata segments of a Vortex file through a caller-provided {@link NativeReadable},
     * instead of a native storage client. See {@link #readMetadata(Session, String, Map)}.
     *
     * <p>The readable must stay open for the duration of the call; native code never closes it.
     *
     * <p>{@link NativeReadable#name()} keys the file in the session's footer cache, exactly as it does when the
     * readable is scanned, so reading metadata and then scanning the same file share one footer read.
     */
    public static Map<String, byte[]> readMetadata(Session session, NativeReadable readable) {
        Objects.requireNonNull(readable, "readable");
        String name = readable.name();
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("readable reported an empty name");
        }
        long length = readable.length();
        if (length < 0) {
            throw new IllegalArgumentException(String.format("readable for %s reported negative length", name));
        }
        try {
            return readMetadataFromReadable(session.nativePointer(), readable, name, length);
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read the per-column statistics stored in the footer of the Vortex file at {@code uri}, in Arrow schema order.
     * Missing statistics are returned as empty optionals. For files with no rows, every column has a null count
     * of zero and floating-point columns also have a NaN count of zero, even if the footer omits these counts.
     *
     * <p>This opens the file on its own, but reads only the footer and no column data.
     */
    public static List<VortexColumnStatistics> readStatistics(
            Session session, String uri, Map<String, String> options) {
        try {
            return List.of(readStatistics(session.nativePointer(), uri, options));
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read the per-column statistics of a Vortex file through a caller-provided {@link NativeReadable}, instead of a
     * native storage client. See {@link #readStatistics(Session, String, Map)}.
     *
     * <p>The readable must stay open for the duration of the call; native code never closes it.
     *
     * <p>{@link NativeReadable#name()} keys the file in the session's footer cache, exactly as it does when the
     * readable is scanned, so reading statistics and then scanning the same file share one footer read.
     */
    public static List<VortexColumnStatistics> readStatistics(Session session, NativeReadable readable) {
        Objects.requireNonNull(readable, "readable");
        String name = readable.name();
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("readable reported an empty name");
        }
        long length = readable.length();
        if (length < 0) {
            throw new IllegalArgumentException(String.format("readable for %s reported negative length", name));
        }
        try {
            return List.of(readStatisticsFromReadable(session.nativePointer(), readable, name, length));
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read footer statistics as if the files' rows were concatenated. Each URI identifies one file, without glob
     * expansion. All files must have the same schema, including field order and nullability. Each occurrence of a
     * URI contributes its rows. An empty list returns an empty result.
     *
     * <p>The result has one entry per top-level column in Arrow schema order. Value counts and compressed sizes
     * are summed. Null and NaN counts require exact counts from every non-empty file. Columns known to contain
     * only nulls or NaNs contribute no bounds. Otherwise a missing bound leaves that bound unknown.
     * No column data is scanned.
     *
     * <p>For columns stored separately over the same rows, read each set of files separately and combine the
     * selected columns with {@link VortexColumnStatistics#forFileGroup(List)}.
     */
    public static List<VortexColumnStatistics> readStatistics(
            Session session, List<String> uris, Map<String, String> options) {
        Objects.requireNonNull(session, "session");
        if (uris.isEmpty()) {
            return List.of();
        }
        String[] files = List.copyOf(uris).toArray(String[]::new);
        try {
            return List.of(readStatisticsFromUris(session.nativePointer(), files, options));
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * Read and merge column statistics through caller-provided byte sources. The schema and merge rules are the same
     * as {@link #readStatistics(Session, List, Map)}. Readable names must identify files uniquely, as for single-file
     * statistics reads. The readables must remain open for the call; native code never closes them.
     */
    public static List<VortexColumnStatistics> readStatistics(
            Session session, List<? extends NativeReadable> readables) {
        Objects.requireNonNull(session, "session");
        if (readables.isEmpty()) {
            return List.of();
        }
        NativeReadable[] files = readables.toArray(NativeReadable[]::new);
        String[] names = new String[files.length];
        long[] lengths = new long[files.length];
        for (int i = 0; i < files.length; i++) {
            NativeReadable readable = Objects.requireNonNull(files[i], "readable");
            names[i] = readable.name();
            if (names[i] == null || names[i].isEmpty()) {
                throw new IllegalArgumentException("readable reported an empty name");
            }
            lengths[i] = readable.length();
            if (lengths[i] < 0) {
                throw new IllegalArgumentException(String.format("readable for %s reported negative length", names[i]));
            }
        }
        try {
            return List.of(readStatisticsFromReadables(session.nativePointer(), files, names, lengths));
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    /**
     * The natural row splits of the Vortex file behind {@code readable}, as their boundaries: split {@code i} holds
     * rows {@code [boundaries[i], boundaries[i + 1])}. The splits use the default split policy, following the file's
     * chunk boundaries and subdividing large chunks.
     *
     * <p>The readable must stay open for the duration of the call; native code never closes it.
     *
     * <p>{@link NativeReadable#name()} keys the file in the session's footer cache, exactly as it does when the
     * readable is scanned.
     */
    public static long[] splits(Session session, NativeReadable readable) {
        return splitsFromReadable(session, readable, null);
    }

    /**
     * {@link #splits(Session, NativeReadable)} for a scan of the top-level {@code columns}: the splits follow the
     * chunks of those columns only. This is much cheaper than the splits of every column for a scan of a few columns of
     * a wide file. Columns that the file does not hold are ignored, and when it holds none of them, the splits follow
     * every column.
     */
    public static long[] splits(Session session, NativeReadable readable, List<String> columns) {
        Objects.requireNonNull(columns, "columns");
        return splitsFromReadable(session, readable, columns.toArray(String[]::new));
    }

    private static long[] splitsFromReadable(Session session, NativeReadable readable, String[] columns) {
        Objects.requireNonNull(session, "session");
        Objects.requireNonNull(readable, "readable");
        String name = readable.name();
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("readable reported an empty name");
        }
        long length = readable.length();
        if (length < 0) {
            throw new IllegalArgumentException(String.format("readable for %s reported negative length", name));
        }
        try {
            return splitsFromReadable(session.nativePointer(), readable, name, length, columns);
        } finally {
            Reference.reachabilityFence(session);
        }
    }

    private static native List<String> listFiles(long sessionPointer, String uri, Map<String, String> options);

    private static native void delete(long sessionPointer, String[] uris, Map<String, String> options);

    private static native Map<String, byte[]> readMetadata(
            long sessionPointer, String uri, Map<String, String> options);

    private static native Map<String, byte[]> readMetadataFromReadable(
            long sessionPointer, Object readable, String name, long length);

    private static native VortexColumnStatistics[] readStatistics(
            long sessionPointer, String uri, Map<String, String> options);

    private static native VortexColumnStatistics[] readStatisticsFromReadable(
            long sessionPointer, Object readable, String name, long length);

    private static native VortexColumnStatistics[] readStatisticsFromUris(
            long sessionPointer, String[] uris, Map<String, String> options);

    private static native VortexColumnStatistics[] readStatisticsFromReadables(
            long sessionPointer, Object[] readables, String[] names, long[] lengths);

    private static native long[] splitsFromReadable(
            long sessionPointer, Object readable, String name, long length, String[] columns);
}
