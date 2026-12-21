// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.vortex.arrow.ArrowAllocation;
import dev.vortex.io.NativeReadable;
import dev.vortex.io.NativeWritable;
import dev.vortex.jni.NativeFiles;
import dev.vortex.jni.NativeLoader;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ViewVarCharVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Tests for segment-level encryption and decryption over JNI. */
public final class EncryptionTest {
    @TempDir
    Path tempDir;

    @BeforeAll
    public static void loadLibrary() {
        NativeLoader.loadJni();
    }

    private static Schema sampleSchema() {
        return new Schema(List.of(
                Field.notNullable("id", new ArrowType.Int(32, true)),
                Field.notNullable("secret", new ArrowType.Utf8())));
    }

    /** The edition that contains the {@code vortex.encrypted} layout, which encrypted writes need. */
    private static final String UNSTABLE_EDITION = "unstable";

    private static Session encryptingSession() {
        Session session = Session.create();
        session.enableEdition(UNSTABLE_EDITION);
        return session;
    }

    private static byte[] makeKey(int length, int seed) {
        byte[] key = new byte[length];
        for (int i = 0; i < length; i++) {
            key[i] = (byte) (seed + i * 7);
        }
        return key;
    }

    private static final class MemoryWritable implements NativeWritable {
        private final ByteArrayOutputStream out = new ByteArrayOutputStream();

        @Override
        public void write(byte[] buffer, int offset, int length) {
            out.write(buffer, offset, length);
        }

        @Override
        public void flush() {}

        @Override
        public void close() {}

        byte[] bytes() {
            return out.toByteArray();
        }
    }

    private static final class MemoryReadable implements NativeReadable {
        private final String name;
        private final byte[] bytes;
        private final AtomicInteger reads = new AtomicInteger();

        MemoryReadable(String name, byte[] bytes) {
            this.name = name;
            this.bytes = bytes;
        }

        int resetReads() {
            return reads.getAndSet(0);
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
        public void readFully(long position, ByteBuffer buffer) throws IOException {
            reads.incrementAndGet();
            int len = buffer.remaining();
            if (position < 0 || position + len > bytes.length) {
                throw new EOFException("out of bounds read at " + position);
            }
            buffer.put(bytes, (int) position, len);
        }

        @Override
        public void close() {}
    }

    private static void writeSampleBatch(VortexWriter writer, BufferAllocator alloc, int startId, List<String> secrets)
            throws IOException {
        try (VectorSchemaRoot root = VectorSchemaRoot.create(sampleSchema(), alloc)) {
            IntVector ids = (IntVector) root.getVector("id");
            VarCharVector sec = (VarCharVector) root.getVector("secret");
            root.allocateNew();
            for (int i = 0; i < secrets.size(); i++) {
                ids.setSafe(i, startId + i);
                sec.setSafe(i, secrets.get(i).getBytes(UTF_8));
            }
            root.setRowCount(secrets.size());
            writer.writeBatch(root, alloc);
        }
    }

    private static List<String> readRows(DataSource ds, BufferAllocator alloc, ScanOptions options) throws IOException {
        List<String> rows = new ArrayList<>();
        Scan scan = ds.scan(options);
        while (scan.hasNext()) {
            Partition partition = scan.next();
            try (ArrowReader reader = partition.scanArrow(alloc)) {
                while (reader.loadNextBatch()) {
                    VectorSchemaRoot root = reader.getVectorSchemaRoot();
                    IntVector ids = (IntVector) root.getVector("id");
                    ViewVarCharVector secrets = (ViewVarCharVector) root.getVector("secret");
                    for (int i = 0; i < root.getRowCount(); i++) {
                        rows.add(ids.get(i) + ":" + new String(secrets.get(i), UTF_8));
                    }
                }
            }
        }
        return rows;
    }

    @Test
    void encryptedWritesRequireTheUnstableEdition() {
        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = Session.create();

        IOException error = assertThrows(
                IOException.class, () -> VortexWriter.builder(session, new MemoryWritable(), sampleSchema(), alloc)
                        .encryption(FileEncryption.of(makeKey(32, 0x30)))
                        .build());
        String cause = error.getCause().getMessage();
        assertTrue(cause.contains("unstable edition"), cause);
    }

    @ParameterizedTest
    @ValueSource(ints = {16, 24, 32})
    void streamRoundTripMetadataStatsAndSplits(int keyLen) throws IOException {
        byte[] key = makeKey(keyLen, 0x10);
        byte[] aad = "table/part-0.vortex".getBytes(UTF_8);
        FileEncryption encryption = FileEncryption.builder(key).aadPrefix(aad).build();
        FileDecryption decryption = FileDecryption.builder(key).aadPrefix(aad).build();

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        MemoryWritable writable = new MemoryWritable();
        try (VortexWriter writer = VortexWriter.builder(session, writable, sampleSchema(), alloc)
                .putMetadata("iceberg.mapping", "{\"fields\":[]}".getBytes(UTF_8))
                .encryption(encryption)
                .build()) {
            writeSampleBatch(writer, alloc, 10, List.of("alpha", "bravo", "charlie"));
            VortexWriteSummary summary = writer.finish();
            assertEquals(3L, summary.rowCount());
        }

        MemoryReadable readable = new MemoryReadable("mem://part-0.vortex", writable.bytes());

        // Keyless opens fail across all entry points, and decrypted opens do not poison the session cache.
        assertThrows(RuntimeException.class, () -> DataSource.open(session, readable));
        assertThrows(RuntimeException.class, () -> NativeFiles.readMetadata(session, readable));
        assertThrows(RuntimeException.class, () -> NativeFiles.readStatistics(session, readable));
        assertThrows(RuntimeException.class, () -> NativeFiles.splits(session, readable));

        Map<String, byte[]> meta = NativeFiles.readMetadata(session, readable, decryption);
        assertArrayEquals("{\"fields\":[]}".getBytes(UTF_8), meta.get("iceberg.mapping"));
        readable.resetReads();

        // Subsequent static-key opens with the same key and AAD prefix reuse the cached footer and metadata.
        assertArrayEquals(
                "{\"fields\":[]}".getBytes(UTF_8),
                NativeFiles.readMetadata(session, readable, decryption).get("iceberg.mapping"));
        List<VortexColumnStatistics> stats = NativeFiles.readStatistics(session, readable, decryption);
        assertEquals(2, stats.size());

        long[] splits = NativeFiles.splits(session, readable, List.of("id"), decryption);
        assertArrayEquals(splits, NativeFiles.splitsWithDecryption(session, readable, decryption));
        assertEquals(0L, splits[0]);
        assertEquals(3L, splits[splits.length - 1]);
        assertEquals(0, readable.resetReads());

        try (DataSource ds = DataSource.open(session, readable, decryption)) {
            assertEquals(0, readable.resetReads());
            assertEquals(List.of("10:alpha", "11:bravo", "12:charlie"), readRows(ds, alloc, ScanOptions.of()));
        }

        // Re-verify keyless open still fails on the same session after decrypted reads.
        assertThrows(RuntimeException.class, () -> DataSource.open(session, readable));

        // A different key of the same length must miss the warm cache even with the correct AAD.
        FileDecryption wrongKey =
                FileDecryption.builder(makeKey(keyLen, 0x42)).aadPrefix(aad).build();
        assertThrows(RuntimeException.class, () -> DataSource.open(session, readable, wrongKey));

        // Wrong AAD or missing AAD fails decryption.
        FileDecryption wrongAad =
                FileDecryption.builder(key).aadPrefix("wrong".getBytes(UTF_8)).build();
        assertThrows(RuntimeException.class, () -> DataSource.open(session, readable, wrongAad));
        assertThrows(RuntimeException.class, () -> DataSource.open(session, readable, FileDecryption.of(key)));
    }

    @Test
    void uriRoundTripWithKeyRetriever() throws IOException {
        byte[] key = makeKey(32, 0x33);
        byte[] keyId = "key-id-42".getBytes(UTF_8);
        String uri = tempDir.resolve("encrypted.vortex").toUri().toString();
        AtomicInteger calls = new AtomicInteger();

        KeyRetriever retriever = metadata -> {
            calls.incrementAndGet();
            if (!Arrays.equals(metadata, keyId)) {
                throw new IOException("unknown key metadata");
            }
            return key;
        };

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        try (VortexWriter writer = VortexWriter.builder(session, uri, sampleSchema(), alloc)
                .putMetadata("m", "v".getBytes(UTF_8))
                .encryption(FileEncryption.of(KeyConfig.of(key, keyId)))
                .build()) {
            writeSampleBatch(writer, alloc, 1, List.of("one", "two"));
            writer.close();
        }

        FileDecryption decryption = FileDecryption.of(retriever);
        assertArrayEquals(
                "v".getBytes(UTF_8),
                NativeFiles.readMetadata(session, uri, Map.of(), decryption).get("m"));
        assertEquals(
                2,
                NativeFiles.readStatistics(session, uri, Map.of(), decryption).size());

        try (DataSource ds = DataSource.open(session, uri, Map.of(), decryption)) {
            assertEquals(List.of("1:one", "2:two"), readRows(ds, alloc, ScanOptions.of()));
        }
        assertEquals(3, calls.get());

        AtomicInteger failures = new AtomicInteger();
        FileDecryption failing = FileDecryption.of(metadata -> {
            failures.incrementAndGet();
            throw new IOException("kms unavailable");
        });
        RuntimeException failure =
                assertThrows(RuntimeException.class, () -> DataSource.open(session, uri, Map.of(), failing));
        assertTrue(failures.get() > 0);
        Throwable cause = failure;
        while (cause != null && !cause.toString().contains("kms unavailable")) {
            cause = cause.getCause();
        }
        assertTrue(cause != null, failure.toString());
    }

    @Test
    void multiFilePerReadableKeysAndPlaintextPolicy() throws IOException {
        byte[] key1 = makeKey(16, 0x41);
        byte[] key2 = makeKey(32, 0x77);
        byte[] aad1 = "f1".getBytes(UTF_8);
        byte[] aad2 = "f2".getBytes(UTF_8);

        MemoryWritable w1 = new MemoryWritable();
        MemoryWritable w2 = new MemoryWritable();
        MemoryWritable wPlain = new MemoryWritable();

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        try (VortexWriter writer = VortexWriter.builder(session, w1, sampleSchema(), alloc)
                .encryption(FileEncryption.builder(key1).aadPrefix(aad1).build())
                .build()) {
            writeSampleBatch(writer, alloc, 1, List.of("a"));
            writer.close();
        }
        try (VortexWriter writer = VortexWriter.builder(session, w2, sampleSchema(), alloc)
                .encryption(FileEncryption.builder(key2).aadPrefix(aad2).build())
                .build()) {
            writeSampleBatch(writer, alloc, 2, List.of("b"));
            writer.close();
        }
        try (VortexWriter writer =
                VortexWriter.builder(session, wPlain, sampleSchema(), alloc).build()) {
            writeSampleBatch(writer, alloc, 3, List.of("plain"));
            writer.close();
        }

        MemoryReadable r1 = new MemoryReadable("mem://f1.vortex", w1.bytes());
        MemoryReadable r2 = new MemoryReadable("mem://f2.vortex", w2.bytes());
        MemoryReadable rPlain = new MemoryReadable("mem://plain.vortex", wPlain.bytes());

        FileDecryption d1 = FileDecryption.builder(key1).aadPrefix(aad1).build();
        FileDecryption d2 = FileDecryption.builder(key2).aadPrefix(aad2).build();

        // Plaintext file rejected by default when decryption is configured, accepted when allowed.
        assertThrows(RuntimeException.class, () -> DataSource.open(session, rPlain, FileDecryption.of(key1)));
        try (DataSource ds = DataSource.open(
                session,
                rPlain,
                FileDecryption.builder(key1).allowPlaintextFiles(true).build())) {
            assertEquals(List.of("3:plain"), readRows(ds, alloc, ScanOptions.of()));
        }

        FileDecryption allowPlain =
                FileDecryption.builder(key1).allowPlaintextFiles(true).build();
        try (DataSource ds = DataSource.open(session, List.of(r1, r2, rPlain), List.of(d1, d2, allowPlain), 0)) {
            assertEquals(List.of("1:a", "2:b", "3:plain"), readRows(ds, alloc, ScanOptions.of()));
        }
    }

    @Test
    void rejectsInvalidKeyLengths() {
        assertThrows(IllegalArgumentException.class, () -> KeyConfig.of(new byte[15]));
        assertThrows(IllegalArgumentException.class, () -> FileDecryption.of(new byte[31]));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void perFieldKeysAndPartialProjection(boolean compact) throws IOException {
        byte[] footerKey = makeKey(32, 0x05);
        byte[] secretKey = makeKey(32, 0x50);
        byte[] footerId = "footer".getBytes(UTF_8);
        byte[] secretId = "secret".getBytes(UTF_8);

        FileEncryption encryption = FileEncryption.builder(KeyConfig.of(footerKey, footerId))
                .fieldKey("secret", KeyConfig.of(secretKey, secretId))
                .build();

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        MemoryWritable writable = new MemoryWritable();
        try (VortexWriter writer = VortexWriter.builder(session, writable, sampleSchema(), alloc)
                .compact(compact)
                .encryption(encryption)
                .build()) {
            writeSampleBatch(writer, alloc, 100, List.of("ssn-1", "ssn-2"));
            writer.close();
        }

        MemoryReadable readable = new MemoryReadable("mem://field-keys-" + compact, writable.bytes());

        // Reader holding only the footer key can project non-PII columns when opting out of field-key statistics,
        // and fails if it tries to read the PII column.
        FileDecryption footerOnly = FileDecryption.builder(metadata -> {
                    if (Arrays.equals(metadata, footerId)) {
                        return footerKey;
                    }
                    throw new IOException("unauthorized field key");
                })
                .fieldKeyStatistics(false)
                .build();

        try (DataSource ds = DataSource.open(session, readable, footerOnly)) {
            Expression idOnly = Expression.pack(new String[] {"id"}, new Expression[] {Expression.column("id")}, false);
            Scan scan = ds.scan(ScanOptions.builder().projection(idOnly).build());
            List<Integer> ids = new ArrayList<>();
            while (scan.hasNext()) {
                Partition p = scan.next();
                try (ArrowReader reader = p.scanArrow(alloc)) {
                    while (reader.loadNextBatch()) {
                        VectorSchemaRoot root = reader.getVectorSchemaRoot();
                        IntVector vec = (IntVector) root.getVector("id");
                        for (int i = 0; i < root.getRowCount(); i++) {
                            ids.add(vec.get(i));
                        }
                    }
                }
            }
            assertEquals(List.of(100, 101), ids);
            assertThrows(IOException.class, () -> readRows(ds, alloc, ScanOptions.of()));
        }

        // Reader holding both keys reads all columns and statistics.
        FileDecryption fullDecryption = FileDecryption.of(metadata -> {
            if (Arrays.equals(metadata, footerId)) {
                return footerKey;
            }
            if (Arrays.equals(metadata, secretId)) {
                return secretKey;
            }
            throw new IOException("unknown key");
        });
        assertEquals(
                2, NativeFiles.readStatistics(session, readable, fullDecryption).size());
        try (DataSource ds = DataSource.open(session, readable, fullDecryption)) {
            assertEquals(List.of("100:ssn-1", "101:ssn-2"), readRows(ds, alloc, ScanOptions.of()));
        }

        // Synchronous validation rejects duplicate key metadata at build() before any batch is written.
        FileEncryption conflictingMetadata = FileEncryption.builder(KeyConfig.of(footerKey, footerId))
                .fieldKey("secret", KeyConfig.of(secretKey, footerId))
                .build();
        assertThrows(IOException.class, () -> VortexWriter.builder(session, new MemoryWritable(), sampleSchema(), alloc)
                .compact(compact)
                .encryption(conflictingMetadata)
                .build());
    }

    @Test
    void plaintextFooterAndPlaintextFields() throws IOException {
        byte[] footerKey = makeKey(32, 0x19);
        byte[] secretKey = makeKey(32, 0x91);
        byte[] footerId = "footer".getBytes(UTF_8);
        byte[] secretId = "secret".getBytes(UTF_8);

        FileEncryption encryption = FileEncryption.builder(KeyConfig.of(footerKey, footerId))
                .plaintextFooter(true)
                .plaintextFields(true)
                .fieldKey("secret", KeyConfig.of(secretKey, secretId))
                .build();

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        MemoryWritable writable = new MemoryWritable();
        try (VortexWriter writer = VortexWriter.builder(session, writable, sampleSchema(), alloc)
                .putMetadata("m", "encrypted-meta".getBytes(UTF_8))
                .encryption(encryption)
                .build()) {
            writeSampleBatch(writer, alloc, 7, List.of("classified"));
            writer.close();
        }

        MemoryReadable readable = new MemoryReadable("mem://plaintext-footer.vortex", writable.bytes());

        // Keyless reader can inspect schema, splits, and plaintext column `id`, but cannot read `secret` or metadata.
        assertEquals(2L, NativeFiles.splits(session, readable).length);
        assertThrows(RuntimeException.class, () -> NativeFiles.readMetadata(session, readable));
        try (DataSource keyless = DataSource.open(session, readable)) {
            assertEquals(
                    List.of("id", "secret"),
                    keyless.arrowSchema(alloc).getFields().stream()
                            .map(Field::getName)
                            .toList());
            Expression idOnly = Expression.pack(new String[] {"id"}, new Expression[] {Expression.column("id")}, false);
            Scan scan = keyless.scan(ScanOptions.builder().projection(idOnly).build());
            List<Integer> ids = new ArrayList<>();
            while (scan.hasNext()) {
                Partition p = scan.next();
                try (ArrowReader reader = p.scanArrow(alloc)) {
                    while (reader.loadNextBatch()) {
                        VectorSchemaRoot root = reader.getVectorSchemaRoot();
                        IntVector vec = (IntVector) root.getVector("id");
                        for (int i = 0; i < root.getRowCount(); i++) {
                            ids.add(vec.get(i));
                        }
                    }
                }
            }
            assertEquals(List.of(7), ids);
            assertThrows(IOException.class, () -> readRows(keyless, alloc, ScanOptions.of()));
        }

        // Wrong footer key fails GMAC footer signature verification; valid keys read everything.
        byte[] wrongFooterKey = makeKey(32, 0x99);
        assertThrows(
                RuntimeException.class, () -> DataSource.open(session, readable, FileDecryption.of(wrongFooterKey)));

        FileDecryption valid = FileDecryption.of(metadata -> {
            if (Arrays.equals(metadata, footerId)) {
                return footerKey;
            }
            if (Arrays.equals(metadata, secretId)) {
                return secretKey;
            }
            throw new IOException("unknown key");
        });
        assertArrayEquals(
                "encrypted-meta".getBytes(UTF_8),
                NativeFiles.readMetadata(session, readable, valid).get("m"));
        try (DataSource ds = DataSource.open(session, readable, valid)) {
            assertEquals(List.of("7:classified"), readRows(ds, alloc, ScanOptions.of()));
        }
    }

    @Test
    void envelopeEncryptionDoubleWrappingAndRotation() throws IOException {
        AtomicInteger currentVersion = new AtomicInteger(1);
        AtomicInteger wrapCalls = new AtomicInteger();
        AtomicInteger retiredVersion = new AtomicInteger(0);

        KmsClient kms = new KmsClient() {
            @Override
            public byte[] wrapKey(byte[] key, String masterKeyId) {
                wrapCalls.incrementAndGet();
                int v = currentVersion.get();
                byte mask = (byte) (masterKeyId.hashCode() ^ (v * 31));
                byte[] out = new byte[key.length + 1];
                out[0] = (byte) v;
                for (int i = 0; i < key.length; i++) {
                    out[i + 1] = (byte) (key[i] ^ mask);
                }
                return out;
            }

            @Override
            public byte[] unwrapKey(byte[] wrappedKey, String masterKeyId) throws IOException {
                int v = wrappedKey[0] & 0xFF;
                if (v <= retiredVersion.get()) {
                    throw new IOException("retired master key version " + v);
                }
                byte mask = (byte) (masterKeyId.hashCode() ^ (v * 31));
                byte[] out = new byte[wrappedKey.length - 1];
                for (int i = 0; i < out.length; i++) {
                    out[i] = (byte) (wrappedKey[i + 1] ^ mask);
                }
                return out;
            }
        };

        Map<String, byte[]> storeMap = new ConcurrentHashMap<>();
        KeyMaterialStore store = new KeyMaterialStore() {
            @Override
            public void put(String id, byte[] material) {
                storeMap.put(id, material.clone());
            }

            @Override
            public byte[] get(String id) throws IOException {
                byte[] bytes = storeMap.get(id);
                if (bytes == null) {
                    throw new IOException("missing material " + id);
                }
                return bytes.clone();
            }

            @Override
            public List<String> ids() {
                return List.copyOf(storeMap.keySet());
            }
        };

        BufferAllocator alloc = ArrowAllocation.rootAllocator();
        Session session = encryptingSession();
        try (EnvelopeEncryption envelope = EnvelopeEncryption.builder(session, kms)
                .dataKeyLength(32)
                .externalKeyMaterial(store)
                .build()) {
            MemoryWritable w1 = new MemoryWritable();
            MemoryWritable w2 = new MemoryWritable();
            try (VortexWriter writer = VortexWriter.builder(session, w1, sampleSchema(), alloc)
                    .encryption(FileEncryption.of(envelope.keyConfig("master-a")))
                    .build()) {
                writeSampleBatch(writer, alloc, 1, List.of("v1-a"));
                writer.close();
            }
            try (VortexWriter writer = VortexWriter.builder(session, w2, sampleSchema(), alloc)
                    .encryption(FileEncryption.of(envelope.keyConfig("master-a")))
                    .build()) {
                writeSampleBatch(writer, alloc, 2, List.of("v1-b"));
                writer.close();
            }
            // Double wrapping calls KMS once to wrap a single KEK shared across both files.
            assertEquals(1, wrapCalls.get());

            MemoryReadable r1 = new MemoryReadable("mem://env-1.vortex", w1.bytes());
            MemoryReadable r2 = new MemoryReadable("mem://env-2.vortex", w2.bytes());

            // Rotate master key to v2, rewrap external key material without rewriting files, and retire v1.
            currentVersion.set(2);
            EnvelopeEncryption.RotationReport report = envelope.rotateMasterKeys();
            assertEquals(2L, report.rewrapped());
            assertEquals(Map.of(), report.failed());
            envelope.clearCaches();
            retiredVersion.set(1);

            FileDecryption decryption = FileDecryption.of(envelope);
            try (DataSource ds = DataSource.open(session, List.of(r1, r2), decryption)) {
                assertEquals(List.of("1:v1-a", "2:v1-b"), readRows(ds, alloc, ScanOptions.of()));
            }
        }
    }
}
