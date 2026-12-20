// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import dev.vortex.VortexCleaner;
import dev.vortex.jni.NativeEnvelopeEncryption;
import java.io.IOException;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.time.Duration;
import java.util.Map;
import java.util.Objects;

/**
 * Envelope encryption backed by a {@link KmsClient}.
 *
 * <p>Generates per-file data encryption keys via {@link #keyConfig(String)} and unwraps them as a {@link KeyRetriever}
 * when passed to {@link FileDecryption#of(KeyRetriever)} or {@link FileDecryption#builder(KeyRetriever)}.
 */
public final class EnvelopeEncryption implements KeyRetriever, AutoCloseable {
    private static final Duration DEFAULT_KEK_LIFETIME = Duration.ofMinutes(10);

    private final Session session;
    private final long pointer;
    private final Cleaner.Cleanable cleanable;
    private boolean closed;

    /** Outcome of {@link #rotateMasterKeys()}. */
    public record RotationReport(long rewrapped, Map<String, String> failed) {
        public RotationReport {
            failed = Map.copyOf(Objects.requireNonNull(failed, "failed"));
        }
    }

    private EnvelopeEncryption(Session session, long pointer) {
        if (pointer == 0 || pointer == -1) {
            throw new IllegalArgumentException("invalid envelope encryption pointer");
        }
        this.session = session;
        this.pointer = pointer;
        this.cleanable = VortexCleaner.register(this, () -> NativeEnvelopeEncryption.free(pointer));
    }

    /** Create an {@link EnvelopeEncryption} with double wrapping and 128-bit data keys. */
    public static EnvelopeEncryption of(Session session, KmsClient kmsClient) {
        return builder(session, kmsClient).build();
    }

    /** Start configuring an {@link EnvelopeEncryption} backed by {@code kmsClient}. */
    public static Builder builder(Session session, KmsClient kmsClient) {
        return new Builder(session, kmsClient);
    }

    /** Generate a fresh data key wrapped under {@code masterKeyId}. */
    public synchronized KeyConfig keyConfig(String masterKeyId) throws IOException {
        checkOpen();
        Objects.requireNonNull(masterKeyId, "masterKeyId");
        try {
            byte[][] pair = NativeEnvelopeEncryption.keyConfig(pointer, masterKeyId);
            return KeyConfig.of(pair[0], pair[1]);
        } catch (RuntimeException e) {
            throw new IOException("failed to generate envelope key config for master key " + masterKeyId, e);
        } finally {
            Reference.reachabilityFence(session);
            Reference.reachabilityFence(this);
        }
    }

    /** Rewrap all entries in the configured external {@link KeyMaterialStore} with current master key versions. */
    public synchronized RotationReport rotateMasterKeys() throws IOException {
        checkOpen();
        try {
            long[] rewrapped = new long[1];
            Map<String, String> failed = NativeEnvelopeEncryption.rotateMasterKeys(pointer, rewrapped);
            return new RotationReport(rewrapped[0], failed);
        } catch (RuntimeException e) {
            throw new IOException("failed to rotate master keys", e);
        } finally {
            Reference.reachabilityFence(session);
            Reference.reachabilityFence(this);
        }
    }

    /** Drop cached read and write key encryption keys. */
    public synchronized void clearCaches() {
        checkOpen();
        try {
            NativeEnvelopeEncryption.clearCaches(pointer);
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    @Override
    public synchronized byte[] retrieveKey(byte[] keyMetadata) throws IOException {
        checkOpen();
        Objects.requireNonNull(keyMetadata, "keyMetadata");
        try {
            return NativeEnvelopeEncryption.retrieveKey(pointer, keyMetadata);
        } catch (RuntimeException e) {
            throw new IOException("failed to unwrap envelope key metadata", e);
        } finally {
            Reference.reachabilityFence(session);
            Reference.reachabilityFence(this);
        }
    }

    synchronized long nativePointer() {
        checkOpen();
        return pointer;
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            cleanable.clean();
        }
    }

    private void checkOpen() {
        if (closed) {
            throw new IllegalStateException("envelope encryption is closed");
        }
    }

    /** Builder for {@link EnvelopeEncryption}. */
    public static final class Builder {
        private final Session session;
        private final KmsClient kmsClient;
        private boolean singleWrapping;
        private int dataKeyLength = 16;
        private Duration kekLifetime = DEFAULT_KEK_LIFETIME;
        private KeyMaterialStore keyMaterialStore;

        private Builder(Session session, KmsClient kmsClient) {
            this.session = Objects.requireNonNull(session, "session");
            this.kmsClient = Objects.requireNonNull(kmsClient, "kmsClient");
        }

        /** Wrap each data key directly with the KMS instead of caching a local key encryption key. */
        public Builder singleWrapping(boolean singleWrapping) {
            this.singleWrapping = singleWrapping;
            return this;
        }

        /** Set generated data key length in bytes (16, 24, or 32). */
        public Builder dataKeyLength(int dataKeyLength) {
            if (dataKeyLength != 16 && dataKeyLength != 24 && dataKeyLength != 32) {
                throw new IllegalArgumentException("data key length must be 16, 24, or 32 bytes, got " + dataKeyLength);
            }
            this.dataKeyLength = dataKeyLength;
            return this;
        }

        /** Set how long cached key encryption keys remain valid before re-wrapping or re-unwrapping. */
        public Builder kekLifetime(Duration kekLifetime) {
            Objects.requireNonNull(kekLifetime, "kekLifetime");
            if (kekLifetime.isNegative()) {
                throw new IllegalArgumentException("kekLifetime must not be negative");
            }
            this.kekLifetime = kekLifetime;
            return this;
        }

        /** Store key material externally in {@code store} and write only opaque IDs into files. */
        public Builder externalKeyMaterial(KeyMaterialStore store) {
            this.keyMaterialStore = Objects.requireNonNull(store, "store");
            return this;
        }

        /** Build the {@link EnvelopeEncryption} handle. */
        public EnvelopeEncryption build() {
            long pointer;
            try {
                pointer = NativeEnvelopeEncryption.create(
                        session.nativePointer(),
                        kmsClient,
                        singleWrapping,
                        dataKeyLength,
                        kekLifetime.toMillis(),
                        keyMaterialStore);
            } finally {
                Reference.reachabilityFence(session);
                Reference.reachabilityFence(kmsClient);
                Reference.reachabilityFence(keyMaterialStore);
            }
            return new EnvelopeEncryption(session, pointer);
        }
    }
}
