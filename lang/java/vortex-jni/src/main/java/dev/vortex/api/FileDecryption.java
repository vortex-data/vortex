// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.util.Objects;
import java.util.Optional;

/**
 * Configures segment-level AES-GCM decryption when opening an encrypted Vortex file.
 *
 * <p>Construct with {@link #of(byte[])} or {@link #builder(byte[])} when the raw file key is already known (for example
 * from an encrypted Iceberg manifest), which resolves keys natively without JNI upcalls. Construct with
 * {@link #of(KeyRetriever)} or {@link #builder(KeyRetriever)} to resolve keys dynamically from key metadata stored in
 * the file.
 */
public final class FileDecryption {
    private final byte[] key;
    private final KeyRetriever keyRetriever;
    private final byte[] aadPrefix;
    private final boolean allowPlaintextFiles;
    private final boolean plaintextCache;
    private final boolean fieldKeyStatistics;

    private FileDecryption(Builder builder) {
        this.key = builder.key;
        this.keyRetriever = builder.keyRetriever;
        this.aadPrefix = builder.aadPrefix;
        this.allowPlaintextFiles = builder.allowPlaintextFiles;
        this.plaintextCache = builder.plaintextCache;
        this.fieldKeyStatistics = builder.fieldKeyStatistics;
    }

    /** Decrypt every segment of the file with the given 16-, 24-, or 32-byte AES {@code key}. */
    public static FileDecryption of(byte[] key) {
        return builder(key).build();
    }

    /** Decrypt segments using keys resolved by {@code keyRetriever}. */
    public static FileDecryption of(KeyRetriever keyRetriever) {
        return builder(keyRetriever).build();
    }

    /** Start building a {@link FileDecryption} backed by a single 16-, 24-, or 32-byte AES {@code key}. */
    public static Builder builder(byte[] key) {
        KeyConfig.validateKeyLength(key);
        return new Builder(key.clone(), null);
    }

    /** Start building a {@link FileDecryption} backed by {@code keyRetriever}. */
    public static Builder builder(KeyRetriever keyRetriever) {
        Objects.requireNonNull(keyRetriever, "keyRetriever");
        return new Builder(null, keyRetriever);
    }

    /** Optional AAD prefix supplied when the file was encrypted with {@link FileEncryption.Builder#aadPrefix}. */
    public Optional<byte[]> aadPrefix() {
        return Optional.ofNullable(aadPrefix).map(byte[]::clone);
    }

    /** Whether unencrypted files are accepted when decryption is configured. */
    public boolean allowPlaintextFiles() {
        return allowPlaintextFiles;
    }

    /** Whether decrypted plaintext segments are stored in the segment cache instead of ciphertext. */
    public boolean plaintextCache() {
        return plaintextCache;
    }

    /** Whether encrypted per-field file statistics are resolved and decrypted when opening the file. */
    public boolean fieldKeyStatistics() {
        return fieldKeyStatistics;
    }

    byte[] rawKey() {
        return key;
    }

    KeyRetriever keyRetriever() {
        return keyRetriever;
    }

    byte[] rawAadPrefix() {
        return aadPrefix;
    }

    /** Builder for {@link FileDecryption}. */
    public static final class Builder {
        private final byte[] key;
        private final KeyRetriever keyRetriever;
        private byte[] aadPrefix;
        private boolean allowPlaintextFiles;
        private boolean plaintextCache;
        private boolean fieldKeyStatistics = true;

        private Builder(byte[] key, KeyRetriever keyRetriever) {
            this.key = key;
            this.keyRetriever = keyRetriever;
        }

        /** Supply the AAD prefix that the file was bound to when written. */
        public Builder aadPrefix(byte[] aadPrefix) {
            Objects.requireNonNull(aadPrefix, "aadPrefix");
            this.aadPrefix = aadPrefix.clone();
            return this;
        }

        /** Allow reading unencrypted files instead of rejecting them when decryption is configured. */
        public Builder allowPlaintextFiles(boolean allowPlaintextFiles) {
            this.allowPlaintextFiles = allowPlaintextFiles;
            return this;
        }

        /** Cache decrypted plaintext segments instead of ciphertext. */
        public Builder plaintextCache(boolean plaintextCache) {
            this.plaintextCache = plaintextCache;
            return this;
        }

        /**
         * Whether opening the file attempts to resolve and decrypt per-field file statistics ({@code true} by default).
         * Set {@code false} to avoid invoking {@link KeyRetriever} for field keys during footer open.
         */
        public Builder fieldKeyStatistics(boolean fieldKeyStatistics) {
            this.fieldKeyStatistics = fieldKeyStatistics;
            return this;
        }

        /** Build the immutable {@link FileDecryption}. */
        public FileDecryption build() {
            return new FileDecryption(this);
        }
    }
}
