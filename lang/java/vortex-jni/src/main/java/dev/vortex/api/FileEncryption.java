// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.util.Objects;
import java.util.Optional;

/**
 * Configures segment-level AES-GCM encryption when writing a Vortex file via {@link VortexWriter.Builder#encryption}.
 *
 * <p>Every segment of the file, including the footer and user metadata segments, is encrypted with
 * {@link #footerKey()}. Readers must supply a matching {@link FileDecryption}.
 *
 * <p>Encrypted files use the {@code vortex.encrypted} layout, which only the unstable edition contains. Enable it on
 * the writer's session with {@code session.enableEdition("unstable2026.10.0")} before the writer is built, or the build
 * fails.
 */
public final class FileEncryption {
    private final KeyConfig footerKey;
    private final byte[] aadPrefix;

    private FileEncryption(Builder builder) {
        this.footerKey = builder.footerKey;
        this.aadPrefix = builder.aadPrefix;
    }

    /** Encrypt the file with {@code footerKey} and default options. */
    public static FileEncryption of(KeyConfig footerKey) {
        return builder(footerKey).build();
    }

    /** Encrypt the file with {@code footerKey} and empty key metadata. */
    public static FileEncryption of(byte[] footerKey) {
        return builder(footerKey).build();
    }

    /** Start building a {@link FileEncryption} with {@code footerKey}. */
    public static Builder builder(KeyConfig footerKey) {
        return new Builder(footerKey);
    }

    /** Start building a {@link FileEncryption} with {@code footerKey} and empty key metadata. */
    public static Builder builder(byte[] footerKey) {
        return new Builder(KeyConfig.of(footerKey));
    }

    /** Footer key configuration. */
    public KeyConfig footerKey() {
        return footerKey;
    }

    /** Optional application-defined AAD prefix bound into every encrypted segment of the file. */
    public Optional<byte[]> aadPrefix() {
        return Optional.ofNullable(aadPrefix).map(byte[]::clone);
    }

    byte[] rawAadPrefix() {
        return aadPrefix;
    }

    /** Builder for {@link FileEncryption}. */
    public static final class Builder {
        private final KeyConfig footerKey;
        private byte[] aadPrefix;

        private Builder(KeyConfig footerKey) {
            this.footerKey = Objects.requireNonNull(footerKey, "footerKey");
        }

        /**
         * Bind every encrypted segment of the file to {@code aadPrefix} (for example a file path or manifest-recorded
         * random prefix). The prefix is not stored in the file; readers must supply the same bytes via
         * {@link FileDecryption.Builder#aadPrefix(byte[])}.
         */
        public Builder aadPrefix(byte[] aadPrefix) {
            Objects.requireNonNull(aadPrefix, "aadPrefix");
            this.aadPrefix = aadPrefix.clone();
            return this;
        }

        /** Build the immutable {@link FileEncryption}. */
        public FileEncryption build() {
            return new FileEncryption(this);
        }
    }
}
