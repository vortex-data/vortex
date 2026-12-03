// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.util.Objects;

/**
 * An AES-128, AES-192, or AES-256 encryption key paired with opaque metadata that identifies the key to readers.
 *
 * <p>{@code keyMetadata} is stored in plaintext in the file's encryption spec and passed to the reader's
 * {@link KeyRetriever} to resolve the key again. It must never contain the raw key itself. When keys are managed out of
 * band (for example in an encrypted Iceberg manifest), pass {@link #of(byte[])} to store empty metadata in the file.
 */
public final class KeyConfig {
    private static final byte[] EMPTY_METADATA = new byte[0];

    private final byte[] key;
    private final byte[] keyMetadata;

    private KeyConfig(byte[] key, byte[] keyMetadata) {
        validateKeyLength(key);
        Objects.requireNonNull(keyMetadata, "keyMetadata");
        this.key = key.clone();
        this.keyMetadata = keyMetadata.length == 0 ? EMPTY_METADATA : keyMetadata.clone();
    }

    /** Create a key configuration with empty key metadata. */
    public static KeyConfig of(byte[] key) {
        return new KeyConfig(key, EMPTY_METADATA);
    }

    /** Create a key configuration with opaque {@code keyMetadata} stored in the file. */
    public static KeyConfig of(byte[] key, byte[] keyMetadata) {
        return new KeyConfig(key, keyMetadata);
    }

    /** Return a defensive copy of the raw AES key bytes (16, 24, or 32 bytes). */
    public byte[] key() {
        return key.clone();
    }

    /** Return a defensive copy of the opaque key metadata bytes. */
    public byte[] keyMetadata() {
        return keyMetadata.length == 0 ? EMPTY_METADATA : keyMetadata.clone();
    }

    byte[] rawKey() {
        return key;
    }

    byte[] rawKeyMetadata() {
        return keyMetadata;
    }

    static void validateKeyLength(byte[] key) {
        Objects.requireNonNull(key, "key");
        if (key.length != 16 && key.length != 24 && key.length != 32) {
            throw new IllegalArgumentException(
                    "encryption key must be 16, 24, or 32 bytes, got " + key.length + " bytes");
        }
    }
}
