// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.jni;

import java.util.Map;

/** JNI boundary for {@link dev.vortex.api.EnvelopeEncryption}. */
public final class NativeEnvelopeEncryption {
    static {
        NativeLoader.loadJni();
    }

    private NativeEnvelopeEncryption() {}

    /** Create a native {@code Arc<EnvelopeEncryption>} handle. */
    public static native long create(
            long sessionPointer,
            Object kmsClient,
            boolean singleWrapping,
            int dataKeyLength,
            long kekLifetimeMillis,
            Object keyMaterialStore);

    /** Free a native {@code Arc<EnvelopeEncryption>} handle. */
    public static native void free(long pointer);

    /** Generate a wrapped data key and return {@code byte[][] { key, keyMetadata }}. */
    public static native byte[][] keyConfig(long pointer, String masterKeyId);

    /** Unwrap {@code keyMetadata} and return the raw AES key bytes. */
    public static native byte[] retrieveKey(long pointer, byte[] keyMetadata);

    /** Clear cached read and write KEKs. */
    public static native void clearCaches(long pointer);

    /**
     * Rewrap external key material with current master keys; writes the rewrapped count into {@code rewrappedOut[0]}
     * and returns {@code id -> errorMessage} for any failed entries.
     */
    public static native Map<String, String> rotateMasterKeys(long pointer, long[] rewrappedOut);
}
