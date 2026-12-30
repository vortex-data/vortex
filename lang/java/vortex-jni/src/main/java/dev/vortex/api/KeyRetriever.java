// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.io.IOException;

/**
 * Resolves the raw AES key (16, 24, or 32 bytes) for the opaque key metadata stored in an encrypted Vortex file.
 *
 * <p>Each distinct key in an opened file is retrieved at most once and cached for the lifetime of that opened file.
 * Implementations must throw an {@link IOException} (or runtime exception) when the key is unknown or unauthorized.
 */
@FunctionalInterface
public interface KeyRetriever {
    /**
     * Return the 16-, 24-, or 32-byte AES key identified by {@code keyMetadata}.
     *
     * @param keyMetadata opaque metadata stored in the file's encryption spec (empty when none was written)
     * @return raw AES key bytes
     * @throws IOException if the key cannot be resolved
     */
    byte[] retrieveKey(byte[] keyMetadata) throws IOException;
}
