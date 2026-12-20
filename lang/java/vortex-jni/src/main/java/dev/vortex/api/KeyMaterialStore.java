// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.io.IOException;
import java.util.List;

/**
 * External store for key material referenced by {@link EnvelopeEncryption.Builder#externalKeyMaterial}, allowing
 * {@link EnvelopeEncryption#rotateMasterKeys()} to rewrap data keys without rewriting Vortex files.
 */
public interface KeyMaterialStore {
    /** Store or replace the key material identified by {@code id}. */
    void put(String id, byte[] material) throws IOException;

    /** Return the key material identified by {@code id}. */
    byte[] get(String id) throws IOException;

    /** Return the IDs of all stored key material entries. */
    List<String> ids() throws IOException;
}
