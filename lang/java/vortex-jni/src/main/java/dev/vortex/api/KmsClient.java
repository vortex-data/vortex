// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.io.IOException;

/**
 * Client of a key management service (KMS) holding master keys for {@link EnvelopeEncryption}.
 *
 * <p>Implementations wrap and unwrap keys with a remote service (such as AWS KMS, GCP Cloud KMS, Azure Key Vault, or an
 * Iceberg {@code KeyManagementClient}) and should support master-key rotation by unwrapping keys wrapped under earlier
 * versions of {@code masterKeyId}.
 */
public interface KmsClient {
    /** Wrap {@code key} with the current version of {@code masterKeyId}. */
    byte[] wrapKey(byte[] key, String masterKeyId) throws IOException;

    /** Unwrap {@code wrappedKey} wrapped with any version of {@code masterKeyId}. */
    byte[] unwrapKey(byte[] wrappedKey, String masterKeyId) throws IOException;
}
