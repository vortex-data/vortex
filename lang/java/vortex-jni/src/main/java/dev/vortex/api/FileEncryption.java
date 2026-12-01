// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Configures segment-level AES-GCM encryption when writing a Vortex file via {@link VortexWriter.Builder#encryption}.
 *
 * <p>The footer is encrypted with {@link #footerKey()}. Individual fields can be encrypted with dedicated keys via
 * {@link Builder#fieldKey}, hiding both their data segments and their file-level statistics from readers that do not
 * hold the field key; all remaining fields use {@link #footerKey()}.
 */
public final class FileEncryption {
    private final KeyConfig footerKey;
    private final byte[] aadPrefix;
    private final Map<String, KeyConfig> namedKeys;
    private final List<FieldKeyBinding> fieldKeys;
    private final boolean plaintextFooter;
    private final boolean plaintextFields;

    private record FieldKeyBinding(List<String> path, String keyName, KeyConfig key) {}

    private FileEncryption(Builder builder) {
        this.footerKey = builder.footerKey;
        this.aadPrefix = builder.aadPrefix;
        this.namedKeys = Map.copyOf(builder.namedKeys);
        this.fieldKeys = List.copyOf(builder.fieldKeys);
        this.plaintextFooter = builder.plaintextFooter;
        this.plaintextFields = builder.plaintextFields;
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

    /** Whether the footer is stored in plaintext and signed with {@link #footerKey()}. */
    public boolean plaintextFooter() {
        return plaintextFooter;
    }

    /** Whether fields without a field key of their own are stored in plaintext. */
    public boolean plaintextFields() {
        return plaintextFields;
    }

    byte[] rawAadPrefix() {
        return aadPrefix;
    }

    String[] namedKeyNames() {
        return namedKeys.keySet().toArray(String[]::new);
    }

    KeyConfig[] namedKeyConfigs() {
        return namedKeys.values().toArray(KeyConfig[]::new);
    }

    String[][] fieldKeyPaths() {
        String[][] paths = new String[fieldKeys.size()][];
        for (int i = 0; i < fieldKeys.size(); i++) {
            paths[i] = fieldKeys.get(i).path().toArray(String[]::new);
        }
        return paths;
    }

    String[] fieldKeyNames() {
        String[] names = new String[fieldKeys.size()];
        for (int i = 0; i < fieldKeys.size(); i++) {
            names[i] = fieldKeys.get(i).keyName();
        }
        return names;
    }

    KeyConfig[] fieldKeyConfigs() {
        KeyConfig[] configs = new KeyConfig[fieldKeys.size()];
        for (int i = 0; i < fieldKeys.size(); i++) {
            configs[i] = fieldKeys.get(i).key();
        }
        return configs;
    }

    /** Builder for {@link FileEncryption}. */
    public static final class Builder {
        private final KeyConfig footerKey;
        private byte[] aadPrefix;
        private final Map<String, KeyConfig> namedKeys = new LinkedHashMap<>();
        private final List<FieldKeyBinding> fieldKeys = new ArrayList<>();
        private boolean plaintextFooter;
        private boolean plaintextFields;

        private Builder(KeyConfig footerKey) {
            this.footerKey = Objects.requireNonNull(footerKey, "footerKey");
        }

        /**
         * Store the footer, layout, dtype, and shared statistics in plaintext, signed with {@link #footerKey()}.
         * Readers without decryption keys can inspect the schema and read plaintext fields, while readers with the
         * footer key verify the footer signature. User metadata segments remain encrypted.
         */
        public Builder plaintextFooter(boolean plaintextFooter) {
            this.plaintextFooter = plaintextFooter;
            return this;
        }

        /**
         * Store fields without a field key of their own in plaintext instead of encrypting them with the footer key.
         */
        public Builder plaintextFields(boolean plaintextFields) {
            this.plaintextFields = plaintextFields;
            return this;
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

        /** Register a named key, replacing any key previously registered under {@code name}. */
        public Builder namedKey(String name, KeyConfig key) {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(key, "key");
            namedKeys.put(name, key);
            return this;
        }

        /** Encrypt top-level {@code fieldName} (its segments, nested fields, and statistics) with {@code key}. */
        public Builder fieldKey(String fieldName, String keyName, KeyConfig key) {
            Objects.requireNonNull(fieldName, "fieldName");
            return fieldKey(List.of(fieldName), keyName, key);
        }

        /** Encrypt the field at {@code fieldPath} (its segments, nested fields, and statistics) with {@code key}. */
        public Builder fieldKey(List<String> fieldPath, String keyName, KeyConfig key) {
            Objects.requireNonNull(fieldPath, "fieldPath");
            Objects.requireNonNull(keyName, "keyName");
            Objects.requireNonNull(key, "key");
            for (String segment : fieldPath) {
                Objects.requireNonNull(segment, "fieldPath element");
            }
            List<String> copiedPath = List.copyOf(fieldPath);
            fieldKeys.add(new FieldKeyBinding(copiedPath, keyName, key));
            namedKeys.put(keyName, key);
            return this;
        }

        /** Build the immutable {@link FileEncryption}. */
        public FileEncryption build() {
            return new FileEncryption(this);
        }
    }
}
