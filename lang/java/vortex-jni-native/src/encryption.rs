// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JNI conversion helpers and upcall bridges for Vortex file encryption and decryption.

use std::sync::Arc;

use async_trait::async_trait;
use jni::Env;
use jni::JValue;
use jni::JavaVM;
use jni::objects::JByteArray;
use jni::objects::JObject;
use jni::objects::JObjectArray;
use jni::objects::JString;
use jni::refs::Global;
use jni::strings::JNIStr;
use vortex::dtype::Field;
use vortex::dtype::FieldPath;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::encryption::EncryptionKey;
use vortex::file::encryption::EncryptionKeyName;
use vortex::file::encryption::FileDecryption;
use vortex::file::encryption::FileEncryption;
use vortex::file::encryption::KeyConfig;
use vortex::file::encryption::KeyRetriever;
use vortex::io::runtime::Handle;

use crate::envelope::NativeEnvelope;
use crate::errors::JNIError;
use crate::io::with_jvm;

/// Extracted [`FileEncryption`] plus field-key bindings for custom strategies (such as `compact`).
pub(crate) struct ExtractedFileEncryption {
    pub(crate) encryption: FileEncryption,
    pub(crate) compact_field_keys: Vec<(FieldPath, EncryptionKeyName)>,
    pub(crate) validation_encryption: Option<FileEncryption>,
}

/// Read a nullable `byte[]` returned by a no-arg method on `obj`.
pub(crate) fn extract_optional_bytes(
    env: &mut Env,
    obj: &JObject,
    method: &JNIStr,
) -> Result<Option<Vec<u8>>, JNIError> {
    let val = env
        .call_method(obj, method, jni::jni_sig!("()[B"), &[])?
        .l()?;
    if val.is_null() {
        return Ok(None);
    }
    let arr = env.cast_local::<JByteArray>(val)?;
    let bytes = env.convert_byte_array(&arr)?;
    env.delete_local_ref(arr);
    Ok(Some(bytes))
}

/// Extract a `dev.vortex.api.KeyConfig` into a Rust [`KeyConfig`].
pub(crate) fn extract_key_config(env: &mut Env, obj: &JObject) -> Result<KeyConfig, JNIError> {
    if obj.is_null() {
        throw_runtime!("null KeyConfig");
    }
    let mut key_bytes = extract_optional_bytes(env, obj, jni::jni_str!("rawKey"))?
        .ok_or_else(|| vortex_err!("null key in KeyConfig"))?;
    let key = EncryptionKey::try_from_slice(&key_bytes);
    key_bytes.fill(0);
    let key = key?;
    let metadata =
        extract_optional_bytes(env, obj, jni::jni_str!("rawKeyMetadata"))?.unwrap_or_default();
    Ok(KeyConfig::new(key, metadata))
}

fn extract_string_array(env: &mut Env, arr: &JObjectArray) -> Result<Vec<String>, JNIError> {
    let len = arr.len(env)?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let elem = arr.get_element(env, i)?;
        let jstr = env.cast_local::<JString>(elem)?;
        let s = jstr.try_to_string(env)?;
        env.delete_local_ref(jstr);
        out.push(s);
    }
    Ok(out)
}

/// Extract an optional `dev.vortex.api.FileEncryption` into a Rust [`ExtractedFileEncryption`].
pub(crate) fn extract_file_encryption(
    env: &mut Env,
    obj: &JObject,
    compact: bool,
) -> Result<Option<ExtractedFileEncryption>, JNIError> {
    if obj.is_null() {
        return Ok(None);
    }
    let footer_key_obj = env
        .call_method(
            obj,
            jni::jni_str!("footerKey"),
            jni::jni_sig!("()Ldev/vortex/api/KeyConfig;"),
            &[],
        )?
        .l()?;
    let footer_key = extract_key_config(env, &footer_key_obj)?;
    env.delete_local_ref(footer_key_obj);

    let aad_prefix = extract_optional_bytes(env, obj, jni::jni_str!("rawAadPrefix"))?;

    let named_names_obj = env
        .call_method(
            obj,
            jni::jni_str!("namedKeyNames"),
            jni::jni_sig!("()[Ljava/lang/String;"),
            &[],
        )?
        .l()?;
    let named_names_arr = env.cast_local::<JObjectArray>(named_names_obj)?;
    let named_names = extract_string_array(env, &named_names_arr)?;
    env.delete_local_ref(named_names_arr);

    let named_configs_obj = env
        .call_method(
            obj,
            jni::jni_str!("namedKeyConfigs"),
            jni::jni_sig!("()[Ldev/vortex/api/KeyConfig;"),
            &[],
        )?
        .l()?;
    let named_configs_arr = env.cast_local::<JObjectArray>(named_configs_obj)?;
    let mut named_keys = Vec::with_capacity(named_names.len());
    for (i, name) in named_names.into_iter().enumerate() {
        let cfg_obj = named_configs_arr.get_element(env, i)?;
        let cfg = extract_key_config(env, &cfg_obj)?;
        env.delete_local_ref(cfg_obj);
        named_keys.push((EncryptionKeyName::from(name), cfg));
    }
    env.delete_local_ref(named_configs_arr);

    let field_paths_obj = env
        .call_method(
            obj,
            jni::jni_str!("fieldKeyPaths"),
            jni::jni_sig!("()[[Ljava/lang/String;"),
            &[],
        )?
        .l()?;
    let field_paths_arr = env.cast_local::<JObjectArray>(field_paths_obj)?;
    let field_count = field_paths_arr.len(env)?;

    let field_names_obj = env
        .call_method(
            obj,
            jni::jni_str!("fieldKeyNames"),
            jni::jni_sig!("()[Ljava/lang/String;"),
            &[],
        )?
        .l()?;
    let field_names_arr = env.cast_local::<JObjectArray>(field_names_obj)?;
    let field_names = extract_string_array(env, &field_names_arr)?;
    env.delete_local_ref(field_names_arr);

    let field_configs_obj = env
        .call_method(
            obj,
            jni::jni_str!("fieldKeyConfigs"),
            jni::jni_sig!("()[Ldev/vortex/api/KeyConfig;"),
            &[],
        )?
        .l()?;
    let field_configs_arr = env.cast_local::<JObjectArray>(field_configs_obj)?;

    let mut field_keys = Vec::with_capacity(field_count);
    for (i, key_name) in field_names.into_iter().enumerate() {
        let path_obj = field_paths_arr.get_element(env, i)?;
        let path_arr = env.cast_local::<JObjectArray>(path_obj)?;
        let parts = extract_string_array(env, &path_arr)?;
        env.delete_local_ref(path_arr);

        let cfg_obj = field_configs_arr.get_element(env, i)?;
        let cfg = extract_key_config(env, &cfg_obj)?;
        env.delete_local_ref(cfg_obj);

        let field_path = FieldPath::from_iter(parts.iter().map(|s| Field::from(s.as_str())));
        field_keys.push((field_path, EncryptionKeyName::from(key_name), cfg));
    }
    env.delete_local_ref(field_paths_arr);
    env.delete_local_ref(field_configs_arr);

    let mut base = FileEncryption::new(footer_key);
    if env
        .call_method(
            obj,
            jni::jni_str!("plaintextFooter"),
            jni::jni_sig!("()Z"),
            &[],
        )?
        .z()?
    {
        base = base.with_plaintext_footer();
    }
    if env
        .call_method(
            obj,
            jni::jni_str!("plaintextFields"),
            jni::jni_sig!("()Z"),
            &[],
        )?
        .z()?
    {
        base = base.with_plaintext_fields();
    }
    if let Some(aad_prefix) = aad_prefix {
        base = base.with_aad_prefix(aad_prefix);
    }
    for (name, cfg) in named_keys {
        base = base.with_named_key(name, cfg);
    }

    if compact && !field_keys.is_empty() {
        let mut validation = base.clone();
        let mut compact_field_keys = Vec::with_capacity(field_keys.len());
        for (path, name, cfg) in field_keys {
            validation = validation.with_field_key(path.clone(), name.clone(), cfg);
            compact_field_keys.push((path, name));
        }
        Ok(Some(ExtractedFileEncryption {
            encryption: base,
            compact_field_keys,
            validation_encryption: Some(validation),
        }))
    } else {
        for (path, name, cfg) in field_keys {
            base = base.with_field_key(path, name, cfg);
        }
        Ok(Some(ExtractedFileEncryption {
            encryption: base,
            compact_field_keys: Vec::new(),
            validation_encryption: None,
        }))
    }
}

/// Extract an optional `dev.vortex.api.FileDecryption` into a Rust [`FileDecryption`].
pub(crate) fn extract_file_decryption(
    env: &mut Env,
    obj: &JObject,
    handle: Handle,
) -> Result<Option<FileDecryption>, JNIError> {
    if obj.is_null() {
        return Ok(None);
    }
    let keys: Arc<dyn KeyRetriever> =
        if let Some(mut key_bytes) = extract_optional_bytes(env, obj, jni::jni_str!("rawKey"))? {
            let key = EncryptionKey::try_from_slice(&key_bytes);
            key_bytes.fill(0);
            Arc::new(key?)
        } else {
            let retriever_obj = env
                .call_method(
                    obj,
                    jni::jni_str!("keyRetriever"),
                    jni::jni_sig!("()Ldev/vortex/api/KeyRetriever;"),
                    &[],
                )?
                .l()?;
            if retriever_obj.is_null() {
                throw_runtime!("FileDecryption has neither a key nor a KeyRetriever");
            }
            if env.is_instance_of(
                &retriever_obj,
                jni::jni_str!("dev/vortex/api/EnvelopeEncryption"),
            )? {
                let ptr = env
                    .call_method(
                        &retriever_obj,
                        jni::jni_str!("nativePointer"),
                        jni::jni_sig!("()J"),
                        &[],
                    )?
                    .j()?;
                env.delete_local_ref(retriever_obj);
                let native = unsafe { NativeEnvelope::from_ptr(ptr) }?;
                native.arc() as Arc<dyn KeyRetriever>
            } else {
                let vm = env.get_java_vm()?;
                let global = Arc::new(env.new_global_ref(&retriever_obj)?);
                env.delete_local_ref(retriever_obj);
                Arc::new(JavaKeyRetriever {
                    vm,
                    retriever: global,
                    handle,
                })
            }
        };

    let mut decryption = FileDecryption::new(keys);
    if let Some(aad_prefix) = extract_optional_bytes(env, obj, jni::jni_str!("rawAadPrefix"))? {
        decryption = decryption.with_aad_prefix(aad_prefix);
    }
    if env
        .call_method(
            obj,
            jni::jni_str!("allowPlaintextFiles"),
            jni::jni_sig!("()Z"),
            &[],
        )?
        .z()?
    {
        decryption = decryption.with_plaintext_files_allowed();
    }
    if env
        .call_method(
            obj,
            jni::jni_str!("plaintextCache"),
            jni::jni_sig!("()Z"),
            &[],
        )?
        .z()?
    {
        decryption = decryption.with_plaintext_cache();
    }
    if !env
        .call_method(
            obj,
            jni::jni_str!("fieldKeyStatistics"),
            jni::jni_sig!("()Z"),
            &[],
        )?
        .z()?
    {
        decryption = decryption.without_field_key_statistics();
    }
    Ok(Some(decryption))
}

/// [`KeyRetriever`] backed by a Java `dev.vortex.api.KeyRetriever` global reference.
struct JavaKeyRetriever {
    vm: JavaVM,
    retriever: Arc<Global<JObject<'static>>>,
    handle: Handle,
}

#[async_trait]
impl KeyRetriever for JavaKeyRetriever {
    async fn retrieve_key(&self, key_metadata: &[u8]) -> VortexResult<EncryptionKey> {
        let vm = self.vm.clone();
        let retriever = Arc::clone(&self.retriever);
        let metadata = key_metadata.to_vec();
        self.handle
            .spawn_blocking(move || {
                with_jvm(&vm, |env| {
                    let meta_arr = env.byte_array_from_slice(&metadata)?;
                    let key_obj = env
                        .call_method(
                            retriever.as_ref(),
                            jni::jni_str!("retrieveKey"),
                            jni::jni_sig!("([B)[B"),
                            &[JValue::Object(meta_arr.as_ref())],
                        )?
                        .l()?;
                    env.delete_local_ref(meta_arr);
                    if key_obj.is_null() {
                        throw_runtime!("KeyRetriever.retrieveKey returned null");
                    }
                    let key_arr = env.cast_local::<JByteArray>(key_obj)?;
                    let mut key_bytes = env.convert_byte_array(&key_arr)?;
                    env.delete_local_ref(key_arr);
                    let key = EncryptionKey::try_from_slice(&key_bytes);
                    key_bytes.fill(0);
                    Ok(key?)
                })
                .map_err(|e| e.with_context("KeyRetriever.retrieveKey upcall failed"))
            })
            .await
    }
}
