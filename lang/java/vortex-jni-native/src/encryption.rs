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
use jni::refs::Global;
use jni::strings::JNIStr;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::encryption::EncryptionKey;
use vortex::file::encryption::FileDecryption;
use vortex::file::encryption::FileEncryption;
use vortex::file::encryption::KeyConfig;
use vortex::file::encryption::KeyRetriever;
use vortex::io::runtime::Handle;

use crate::errors::JNIError;
use crate::io::with_jvm;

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

/// Extract an optional `dev.vortex.api.FileEncryption` into a Rust [`FileEncryption`].
pub(crate) fn extract_file_encryption(
    env: &mut Env,
    obj: &JObject,
) -> Result<Option<FileEncryption>, JNIError> {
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

    let mut encryption = FileEncryption::new(footer_key);
    if let Some(aad_prefix) = extract_optional_bytes(env, obj, jni::jni_str!("rawAadPrefix"))? {
        encryption = encryption.with_aad_prefix(aad_prefix);
    }
    Ok(Some(encryption))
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
            let vm = env.get_java_vm()?;
            let global = Arc::new(env.new_global_ref(&retriever_obj)?);
            env.delete_local_ref(retriever_obj);
            Arc::new(JavaKeyRetriever {
                vm,
                retriever: global,
                handle,
            })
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
