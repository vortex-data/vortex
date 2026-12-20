// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JNI bindings for [`vortex::file::encryption::envelope::EnvelopeEncryption`].

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use jni::EnvUnowned;
use jni::JValue;
use jni::JavaVM;
use jni::objects::JByteArray;
use jni::objects::JClass;
use jni::objects::JList;
use jni::objects::JLongArray;
use jni::objects::JMap;
use jni::objects::JObject;
use jni::objects::JString;
use jni::refs::Global;
use jni::sys::jboolean;
use jni::sys::jbyteArray;
use jni::sys::jint;
use jni::sys::jlong;
use jni::sys::jobject;
use jni::sys::jobjectArray;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::encryption::KeyRetriever;
use vortex::file::encryption::envelope::EnvelopeEncryption;
use vortex::file::encryption::envelope::KeyMaterialStore;
use vortex::file::encryption::envelope::KmsClient;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::Handle;
use vortex::io::session::RuntimeSessionExt;

use crate::RUNTIME;
use crate::errors::is_invalid_handle;
use crate::errors::try_or_throw;
use crate::io::with_jvm;
use crate::session::session_ref;

pub(crate) struct NativeEnvelope {
    inner: Arc<EnvelopeEncryption>,
}

impl NativeEnvelope {
    fn into_raw(self: Box<Self>) -> jlong {
        Box::into_raw(self) as jlong
    }

    pub(crate) unsafe fn from_ptr<'a>(ptr: jlong) -> VortexResult<&'a Self> {
        vortex_ensure!(!is_invalid_handle(ptr), "invalid envelope pointer");
        Ok(unsafe { &*(ptr as *const Self) })
    }

    pub(crate) fn arc(&self) -> Arc<EnvelopeEncryption> {
        Arc::clone(&self.inner)
    }
}

struct JavaKmsClient {
    vm: JavaVM,
    kms: Arc<Global<JObject<'static>>>,
    handle: Handle,
}

#[async_trait]
impl KmsClient for JavaKmsClient {
    async fn wrap_key(&self, key: &[u8], master_key_id: &str) -> VortexResult<Vec<u8>> {
        let vm = self.vm.clone();
        let kms = Arc::clone(&self.kms);
        let key_vec = key.to_vec();
        let master_id = master_key_id.to_string();
        self.handle
            .spawn_blocking(move || {
                let mut key_vec = key_vec;
                let res = with_jvm(&vm, |env| {
                    let key_arr = env.byte_array_from_slice(&key_vec)?;
                    let id_str = env.new_string(&master_id)?;
                    let wrapped_obj = env
                        .call_method(
                            kms.as_ref(),
                            jni::jni_str!("wrapKey"),
                            jni::jni_sig!("([BLjava/lang/String;)[B"),
                            &[
                                JValue::Object(key_arr.as_ref()),
                                JValue::Object(id_str.as_ref()),
                            ],
                        )?
                        .l()?;
                    env.delete_local_ref(key_arr);
                    env.delete_local_ref(id_str);
                    if wrapped_obj.is_null() {
                        throw_runtime!("KmsClient.wrapKey returned null");
                    }
                    let wrapped_arr = env.cast_local::<JByteArray>(wrapped_obj)?;
                    let bytes = env.convert_byte_array(&wrapped_arr)?;
                    env.delete_local_ref(wrapped_arr);
                    Ok(bytes)
                })
                .map_err(|e| e.with_context("KmsClient.wrapKey upcall failed"));
                key_vec.fill(0);
                res
            })
            .await
    }

    async fn unwrap_key(&self, wrapped_key: &[u8], master_key_id: &str) -> VortexResult<Vec<u8>> {
        let vm = self.vm.clone();
        let kms = Arc::clone(&self.kms);
        let wrapped_vec = wrapped_key.to_vec();
        let master_id = master_key_id.to_string();
        self.handle
            .spawn_blocking(move || {
                with_jvm(&vm, |env| {
                    let wrapped_arr = env.byte_array_from_slice(&wrapped_vec)?;
                    let id_str = env.new_string(&master_id)?;
                    let raw_obj = env
                        .call_method(
                            kms.as_ref(),
                            jni::jni_str!("unwrapKey"),
                            jni::jni_sig!("([BLjava/lang/String;)[B"),
                            &[
                                JValue::Object(wrapped_arr.as_ref()),
                                JValue::Object(id_str.as_ref()),
                            ],
                        )?
                        .l()?;
                    env.delete_local_ref(wrapped_arr);
                    env.delete_local_ref(id_str);
                    if raw_obj.is_null() {
                        throw_runtime!("KmsClient.unwrapKey returned null");
                    }
                    let raw_arr = env.cast_local::<JByteArray>(raw_obj)?;
                    let bytes = env.convert_byte_array(&raw_arr)?;
                    env.delete_local_ref(raw_arr);
                    Ok(bytes)
                })
                .map_err(|e| e.with_context("KmsClient.unwrapKey upcall failed"))
            })
            .await
    }
}

struct JavaKeyMaterialStore {
    vm: JavaVM,
    store: Arc<Global<JObject<'static>>>,
    handle: Handle,
}

#[async_trait]
impl KeyMaterialStore for JavaKeyMaterialStore {
    async fn put(&self, id: &str, material: &[u8]) -> VortexResult<()> {
        let vm = self.vm.clone();
        let store = Arc::clone(&self.store);
        let id = id.to_string();
        let material = material.to_vec();
        self.handle
            .spawn_blocking(move || {
                with_jvm(&vm, |env| {
                    let id_str = env.new_string(&id)?;
                    let mat_arr = env.byte_array_from_slice(&material)?;
                    env.call_method(
                        store.as_ref(),
                        jni::jni_str!("put"),
                        jni::jni_sig!("(Ljava/lang/String;[B)V"),
                        &[
                            JValue::Object(id_str.as_ref()),
                            JValue::Object(mat_arr.as_ref()),
                        ],
                    )?;
                    env.delete_local_ref(id_str);
                    env.delete_local_ref(mat_arr);
                    Ok(())
                })
                .map_err(|e| e.with_context("KeyMaterialStore.put upcall failed"))
            })
            .await
    }

    async fn get(&self, id: &str) -> VortexResult<Vec<u8>> {
        let vm = self.vm.clone();
        let store = Arc::clone(&self.store);
        let id = id.to_string();
        self.handle
            .spawn_blocking(move || {
                with_jvm(&vm, |env| {
                    let id_str = env.new_string(&id)?;
                    let mat_obj = env
                        .call_method(
                            store.as_ref(),
                            jni::jni_str!("get"),
                            jni::jni_sig!("(Ljava/lang/String;)[B"),
                            &[JValue::Object(id_str.as_ref())],
                        )?
                        .l()?;
                    env.delete_local_ref(id_str);
                    if mat_obj.is_null() {
                        throw_runtime!("KeyMaterialStore.get returned null for id '{id}'");
                    }
                    let mat_arr = env.cast_local::<JByteArray>(mat_obj)?;
                    let bytes = env.convert_byte_array(&mat_arr)?;
                    env.delete_local_ref(mat_arr);
                    Ok(bytes)
                })
                .map_err(|e| e.with_context("KeyMaterialStore.get upcall failed"))
            })
            .await
    }

    async fn ids(&self) -> VortexResult<Vec<String>> {
        let vm = self.vm.clone();
        let store = Arc::clone(&self.store);
        self.handle
            .spawn_blocking(move || {
                with_jvm(&vm, |env| {
                    let list_obj = env
                        .call_method(
                            store.as_ref(),
                            jni::jni_str!("ids"),
                            jni::jni_sig!("()Ljava/util/List;"),
                            &[],
                        )?
                        .l()?;
                    if list_obj.is_null() {
                        throw_runtime!("KeyMaterialStore.ids returned null");
                    }
                    let list = env.cast_local::<JList>(list_obj)?;
                    let iter = list.iter(env)?;
                    let mut out = Vec::new();
                    while let Some(elem) = iter.next(env)? {
                        let jstr = env.cast_local::<JString>(elem)?;
                        let s = jstr.try_to_string(env)?;
                        env.delete_local_ref(jstr);
                        out.push(s);
                    }
                    Ok(out)
                })
                .map_err(|e| e.with_context("KeyMaterialStore.ids upcall failed"))
            })
            .await
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_create(
    mut env: EnvUnowned,
    _class: JClass,
    session_ptr: jlong,
    kms_client: JObject,
    single_wrapping: jboolean,
    data_key_length: jint,
    kek_lifetime_millis: jlong,
    key_material_store: JObject,
) -> jlong {
    try_or_throw(&mut env, |env| {
        let session = unsafe { session_ref(session_ptr) }?;
        if kms_client.is_null() {
            throw_runtime!("null kmsClient");
        }
        let data_key_length = usize::try_from(data_key_length)
            .map_err(|_| vortex_err!("negative dataKeyLength: {data_key_length}"))?;
        let kek_millis = u64::try_from(kek_lifetime_millis)
            .map_err(|_| vortex_err!("negative kekLifetimeMillis: {kek_lifetime_millis}"))?;

        let vm = env.get_java_vm()?;
        let kms_global = Arc::new(env.new_global_ref(&kms_client)?);
        let kms: Arc<dyn KmsClient> = Arc::new(JavaKmsClient {
            vm: vm.clone(),
            kms: kms_global,
            handle: session.handle(),
        });

        let mut envelope = EnvelopeEncryption::new(kms)
            .with_data_key_length(data_key_length)?
            .with_kek_lifetime(Duration::from_millis(kek_millis));
        if single_wrapping {
            envelope = envelope.with_single_wrapping();
        }
        if !key_material_store.is_null() {
            let store_global = Arc::new(env.new_global_ref(&key_material_store)?);
            let store: Arc<dyn KeyMaterialStore> = Arc::new(JavaKeyMaterialStore {
                vm,
                store: store_global,
                handle: session.handle(),
            });
            envelope = envelope.with_external_key_material(store);
        }

        Ok(Box::new(NativeEnvelope {
            inner: Arc::new(envelope),
        })
        .into_raw())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_free(
    _env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    if is_invalid_handle(pointer) {
        return;
    }
    drop(unsafe { Box::from_raw(pointer as *mut NativeEnvelope) });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_keyConfig(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    master_key_id: JString,
) -> jobjectArray {
    try_or_throw(&mut env, |env| {
        let envelope = unsafe { NativeEnvelope::from_ptr(pointer) }?;
        let master_key_id: String = master_key_id.try_to_string(env)?;
        let config = RUNTIME.block_on(envelope.inner.key_config(&master_key_id))?;

        let byte_array_cls = env.find_class(jni::jni_str!("[B"))?;
        let pair = env.new_object_array(2, &byte_array_cls, JObject::null())?;
        let key_arr = env.byte_array_from_slice(config.key().as_bytes())?;
        let meta_arr = env.byte_array_from_slice(config.key_metadata())?;
        pair.set_element(env, 0, &key_arr)?;
        pair.set_element(env, 1, &meta_arr)?;
        env.delete_local_ref(key_arr);
        env.delete_local_ref(meta_arr);
        Ok(pair.into_raw())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_retrieveKey(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    key_metadata: JByteArray,
) -> jbyteArray {
    try_or_throw(&mut env, |env| {
        let envelope = unsafe { NativeEnvelope::from_ptr(pointer) }?;
        if key_metadata.is_null() {
            throw_runtime!("null keyMetadata");
        }
        let meta_bytes = env.convert_byte_array(&key_metadata)?;
        let key = RUNTIME.block_on(envelope.inner.retrieve_key(&meta_bytes))?;
        let arr = env.byte_array_from_slice(key.as_bytes())?;
        Ok(arr.into_raw())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_clearCaches(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    try_or_throw(&mut env, |_env| {
        let envelope = unsafe { NativeEnvelope::from_ptr(pointer) }?;
        envelope.inner.clear_caches();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeEnvelopeEncryption_rotateMasterKeys(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    rewrapped_out: JLongArray,
) -> jobject {
    try_or_throw(&mut env, |env| {
        let envelope = unsafe { NativeEnvelope::from_ptr(pointer) }?;
        let report = RUNTIME.block_on(envelope.inner.rotate_master_keys())?;
        let rewrapped = jlong::try_from(report.rewrapped)
            .map_err(|_| vortex_err!("rewrapped count overflows jlong"))?;
        rewrapped_out.set_region(env, 0, &[rewrapped])?;

        let map = env.new_object(
            jni::jni_str!("java/util/HashMap"),
            jni::jni_sig!("()V"),
            &[],
        )?;
        let raw = map.as_raw();
        let map = env.cast_local::<JMap>(map)?;
        for (id, err) in report.failed {
            let k = env.new_string(id)?;
            let v = env.new_string(err.to_string())?;
            if let Some(prev) = map.put(env, k.as_ref(), v.as_ref())? {
                env.delete_local_ref(prev);
            }
            env.delete_local_ref(k);
            env.delete_local_ref(v);
        }
        Ok(raw)
    })
}
