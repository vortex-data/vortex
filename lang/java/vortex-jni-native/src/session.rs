// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JNI bindings for [`vortex::session::VortexSession`].

use std::any::Any;
use std::sync::Arc;

use jni::Env;
use jni::EnvUnowned;
use jni::objects::JClass;
use jni::objects::JObjectArray;
use jni::objects::JString;
use jni::sys::jlong;
use vortex::VortexSessionDefault;
use vortex::editions::CORE_2026_08_3;
use vortex::editions::EditionSessionExt;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::file::multi::FooterCache;
use vortex::file::multi::InMemoryFooterCache;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::SessionExt;
use vortex::session::SessionVar;
use vortex::session::VortexSession;

use crate::RUNTIME;
use crate::errors::is_invalid_handle;
use crate::errors::try_or_throw;

/// Host-owned per-session footer cache (100 MiB) shared across JNI file and scan entry points.
#[derive(Clone, Debug)]
struct JniFooterCache(InMemoryFooterCache);

impl Default for JniFooterCache {
    fn default() -> Self {
        Self(InMemoryFooterCache::new(100 * 1024 * 1024))
    }
}

impl SessionVar for JniFooterCache {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Returns the host-owned footer cache bound to `session`.
pub(crate) fn footer_cache(session: &VortexSession) -> Arc<dyn FooterCache> {
    Arc::new(session.get::<JniFooterCache>().0.clone())
}

/// Constructs a fresh [`VortexSession`] bound to the JNI-shared tokio runtime and returns
/// an opaque pointer that Java must pass to [`Java_dev_vortex_jni_NativeSession_free`].
pub(crate) fn new_session() -> Box<VortexSession> {
    let session = VortexSession::default()
        .with_handle(RUNTIME.handle())
        .with::<JniFooterCache>();
    session
        .enable_edition(CORE_2026_08_3)
        .vortex_expect("JNI-supported draft core edition is registered");
    vortex_parquet_variant::initialize(&session);
    vortex_spatial::initialize(&session);
    Box::new(session)
}

/// SAFETY: caller must pass a pointer previously returned by [`new_session`] (or `0`/`-1`, which
/// are rejected with an error).
pub(crate) unsafe fn session_ref<'a>(ptr: jlong) -> VortexResult<&'a VortexSession> {
    vortex_ensure!(!is_invalid_handle(ptr), "invalid session pointer");
    Ok(unsafe { &*(ptr as *const VortexSession) })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeSession_newSession(
    _env: EnvUnowned,
    _class: JClass,
) -> jlong {
    Box::into_raw(new_session()) as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeSession_free(
    _env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
) {
    if is_invalid_handle(pointer) {
        return;
    }
    // SAFETY: pointer must have been created by `newSession` and not yet freed.
    drop(unsafe { Box::from_raw(pointer as *mut VortexSession) });
}

/// Enable one named edition for subsequent writes.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeSession_enableEdition(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    edition: JString,
) {
    try_or_throw(&mut env, |env| {
        // SAFETY: pointer must have been created by `newSession` and not yet freed.
        let session = unsafe { session_ref(pointer) }?;
        session.enable_editions_by_name(&[edition.try_to_string(env)?])?;
        Ok(())
    })
}

fn edition_names(
    env: &mut Env,
    editions: &JObjectArray<JString>,
) -> jni::errors::Result<Vec<String>> {
    (0..editions.len(env)?)
        .map(|i| editions.get_element(env, i)?.try_to_string(env))
        .collect()
}

/// Enable the named editions together for subsequent writes.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeSession_enableEditions(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    editions: JObjectArray<JString>,
) {
    try_or_throw(&mut env, |env| {
        // SAFETY: pointer must have been created by `newSession` and not yet freed.
        let session = unsafe { session_ref(pointer) }?;
        session.enable_editions_by_name(&edition_names(env, &editions)?)?;
        Ok(())
    })
}

/// Inherit the session's enabled families and apply overrides without changing other writers.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_vortex_jni_NativeSession_newWriteSession(
    mut env: EnvUnowned,
    _class: JClass,
    pointer: jlong,
    editions: JObjectArray<JString>,
) -> jlong {
    try_or_throw(&mut env, |env| {
        // SAFETY: pointer must have been created by `newSession` and not yet freed.
        let parent = unsafe { session_ref(pointer) }?;
        // A clone would share its enabled editions with the parent.
        let session = new_session();
        for edition in parent.enabled_editions().editions() {
            session.enable_edition(edition)?;
        }
        session.enable_editions_by_name(&edition_names(env, &editions)?)?;
        Ok(Box::into_raw(session) as jlong)
    })
}

#[cfg(test)]
mod tests {
    use super::session_ref;

    #[test]
    fn test_session_ref_rejects_invalid_sentinel_pointers() {
        assert!(unsafe { session_ref(0) }.is_err());
        assert!(unsafe { session_ref(-1) }.is_err());
    }
}
