// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use parking_lot::Mutex;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_utils::aliases::hash_map::HashMap;

use super::EncryptionKey;
use super::EncryptionSpec;
use super::FileDecryption;
use super::KeyRetriever;
use super::SegmentCipher;

type KeyResult = Result<EncryptionKey, Arc<VortexError>>;
type KeyLookup = Shared<BoxFuture<'static, KeyResult>>;

/// Specs with different AAD can name the same key. Share the lookup within a file while
/// retaining a distinct cipher for every spec.
struct FileKeys {
    source: Arc<dyn KeyRetriever>,
    lookups: Mutex<HashMap<Arc<[u8]>, KeyLookup>>,
}

#[async_trait]
impl KeyRetriever for FileKeys {
    async fn retrieve_key(&self, metadata: &[u8]) -> VortexResult<EncryptionKey> {
        let lookup = {
            let mut lookups = self.lookups.lock();
            lookups
                .entry(Arc::from(metadata))
                .or_insert_with_key(|key| {
                    let source = Arc::clone(&self.source);
                    let key = Arc::clone(key);
                    async move { source.retrieve_key(&key).await.map_err(Arc::new) }
                        .boxed()
                        .shared()
                })
                .clone()
        };
        lookup.await.map_err(VortexError::from)
    }

    fn static_key(&self) -> Option<&EncryptionKey> {
        self.source.static_key()
    }
}

/// The outcome of resolving a spec's cipher. Errors are shared, so that every segment of a spec
/// whose key is unavailable reports the same error without retrying the retriever.
type Resolution = Result<Option<Arc<SegmentCipher>>, Arc<VortexError>>;

/// Resolves the cipher of each [`EncryptionSpec`] of one file at most once, when it is first
/// needed, and shares it between the footer deserializer and the file's segment source.
pub(crate) struct CipherResolver {
    decryption: Option<FileDecryption>,
    resolutions: Mutex<HashMap<EncryptionSpec, Shared<BoxFuture<'static, Resolution>>>>,
}

impl CipherResolver {
    pub(crate) fn new(decryption: Option<FileDecryption>) -> Arc<Self> {
        let decryption = decryption.map(|mut options| {
            options.keys = Arc::new(FileKeys {
                source: options.keys,
                lookups: Mutex::default(),
            });
            options
        });
        Arc::new(Self {
            decryption,
            resolutions: Mutex::default(),
        })
    }

    pub(crate) fn decryption(&self) -> Option<&FileDecryption> {
        self.decryption.as_ref()
    }

    /// The pending or finished resolution of `spec`, started if this is its first request.
    fn resolution(&self, spec: &EncryptionSpec) -> Shared<BoxFuture<'static, Resolution>> {
        let mut resolutions = self.resolutions.lock();
        if let Some(resolution) = resolutions.get(spec) {
            return resolution.clone();
        }
        let decryption = self.decryption.clone();
        let owned = spec.clone();
        let resolution = async move {
            SegmentCipher::resolve(&owned, decryption.as_ref())
                .await
                .map(|cipher| cipher.map(Arc::new))
                .map_err(Arc::new)
        }
        .boxed()
        .shared();
        resolutions.insert(spec.clone(), resolution.clone());
        resolution
    }

    /// The cipher of `spec`, or `None` if it describes plaintext segments.
    pub(crate) async fn cipher(
        &self,
        spec: &EncryptionSpec,
    ) -> VortexResult<Option<Arc<SegmentCipher>>> {
        self.resolution(spec).await.map_err(VortexError::from)
    }

    /// The cipher of `spec` if its resolution finished, or `None` if it has not.
    pub(crate) fn resolved(
        &self,
        spec: &EncryptionSpec,
    ) -> Option<VortexResult<Option<Arc<SegmentCipher>>>> {
        self.resolutions
            .lock()
            .get(spec)
            .and_then(Shared::peek)
            .map(|resolution| resolution.clone().map_err(VortexError::from))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use flatbuffers::FlatBufferBuilder;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexExpect;
    use vortex_error::vortex_bail;

    use super::*;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::KeyConfig;
    use crate::encryption::SegmentRole;
    use crate::flatbuffers::footer as fb;

    #[test]
    fn encrypted_specs_require_file_unique_bytes() -> VortexResult<()> {
        for len in [0, 15, 16, 17] {
            let mut builder = FlatBufferBuilder::new();
            let unique = (len > 0).then(|| builder.create_vector(&vec![0u8; len]));
            let offset = fb::EncryptionSpec::create(
                &mut builder,
                &fb::EncryptionSpecArgs {
                    algorithm: fb::EncryptionAlgorithm::AesGcm,
                    aad_file_unique: unique,
                    ..Default::default()
                },
            );
            builder.finish_minimal(offset);
            let spec = flatbuffers::root::<fb::EncryptionSpec>(builder.finished_data())?;
            assert_eq!(EncryptionSpec::read_flatbuffer(&spec).is_ok(), len == 16);
        }
        Ok(())
    }

    struct PendingKeys {
        calls: AtomicUsize,
        fail: bool,
    }

    #[async_trait]
    impl KeyRetriever for PendingKeys {
        async fn retrieve_key(&self, _: &[u8]) -> VortexResult<EncryptionKey> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            // Let join! poll both other requests while this lookup is pending.
            tokio::task::yield_now().await;
            if self.fail {
                vortex_bail!("unavailable key");
            }
            Ok(EncryptionKey::from([7; 32]))
        }
    }

    #[tokio::test]
    async fn concurrent_specs_share_key_lookups_and_failures() -> VortexResult<()> {
        let key = KeyConfig::new(EncryptionKey::from([7; 32]), b"shared".as_slice());
        let first = key.file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        let second = key.file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        for fail in [false, true] {
            let keys = Arc::new(PendingKeys {
                calls: AtomicUsize::new(0),
                fail,
            });
            let options = FileDecryption::new(Arc::clone(&keys) as _);
            let resolver = CipherResolver::new(Some(options));
            assert!(resolver.resolved(first.spec()).is_none());
            let (original, repeated, distinct) = tokio::join!(
                resolver.cipher(first.spec()),
                resolver.cipher(first.spec()),
                resolver.cipher(second.spec()),
            );
            if fail {
                assert!(original.is_err() && repeated.is_err() && distinct.is_err());
                assert!(resolver.cipher(second.spec()).await.is_err());
            } else {
                let original = original?.vortex_expect("first cipher");
                let repeated = repeated?.vortex_expect("same cipher");
                let distinct = distinct?.vortex_expect("second cipher");
                assert!(Arc::ptr_eq(&original, &repeated));
                assert_eq!(distinct.spec(), second.spec());
                assert!(!Arc::ptr_eq(&original, &distinct));
            }
            assert_eq!(
                resolver.resolved(first.spec()).map(|r| r.is_err()),
                Some(fail)
            );
            assert_eq!(keys.calls.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn requires_matching_file_prefix() -> VortexResult<()> {
        let key = EncryptionKey::from([7; 32]);
        let config = KeyConfig::new(key.clone(), b"key".as_slice());
        let writer = config.file_cipher(EncryptionAlgorithm::AesGcm, Some(b"file"))?;
        let bytes = writer.encrypt(
            SegmentRole::Data(0),
            &[ByteBuffer::copy_from(b"data")],
            Alignment::none(),
        )?;
        let mut builder = FlatBufferBuilder::new();
        let offset = writer.spec().write_flatbuffer(&mut builder);
        builder.finish_minimal(offset);
        let wire = flatbuffers::root::<fb::EncryptionSpec>(builder.finished_data())?;
        let decoded = EncryptionSpec::read_flatbuffer(&wire)?;
        assert_eq!(&decoded, writer.spec());
        let options = FileDecryption::new(Arc::new(move |metadata: &[u8]| {
            assert_eq!(metadata, b"key");
            Ok(key.clone())
        }));
        assert!(
            config
                .file_cipher(EncryptionAlgorithm::AesGcm, Some(b""))
                .is_err()
        );
        let empty = CipherResolver::new(Some(options.clone().with_aad_prefix(b"".as_slice())));
        assert!(empty.cipher(writer.spec()).await.is_err());
        let missing = CipherResolver::new(Some(options.clone()));
        assert!(missing.cipher(writer.spec()).await.is_err());
        let wrong = CipherResolver::new(Some(options.clone().with_aad_prefix(b"other".as_slice())));
        let cipher = wrong.cipher(writer.spec()).await?.vortex_expect("cipher");
        assert!(
            cipher
                .decrypt(SegmentRole::Data(0), bytes.clone(), Alignment::none())
                .is_err()
        );
        let reader = CipherResolver::new(Some(options.with_aad_prefix(b"file".as_slice())));
        let cipher = reader.cipher(&decoded).await?.vortex_expect("cipher");
        let actual = cipher.decrypt(SegmentRole::Data(0), bytes, Alignment::none())?;
        assert_eq!(actual.as_slice(), b"data");
        let unbound = config.file_cipher(EncryptionAlgorithm::AesGcm, None)?;
        assert!(reader.cipher(unbound.spec()).await.is_err());
        Ok(())
    }
}
