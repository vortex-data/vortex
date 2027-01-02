// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::FutureExt;
use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;

use crate::Footer;
use crate::SegmentSpec;
use crate::encryption::CipherResolver;
use crate::encryption::EncryptionSpec;
use crate::encryption::SegmentRole;

/// The segments that a [`DecryptingSegmentSource`] decrypts.
#[derive(Clone)]
enum Scope {
    /// The data segments, the ids of the segment map, as a `vortex.encrypted` layout reads them.
    Data,
    /// The user-defined metadata segments, which follow the segment map, with their keys in
    /// segment id order.
    Metadata(Arc<[String]>),
}

/// A [`SegmentSource`] that decrypts the segments of one encryption spec.
///
/// The file wraps its segment source with one for its metadata segments. Each `vortex.encrypted`
/// layout wraps the file's raw segment source with one for the data segments of its subtree.
/// Segments outside the scope pass through unchanged. Keys are retrieved when a segment that needs
/// them is first requested.
pub(crate) struct DecryptingSegmentSource {
    inner: Arc<dyn SegmentSource>,
    /// The segment map followed by the metadata segments, indexed by segment id.
    segments: Arc<[SegmentSpec]>,
    spec: EncryptionSpec,
    resolver: Arc<CipherResolver>,
    /// The number of segments in the segment map. Later ids are metadata segments.
    num_data_segments: usize,
    scope: Scope,
}

impl DecryptingSegmentSource {
    /// Wrap `inner` to decrypt the metadata segments of `footer`, or return it unchanged if the
    /// file is not encrypted.
    pub(crate) fn wrap_metadata(
        inner: Arc<dyn SegmentSource>,
        footer: &Footer,
        resolver: &Arc<CipherResolver>,
    ) -> VortexResult<Arc<dyn SegmentSource>> {
        if let Some(decryption) = resolver.decryption() {
            decryption.check_plaintext_file(footer)?;
        }
        let Some(spec) = footer.metadata_encryption() else {
            return Ok(inner);
        };
        let keys = footer
            .metadata_segments()
            .map(|(key, _)| key.to_string())
            .collect();
        Ok(Arc::new(Self::new(
            inner,
            footer,
            spec.clone(),
            resolver,
            Scope::Metadata(keys),
        )))
    }

    /// Wrap `inner` to decrypt the data segments encrypted with `spec`.
    pub(crate) fn data(
        inner: Arc<dyn SegmentSource>,
        footer: &Footer,
        spec: EncryptionSpec,
        resolver: &Arc<CipherResolver>,
    ) -> Self {
        Self::new(inner, footer, spec, resolver, Scope::Data)
    }

    fn new(
        inner: Arc<dyn SegmentSource>,
        footer: &Footer,
        spec: EncryptionSpec,
        resolver: &Arc<CipherResolver>,
        scope: Scope,
    ) -> Self {
        Self {
            inner,
            segments: footer.segment_specs_with_metadata(),
            spec,
            resolver: Arc::clone(resolver),
            num_data_segments: footer.segment_map().len(),
            scope,
        }
    }

    /// The segment spec and the AAD role of segment `id`, or `None` if it is outside the scope.
    fn segment(&self, id: SegmentId) -> Option<(&SegmentSpec, SegmentRole<'_>)> {
        let index = *id as usize;
        let segment = self.segments.get(index)?;
        let role = match &self.scope {
            Scope::Data => (index < self.num_data_segments).then_some(SegmentRole::Data(*id))?,
            Scope::Metadata(keys) => SegmentRole::Metadata(
                index
                    .checked_sub(self.num_data_segments)
                    .and_then(|metadata| keys.get(metadata))?,
            ),
        };
        Some((segment, role))
    }
}

impl SegmentSource for DecryptingSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let Some((segment, role)) = self.segment(id) else {
            // Segments outside the scope, and unknown ids for the inner source to reject.
            return self.inner.request(id);
        };
        let alignment = segment.alignment;
        let metadata_key = match role {
            SegmentRole::Metadata(key) => Some(key.to_string()),
            _ => None,
        };
        let spec = self.spec.clone();
        let resolver = Arc::clone(&self.resolver);
        // Request the segment now, so that the read is registered for coalescing while the key
        // is retrieved.
        let read = self.inner.request(id);
        async move {
            let resolve = async {
                resolver
                    .cipher(&spec)
                    .await
                    .map_err(|err| vortex_err!("Cannot decrypt segment {}: {err}", *id))?
                    .ok_or_else(|| vortex_err!("Encrypted segment {} has a plaintext spec", *id))
            };
            let fetch = async { read.await?.try_into_host()?.await };
            let (cipher, encrypted) = futures::try_join!(resolve, fetch)?;
            let role = match &metadata_key {
                Some(key) => SegmentRole::Metadata(key),
                None => SegmentRole::Data(*id),
            };
            let plaintext = cipher.decrypt(role, encrypted, alignment)?;
            Ok(BufferHandle::new_host(plaintext))
        }
        .boxed()
    }
}
