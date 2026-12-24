// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_layout::FieldWriterHook;
use vortex_layout::LayoutChildType;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::layouts::flat::Flat;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSeal;
use vortex_layout::segments::SegmentSink;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequencePointer;
use vortex_session::VortexSession;

use crate::encryption::Encrypted;
use crate::encryption::EncryptionSpec;
use crate::encryption::FileEncryption;
use crate::encryption::KeyConfig;
use crate::encryption::SegmentCipher;
use crate::encryption::SegmentRole;

/// The index of the encryption spec that sealed each segment, by segment id, or `None` for a
/// segment that no `vortex.encrypted` layout sealed.
///
/// The writer checks it against the `vortex.encrypted` layouts of the file.
#[derive(Clone, Default)]
struct SegmentKeys(Arc<Mutex<Vec<Option<u16>>>>);

impl SegmentKeys {
    fn record(&self, segment_id: SegmentId, spec: u16) {
        let index = *segment_id as usize;

        let mut keys = self.0.lock();
        if keys.len() <= index {
            keys.resize(index + 1, None);
        }
        keys[index] = Some(spec);
    }
}

/// The strategy that the file writer wraps around a layout strategy, so that every data segment
/// it writes is encrypted with one key, and its layout is wrapped in a `vortex.encrypted` layout.
///
/// It seals the segments of its child through the segment sink that it is given. The sink
/// assigns the segment id that the ciphertext is bound to.
struct EncryptingStrategy {
    child: Arc<dyn LayoutStrategy>,
    seal: SegmentSeal,
    /// The index of the cipher's spec in the footer's encryption specs.
    spec: u16,
}

impl EncryptingStrategy {
    fn new(
        child: Arc<dyn LayoutStrategy>,
        cipher: SegmentCipher,
        spec: u16,
        segment_keys: SegmentKeys,
    ) -> Self {
        let seal: SegmentSeal = Arc::new(move |segment_id, buffers| {
            let sealed =
                cipher.encrypt(SegmentRole::Data(*segment_id), &buffers, Alignment::none())?;
            segment_keys.record(segment_id, spec);
            Ok(sealed)
        });

        Self { child, seal, spec }
    }
}

#[async_trait]
impl LayoutStrategy for EncryptingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let sink = Arc::new(SealingSegmentSink {
            inner: segment_sink,
            seal: Arc::clone(&self.seal),
        });
        let child = self
            .child
            .write_stream(ctx, sink, stream, eof, session)
            .await?;

        Ok(Encrypted::wrap(child, self.spec))
    }
}

/// A segment sink that seals every segment with one seal.
struct SealingSegmentSink {
    inner: SegmentSinkRef,
    seal: SegmentSeal,
}

#[async_trait]
impl SegmentSink for SealingSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.inner
            .write_sealed(sequence_id, buffers, Arc::clone(&self.seal))
            .await
    }

    /// A segment that a nested node seals keeps that seal, so the nearest node wins.
    async fn write_sealed(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
        seal: SegmentSeal,
    ) -> VortexResult<SegmentId> {
        self.inner.write_sealed(sequence_id, buffers, seal).await
    }
}

/// The keys that encrypt the data of a file, and the layouts that the writer encrypts with them.
///
/// The footer key encrypts the data through a `vortex.encrypted` layout at the root of the file.
/// Each field key encrypts the data of its field through a `vortex.encrypted` layout that wraps
/// the layout of the field.
pub(crate) struct DataEncryption {
    /// The cipher of each key, the footer key's first, in the order of the footer's encryption
    /// specs.
    ciphers: Vec<SegmentCipher>,
    /// The fields with their own key, and the index of their key's spec.
    fields: Vec<(FieldPath, u16)>,
    /// The key that sealed each segment, as the layouts write them.
    segment_keys: SegmentKeys,
}

impl DataEncryption {
    /// Create the ciphers of the keys of `encryption` for a file of `dtype`.
    ///
    /// Fields whose key is the footer key need no layout of their own. Fields that share a key
    /// share its spec.
    pub(crate) fn new(encryption: &FileEncryption, dtype: &DType) -> VortexResult<Self> {
        let mut keys: Vec<&KeyConfig> = vec![encryption.footer_key()];
        let mut ciphers = vec![encryption.file_cipher(encryption.footer_key())?];
        let mut fields = Vec::new();

        for (path, key) in encryption.field_keys() {
            check_field_path(dtype, path)?;

            let index = match keys
                .iter()
                .position(|other| other.key_metadata() == key.key_metadata())
            {
                Some(index) => index,
                None => {
                    keys.push(key);
                    ciphers.push(encryption.file_cipher(key)?);
                    keys.len() - 1
                }
            };

            if index > 0 {
                let index = u16::try_from(index).map_err(|_| vortex_err!("Too many field keys"))?;
                fields.push((path.clone(), index));
            }
        }

        Ok(Self {
            ciphers,
            fields,
            segment_keys: SegmentKeys::default(),
        })
    }

    /// The specs of the keys, the footer key's first, as the footer lists them.
    pub(crate) fn specs(&self) -> Vec<EncryptionSpec> {
        self.ciphers
            .iter()
            .map(|cipher| cipher.spec().clone())
            .collect()
    }

    /// The cipher of the footer key.
    pub(crate) fn footer_cipher(&self) -> &SegmentCipher {
        &self.ciphers[0]
    }

    /// The cipher of each field key, by the index of its spec.
    pub(crate) fn field_ciphers(&self) -> impl Iterator<Item = (u16, &SegmentCipher)> {
        self.fields.iter().map(|(_, index)| {
            let cipher = &self.ciphers[usize::from(*index)];
            (*index, cipher)
        })
    }

    /// Wrap `strategy`, so that it encrypts the data that it writes.
    ///
    /// The root of the data is encrypted with the footer key. When there are field keys, `ctx`
    /// gets a hook that encrypts the data of each such field with its key.
    pub(crate) fn wrap(
        &self,
        strategy: Arc<dyn LayoutStrategy>,
        ctx: LayoutWriterContext,
    ) -> (Arc<dyn LayoutStrategy>, LayoutWriterContext) {
        let strategy = Arc::new(EncryptingStrategy::new(
            strategy,
            self.footer_cipher().clone(),
            0,
            self.segment_keys.clone(),
        ));

        if self.fields.is_empty() {
            return (strategy, ctx);
        }

        let hook = FieldKeys {
            fields: self
                .fields
                .iter()
                .map(|(path, index)| {
                    let cipher = self.ciphers[usize::from(*index)].clone();
                    (path.clone(), cipher, *index)
                })
                .collect(),
            segment_keys: self.segment_keys.clone(),
        };
        (strategy, ctx.with_field_hook(Arc::new(hook)))
    }

    /// The index of the spec that sealed each segment, by segment id, or `None` for a segment
    /// that no `vortex.encrypted` layout sealed.
    pub(crate) fn segment_keys(&self) -> Vec<Option<u16>> {
        self.segment_keys.0.lock().clone()
    }

    /// Check that `layout` encrypts every data segment with the key of its nearest enclosing
    /// `vortex.encrypted` layout, and that every field key has a layout at its field.
    ///
    /// `segment_keys` holds the index of the spec that encrypts each segment, by segment id.
    /// Returns the fields with their own key, and the index of their key's spec.
    pub(crate) fn check_layout(
        &self,
        layout: &LayoutRef,
        segment_keys: &[Option<u16>],
    ) -> VortexResult<Vec<(FieldPath, u16)>> {
        let Some(root) = layout.as_opt::<Encrypted>() else {
            vortex_bail!("The root layout of an encrypted file must be a vortex.encrypted layout");
        };
        if root.spec != 0 {
            vortex_bail!("The root layout of an encrypted file must use the footer key");
        }

        let mut nodes = Vec::new();
        let mut stack = vec![(LayoutRef::clone(layout), FieldPath::root(), 0u16)];
        while let Some((layout, path, mut key)) = stack.pop() {
            if let Some(encrypted) = layout.as_opt::<Encrypted>() {
                key = encrypted.spec;
                if !path.is_root() {
                    nodes.push((path.clone(), key));
                }
            }

            for segment in layout.segment_ids() {
                let segment_key = segment_keys.get(*segment as usize).copied().flatten();
                if segment_key != Some(key) {
                    vortex_bail!(
                        "Segment {} of field {path} is not encrypted with the key of its \
                         vortex.encrypted layout",
                        *segment
                    );
                }
            }

            // The encoding tree of an inlined array holds values of the array, which the footer
            // would reveal to every reader of the footer.
            if key != 0
                && layout
                    .as_opt::<Flat>()
                    .is_some_and(|flat| flat.array_tree().is_some())
            {
                vortex_bail!(
                    "Flat layouts that inline their array encoding tree \
                     (FLAT_LAYOUT_INLINE_ARRAY_NODE) are not supported in fields with their own \
                     key, as the footer would reveal values of the encrypted array"
                );
            }

            for (child, child_type) in layout.children()?.into_iter().zip(layout.child_types()) {
                let child_path = match child_type {
                    LayoutChildType::Field(name) => path.clone().push(name),
                    _ => path.clone(),
                };
                stack.push((child, child_path, key));
            }
        }

        // A strategy can write a field more than once, such as once per chunk of a chunked
        // layout, so compare the fields as sets.
        let missing: Vec<&FieldPath> = self
            .fields
            .iter()
            .filter(|field| !nodes.contains(field))
            .map(|(path, _)| path)
            .collect();
        let unexpected = nodes.iter().any(|node| !self.fields.contains(node));
        if !missing.is_empty() || unexpected {
            vortex_bail!(
                "The layout strategy did not write every field with its own key through a struct \
                 writer that keeps its LayoutWriterContext, so the fields are not encrypted as \
                 configured: missing {missing:?}, found {nodes:?}"
            );
        }
        Ok(nodes)
    }
}

/// Check that `path` names a field of `dtype` through struct fields only.
fn check_field_path(dtype: &DType, path: &FieldPath) -> VortexResult<()> {
    let mut dtype = dtype.clone();
    for part in path.parts() {
        let (Field::Name(name), Some(fields)) = (part, dtype.as_struct_fields_opt()) else {
            vortex_bail!("Encrypted field {path} must be a path of struct fields of the file");
        };
        dtype = fields
            .field(name)
            .ok_or_else(|| vortex_err!("Encrypted field {path} is not a field of the file"))?;
    }
    Ok(())
}

/// Encrypts the data of fields with their own key, as the struct writers of the strategy select
/// the writer of each field.
struct FieldKeys {
    fields: Vec<(FieldPath, SegmentCipher, u16)>,
    segment_keys: SegmentKeys,
}

impl FieldWriterHook for FieldKeys {
    fn field_writer(
        &self,
        path: &FieldPath,
        writer: Arc<dyn LayoutStrategy>,
    ) -> Arc<dyn LayoutStrategy> {
        match self.fields.iter().find(|(field, ..)| field == path) {
            Some((_, cipher, spec)) => Arc::new(EncryptingStrategy::new(
                writer,
                cipher.clone(),
                *spec,
                self.segment_keys.clone(),
            )),
            None => writer,
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;

    use super::*;
    use crate::encryption::EncryptionAlgorithm;
    use crate::encryption::EncryptionKey;

    struct AssignId {
        inner: SegmentCipher,
        outer: SegmentCipher,
    }

    #[async_trait]
    impl SegmentSink for AssignId {
        async fn write(
            &self,
            _seq: SequenceId,
            _buffers: Vec<ByteBuffer>,
        ) -> VortexResult<SegmentId> {
            unreachable!("a sealed write must carry its seal")
        }

        async fn write_sealed(
            &self,
            _seq: SequenceId,
            buffers: Vec<ByteBuffer>,
            seal: SegmentSeal,
        ) -> VortexResult<SegmentId> {
            let id = SegmentId::from(42u32);
            let bytes = seal(id, buffers)?;
            assert_eq!(bytes.len(), b"data".len() + self.inner.overhead());
            assert!(
                self.outer
                    .decrypt(SegmentRole::Data(*id), bytes.clone(), Alignment::none())
                    .is_err()
            );
            assert!(
                self.inner
                    .decrypt(SegmentRole::Data(*id + 1), bytes.clone(), Alignment::none())
                    .is_err()
            );
            let plain = self
                .inner
                .decrypt(SegmentRole::Data(*id), bytes, Alignment::none())?;
            assert_eq!(plain.as_slice(), b"data");
            Ok(id)
        }
    }

    #[tokio::test]
    async fn nested_sink_preserves_innermost_seal_and_assigned_id() -> VortexResult<()> {
        let cipher = |byte: u8| {
            KeyConfig::new(EncryptionKey::from([byte; 32]), vec![byte])
                .file_cipher(EncryptionAlgorithm::AesGcm, None)
        };
        let keys = AssignId {
            inner: cipher(1)?,
            outer: cipher(2)?,
        };
        let segments = SegmentKeys::default();
        let seal = |cipher, spec| {
            EncryptingStrategy::new(
                Arc::new(FlatLayoutStrategy::default()),
                cipher,
                spec,
                segments.clone(),
            )
            .seal
        };
        let outer_seal = seal(keys.outer.clone(), 0);
        let inner_seal = seal(keys.inner.clone(), 1);
        let outer = SealingSegmentSink {
            inner: Arc::new(keys),
            seal: outer_seal,
        };
        let inner = SealingSegmentSink {
            inner: Arc::new(outer),
            seal: inner_seal,
        };
        let id = inner
            .write(
                SequenceId::root().advance(),
                vec![ByteBuffer::copy_from(b"data")],
            )
            .await?;
        assert_eq!(*id, 42);
        assert_eq!(segments.0.lock()[*id as usize], Some(1));
        Ok(())
    }
}
