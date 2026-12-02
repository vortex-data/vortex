// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_layout::FieldWriterHook;
use vortex_layout::LayoutRef;
use vortex_layout::LayoutStrategy;
use vortex_layout::LayoutWriterContext;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSink;
use vortex_layout::segments::SegmentSinkRef;
use vortex_layout::sequence::SendableSequentialStream;
use vortex_layout::sequence::SequenceId;
use vortex_layout::sequence::SequencePointer;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::encryption::Encrypted;
use crate::encryption::EncryptedLayouts;
use crate::encryption::EncryptionSpec;
use crate::encryption::FileEncryption;
use crate::encryption::KeyConfig;
use crate::encryption::SegmentCipher;
use crate::segments::writer::BufferedSegmentSink;

/// The strategy that the file writer wraps around a layout strategy, so that every data segment
/// it writes is encrypted with one key, and its layout is wrapped in a `vortex.encrypted` layout.
///
/// It writes to the file's segment sink directly, whichever sink it is given, because only that
/// sink knows the segment ids that the ciphertext is bound to.
pub(crate) struct EncryptingStrategy {
    child: Arc<dyn LayoutStrategy>,
    file: Arc<BufferedSegmentSink>,
    cipher: SegmentCipher,
    /// The index of the cipher's spec in the footer's encryption specs.
    spec: u16,
}

impl EncryptingStrategy {
    pub(crate) fn new(
        child: Arc<dyn LayoutStrategy>,
        file: Arc<BufferedSegmentSink>,
        cipher: SegmentCipher,
        spec: u16,
    ) -> Self {
        Self {
            child,
            file,
            cipher,
            spec,
        }
    }
}

#[async_trait]
impl LayoutStrategy for EncryptingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        _segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let sink = Arc::new(EncryptingSegmentSink {
            file: Arc::clone(&self.file),
            cipher: self.cipher.clone(),
            spec: self.spec,
        });
        let child = self
            .child
            .write_stream(ctx, sink, stream, eof, session)
            .await?;
        Ok(Encrypted::wrap(child, self.spec))
    }
}

/// A segment sink that encrypts every segment with one cipher.
struct EncryptingSegmentSink {
    file: Arc<BufferedSegmentSink>,
    cipher: SegmentCipher,
    spec: u16,
}

#[async_trait]
impl SegmentSink for EncryptingSegmentSink {
    async fn write(
        &self,
        sequence_id: SequenceId,
        buffers: Vec<ByteBuffer>,
    ) -> VortexResult<SegmentId> {
        self.file
            .write_segment(sequence_id, buffers, Some((&self.cipher, self.spec)))
            .await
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
    /// Whether the footer is stored in plaintext and signed.
    plaintext_footer: bool,
    /// Whether data without a field key is stored in plaintext.
    plaintext_fields: bool,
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
            plaintext_footer: encryption.is_plaintext_footer(),
            plaintext_fields: encryption.is_plaintext_fields(),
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

    /// The cipher of every key, by the index of its spec.
    pub(crate) fn ciphers(&self) -> VortexResult<HashMap<u16, SegmentCipher>> {
        self.ciphers
            .iter()
            .enumerate()
            .map(|(index, cipher)| Ok((u16::try_from(index)?, cipher.clone())))
            .collect()
    }

    /// Wrap `strategy`, so that it encrypts the data that it writes to `file`.
    ///
    /// The root of the data is encrypted with the footer key, unless data without a field key is
    /// stored in plaintext. When there are field keys, `ctx` gets a hook that encrypts the data of
    /// each such field with its key.
    pub(crate) fn wrap(
        &self,
        strategy: Arc<dyn LayoutStrategy>,
        ctx: LayoutWriterContext,
        file: &Arc<BufferedSegmentSink>,
    ) -> (Arc<dyn LayoutStrategy>, LayoutWriterContext) {
        let strategy: Arc<dyn LayoutStrategy> = if self.plaintext_fields {
            strategy
        } else {
            Arc::new(EncryptingStrategy::new(
                strategy,
                Arc::clone(file),
                self.footer_cipher().clone(),
                0,
            ))
        };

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
            file: Arc::clone(file),
        };
        (strategy, ctx.with_field_hook(Arc::new(hook)))
    }

    /// The key that protects the footer: `None` for a plaintext footer, and the footer key's
    /// spec index, 0, otherwise.
    pub(crate) fn footer_key(&self) -> Option<u16> {
        (!self.plaintext_footer).then_some(0)
    }

    /// Check that `layout` encrypts every data segment with the key of its nearest enclosing
    /// `vortex.encrypted` layout, and that the layouts are those that the configuration
    /// requires.
    ///
    /// `segment_keys` holds the spec index of the key of each segment, by segment id.
    pub(crate) fn check_layout(
        &self,
        layout: &LayoutRef,
        segment_keys: &[Option<u16>],
    ) -> VortexResult<EncryptedLayouts> {
        let layouts = EncryptedLayouts::new(layout, self.footer_key(), Some(segment_keys))?;

        let root = (!self.plaintext_fields).then_some(0);
        if layouts.root != root {
            vortex_bail!(
                "The root layout of the file has key {:?}, but the encryption requires {root:?}",
                layouts.root
            );
        }

        // A strategy can write a field more than once, such as once per chunk of a chunked
        // layout, so compare the fields as sets.
        let missing: Vec<&FieldPath> = self
            .fields
            .iter()
            .filter(|field| !layouts.fields.contains(field))
            .map(|(path, _)| path)
            .collect();
        let unexpected = layouts
            .fields
            .iter()
            .any(|field| !self.fields.contains(field));
        if !missing.is_empty() || unexpected {
            vortex_bail!(
                "The layout strategy did not write every field with its own key through a struct \
                 writer that keeps its LayoutWriterContext, so the fields are not encrypted as \
                 configured: missing {missing:?}, found {:?}",
                layouts.fields
            );
        }
        Ok(layouts)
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
    file: Arc<BufferedSegmentSink>,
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
                Arc::clone(&self.file),
                cipher.clone(),
                *spec,
            )),
            None => writer,
        }
    }
}
