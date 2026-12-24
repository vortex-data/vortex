// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The cases exceed the usual test budget because the file format has independent
//! trust boundaries for the footer, layout, data, metadata, and caches. Each
//! tampering case must fail at the boundary it targets, even after a valid open.

use std::fs;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use flatbuffers::FlatBufferBuilder;
use futures::TryStreamExt;
use parking_lot::Mutex;
use rstest::rstest;
use tempfile::tempdir;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::flatbuffers::ReadFlatBuffer;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_expr::root;
use vortex_functions::expr::select;
use vortex_io::session::RuntimeSession;
use vortex_layout::LayoutStrategy;
use vortex_layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex_layout::layouts::flat::FlatLayout;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::struct_::StructLayout;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentId;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_map::HashMap;

use super::envelope::EnvelopeEncryption;
use super::envelope::InMemoryKeyMaterialStore;
use super::envelope::KeyMaterialStore;
use super::envelope::KmsClient;
use super::*;
use crate::DeserializeStep;
use crate::EOF_SIZE;
use crate::Footer;
use crate::OpenOptionsSessionExt;
use crate::VortexFile;
use crate::WriteOptionsSessionExt;
use crate::WriteStrategyBuilder;
use crate::encryption::Encrypted;
use crate::flatbuffers::footer as fb;
use crate::footer::postscript::Postscript;
use crate::footer::postscript::PostscriptSegment;
use crate::multi::MultiFileSession;
use crate::multi::open_cached;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();
    crate::register_default_encodings(&session);
    crate::enable_all_registered_array_encodings(&session);
    session
});

const FOOTER_KEY_METADATA: &[u8] = b"kms://keys/footer";
const COLUMN_KEY_METADATA: &[u8] = b"kms://keys/pii";
const SECRET: &str = "a-secret-string-value";
const SECRET_COLUMN: &str = "secret_column_name";
const VISIBLE: &str = "a-visible-string-value";
const AAD: &[u8] = b"s3://bucket/table/part-0.vortex";

fn footer_key() -> KeyConfig {
    KeyConfig::new(EncryptionKey::from([42; 32]), FOOTER_KEY_METADATA)
}

fn column_key() -> KeyConfig {
    KeyConfig::new(EncryptionKey::from([7; 32]), COLUMN_KEY_METADATA)
}

/// Resolves the footer key, and the column key only if `with_column_key`.
fn keys(with_column_key: bool) -> Arc<dyn KeyRetriever> {
    Arc::new(move |key_metadata: &[u8]| match key_metadata {
        FOOTER_KEY_METADATA => Ok(footer_key().key().clone()),
        COLUMN_KEY_METADATA if with_column_key => Ok(column_key().key().clone()),
        _ => vortex_bail!("access denied to key {key_metadata:?}"),
    })
}

fn decryption() -> FileDecryption {
    FileDecryption::new(keys(true))
}

fn array() -> VortexResult<ArrayRef> {
    let secret = VarBinArray::from(vec![SECRET, "foo", SECRET, "bar"]).into_array();
    let visible = VarBinArray::from(vec![VISIBLE, "baz", VISIBLE, "qux"]).into_array();
    let numbers = buffer![1u32, 2, 3, 4].into_array();
    Ok(StructArray::from_fields(&[
        (SECRET_COLUMN, secret),
        ("visible", visible),
        ("numbers", numbers),
    ])?
    .into_array())
}

/// Encrypt the secret column with its own key.
fn with_column_key(encryption: FileEncryption) -> FileEncryption {
    encryption.with_field_key(FieldPath::from_name(SECRET_COLUMN), column_key())
}

async fn write(encryption: Option<FileEncryption>) -> VortexResult<ByteBuffer> {
    let mut buf = ByteBufferMut::empty();
    let mut options = SESSION
        .write_options()
        .with_metadata_segment("meta", ByteBuffer::copy_from(SECRET.as_bytes()));
    if let Some(encryption) = encryption {
        options = options.with_encryption(encryption);
    }
    options.write(&mut buf, array()?.to_array_stream()).await?;
    Ok(buf.freeze())
}

fn open(bytes: ByteBuffer, decryption: Option<FileDecryption>) -> VortexResult<VortexFile> {
    let mut options = SESSION.open_options().include_metadata();
    if let Some(decryption) = decryption {
        options = options.with_decryption(decryption);
    }
    options.open_buffer(bytes)
}

async fn read_all(file: &VortexFile) -> VortexResult<ArrayRef> {
    let chunks: Vec<ArrayRef> = file.scan()?.into_array_stream()?.try_collect().await?;
    Ok(ChunkedArray::try_new(chunks, file.dtype().clone())?.into_array())
}

async fn read_field(file: &VortexFile, field: &str) -> VortexResult<ArrayRef> {
    let projection = select([field], root())
        .bind(file.dtype())?
        .optimize_recursive()?;
    file.scan()?
        .with_projection(projection)
        .into_array_stream()?
        .read_all()
        .await
}

/// Deserialize a standalone footer, retrieving its keys when asked to.
async fn deserialize_footer(bytes: &[u8], decryption: FileDecryption) -> VortexResult<Footer> {
    let mut deserializer = Footer::deserializer(ByteBuffer::copy_from(bytes), SESSION.clone())
        .with_size(bytes.len() as u64)
        .with_decryption(decryption);
    loop {
        match deserializer.deserialize()? {
            DeserializeStep::NeedKeys => deserializer.resolve_keys().await,
            DeserializeStep::Done(footer) => return Ok(footer),
            step => vortex_bail!("standalone footer needs no {step:?}"),
        }
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

fn expect_err<T>(result: VortexResult<T>, expected: &str) {
    match result {
        Ok(_) => panic!("expected an error containing {expected:?}"),
        Err(err) => assert!(err.to_string().contains(expected), "{err}"),
    }
}

async fn assert_reads_all(file: &VortexFile) -> VortexResult<()> {
    assert_arrays_eq!(
        read_all(file).await?,
        array()?,
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn key_lengths() -> VortexResult<()> {
    for len in KEY_LENGTHS {
        assert_eq!(EncryptionKey::generate(len)?.as_bytes().len(), len);
    }
    for len in [0, 15, 31, 33] {
        assert!(EncryptionKey::try_from_slice(&vec![0; len]).is_err());
    }
    Ok(())
}

#[test]
fn spec_flatbuffer_roundtrip() -> VortexResult<()> {
    let spec = FileEncryption::new(KeyConfig::new(
        EncryptionKey::from([7; 32]),
        b"k".as_slice(),
    ))
    .with_aad_prefix(b"prefix".as_slice())
    .file_cipher(&KeyConfig::new(
        EncryptionKey::from([7; 16]),
        b"k".as_slice(),
    ))?
    .spec()
    .clone();
    let mut fbb = FlatBufferBuilder::new();
    let offset = spec.write_flatbuffer(&mut fbb);
    fbb.finish_minimal(offset);
    let read = EncryptionSpec::read_flatbuffer(&flatbuffers::root::<
        crate::flatbuffers::footer::EncryptionSpec,
    >(fbb.finished_data())?)?;
    assert_eq!(read, spec);
    assert!(read.requires_aad_prefix());
    Ok(())
}

#[tokio::test]
async fn external_dtype_and_metadata_segments() -> VortexResult<()> {
    let mut buf = ByteBufferMut::empty();
    let data = array()?;
    let dtype = data.dtype().clone();
    SESSION
        .write_options()
        .exclude_dtype()
        .with_metadata_segment("z", ByteBuffer::copy_from(b"last"))
        .with_metadata_segment("a", ByteBuffer::copy_from(b"first"))
        .with_encryption(FileEncryption::new(footer_key()))
        .write(&mut buf, data.to_array_stream())
        .await?;
    let file = SESSION
        .open_options()
        .with_dtype(dtype)
        .with_decryption(decryption())
        .include_metadata()
        .open_buffer(buf.freeze())?;
    for (key, value) in [("a", "first"), ("z", "last")] {
        assert_eq!(
            file.metadata_segment(key).map(ByteBuffer::as_slice),
            Some(value.as_bytes())
        );
    }
    expect_err(
        file.segment_source()
            .request(SegmentId::from(u32::MAX))
            .await,
        "Missing segment",
    );
    assert_reads_all(&file).await
}

#[tokio::test]
async fn roundtrip() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;

    // Neither the data, nor the schema, nor user metadata are stored in plaintext.
    for value in [SECRET, SECRET_COLUMN, VISIBLE] {
        assert!(!contains(&bytes, value.as_bytes()), "{value}");
    }

    // The postscript stores the footer key's spec once, however many segments it protects.
    assert_eq!(
        bytes
            .windows(FOOTER_KEY_METADATA.len())
            .filter(|window| *window == FOOTER_KEY_METADATA)
            .count(),
        1
    );

    let file = open(bytes, Some(decryption()))?;
    assert!(!file.footer().encryption_specs().is_empty());
    assert_eq!(
        file.metadata_segment("meta").map(ByteBuffer::as_slice),
        Some(SECRET.as_bytes())
    );
    assert_reads_all(&file).await
}

/// The writer checks that every data segment is encrypted with the key of its nearest
/// `vortex.encrypted` layout, that every field key has its layout, and that no field with its own
/// key inlines its array encoding tree, which the footer would reveal.
#[rstest]
#[case::accepted(true, false, [Some(1), Some(0)], None)]
#[case::inline_array_tree(true, true, [Some(1), Some(0)], Some("inline their array encoding tree"))]
#[case::footer_key_in_field(true, false, [Some(0), Some(0)], Some("not encrypted with the key"))]
#[case::plaintext_segment(true, false, [Some(1), None], Some("not encrypted with the key"))]
#[case::missing_field_layout(false, false, [Some(0), Some(0)], Some("did not write every field"))]
fn check_layout(
    #[case] wrap_field: bool,
    #[case] inline_array_tree: bool,
    #[case] segment_keys: [Option<u16>; 2],
    #[case] expected_error: Option<&str>,
) -> VortexResult<()> {
    let int = DType::Primitive(PType::I32, Nullability::NonNullable);
    let dtype = DType::struct_(
        [("a", int.clone()), ("b", int.clone())],
        Nullability::NonNullable,
    );
    let flat = |segment: u32, array_tree: Option<ByteBuffer>| {
        FlatLayout::new_with_metadata(
            2,
            int.clone(),
            SegmentId::from(segment),
            ReadContext::new([]),
            array_tree,
        )
        .into_layout()
    };

    let mut a = flat(0, inline_array_tree.then(|| ByteBuffer::copy_from(b"tree")));
    if wrap_field {
        a = Encrypted::wrap(a, 1);
    }
    let table = StructLayout::new(2, dtype.clone(), vec![a, flat(1, None)]).into_layout();
    let layout = Encrypted::wrap(table, 0);

    let encryption =
        FileEncryption::new(footer_key()).with_field_key(FieldPath::from_name("a"), column_key());
    let result = DataEncryption::new(&encryption, &dtype)?.check_layout(&layout, &segment_keys);
    match expected_error {
        None => assert_eq!(
            result?,
            EncryptedLayouts {
                root: Some(0),
                fields: vec![(FieldPath::from_name("a"), 1)],
            }
        ),
        Some(expected) => expect_err(result, expected),
    }
    Ok(())
}

/// A plaintext footer reveals an inlined array encoding tree to every reader, so only plaintext
/// data may inline it.
#[rstest]
#[case::encrypted_footer(false, Some(0), true)]
#[case::plaintext_footer(true, Some(0), false)]
#[case::plaintext_footer_and_data(true, None, true)]
fn inline_array_tree_follows_footer(
    #[case] plaintext_footer: bool,
    #[case] data_key: Option<u16>,
    #[case] accepted: bool,
) -> VortexResult<()> {
    let int = DType::Primitive(PType::I32, Nullability::NonNullable);
    let mut layout = FlatLayout::new_with_metadata(
        2,
        int,
        SegmentId::from(0),
        ReadContext::new([]),
        Some(ByteBuffer::copy_from(b"tree")),
    )
    .into_layout();
    if let Some(key) = data_key {
        layout = Encrypted::wrap(layout, key);
    }

    let footer_key = (!plaintext_footer).then_some(0);
    let result = EncryptedLayouts::new(&layout, footer_key, Some(&[data_key]));
    assert_eq!(result.is_ok(), accepted);
    Ok(())
}

/// The writer wraps the layout of any strategy in a `vortex.encrypted` layout of the footer key.
#[rstest]
#[case::default_strategy(false)]
#[case::custom_strategy(true)]
#[tokio::test]
async fn writer_inserts_encrypted_layout(#[case] custom_strategy: bool) -> VortexResult<()> {
    let mut options = SESSION
        .write_options()
        .with_encryption(FileEncryption::new(footer_key()));
    if custom_strategy {
        options = options.with_strategy(WriteStrategyBuilder::from_session(&SESSION).build());
    }
    let mut buf = ByteBufferMut::empty();
    options.write(&mut buf, array()?.to_array_stream()).await?;
    let file = open(buf.freeze(), Some(decryption()))?;

    let root = file.footer().layout();
    assert_eq!(root.encoding_id().as_str(), ENCRYPTED_LAYOUT_ID);
    assert_eq!(
        root.as_opt::<Encrypted>()
            .vortex_expect("encrypted root")
            .spec,
        0
    );
    assert_reads_all(&file).await
}

/// The encrypted layout decrypts with the keys of the file it was read from, so its reader fails
/// outside of a [`VortexFile`].
#[tokio::test]
async fn encrypted_layout_requires_its_file() -> VortexResult<()> {
    let file = open(
        write(Some(FileEncryption::new(footer_key()))).await?,
        Some(decryption()),
    )?;
    expect_err(
        file.footer().layout().new_reader(
            "".into(),
            file.segment_source(),
            &SESSION,
            &Default::default(),
        ),
        "can only be read through a VortexFile",
    );
    Ok(())
}

/// A segment cache recording what it holds.
#[derive(Default)]
struct RecordingCache {
    plaintext_hits: AtomicUsize,
    segments: Mutex<HashMap<SegmentId, ByteBuffer>>,
}

#[async_trait::async_trait]
impl SegmentCache for RecordingCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let found = self.segments.lock().get(&id).cloned();
        if found.is_some() && *id & (1 << 31) != 0 {
            self.plaintext_hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(found)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.segments.lock().insert(id, buffer);
        Ok(())
    }
}

async fn open_with_cache(
    bytes: ByteBuffer,
    decryption: FileDecryption,
) -> VortexResult<(VortexFile, Arc<RecordingCache>)> {
    let cache = Arc::new(RecordingCache::default());
    let file = SESSION
        .open_options()
        .with_decryption(decryption)
        .with_segment_cache(Arc::clone(&cache) as _)
        .open_read(bytes)
        .await?;
    Ok((file, cache))
}

/// By default the segment cache holds ciphertext; with a plaintext cache it holds plaintext.
#[tokio::test]
async fn plaintext_cache() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    // The cache keeps the plaintext of a segment under its id with the top bit set.
    let cached_data_segment = |file: &VortexFile, cache: &RecordingCache, cache_id: u32| {
        let segment = file.footer().segment_map()[0];
        let ciphertext = bytes.slice(
            usize::try_from(segment.offset).vortex_expect("offset")
                ..usize::try_from(segment.offset + u64::from(segment.length)).vortex_expect("end"),
        );
        let cached = cache
            .segments
            .lock()
            .get(&SegmentId::from(cache_id))
            .cloned()
            .vortex_expect("segment 0 cached");
        (ciphertext, cached)
    };

    let (file, cache) = open_with_cache(bytes.clone(), decryption()).await?;
    assert_reads_all(&file).await?;
    let (ciphertext, cached) = cached_data_segment(&file, &cache, 0);
    assert_eq!(cached.as_slice(), ciphertext.as_slice());
    assert!(cache.segments.lock().keys().all(|id| **id & (1 << 31) == 0));

    let (file, cache) = open_with_cache(bytes.clone(), decryption().with_plaintext_cache()).await?;
    assert_reads_all(&file).await?;
    let (ciphertext, cached) = cached_data_segment(&file, &cache, 1 << 31);
    assert_eq!(cached.len() + NONCE_TAG_LEN, ciphertext.len());
    assert_ne!(cached.as_slice(), &ciphertext[..cached.len()]);
    // A second scan is served from the plaintext cache.
    let before = cache.plaintext_hits.load(Ordering::Relaxed);
    assert_reads_all(&file).await?;
    assert!(cache.plaintext_hits.load(Ordering::Relaxed) > before);

    // Without the column key, its segments stay out of the plaintext cache and the other
    // fields remain readable.
    let (file, _) = open_with_cache(
        bytes,
        FileDecryption::new(keys(false)).with_plaintext_cache(),
    )
    .await?;
    read_field(&file, "numbers").await?;
    expect_err(read_field(&file, SECRET_COLUMN).await, "access denied");
    Ok(())
}

/// A reader without a field key cannot read the field from a plaintext cache that a reader with
/// the key filled.
#[tokio::test]
async fn plaintext_cache_requires_field_key() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let cache: Arc<dyn SegmentCache> = Arc::new(RecordingCache::default());
    let open = |decryption: FileDecryption| {
        SESSION
            .open_options()
            .with_decryption(decryption.with_plaintext_cache())
            .with_segment_cache(Arc::clone(&cache))
            .open_read(bytes.clone())
    };

    let file = open(decryption()).await?;
    read_field(&file, SECRET_COLUMN).await?;

    let file = open(FileDecryption::new(keys(false))).await?;
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates()[0].is_empty());
    assert!(!stats.aggregates()[2].is_empty());
    read_field(&file, "numbers").await?;
    expect_err(read_field(&file, SECRET_COLUMN).await, "access denied");

    // A failed lookup belongs to the restricted open. It must not suppress the
    // same field's statistics or segments when a reader regains access.
    let restored = open(decryption()).await?;
    let stats = restored
        .footer()
        .statistics()
        .vortex_expect("file statistics");
    assert!(!stats.aggregates()[0].is_empty());
    assert_reads_all(&restored).await?;
    Ok(())
}

/// A file that opens again with its footer and the same cache, but with the other cache mode,
/// must not read the entries of the first open as its own.
#[rstest]
#[case::ciphertext_then_plaintext(false)]
#[case::plaintext_then_ciphertext(true)]
#[tokio::test]
async fn cache_mode_change_on_reopen(#[case] first_plaintext: bool) -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let cache: Arc<dyn SegmentCache> = Arc::new(RecordingCache::default());
    let with_mode = |plaintext: bool| {
        let decryption = decryption();
        if plaintext {
            decryption.with_plaintext_cache()
        } else {
            decryption
        }
    };

    let first = SESSION
        .open_options()
        .include_metadata()
        .with_decryption(with_mode(first_plaintext))
        .with_segment_cache(Arc::clone(&cache))
        .open_read(bytes.clone())
        .await?;
    assert_reads_all(&first).await?;

    let second = SESSION
        .open_options()
        .include_metadata()
        .with_footer(first.footer().clone())
        .with_decryption(with_mode(!first_plaintext))
        .with_segment_cache(cache)
        .open_read(bytes)
        .await?;
    assert_eq!(
        second.metadata_segment("meta").map(ByteBuffer::as_slice),
        Some(SECRET.as_bytes())
    );
    assert_reads_all(&second).await
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn roundtrip_path() -> VortexResult<()> {
    let dir = tempdir()?;
    let path = dir.path().join("encrypted.vortex");
    fs::write(
        &path,
        write(Some(FileEncryption::new(footer_key())))
            .await?
            .as_slice(),
    )?;

    let file = SESSION
        .open_options()
        .with_decryption(decryption())
        .include_metadata()
        .open_path(&path)
        .await?;
    assert_eq!(
        file.metadata_segment("meta").map(ByteBuffer::as_slice),
        Some(SECRET.as_bytes())
    );
    assert_reads_all(&file).await
}

#[rstest]
#[case::aes_128(16)]
#[case::aes_192(24)]
#[case::aes_256(32)]
#[tokio::test]
async fn key_lengths_roundtrip(#[case] key_len: usize) -> VortexResult<()> {
    let key = EncryptionKey::generate(key_len)?;
    let bytes = write(Some(FileEncryption::new(KeyConfig::new(
        key.clone(),
        b"key".as_slice(),
    ))))
    .await?;
    assert!(!contains(&bytes, SECRET.as_bytes()));

    let file = open(bytes, Some(FileDecryption::new(Arc::new(key))))?;
    assert!(
        file.footer()
            .encryption_specs()
            .iter()
            .all(|spec| spec.algorithm() == EncryptionAlgorithm::AesGcm)
    );
    assert_reads_all(&file).await
}

#[tokio::test]
async fn none_algorithm_fails() -> VortexResult<()> {
    let result = write(Some(
        FileEncryption::new(footer_key()).with_algorithm(EncryptionAlgorithm::None),
    ))
    .await;
    expect_err(result, "cannot be used to encrypt");
    Ok(())
}

#[tokio::test]
async fn requires_decryption() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    expect_err(open(bytes.clone(), None), "no FileDecryption");
    expect_err(
        SESSION.open_options().open_read(bytes).await,
        "no FileDecryption",
    );
    Ok(())
}

#[tokio::test]
async fn rejects_wrong_key() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let wrong = FileDecryption::new(Arc::new(EncryptionKey::from([0; 32])));
    expect_err(
        open(bytes.clone(), Some(wrong.clone())),
        "Failed to decrypt",
    );
    expect_err(
        SESSION
            .open_options()
            .with_decryption(wrong)
            .open_read(bytes)
            .await,
        "Failed to decrypt",
    );
    Ok(())
}

#[tokio::test]
async fn rejects_tampered_data_segment() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let segment = open(bytes.clone(), Some(decryption()))?
        .footer()
        .segment_map()[0];

    let mut tampered = ByteBufferMut::copy_from(&bytes);
    tampered[usize::try_from(segment.offset)?] ^= 1;
    let file = open(tampered.freeze(), Some(decryption()))?;
    expect_err(read_all(&file).await, "Failed to decrypt");
    Ok(())
}

#[tokio::test]
async fn plaintext_files_are_rejected_unless_allowed() -> VortexResult<()> {
    let bytes = write(None).await?;
    expect_err(open(bytes.clone(), Some(decryption())), "not encrypted");

    let file = open(bytes, Some(decryption().with_plaintext_files_allowed()))?;
    assert_reads_all(&file).await
}

/// The standalone footer of a plaintext file is rejected like the file itself, so that it cannot
/// replace an encrypted one.
#[tokio::test]
async fn standalone_plaintext_footer_is_rejected_unless_allowed() -> VortexResult<()> {
    let footer_bytes = open(write(None).await?, None)?
        .footer()
        .clone()
        .into_serializer(&SESSION)
        .serialize()?
        .iter()
        .flat_map(|buffer| buffer.as_slice().iter().copied())
        .collect::<Vec<u8>>();
    expect_err(
        deserialize_footer(&footer_bytes, decryption()).await,
        "not encrypted",
    );
    deserialize_footer(&footer_bytes, decryption().with_plaintext_files_allowed()).await?;
    Ok(())
}

#[tokio::test]
async fn standalone_footer() -> VortexResult<()> {
    let encryption = FileEncryption::new(footer_key());
    let bytes = write(Some(encryption.clone())).await?;
    let footer = open(bytes.clone(), Some(decryption()))?.footer().clone();

    expect_err(
        footer.clone().into_serializer(&SESSION).serialize(),
        "with_encryption",
    );

    // A standalone footer, encrypted under the same key, opens the file without reading its
    // footer.
    let footer_bytes = footer
        .into_serializer(&SESSION)
        .with_encryption(&encryption)?
        .serialize()?
        .iter()
        .flat_map(|buffer| buffer.as_slice().iter().copied())
        .collect::<Vec<u8>>();
    let footer = deserialize_footer(&footer_bytes, decryption()).await?;

    assert_eq!(footer.dtype(), array()?.dtype());
    assert_eq!(footer.row_count(), array()?.len() as u64);
    assert_eq!(footer.layout().encoding_id().as_str(), ENCRYPTED_LAYOUT_ID);
    assert!(footer.statistics().is_some());
    assert_eq!(
        footer
            .metadata_segments()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["meta"]
    );
    let wrong = FileDecryption::new(Arc::new(EncryptionKey::from([0; 32])));
    expect_err(
        deserialize_footer(&footer_bytes, wrong).await,
        "Failed to decrypt",
    );

    // Keep the data segments intact but make the embedded footer unusable.
    let eof = bytes.len() - EOF_SIZE;
    let ps_len = usize::from(u16::from_le_bytes([bytes[eof + 2], bytes[eof + 3]]));
    let postscript = Postscript::read_flatbuffer_bytes(&bytes[eof - ps_len..eof])?;
    let mut damaged = ByteBufferMut::copy_from(&bytes);
    damaged[usize::try_from(postscript.footer.offset)?] ^= 1;
    let bytes = damaged.freeze();
    expect_err(open(bytes.clone(), Some(decryption())), "Failed to decrypt");
    let file = SESSION
        .open_options()
        .with_decryption(decryption())
        .with_footer(footer)
        .include_metadata()
        .open_buffer(bytes)?;
    assert_eq!(
        file.metadata_segment("meta").map(ByteBuffer::as_slice),
        Some(SECRET.as_bytes())
    );
    assert_reads_all(&file).await
}

/// A standalone footer keeps the statistics of a column-keyed field under that key.
#[tokio::test]
async fn standalone_footer_with_field_key() -> VortexResult<()> {
    let encryption = with_column_key(FileEncryption::new(footer_key()));
    let bytes = write(Some(encryption.clone())).await?;
    let footer = open(bytes, Some(decryption()))?.footer().clone();

    let footer_bytes = footer
        .into_serializer(&SESSION)
        .with_encryption(&encryption)?
        .serialize()?
        .iter()
        .flat_map(|buffer| buffer.as_slice().iter().copied())
        .collect::<Vec<u8>>();
    for (with_column_key, expect_secret_stats) in [(true, true), (false, false)] {
        let footer =
            deserialize_footer(&footer_bytes, FileDecryption::new(keys(with_column_key))).await?;
        assert_eq!(footer.statistics_encryption().as_ref(), [(0, 1)]);
        let stats = footer.statistics().vortex_expect("file statistics");
        assert_eq!(!stats.aggregates()[0].is_empty(), expect_secret_stats);
        assert!(!stats.aggregates()[2].is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn field_key() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    for value in [SECRET, SECRET_COLUMN, VISIBLE] {
        assert!(!contains(&bytes, value.as_bytes()), "{value}");
    }

    let file = open(bytes, Some(decryption()))?;
    let footer = file.footer();
    let key_metadata: Vec<&[u8]> = footer
        .encryption_specs()
        .iter()
        .map(|spec| spec.key_metadata())
        .collect();
    assert_eq!(key_metadata, [FOOTER_KEY_METADATA, COLUMN_KEY_METADATA]);

    // The footer key encrypts the data at the root, and the column key the secret column, which
    // is the first field of the struct under the root.
    let root = footer
        .layout()
        .as_opt::<Encrypted>()
        .vortex_expect("encrypted root");
    assert_eq!(root.spec, 0);
    let table = root.slot(0)?.vortex_expect("root data");
    let secret_field = table.slot(1)?.vortex_expect("secret column");
    assert_eq!(
        secret_field
            .as_opt::<Encrypted>()
            .vortex_expect("encrypted secret column")
            .spec,
        1
    );
    let visible_field = table.slot(2)?.vortex_expect("visible column");
    assert!(visible_field.as_opt::<Encrypted>().is_none());

    // The secret column's statistics are encrypted with its key, in a segment of their own.
    assert_eq!(footer.statistics_encryption().as_ref(), [(0, 1)]);

    // A virtual schema clears the old statistics and their field assignments, but
    // the segment keys are still needed to read the underlying layouts.
    let replaced = footer.with_root_layout(Arc::clone(footer.layout()));
    assert_eq!(replaced.encryption_specs(), footer.encryption_specs());
    assert!(replaced.statistics().is_none());
    assert!(replaced.statistics_encryption().is_empty());
    let stats = footer.statistics().vortex_expect("file statistics");
    assert!(stats.aggregates().iter().all(|stats| !stats.is_empty()));

    assert_reads_all(&file).await
}

#[tokio::test]
async fn column_key_unavailable() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let file = open(bytes, Some(FileDecryption::new(keys(false))))?;

    // Without the column key, the secret column's statistics are unavailable too.
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates()[0].is_empty());
    assert!(!stats.aggregates()[2].is_empty());

    // Columns encrypted with the footer key remain readable.
    let expected = StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3, 4].into_array())])?;
    assert_arrays_eq!(
        read_field(&file, "numbers").await?,
        expected,
        &mut SESSION.create_execution_ctx()
    );
    expect_err(read_field(&file, SECRET_COLUMN).await, "access denied");
    Ok(())
}

/// Statistics are merged by field path, so a field key keeps a field's statistics whether the
/// file holds nested statistics, where the field's entry sits after its predecessors' nested
/// entries, or only the legacy top-level ones.
#[rstest]
#[case::legacy(false)]
#[case::nested(true)]
#[tokio::test]
async fn field_key_statistics_by_path(#[case] nested: bool) -> VortexResult<()> {
    let inner = StructArray::from_fields(&[
        ("x", buffer![1i32, 2].into_array()),
        ("y", buffer![3i32, 4].into_array()),
    ])?
    .into_array();
    let array = StructArray::from_fields(&[("b", inner), ("c", buffer![5i32, 6].into_array())])?
        .into_array();
    let mut options = SESSION.write_options().with_encryption(
        FileEncryption::new(footer_key()).with_field_key(FieldPath::from_name("c"), column_key()),
    );
    if nested {
        options = options.include_nested_statistics();
    }
    let mut buf = ByteBufferMut::empty();
    options.write(&mut buf, array.to_array_stream()).await?;
    let bytes = buf.freeze();

    let c = FieldPath::from_name("c");
    let x = FieldPath::from_name("b").push(Field::Name("x".into()));
    for (with_column_key, expect_c_stats) in [(true, true), (false, false)] {
        let file = open(
            bytes.clone(),
            Some(FileDecryption::new(keys(with_column_key))),
        )?;
        assert_eq!(file.footer().statistics_encryption().as_ref(), [(1, 1)]);
        let stats = file.footer().statistics().vortex_expect("file statistics");
        let (c_stats, _) = stats.get_by_path(&c).vortex_expect("statistics of c");
        assert_eq!(!c_stats.is_empty(), expect_c_stats);
        assert_eq!(
            stats
                .get_by_path(&x)
                .is_some_and(|(stats, _)| !stats.is_empty()),
            nested
        );
    }
    Ok(())
}

/// Fields without their own key are stored in plaintext, while the footer stays encrypted.
#[tokio::test]
async fn plaintext_fields() -> VortexResult<()> {
    let encryption = with_column_key(FileEncryption::new(footer_key()).with_plaintext_fields());
    let bytes = write(Some(encryption)).await?;
    assert!(contains(&bytes, VISIBLE.as_bytes()));
    assert!(!contains(&bytes, SECRET.as_bytes()));
    assert!(!contains(&bytes, SECRET_COLUMN.as_bytes()));

    // Without a vortex.encrypted layout at the root, only the secret column is encrypted. Slot 0
    // holds the struct validity, followed by the fields.
    let file = open(bytes, Some(decryption()))?;
    let table = file.footer().layout();
    assert!(table.as_opt::<Encrypted>().is_none());
    let secret_field = table.slot(1)?.vortex_expect("secret column");
    assert_eq!(
        secret_field
            .as_opt::<Encrypted>()
            .vortex_expect("encrypted secret column")
            .spec,
        1
    );
    assert_reads_all(&file).await
}

/// With a plaintext footer, readers without keys can read the plaintext fields, and readers with
/// the footer key verify its signature.
#[tokio::test]
async fn plaintext_footer() -> VortexResult<()> {
    let encryption = with_column_key(
        FileEncryption::new(footer_key())
            .with_plaintext_footer()
            .with_plaintext_fields(),
    );
    let bytes = write(Some(encryption)).await?;
    // The schema is visible, but not the data or user metadata of the encrypted column.
    assert!(contains(&bytes, SECRET_COLUMN.as_bytes()));
    assert!(contains(&bytes, VISIBLE.as_bytes()));
    assert!(!contains(&bytes, SECRET.as_bytes()));

    // A reader without encryption support reads the plaintext fields.
    let file = SESSION.open_options().open_buffer(bytes.clone())?;
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates()[0].is_empty());
    assert!(!stats.aggregates()[2].is_empty());
    let expected = StructArray::from_fields(&[("numbers", buffer![1u32, 2, 3, 4].into_array())])?;
    assert_arrays_eq!(
        read_field(&file, "numbers").await?,
        expected,
        &mut SESSION.create_execution_ctx()
    );
    expect_err(read_field(&file, SECRET_COLUMN).await, "no FileDecryption");

    let file = open(bytes, Some(decryption()))?;
    assert_eq!(
        file.metadata_segment("meta").map(ByteBuffer::as_slice),
        Some(SECRET.as_bytes())
    );
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates().iter().all(|stats| !stats.is_empty()));
    assert_reads_all(&file).await
}

/// With a plaintext footer and every field encrypted with the footer key, the file statistics
/// are encrypted with the footer key.
#[tokio::test]
async fn plaintext_footer_with_encrypted_fields() -> VortexResult<()> {
    let bytes = write(Some(
        FileEncryption::new(footer_key()).with_plaintext_footer(),
    ))
    .await?;
    assert!(contains(&bytes, SECRET_COLUMN.as_bytes()));
    assert!(!contains(&bytes, VISIBLE.as_bytes()));

    let file = SESSION.open_options().open_buffer(bytes.clone())?;
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates().iter().all(|stats| stats.is_empty()));
    assert_eq!(
        file.footer().statistics_encryption().as_ref(),
        [(0, 0), (1, 0), (2, 0)]
    );
    expect_err(read_field(&file, "numbers").await, "no FileDecryption");

    let file = open(bytes, Some(decryption()))?;
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates().iter().all(|stats| !stats.is_empty()));
    assert_reads_all(&file).await
}

/// A custom strategy that keeps the writer context gets the same field encryption and
/// statistics protection as the default strategy.
#[tokio::test]
async fn custom_strategy_field_key() -> VortexResult<()> {
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(WriteStrategyBuilder::from_session(&SESSION).build())
        .with_encryption(with_column_key(FileEncryption::new(footer_key())))
        .write(&mut buf, array()?.to_array_stream())
        .await?;
    let bytes = buf.freeze();
    assert!(!contains(&bytes, SECRET.as_bytes()));

    let file = open(bytes.clone(), Some(FileDecryption::new(keys(false))))?;
    assert_eq!(file.footer().statistics_encryption().as_ref(), [(0, 1)]);
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates()[0].is_empty());
    assert!(!stats.aggregates()[1].is_empty());
    expect_err(read_field(&file, SECRET_COLUMN).await, "access denied");

    let file = open(bytes, Some(decryption()))?;
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates().iter().all(|stats| !stats.is_empty()));
    assert_reads_all(&file).await
}

/// A strategy that writes the table once per chunk has a `vortex.encrypted` layout per chunk for
/// each field with its own key.
#[tokio::test]
async fn field_key_in_every_chunk() -> VortexResult<()> {
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy = ChunkedLayoutStrategy::new(TableStrategy::new(Arc::clone(&flat), flat));
    let chunks = ChunkedArray::try_new(vec![array()?, array()?], array()?.dtype().clone())?;

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_strategy(Arc::new(strategy))
        .with_encryption(with_column_key(FileEncryption::new(footer_key())))
        .write(&mut buf, chunks.into_array().to_array_stream())
        .await?;
    let bytes = buf.freeze();
    assert!(!contains(&bytes, SECRET.as_bytes()));

    let file = open(bytes, Some(FileDecryption::new(keys(false))))?;
    read_field(&file, "numbers").await?;
    expect_err(read_field(&file, SECRET_COLUMN).await, "access denied");
    Ok(())
}

/// A strategy that does not write the fields through a struct writer cannot encrypt them with
/// their own key, so the write fails instead of using the footer key for them.
#[tokio::test]
async fn field_key_requires_struct_writer() -> VortexResult<()> {
    let result = SESSION
        .write_options()
        .with_strategy(Arc::new(FlatLayoutStrategy::default()))
        .with_encryption(with_column_key(FileEncryption::new(footer_key())))
        .write(ByteBufferMut::empty(), array()?.to_array_stream())
        .await;
    expect_err(result, "did not write every field with its own key");
    Ok(())
}

/// Field keys must name struct fields of the file.
#[rstest]
#[case::missing(FieldPath::from_name("missing"), "is not a field of the file")]
#[case::through_primitive(
    FieldPath::from_name("numbers").push(Field::Name("x".into())),
    "must be a path of struct fields"
)]
#[tokio::test]
async fn rejects_field_keys_outside_the_schema(
    #[case] field: FieldPath,
    #[case] expected: &str,
) -> VortexResult<()> {
    let encryption = FileEncryption::new(footer_key()).with_field_key(field, column_key());
    expect_err(write(Some(encryption)).await, expected);
    Ok(())
}

#[tokio::test]
async fn plaintext_footer_signature() -> VortexResult<()> {
    let bytes = write(Some(
        FileEncryption::new(footer_key())
            .with_plaintext_footer()
            .with_plaintext_fields(),
    ))
    .await?;

    // A wrong footer key fails verification.
    let wrong_keys: Arc<dyn KeyRetriever> = Arc::new(EncryptionKey::from([0; 32]));
    let wrong = FileDecryption::new(wrong_keys);
    expect_err(
        open(bytes.clone(), Some(wrong.clone())),
        "verify the signature",
    );
    expect_err(
        SESSION
            .open_options()
            .with_decryption(wrong)
            .open_read(bytes.clone())
            .await,
        "verify the signature",
    );

    // A modified schema fails verification.
    let offset = bytes
        .windows(SECRET_COLUMN.len())
        .position(|window| window == SECRET_COLUMN.as_bytes())
        .vortex_expect("plaintext schema");
    let mut tampered = ByteBufferMut::copy_from(&bytes);
    tampered[offset] ^= 1;
    expect_err(
        open(tampered.freeze(), Some(decryption())),
        "verify the signature",
    );
    Ok(())
}

#[tokio::test]
async fn aad_prefix() -> VortexResult<()> {
    let encryption = with_column_key(FileEncryption::new(footer_key()).with_aad_prefix(AAD));
    let bytes = write(Some(encryption)).await?;
    assert!(!contains(&bytes, AAD));

    let file = open(bytes.clone(), Some(decryption().with_aad_prefix(AAD)))?;
    assert!(
        file.footer()
            .encryption_specs()
            .iter()
            .all(|spec| spec.requires_aad_prefix())
    );
    assert_reads_all(&file).await?;

    expect_err(
        open(bytes.clone(), Some(decryption())),
        "requires an AAD prefix",
    );
    expect_err(
        open(
            bytes,
            Some(decryption().with_aad_prefix(b"s3://bucket/table/other.vortex".as_slice())),
        ),
        "Failed to decrypt",
    );
    Ok(())
}

#[tokio::test]
async fn aad_prefix_for_file_without_one_fails() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    expect_err(
        open(bytes, Some(decryption().with_aad_prefix(AAD))),
        "not bound to one",
    );
    Ok(())
}

/// A KMS with versioned master keys, counting its calls. Wrapped keys are the master key version
/// followed by the AES-GCM encrypted key.
#[derive(Default)]
struct TestKms {
    master_keys: Mutex<HashMap<String, Vec<Option<EncryptionKey>>>>,
    wraps: AtomicUsize,
    unwraps: AtomicUsize,
}

impl TestKms {
    fn new(master_key_ids: &[&str]) -> Self {
        let kms = Self::default();
        for id in master_key_ids {
            kms.rotate(id);
        }
        kms
    }

    /// Add a new version of the master key.
    fn rotate(&self, master_key_id: &str) {
        self.master_keys
            .lock()
            .entry(master_key_id.to_string())
            .or_default()
            .push(Some(
                EncryptionKey::generate(32).vortex_expect("random key"),
            ));
    }

    /// Destroy every version of the master key but the current one.
    fn retire_old_versions(&self, master_key_id: &str) {
        let mut master_keys = self.master_keys.lock();
        let versions = master_keys
            .get_mut(master_key_id)
            .vortex_expect("master key");
        let current = versions.len() - 1;
        versions[..current].fill(None);
    }
}

#[async_trait::async_trait]
impl KmsClient for TestKms {
    async fn wrap_key(&self, key: &[u8], master_key_id: &str) -> VortexResult<Vec<u8>> {
        self.wraps.fetch_add(1, Ordering::Relaxed);
        let master_keys = self.master_keys.lock();
        let versions = master_keys
            .get(master_key_id)
            .ok_or_else(|| vortex_err!("unknown master key {master_key_id}"))?;
        let version = versions.len() - 1;
        let master = versions[version].as_ref().vortex_expect("current version");
        let mut wrapped = key.to_vec();
        let nonce_tag = Aead::new(master)?.seal(master_key_id.as_bytes(), &mut wrapped)?;
        wrapped.extend_from_slice(&nonce_tag);
        wrapped.insert(0, u8::try_from(version)?);
        Ok(wrapped)
    }

    async fn unwrap_key(&self, wrapped_key: &[u8], master_key_id: &str) -> VortexResult<Vec<u8>> {
        self.unwraps.fetch_add(1, Ordering::Relaxed);
        let master_keys = self.master_keys.lock();
        let (version, wrapped) = wrapped_key
            .split_first()
            .ok_or_else(|| vortex_err!("empty wrapped key"))?;
        let master = master_keys
            .get(master_key_id)
            .and_then(|versions| versions.get(usize::from(*version)))
            .and_then(Option::as_ref)
            .ok_or_else(|| vortex_err!("master key {master_key_id} v{version} unavailable"))?;
        let len = wrapped
            .len()
            .checked_sub(NONCE_TAG_LEN)
            .ok_or_else(|| vortex_err!("wrapped key too short"))?;
        let mut key = wrapped[..len].to_vec();
        Aead::new(master)?
            .open(master_key_id.as_bytes(), &mut key, &wrapped[len..])
            .map_err(|()| vortex_err!("failed to unwrap key"))?;
        Ok(key)
    }
}

async fn write_envelope(envelope: &EnvelopeEncryption) -> VortexResult<ByteBuffer> {
    let encryption = FileEncryption::new(envelope.key_config("footer-master").await?)
        .with_field_key(
            FieldPath::from_name(SECRET_COLUMN),
            envelope.key_config("pii-master").await?,
        );
    write(Some(encryption)).await
}

#[tokio::test]
async fn envelope_double_wrapping() -> VortexResult<()> {
    let kms = Arc::new(TestKms::new(&["footer-master", "pii-master"]));
    let writer = EnvelopeEncryption::new(Arc::clone(&kms) as _);
    let first = write_envelope(&writer).await?;
    let second = write_envelope(&writer).await?;
    // One key encryption key is wrapped per master key, however many files are written.
    assert_eq!(kms.wraps.load(Ordering::Relaxed), 2);

    let reader = Arc::new(EnvelopeEncryption::new(Arc::clone(&kms) as _));
    for bytes in [first, second] {
        let file = open(bytes, Some(FileDecryption::new(Arc::clone(&reader) as _)))?;
        assert_reads_all(&file).await?;
    }
    // Key encryption keys are cached by id when reading.
    assert_eq!(kms.unwraps.load(Ordering::Relaxed), 2);
    Ok(())
}

#[tokio::test]
async fn envelope_single_wrapping() -> VortexResult<()> {
    let kms = Arc::new(TestKms::new(&["footer-master", "pii-master"]));
    let envelope = Arc::new(
        EnvelopeEncryption::new(Arc::clone(&kms) as _)
            .with_single_wrapping()
            .with_data_key_length(32)?,
    );
    assert_eq!(
        envelope
            .key_config("footer-master")
            .await?
            .key()
            .as_bytes()
            .len(),
        32
    );
    let bytes = write_envelope(&envelope).await?;
    assert_eq!(kms.wraps.load(Ordering::Relaxed), 3);

    let file = open(bytes, Some(FileDecryption::new(envelope)))?;
    assert_reads_all(&file).await
}

#[tokio::test]
async fn envelope_master_key_rotation() -> VortexResult<()> {
    let kms = Arc::new(TestKms::new(&["footer-master", "pii-master"]));
    let store = Arc::new(InMemoryKeyMaterialStore::default());
    let envelope = Arc::new(
        EnvelopeEncryption::new(Arc::clone(&kms) as _)
            .with_external_key_material(Arc::clone(&store) as _),
    );
    let bytes = write_envelope(&envelope).await?;
    assert_eq!(store.ids().await?.len(), 2);

    // After rotating the master keys and retiring their old versions, a reader without cached
    // keys can still read the file.
    for id in ["footer-master", "pii-master"] {
        kms.rotate(id);
    }
    let report = envelope.rotate_master_keys().await?;
    assert_eq!(report.rewrapped, 2);
    assert!(report.failed.is_empty());
    for id in ["footer-master", "pii-master"] {
        kms.retire_old_versions(id);
    }
    let reader = EnvelopeEncryption::new(Arc::clone(&kms) as _)
        .with_external_key_material(Arc::clone(&store) as _);
    let file = open(bytes.clone(), Some(FileDecryption::new(Arc::new(reader))))?;
    assert_reads_all(&file).await?;

    // The file only references the key material, so a reader needs the store.
    let without_store = EnvelopeEncryption::new(Arc::clone(&kms) as _);
    expect_err(
        open(bytes, Some(FileDecryption::new(Arc::new(without_store)))),
        "no key material store",
    );
    Ok(())
}

#[tokio::test]
async fn envelope_rotation_requires_external_key_material() {
    let envelope = EnvelopeEncryption::new(Arc::new(TestKms::new(&["master"])));
    expect_err(envelope.rotate_master_keys().await, "external key material");
}

/// Expired KEKs are replaced, so that new files pick up master key rotations.
#[tokio::test]
async fn envelope_kek_lifetime() -> VortexResult<()> {
    let kms = Arc::new(TestKms::new(&["master"]));
    let envelope = EnvelopeEncryption::new(Arc::clone(&kms) as _).with_kek_lifetime(Duration::ZERO);
    envelope.key_config("master").await?;
    envelope.key_config("master").await?;
    assert_eq!(kms.wraps.load(Ordering::Relaxed), 2);
    Ok(())
}

/// Key material that fails to rewrap is reported, and the rest is still rewrapped.
#[tokio::test]
async fn envelope_rotation_reports_failures() -> VortexResult<()> {
    let kms = Arc::new(TestKms::new(&["master"]));
    let store = Arc::new(InMemoryKeyMaterialStore::default());
    let envelope = EnvelopeEncryption::new(Arc::clone(&kms) as _)
        .with_external_key_material(Arc::clone(&store) as _);
    envelope.key_config("master").await?;
    store.put("corrupt", b"not key material").await?;

    let report = envelope.rotate_master_keys().await?;
    assert_eq!(report.rewrapped, 1);
    assert_eq!(report.failed.len(), 1);
    assert_eq!(report.failed[0].0, "corrupt");
    Ok(())
}

#[test]
fn envelope_rejects_invalid_data_key_length() {
    let envelope = EnvelopeEncryption::new(Arc::new(TestKms::new(&["master"])));
    expect_err(envelope.with_data_key_length(7), "16, 24, or 32 bytes");
}

/// Rewrite the postscript of `bytes` with `edit`, as an attacker without keys could, since the
/// postscript is not authenticated.
fn edit_postscript(
    bytes: &ByteBuffer,
    edit: impl FnOnce(&mut Postscript),
) -> VortexResult<ByteBuffer> {
    let eof = bytes.len() - EOF_SIZE;
    let ps_len = usize::from(u16::from_le_bytes([bytes[eof + 2], bytes[eof + 3]]));
    let mut postscript = Postscript::read_flatbuffer_bytes(&bytes[eof - ps_len..eof])?;
    edit(&mut postscript);
    let edited = postscript.write_flatbuffer_bytes()?;
    let mut out = ByteBufferMut::copy_from(&bytes[..eof - ps_len]);
    out.extend_from_slice(&edited);
    out.extend_from_slice(&bytes[eof..eof + 2]);
    out.extend_from_slice(&u16::try_from(edited.len())?.to_le_bytes());
    out.extend_from_slice(&bytes[eof + 4..]);
    Ok(out.freeze())
}

/// Stripping the signatures of a plaintext footer would let an attacker modify the footer, so a
/// reader configured for decryption rejects it.
#[tokio::test]
async fn rejects_stripped_footer_signatures() -> VortexResult<()> {
    let bytes = write(Some(
        FileEncryption::new(footer_key())
            .with_plaintext_footer()
            .with_plaintext_fields(),
    ))
    .await?;
    let stripped = edit_postscript(&bytes, |postscript| {
        for segment in [&mut postscript.layout, &mut postscript.footer]
            .into_iter()
            .chain(postscript.dtype.as_mut())
            .chain(postscript.statistics.as_mut())
        {
            segment.encryption = EncryptionSpec::plaintext();
            segment.signature = None;
        }
    })?;
    expect_err(
        open(stripped.clone(), Some(decryption())),
        "not protected by its footer key",
    );
    // A reader without keys cannot tell, as for any plaintext footer it cannot verify.
    SESSION.open_options().open_buffer(stripped)?;
    Ok(())
}

/// Replacing the encrypted footer segments with their plaintext would let an attacker who once
/// held the footer key forge them, so a reader configured for decryption rejects it.
#[tokio::test]
async fn rejects_decrypted_footer_segments() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let eof = bytes.len() - EOF_SIZE;
    let ps_len = usize::from(u16::from_le_bytes([bytes[eof + 2], bytes[eof + 3]]));
    let postscript = Postscript::read_flatbuffer_bytes(&bytes[eof - ps_len..eof])?;
    let cipher = FileEncryption::new(footer_key())
        .cipher_for_spec(&footer_key(), &postscript.footer.encryption)?;

    let binding = postscript.binding();
    let mut decrypted = ByteBufferMut::copy_from(&bytes);
    let mut decrypt = |segment: &PostscriptSegment, role| -> VortexResult<()> {
        let start = usize::try_from(segment.offset)?;
        let end = start + segment.length as usize;
        let plaintext = cipher.decrypt(
            role,
            ByteBuffer::copy_from(&bytes[start..end]),
            segment.alignment,
        )?;
        decrypted[start..start + plaintext.len()].copy_from_slice(&plaintext);
        Ok(())
    };
    decrypt(&postscript.layout, SegmentRole::Layout)?;
    decrypt(&postscript.footer, SegmentRole::Footer(&binding))?;
    if let Some(dtype) = &postscript.dtype {
        decrypt(dtype, SegmentRole::DType)?;
    }
    if let Some(statistics) = &postscript.statistics {
        decrypt(statistics, SegmentRole::Statistics)?;
    }

    let decrypted = edit_postscript(&decrypted.freeze(), |postscript| {
        for segment in [&mut postscript.layout, &mut postscript.footer]
            .into_iter()
            .chain(postscript.dtype.as_mut())
            .chain(postscript.statistics.as_mut())
        {
            segment.encryption = EncryptionSpec::plaintext();
            segment.length -= u32::try_from(NONCE_TAG_LEN).vortex_expect("small");
        }
    })?;
    expect_err(
        open(decrypted.clone(), Some(decryption())),
        "not protected by its footer key",
    );
    // A reader without keys reads the plaintext footer.
    SESSION.open_options().open_buffer(decrypted)?;
    Ok(())
}

#[tokio::test]
async fn metadata_segments_are_bound_to_their_keys() -> VortexResult<()> {
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_metadata_segment("a", ByteBuffer::copy_from(b"first"))
        .with_metadata_segment("b", ByteBuffer::copy_from(b"other"))
        .with_encryption(FileEncryption::new(footer_key()))
        .write(&mut buf, array()?.to_array_stream())
        .await?;
    let bytes = buf.freeze();
    let swapped = edit_postscript(&bytes, |postscript| {
        let (left, right) = postscript.metadata.split_at_mut(1);
        std::mem::swap(&mut left[0].segment, &mut right[0].segment);
    })?;
    expect_err(
        open(swapped, Some(decryption())),
        "Failed to decrypt Metadata",
    );
    Ok(())
}

/// Stripping the encryption of a metadata segment would let an attacker forge its value.
#[tokio::test]
async fn rejects_stripped_metadata_encryption() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let stripped = edit_postscript(&bytes, |postscript| {
        postscript.metadata[0].segment.encryption = EncryptionSpec::plaintext();
    })?;
    expect_err(open(stripped, Some(decryption())), "is not encrypted");
    Ok(())
}

/// A forged plaintext file that lists plaintext encryption specs must not bypass required
/// decryption.
#[tokio::test]
async fn rejects_plaintext_footer_with_empty_encryption_specs() -> VortexResult<()> {
    let bytes = write(None).await?;
    let mut postscript = read_postscript(&bytes)?;
    let footer_start = usize::try_from(postscript.footer.offset)?;
    let footer_end = footer_start + postscript.footer.length as usize;
    let orig = flatbuffers::root::<fb::Footer>(&bytes[footer_start..footer_end])?;

    let mut fbb = FlatBufferBuilder::new();
    let segment_specs = orig.segment_specs().map(|specs| {
        let copied: Vec<_> = specs.iter().copied().collect();
        fbb.create_vector(&copied)
    });
    let array_specs = orig.array_specs().map(|specs| {
        let copied: Vec<_> = specs
            .iter()
            .map(|spec| {
                let id = Some(fbb.create_string(spec.id()));
                fb::ArraySpec::create(&mut fbb, &fb::ArraySpecArgs { id })
            })
            .collect();
        fbb.create_vector(&copied)
    });
    let layout_specs = orig.layout_specs().map(|specs| {
        let copied: Vec<_> = specs
            .iter()
            .map(|spec| {
                let id = Some(fbb.create_string(spec.id()));
                fb::LayoutSpec::create(&mut fbb, &fb::LayoutSpecArgs { id })
            })
            .collect();
        fbb.create_vector(&copied)
    });
    let encryption_specs = {
        let specs = [EncryptionSpec::plaintext(), EncryptionSpec::plaintext()]
            .iter()
            .map(|spec| spec.write_flatbuffer(&mut fbb))
            .collect::<Vec<_>>();
        fbb.create_vector(&specs)
    };
    let root = fb::Footer::create(
        &mut fbb,
        &fb::FooterArgs {
            segment_specs,
            array_specs,
            layout_specs,
            compression_specs: None,
            encryption_specs: Some(encryption_specs),
        },
    );
    fbb.finish_minimal(root);
    let forged_footer = fbb.finished_data();

    let eof = bytes.len() - EOF_SIZE;
    let ps_len = usize::from(u16::from_le_bytes([bytes[eof + 2], bytes[eof + 3]]));
    let mut forged = ByteBufferMut::copy_from(&bytes[..eof - ps_len]);
    let forged_offset = u64::try_from(forged.len())?;
    forged.extend_from_slice(forged_footer);
    postscript.metadata.clear();
    postscript.footer.offset = forged_offset;
    postscript.footer.length = u32::try_from(forged_footer.len())?;
    postscript.footer.alignment = Alignment::none();
    let ps_bytes = postscript.write_flatbuffer_bytes()?;
    forged.extend_from_slice(&ps_bytes);
    forged.extend_from_slice(&bytes[eof..eof + 2]);
    forged.extend_from_slice(&u16::try_from(ps_bytes.len())?.to_le_bytes());
    forged.extend_from_slice(&bytes[eof + 4..]);

    expect_err(
        SESSION
            .open_options()
            .with_decryption(decryption())
            .open_buffer(forged.freeze()),
        "must encrypt",
    );
    Ok(())
}

fn read_postscript(bytes: &[u8]) -> VortexResult<Postscript> {
    let eof = bytes.len() - EOF_SIZE;
    let ps_len = usize::from(u16::from_le_bytes([bytes[eof + 2], bytes[eof + 3]]));
    Postscript::read_flatbuffer_bytes(&bytes[eof - ps_len..eof])
}

/// The footer authenticates the postscript entries it does not list, so dropping them fails.
#[rstest]
#[case::metadata(|postscript: &mut Postscript| postscript.metadata.clear())]
#[case::statistics(|postscript: &mut Postscript| postscript.statistics = None)]
#[tokio::test]
async fn rejects_dropped_postscript_entries(#[case] edit: fn(&mut Postscript)) -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let edited = edit_postscript(&bytes, edit)?;
    expect_err(open(edited, Some(decryption())), "Failed to decrypt Footer");
    Ok(())
}

/// Statistics that fail to decrypt were tampered with, which fails the open.
#[tokio::test]
async fn rejects_tampered_statistics() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let statistics = read_postscript(&bytes)?
        .statistics
        .vortex_expect("statistics segment");
    let mut tampered = ByteBufferMut::copy_from(&bytes);
    tampered[usize::try_from(statistics.offset)?] ^= 1;
    expect_err(
        open(tampered.freeze(), Some(decryption())),
        "Failed to decrypt Statistics",
    );
    Ok(())
}

/// The standalone footer of a plaintext file can be encrypted, unless the file has plaintext
/// metadata segments, which an encrypted footer cannot reference.
#[tokio::test]
async fn encrypted_standalone_footer_of_plaintext_file() -> VortexResult<()> {
    let encryption = FileEncryption::new(footer_key());
    let with_metadata = open(write(None).await?, None)?.footer().clone();
    expect_err(
        with_metadata
            .into_serializer(&SESSION)
            .with_encryption(&encryption),
        "plaintext metadata segments",
    );

    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut buf, array()?.to_array_stream())
        .await?;
    let bytes = buf.freeze();
    let footer = open(bytes.clone(), None)?.footer().clone();
    let footer_bytes = footer
        .into_serializer(&SESSION)
        .with_encryption(&encryption)?
        .serialize()?
        .iter()
        .flat_map(|buffer| buffer.as_slice().iter().copied())
        .collect::<Vec<u8>>();
    assert!(!contains(&footer_bytes, SECRET_COLUMN.as_bytes()));

    let footer = deserialize_footer(&footer_bytes, decryption()).await?;
    let file = SESSION
        .open_options()
        .with_decryption(decryption())
        .with_footer(footer)
        .open_buffer(bytes)?;
    assert_reads_all(&file).await
}

/// Swapping the fields of encrypted statistics would attribute one field's statistics to
/// another, and prune wrongly.
#[tokio::test]
async fn rejects_swapped_statistics_fields() -> VortexResult<()> {
    let encryption = FileEncryption::new(footer_key())
        .with_field_key(FieldPath::from_name(SECRET_COLUMN), column_key())
        .with_field_key(FieldPath::from_name("visible"), column_key());
    let bytes = write(Some(encryption)).await?;
    assert_eq!(
        open(bytes.clone(), Some(decryption()))?
            .footer()
            .statistics_encryption()
            .as_ref(),
        [(0, 1), (1, 1)]
    );
    let swapped = edit_postscript(&bytes, |postscript| {
        postscript.encrypted_statistics[0].fields.reverse();
    })?;
    expect_err(open(swapped, Some(decryption())), "Failed to decrypt");
    Ok(())
}

/// Invalid field keys fail the write instead of panicking.
#[rstest]
#[case::root(FieldPath::root(), FieldPath::from_name("numbers"), "root field")]
#[case::overlap(
    FieldPath::from_name(SECRET_COLUMN),
    FieldPath::from_name(SECRET_COLUMN),
    "overlap"
)]
#[tokio::test]
async fn rejects_invalid_field_keys(
    #[case] first: FieldPath,
    #[case] second: FieldPath,
    #[case] expected: &str,
) -> VortexResult<()> {
    let encryption = FileEncryption::new(footer_key())
        .with_field_key(first, column_key())
        .with_field_key(second, column_key());
    expect_err(write(Some(encryption)).await, expected);
    Ok(())
}

/// Readers resolve keys by their metadata, so it must not identify two different keys.
#[tokio::test]
async fn rejects_shared_key_metadata() -> VortexResult<()> {
    let other = KeyConfig::new(EncryptionKey::from([9; 32]), COLUMN_KEY_METADATA);
    let encryption = with_column_key(FileEncryption::new(footer_key()))
        .with_field_key(FieldPath::from_name("visible"), other);
    expect_err(write(Some(encryption)).await, "share the same key metadata");
    Ok(())
}

/// The footer authenticates the encrypted statistics entries of the postscript.
#[tokio::test]
async fn rejects_dropped_encrypted_statistics() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let edited = edit_postscript(&bytes, |postscript| postscript.encrypted_statistics.clear())?;
    expect_err(open(edited, Some(decryption())), "Failed to decrypt Footer");
    Ok(())
}

/// Readers can open a file without retrieving field keys, until they read the field.
#[tokio::test]
async fn field_keys_are_retrieved_on_demand() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let counting = Arc::new(CountingKeys(Mutex::default()));
    let file = open(
        bytes,
        Some(FileDecryption::new(Arc::clone(&counting) as _).without_field_key_statistics()),
    )?;
    assert_eq!(counting.0.lock().get(COLUMN_KEY_METADATA), None);
    let stats = file.footer().statistics().vortex_expect("file statistics");
    assert!(stats.aggregates()[0].is_empty());

    assert_reads_all(&file).await?;
    assert_eq!(counting.0.lock().get(COLUMN_KEY_METADATA), Some(&1));
    Ok(())
}

/// A [`KeyRetriever`] counting the keys it retrieves.
struct CountingKeys(Mutex<HashMap<Vec<u8>, usize>>);

#[async_trait::async_trait]
impl KeyRetriever for CountingKeys {
    async fn retrieve_key(&self, key_metadata: &[u8]) -> VortexResult<EncryptionKey> {
        *self.0.lock().entry(key_metadata.to_vec()).or_default() += 1;
        keys(true).retrieve_key(key_metadata).await
    }
}

/// The footer and the segments share key resolution, so each key is retrieved once per open.
#[tokio::test]
async fn retrieves_each_key_once() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let counting = Arc::new(CountingKeys(Mutex::default()));
    let file = SESSION
        .open_options()
        .with_decryption(FileDecryption::new(Arc::clone(&counting) as _))
        .include_metadata()
        .open_read(bytes)
        .await?;
    assert_reads_all(&file).await?;
    assert_reads_all(&file).await?;
    let counts = counting.0.lock();
    assert_eq!(counts.get(FOOTER_KEY_METADATA), Some(&1));
    assert_eq!(counts.get(COLUMN_KEY_METADATA), Some(&1));
    Ok(())
}

/// A postscript whose footer segments disagree on their encryption spec is rejected before any
/// key is requested from the [`KeyRetriever`].
#[tokio::test]
async fn rejects_mismatched_postscript_keys_before_retrieving() -> VortexResult<()> {
    let bytes = write(Some(FileEncryption::new(footer_key()))).await?;
    let tampered = edit_postscript(&bytes, |postscript| {
        postscript
            .statistics
            .as_mut()
            .vortex_expect("file has statistics")
            .encryption
            .key_metadata = b"kms://keys/attacker".as_slice().into();
    })?;
    let counting = Arc::new(CountingKeys(Mutex::default()));
    expect_err(
        SESSION
            .open_options()
            .with_decryption(FileDecryption::new(Arc::clone(&counting) as _))
            .open_read(tampered)
            .await,
        "not protected by its footer key",
    );
    assert!(counting.0.lock().is_empty());
    Ok(())
}

#[test]
fn generate_validates_key_length_before_allocating() -> VortexResult<()> {
    for len in KEY_LENGTHS {
        let key = EncryptionKey::generate(len)?;
        assert_eq!(key.as_bytes().len(), len);
    }

    for invalid in [0, 15, 17, 33, usize::MAX] {
        let err = EncryptionKey::generate(invalid).unwrap_err();
        assert!(
            err.to_string()
                .contains("Encryption key must be 16, 24, or 32 bytes"),
            "unexpected error for len {invalid}: {err}"
        );
    }

    Ok(())
}

/// Keyless `open_cached` must not cache an unverified plaintext footer for later keyed opens.
#[tokio::test]
async fn open_cached_does_not_reuse_unverified_plaintext_footer() -> VortexResult<()> {
    let bytes = write(Some(
        FileEncryption::new(footer_key()).with_plaintext_footer(),
    ))
    .await?;
    let mut tampered = bytes.as_slice().to_vec();
    let pos = tampered
        .windows(SECRET_COLUMN.len())
        .position(|w| w == SECRET_COLUMN.as_bytes())
        .vortex_expect("plaintext footer contains column name");
    tampered[pos] ^= 1;
    let tampered = ByteBuffer::from(tampered);

    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with::<MultiFileSession>();
    crate::register_default_encodings(&session);
    crate::enable_all_registered_array_encodings(&session);

    let source: Arc<dyn vortex_io::VortexReadAt> = Arc::new(tampered);
    open_cached(
        &session,
        Some("tampered.vortex"),
        Arc::clone(&source),
        None,
        &|o| o,
    )
    .await?;
    expect_err(
        open_cached(&session, Some("tampered.vortex"), source, None, &|o| {
            o.with_decryption(decryption())
        })
        .await,
        "verify the signature",
    );
    Ok(())
}

/// With a plaintext footer, an encrypted non-struct root array must not expose statistics.
#[tokio::test]
async fn plaintext_footer_omits_encrypted_root_array_statistics() -> VortexResult<()> {
    let root_array = VarBinArray::from(vec![SECRET, VISIBLE]).into_array();
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_encryption(FileEncryption::new(footer_key()).with_plaintext_footer())
        .write(&mut buf, root_array.to_array_stream())
        .await?;
    let bytes = buf.freeze();
    assert!(!contains(&bytes, SECRET.as_bytes()));
    assert!(open(bytes.clone(), None)?.footer().statistics().is_none());
    let file = open(bytes, Some(decryption()))?;
    assert_arrays_eq!(
        read_all(&file).await?,
        root_array,
        &mut SESSION.create_execution_ctx()
    );

    // When the root array is itself stored in plaintext, its statistics remain available.
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .with_encryption(
            FileEncryption::new(footer_key())
                .with_plaintext_footer()
                .with_plaintext_fields(),
        )
        .write(&mut buf, root_array.to_array_stream())
        .await?;
    assert!(open(buf.freeze(), None)?.footer().statistics().is_some());
    Ok(())
}

/// Reserializing an encrypted footer as a standalone plaintext footer moves footer-key column
/// statistics out of the shared plaintext segment.
#[tokio::test]
async fn standalone_plaintext_footer_encrypts_footer_key_statistics() -> VortexResult<()> {
    let bytes = write(Some(with_column_key(FileEncryption::new(footer_key())))).await?;
    let footer = open(bytes, Some(decryption()))?.footer().clone();

    let plaintext_encryption =
        with_column_key(FileEncryption::new(footer_key())).with_plaintext_footer();
    let footer_bytes = footer
        .into_serializer(&SESSION)
        .with_encryption(&plaintext_encryption)?
        .serialize()?
        .iter()
        .flat_map(|buffer| buffer.as_slice().iter().copied())
        .collect::<Vec<u8>>();
    assert!(!contains(&footer_bytes, SECRET.as_bytes()));
    assert!(!contains(&footer_bytes, VISIBLE.as_bytes()));

    let DeserializeStep::Done(keyless) =
        Footer::deserializer(ByteBuffer::copy_from(&footer_bytes), SESSION.clone())
            .with_size(footer_bytes.len() as u64)
            .deserialize()?
    else {
        vortex_bail!("keyless plaintext standalone footer should deserialize in one step");
    };
    let keyless_stats = keyless.statistics().vortex_expect("file statistics");
    for agg in keyless_stats.aggregates().iter() {
        assert!(agg.is_empty());
    }

    let keyed = deserialize_footer(&footer_bytes, decryption()).await?;
    let keyed_stats = keyed.statistics().vortex_expect("file statistics");
    assert!(!keyed_stats.aggregates()[0].is_empty());
    assert!(!keyed_stats.aggregates()[1].is_empty());
    assert!(!keyed_stats.aggregates()[2].is_empty());
    Ok(())
}

/// Key material claiming a cached KEK under another master key must not be served from the
/// cache, or a reader could use a master key the KMS would not let it use.
#[tokio::test]
async fn envelope_kek_cache_is_scoped_to_master_key() -> VortexResult<()> {
    use crate::flatbuffers::key_material as km;

    let kms = Arc::new(TestKms::new(&["master-1", "master-2"]));
    let envelope = EnvelopeEncryption::new(Arc::clone(&kms) as _);
    let key = envelope.key_config("master-1").await?;
    // The KEK of "master-1" is now cached; unwrapping the genuine material needs no KMS call.
    let unwraps = kms.unwraps.load(Ordering::Relaxed);
    envelope.retrieve_key(key.key_metadata()).await?;
    assert_eq!(kms.unwraps.load(Ordering::Relaxed), unwraps);

    // Copy the material, but claim that "master-2" wraps the KEK.
    let forged = {
        let metadata = flatbuffers::root::<km::EnvelopeKeyMetadata>(key.key_metadata())?;
        let material = metadata.material().vortex_expect("inline key material");
        let mut fbb = FlatBufferBuilder::new();
        let args = km::KeyMaterialArgs {
            master_key_id: Some(fbb.create_string("master-2")),
            wrapped_dek: Some(fbb.create_vector(material.wrapped_dek().bytes())),
            kek_id: material.kek_id().map(|id| fbb.create_vector(id.bytes())),
            wrapped_kek: material
                .wrapped_kek()
                .map(|kek| fbb.create_vector(kek.bytes())),
        };
        let material = km::KeyMaterial::create(&mut fbb, &args);
        let metadata = km::EnvelopeKeyMetadata::create(
            &mut fbb,
            &km::EnvelopeKeyMetadataArgs {
                material: Some(material),
                external_id: None,
            },
        );
        fbb.finish_minimal(metadata);
        fbb.finished_data().to_vec()
    };
    expect_err(envelope.retrieve_key(&forged).await, "failed to unwrap key");
    assert_eq!(kms.unwraps.load(Ordering::Relaxed), unwraps + 1);
    Ok(())
}
