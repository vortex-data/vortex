// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use futures::TryStreamExt;
use futures::future::BoxFuture;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use parking_lot::Mutex;
use vortex::VortexSessionDefault;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::col;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_file::DeserializeStep;
use vortex_file::Footer;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::VortexReadAt;
use vortex_io::filesystem::FileSystemRef;
use vortex_io::object_store::ObjectStoreFileSystem;
use vortex_io::session::IoSchedulerSessionExt;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use crate::FileSystemOpenable;
use crate::Manifest;
use crate::ManifestEntry;
use crate::Openable;
use crate::ReadAtOpenable;
use crate::TableScan;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| VortexSession::default().with_tokio());

async fn data_file(rows: std::ops::Range<u64>) -> VortexResult<ByteBuffer> {
    let mut buf = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(
            &mut buf,
            StructArray::from_fields(&[("x", PrimitiveArray::from_iter(rows).into_array())])?
                .into_array()
                .to_array_stream(),
        )
        .await?;
    Ok(buf.freeze())
}

async fn manifest(files: &[ByteBuffer]) -> VortexResult<Manifest> {
    let mut manifest = Manifest::default();
    for (i, bytes) in files.iter().enumerate() {
        let path = format!("data/part-{i}.vortex");
        let entry = ManifestEntry::read(&SESSION, path, Arc::new(bytes.clone())).await?;
        manifest.entries.push(entry);
    }
    Ok(manifest)
}

#[tokio::test]
async fn a_written_manifest_reads_back_the_same() -> VortexResult<()> {
    let files = [
        data_file(0..1000).await?,
        data_file(1000..1500).await?,
        data_file(1500..4000).await?,
    ];
    let manifest = manifest(&files).await?;
    assert_eq!(manifest.entries[1].row_count, 500);

    let mut written = ByteBufferMut::empty();
    manifest.write(&SESSION, &mut written).await?;
    let read = Manifest::read(&SESSION, Arc::new(written.freeze())).await?;
    assert_eq!(read, manifest);
    Ok(())
}

#[tokio::test]
async fn an_entry_records_the_exact_footer_region() -> VortexResult<()> {
    let bytes = data_file(0..2048).await?;
    let manifest = manifest(std::slice::from_ref(&bytes)).await?;
    let entry = &manifest.entries[0];

    assert_eq!(entry.byte_size, bytes.len() as u64);
    // The region from the recorded offset is enough to parse the footer: no more data is asked
    // for.
    let region = bytes.slice(usize::try_from(entry.footer_offset)?..);
    let step = Footer::deserializer(region, SESSION.clone())
        .with_size(entry.byte_size)
        .deserialize()?;
    let DeserializeStep::Done(footer) = step else {
        vortex_error::vortex_bail!("the region is not the whole footer");
    };
    assert_eq!(footer.row_count(), 2048);
    Ok(())
}

#[tokio::test]
async fn an_empty_manifest_reads_back_empty() -> VortexResult<()> {
    let mut written = ByteBufferMut::empty();
    Manifest::default().write(&SESSION, &mut written).await?;
    let read = Manifest::read(&SESSION, Arc::new(written.freeze())).await?;
    assert_eq!(read, Manifest::default());
    Ok(())
}

#[tokio::test]
async fn a_manifest_with_the_wrong_column_types_is_an_error() -> VortexResult<()> {
    // The manifest's column names, but signed sizes: reading must fail, not panic.
    let wrong = StructArray::from_fields(&[
        ("path", VarBinArray::from(vec!["a"]).into_array()),
        ("byte_size", PrimitiveArray::from_iter([1i64]).into_array()),
        ("row_count", PrimitiveArray::from_iter([1u64]).into_array()),
        (
            "footer_offset",
            PrimitiveArray::from_iter([0u64]).into_array(),
        ),
    ])?;
    let mut written = ByteBufferMut::empty();
    SESSION
        .write_options()
        .write(&mut written, wrong.into_array().to_array_stream())
        .await?;
    assert!(
        Manifest::read(&SESSION, Arc::new(written.freeze()))
            .await
            .is_err()
    );
    Ok(())
}

/// Three files holding `x` = 0..1000, 1000..1500 and 1500..4000, and a way to open them.
async fn table() -> VortexResult<(
    Manifest,
    impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>>,
)> {
    let files = [
        data_file(0..1000).await?,
        data_file(1000..1500).await?,
        data_file(1500..4000).await?,
    ];
    let manifest = manifest(&files).await?;
    Ok((manifest, buffers(files.to_vec())))
}

/// Opens the file of manifest entry `data/part-{i}.vortex` from `files[i]`. Each call keys its
/// files under a root of their own: the tests share a session, whose scheduler shares the reads
/// of opens with the same key.
fn buffers(files: Vec<ByteBuffer>) -> impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>> {
    static TABLES: AtomicUsize = AtomicUsize::new(0);
    let table = TABLES.fetch_add(1, Ordering::Relaxed);
    move |entry: &ManifestEntry| -> VortexResult<Arc<dyn Openable>> {
        let path = entry.path.as_str();
        let i: usize = path
            .trim_start_matches("data/part-")
            .trim_end_matches(".vortex")
            .parse()
            .map_err(|_| vortex_err!("no file at {path}"))?;
        Ok(Arc::new(ReadAtOpenable::new(
            format!("mem://table-{table}/{path}"),
            Arc::new(files[i].clone()),
        )))
    }
}

fn xs_dtype() -> VortexResult<DType> {
    Ok(xs(0..1)?.dtype().clone())
}

async fn collect(
    scan: &TableScan,
    manifest: &Manifest,
    open: impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>>,
) -> VortexResult<ArrayRef> {
    let chunks: Vec<ArrayRef> = scan.run(manifest, open)?.try_collect().await?;
    Ok(ChunkedArray::try_new(chunks, xs_dtype()?)?.into_array())
}

fn xs(rows: std::ops::Range<u64>) -> VortexResult<ArrayRef> {
    Ok(
        StructArray::from_fields(&[("x", PrimitiveArray::from_iter(rows).into_array())])?
            .into_array(),
    )
}

#[tokio::test]
async fn a_scan_returns_every_row_in_table_order() -> VortexResult<()> {
    let (manifest, open) = table().await?;
    let scan = TableScan::new(SESSION.clone(), xs_dtype()?);
    let actual = collect(&scan, &manifest, open).await?;
    assert_arrays_eq!(actual, xs(0..4000)?, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[tokio::test]
async fn a_filter_prunes_files_on_their_statistics() -> VortexResult<()> {
    let (manifest, open) = table().await?;
    let opened = Arc::new(Mutex::new(Vec::new()));
    let open = {
        let opened = Arc::clone(&opened);
        move |entry: &ManifestEntry| -> VortexResult<Arc<dyn Openable>> {
            Ok(Arc::new(Counting {
                inner: open(entry)?,
                opened: Arc::clone(&opened),
            }))
        }
    };
    let scan =
        TableScan::new(SESSION.clone(), xs_dtype()?).with_filter(gt_eq(col("x"), lit(1600u64)));
    let actual = collect(&scan, &manifest, open).await?;
    assert_arrays_eq!(actual, xs(1600..4000)?, &mut SESSION.create_execution_ctx());
    // Each file is opened for its footer, and only the third, which can hold x >= 1600, again
    // for its data.
    let opened = opened.lock();
    for pruned in ["data/part-0.vortex", "data/part-1.vortex"] {
        let opens = opened.iter().filter(|key| key.ends_with(pruned)).count();
        assert_eq!(opens, 1, "{pruned}");
    }
    Ok(())
}

#[tokio::test]
async fn a_scan_opens_files_on_a_file_system() -> VortexResult<()> {
    let files = [
        data_file(0..1000).await?,
        data_file(1000..1500).await?,
        data_file(1500..4000).await?,
    ];
    let manifest = manifest(&files).await?;
    let store = InMemory::new();
    for (entry, bytes) in manifest.entries.iter().zip(&files) {
        store
            .put(
                &ObjectPath::from(entry.path.as_str()),
                bytes.to_vec().into(),
            )
            .await?;
    }
    let fs: FileSystemRef = Arc::new(ObjectStoreFileSystem::new(
        Arc::new(store),
        SESSION.handle(),
    ));
    let scan =
        TableScan::new(SESSION.clone(), xs_dtype()?).with_filter(gt_eq(col("x"), lit(1200u64)));
    let actual = collect(&scan, &manifest, |entry| {
        Ok(Arc::new(FileSystemOpenable::new(
            Arc::clone(&fs),
            entry.path.as_str(),
        )))
    })
    .await?;
    assert_arrays_eq!(actual, xs(1200..4000)?, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// An [`Openable`] that records each open, by key.
#[derive(Debug)]
struct Counting {
    inner: Arc<dyn Openable>,
    opened: Arc<Mutex<Vec<Arc<str>>>>,
}

impl Openable for Counting {
    fn key(&self) -> &Arc<str> {
        self.inner.key()
    }

    fn open(&self) -> BoxFuture<'static, VortexResult<Arc<dyn VortexReadAt>>> {
        self.opened.lock().push(Arc::clone(self.inner.key()));
        self.inner.open()
    }
}

/// `count` one-row files, the `i`th holding `x` = i, and their manifest.
async fn tiny_files(count: u64) -> VortexResult<(Manifest, Vec<ByteBuffer>)> {
    let mut files = Vec::new();
    let mut manifest = Manifest::default();
    for i in 0..count {
        let bytes = data_file(i..i + 1).await?;
        let path = format!("data/part-{i}.vortex");
        manifest
            .entries
            .push(ManifestEntry::read(&SESSION, path, Arc::new(bytes.clone())).await?);
        files.push(bytes);
    }
    Ok((manifest, files))
}

const TINY_FILES: u64 = 10_000;

/// Ten thousand tiny files are one scan: every row is returned once, in table order, and the
/// files open at once stay bounded by the worker's claims, far below the number of files.
#[tokio::test]
async fn ten_thousand_tiny_files_are_one_scan() -> VortexResult<()> {
    let (manifest, files) = tiny_files(TINY_FILES).await?;
    // A session of its own, so its scheduler counts only this scan's objects.
    let session = VortexSession::default().with_tokio();
    let scan = TableScan::new(session.clone(), xs_dtype()?);
    let chunks: Vec<ArrayRef> = scan.run(&manifest, buffers(files))?.try_collect().await?;
    let actual = ChunkedArray::try_new(chunks, xs_dtype()?)?.into_array();
    assert_arrays_eq!(
        actual,
        xs(0..TINY_FILES)?,
        &mut session.create_execution_ctx()
    );
    let peak = session.io_scheduler().peak_objects();
    assert!(peak <= 128, "{peak} objects were open at once");
    assert_eq!(session.io_scheduler().registered_objects(), 0);
    Ok(())
}

/// A scan that stops at a row limit opens only the files it claimed before it stopped.
#[tokio::test]
async fn a_row_limit_opens_fewer_files_than_the_table_has() -> VortexResult<()> {
    const FILES: usize = 1000;
    let (manifest, files) = tiny_files(u64::try_from(FILES)?).await?;
    let open = buffers(files);
    let opened = Arc::new(Mutex::new(Vec::new()));
    let counting = {
        let opened = Arc::clone(&opened);
        move |entry: &ManifestEntry| -> VortexResult<Arc<dyn Openable>> {
            Ok(Arc::new(Counting {
                inner: open(entry)?,
                opened: Arc::clone(&opened),
            }))
        }
    };
    let scan = TableScan::new(SESSION.clone(), xs_dtype()?).with_limit(3);
    let actual = collect(&scan, &manifest, counting).await?;
    assert_arrays_eq!(actual, xs(0..3)?, &mut SESSION.create_execution_ctx());
    let opened = opened.lock().iter().cloned().collect::<BTreeSet<_>>().len();
    assert!(opened < FILES / 4, "{opened} of {FILES} files were opened");
    Ok(())
}
