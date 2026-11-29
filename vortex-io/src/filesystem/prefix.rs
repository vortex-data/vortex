// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use vortex_error::VortexResult;

use crate::VortexReadAt;
use crate::filesystem::FileListing;
use crate::filesystem::FileSystem;
use crate::filesystem::FileSystemRef;

/// A [`FileSystem`] decorator that roots all operations under a given prefix.
///
/// Paths returned from [`list`](FileSystem::list) are relative to the prefix, and paths
/// passed to [`open_read`](FileSystem::open_read) are automatically prefixed.
#[derive(Debug)]
pub struct PrefixFileSystem {
    inner: FileSystemRef,
    prefix: String,
}

impl PrefixFileSystem {
    pub fn new(inner: FileSystemRef, prefix: String) -> Self {
        // Normalize non-empty prefixes to have a single trailing slash for clean concatenation,
        // and leave empty prefixes empty so keys are not rewritten with a leading slash.
        let trimmed = prefix.trim_matches('/');
        let prefix = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}/")
        };
        Self { inner, prefix }
    }
}

#[async_trait]
impl FileSystem for PrefixFileSystem {
    fn list(&self, prefix: &str) -> BoxStream<'_, VortexResult<FileListing>> {
        let full_prefix = format!("{}{}", self.prefix, prefix.trim_start_matches('/'));

        let strip_prefix = self.prefix.clone();
        self.inner
            .list(&full_prefix)
            .map(move |result| {
                result.map(|mut listing| {
                    listing.path = listing
                        .path
                        .strip_prefix(&strip_prefix)
                        .unwrap_or(&listing.path)
                        .to_string();
                    listing
                })
            })
            .boxed()
    }

    async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
        let full_path = format!("{}{}", self.prefix, path.trim_start_matches('/'));
        Ok(self.inner.head(&full_path).await?.map(|mut listing| {
            listing.path = listing
                .path
                .strip_prefix(&self.prefix)
                .unwrap_or(&listing.path)
                .to_string();
            listing
        }))
    }

    async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
        self.inner
            .open_read(&format!("{}{}", self.prefix, path.trim_start_matches('/')))
            .await
    }

    async fn delete(&self, path: &str) -> VortexResult<()> {
        self.inner
            .delete(&format!("{}{}", self.prefix, path.trim_start_matches('/')))
            .await
    }
}

impl dyn FileSystem + 'static {
    /// Create a new filesystem that applies the given prefix to all operations on this filesystem.
    pub fn with_prefix(self: Arc<Self>, prefix: String) -> FileSystemRef {
        Arc::new(PrefixFileSystem::new(self, prefix))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use async_trait::async_trait;
    use futures::TryStreamExt;
    use futures::executor::block_on;
    use futures::stream;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;

    use super::*;

    #[derive(Debug)]
    struct MemFs {
        files: Mutex<BTreeMap<String, ByteBuffer>>,
        prefixes: Mutex<Vec<String>>,
    }

    impl MemFs {
        fn new(entries: &[(&str, &[u8])]) -> Arc<Self> {
            Arc::new(Self {
                files: Mutex::new(
                    entries
                        .iter()
                        .map(|(k, v)| ((*k).to_owned(), ByteBuffer::from(v.to_vec())))
                        .collect(),
                ),
                prefixes: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl FileSystem for MemFs {
        fn list(&self, prefix: &str) -> BoxStream<'_, VortexResult<FileListing>> {
            self.prefixes.lock().push(prefix.to_owned());
            let items: Vec<_> = self
                .files
                .lock()
                .iter()
                .filter(|(p, _)| p.starts_with(prefix))
                .map(|(p, b)| {
                    Ok(FileListing {
                        path: p.clone(),
                        size: Some(b.len() as u64),
                    })
                })
                .collect();
            stream::iter(items).boxed()
        }

        async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
            Ok(self.files.lock().get(path).map(|b| FileListing {
                path: path.to_owned(),
                size: Some(b.len() as u64),
            }))
        }

        async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
            let Some(buf) = self.files.lock().get(path).cloned() else {
                vortex_bail!("not found: {path}");
            };
            Ok(Arc::new(buf))
        }

        async fn delete(&self, path: &str) -> VortexResult<()> {
            if self.files.lock().remove(path).is_none() {
                vortex_bail!("cannot delete missing: {path}");
            }
            Ok(())
        }
    }

    #[rstest]
    #[case::plain("data/v1")]
    #[case::leading_slash("/data/v1")]
    #[case::trailing_slash("data/v1/")]
    #[case::multiple_slashes("///data/v1///")]
    fn test_prefix_normalization_isolation_and_chaining(#[case] raw: &str) -> VortexResult<()> {
        block_on(async {
            let mem = MemFs::new(&[
                ("data/v1/a.vortex", b"aaa"),
                ("data/v1/sub/b.vortex", b"bbbbb"),
                ("data/v10/sibling.vortex", b"sibling"),
            ]);
            let prefixed = (Arc::clone(&mem) as FileSystemRef).with_prefix(raw.to_owned());

            let mut listed = prefixed.list("").try_collect::<Vec<_>>().await?;
            listed.sort();
            assert_eq!(
                listed
                    .iter()
                    .map(|l| (l.path.as_str(), l.size))
                    .collect::<Vec<_>>(),
                vec![("a.vortex", Some(3)), ("sub/b.vortex", Some(5))]
            );
            assert_eq!(mem.prefixes.lock().as_slice(), ["data/v1/"]);
            assert_eq!(prefixed.head("/a.vortex").await?.unwrap().path, "a.vortex");
            assert_eq!(prefixed.head("sibling.vortex").await?, None);

            let reader = prefixed.open_read("/sub/b.vortex").await?;
            assert_eq!(
                reader
                    .read_at(0, 5, Alignment::none())
                    .await?
                    .to_host()
                    .await
                    .as_ref(),
                b"bbbbb"
            );
            assert!(prefixed.open_read("missing").await.is_err());

            prefixed.delete("/a.vortex").await?;
            assert_eq!(prefixed.head("a.vortex").await?, None);
            assert!(mem.head("data/v10/sibling.vortex").await?.is_some());

            let nested = prefixed.with_prefix("/sub/".to_owned());
            let nested_listed = nested.list("").try_collect::<Vec<_>>().await?;
            assert_eq!(
                nested_listed,
                vec![FileListing {
                    path: "b.vortex".to_owned(),
                    size: Some(5),
                }]
            );
            assert_eq!(nested.head("b.vortex").await?.unwrap().path, "b.vortex");
            let nested_reader = nested.open_read("b.vortex").await?;
            assert_eq!(
                nested_reader
                    .read_at(0, 5, Alignment::none())
                    .await?
                    .to_host()
                    .await
                    .as_ref(),
                b"bbbbb"
            );
            Ok(())
        })
    }

    #[rstest]
    #[case::empty("")]
    #[case::single_slash("/")]
    #[case::multi_slash("///")]
    fn test_empty_prefix_does_not_prepend_leading_slash(#[case] empty: &str) -> VortexResult<()> {
        block_on(async {
            let mem = MemFs::new(&[("root.vortex", b"root"), ("dir/x.vortex", b"xx")]);
            let prefixed = (Arc::clone(&mem) as FileSystemRef).with_prefix(empty.to_owned());

            assert_eq!(prefixed.list("").try_collect::<Vec<_>>().await?.len(), 2);
            assert_eq!(mem.prefixes.lock().as_slice(), [""]);
            assert_eq!(
                prefixed.head("root.vortex").await?.unwrap().path,
                "root.vortex"
            );
            let reader = prefixed.open_read("/dir/x.vortex").await?;
            assert_eq!(
                reader
                    .read_at(0, 2, Alignment::none())
                    .await?
                    .to_host()
                    .await
                    .as_ref(),
                b"xx"
            );
            Ok(())
        })
    }
}
