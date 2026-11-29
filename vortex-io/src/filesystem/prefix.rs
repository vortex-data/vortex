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
        // Leave empty prefixes empty so relative keys stay relative; normalize non-empty
        // prefixes to a single trailing slash (preserving "/" for the filesystem root).
        let prefix = if prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", prefix.trim_matches('/'))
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
    use std::sync::Arc;

    use async_trait::async_trait;
    use futures::TryStreamExt;
    use futures::executor::block_on;
    use futures::stream;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use super::*;

    #[derive(Debug, Default)]
    struct RecordingFs {
        calls: Mutex<Vec<(&'static str, String)>>,
    }

    #[async_trait]
    impl FileSystem for RecordingFs {
        fn list(&self, prefix: &str) -> BoxStream<'_, VortexResult<FileListing>> {
            self.calls.lock().push(("list", prefix.to_owned()));
            stream::iter([Ok(FileListing {
                path: format!("{prefix}a.vortex"),
                size: Some(3),
            })])
            .boxed()
        }

        async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
            self.calls.lock().push(("head", path.to_owned()));
            Ok(Some(FileListing {
                path: path.to_owned(),
                size: Some(3),
            }))
        }

        async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
            self.calls.lock().push(("open_read", path.to_owned()));
            Ok(Arc::new(ByteBuffer::empty()))
        }

        async fn delete(&self, path: &str) -> VortexResult<()> {
            self.calls.lock().push(("delete", path.to_owned()));
            Ok(())
        }
    }

    #[rstest]
    #[case::empty("", "", "a.vortex")]
    #[case::root("/", "/", "/a.vortex")]
    #[case::multi_root("///", "/", "/a.vortex")]
    #[case::plain("data/v1", "data/v1/", "data/v1/a.vortex")]
    #[case::slashed("///data/v1///", "data/v1/", "data/v1/a.vortex")]
    fn test_prefix_delegation(
        #[case] raw: &str,
        #[case] expected_list: &str,
        #[case] expected_key: &str,
    ) -> VortexResult<()> {
        block_on(async {
            let inner = Arc::new(RecordingFs::default());
            let prefixed = (Arc::clone(&inner) as FileSystemRef).with_prefix(raw.to_owned());

            let listed = prefixed.list("").try_collect::<Vec<_>>().await?;
            assert_eq!(listed[0].path, "a.vortex");
            assert_eq!(prefixed.head("a.vortex").await?.unwrap().path, "a.vortex");
            prefixed.open_read("/a.vortex").await?;
            prefixed.delete("a.vortex").await?;

            assert_eq!(
                inner.calls.lock().as_slice(),
                [
                    ("list", expected_list.to_owned()),
                    ("head", expected_key.to_owned()),
                    ("open_read", expected_key.to_owned()),
                    ("delete", expected_key.to_owned()),
                ]
            );
            Ok(())
        })
    }
}
