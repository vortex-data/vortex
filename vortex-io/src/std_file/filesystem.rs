// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Formatter;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;
use futures::stream::BoxStream;
use vortex_error::VortexResult;

use crate::VortexReadAt;
use crate::filesystem::FileListing;
use crate::filesystem::FileSystem;
use crate::runtime::Handle;
use crate::std_file::FileReadAt;

/// A FileSystem over local filesystem.
pub struct StdFileSystem {
    handle: Handle,
}

impl Debug for StdFileSystem {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdFileSystem").finish()
    }
}

impl StdFileSystem {
    pub fn new(handle: Handle) -> Self {
        Self { handle }
    }
}

fn walk(dir: &Path, strip_dot: bool, out: &mut Vec<FileListing>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            walk(&entry.path(), strip_dot, out)?;
        } else {
            let metadata = entry.metadata()?;
            let entry_path = entry.path();
            let path = if strip_dot {
                entry_path.strip_prefix(".").unwrap_or(&entry_path)
            } else {
                &entry_path
            };
            out.push(FileListing {
                path: path.to_string_lossy().into_owned(),
                size: Some(metadata.len()),
            });
        }
    }
    Ok(())
}

#[async_trait]
impl FileSystem for StdFileSystem {
    fn list(&self, prefix: &str) -> BoxStream<'_, VortexResult<FileListing>> {
        let (dir, strip_dot) = if prefix.is_empty() {
            (PathBuf::from("."), true)
        } else {
            (PathBuf::from(prefix), false)
        };
        let listing = self.handle.spawn_blocking(move || {
            let mut out = Vec::new();
            walk(&dir, strip_dot, &mut out)?;
            Ok::<_, io::Error>(out)
        });
        stream::once(listing)
            .flat_map(|result| match result {
                Ok(listings) => stream::iter(listings.into_iter().map(Ok)).boxed(),
                Err(e) => stream::once(async move { Err(e.into()) }).boxed(),
            })
            .boxed()
    }

    async fn head(&self, path: &str) -> VortexResult<Option<FileListing>> {
        let path = path.to_owned();
        self.handle
            .spawn_blocking(move || match fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => Ok(Some(FileListing {
                    path,
                    size: Some(metadata.len()),
                })),
                Ok(_) => Ok(None),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e.into()),
            })
            .await
    }

    async fn open_read(&self, path: &str) -> VortexResult<Arc<dyn VortexReadAt>> {
        let handle = self.handle.clone();
        let path = path.to_owned();
        let reader = self
            .handle
            .spawn_blocking(move || FileReadAt::open(path, handle))
            .await?;
        Ok(Arc::new(reader))
    }

    async fn delete(&self, path: &str) -> VortexResult<()> {
        let path = path.to_owned();
        self.handle
            .spawn_blocking(move || fs::remove_file(path))
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::path::PathBuf;
    use std::sync::Arc;

    use futures::TryStreamExt;
    use tempfile::tempdir;
    use vortex_error::VortexResult;

    use super::*;
    use crate::filesystem::FileSystemRef;
    use crate::runtime::BlockingRuntime;
    use crate::runtime::current::CurrentThreadRuntime;

    struct CurrentDirGuard(PathBuf);

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            drop(env::set_current_dir(&self.0));
        }
    }

    #[test]
    fn test_std_fs_empty_prefix_list_strips_dot() -> VortexResult<()> {
        let dir = tempdir()?;
        fs::create_dir(dir.path().join("sub"))?;
        fs::write(dir.path().join("a.vortex"), b"1")?;
        fs::write(dir.path().join("sub").join("b.vortex"), b"22")?;

        let _cwd = CurrentDirGuard(env::current_dir()?);
        env::set_current_dir(dir.path())?;
        let runtime = CurrentThreadRuntime::new();
        let fs_ref: FileSystemRef = Arc::new(StdFileSystem::new(runtime.handle()));

        runtime.block_on(async {
            let mut paths: Vec<_> = fs_ref
                .list("")
                .try_collect::<Vec<_>>()
                .await?
                .into_iter()
                .map(|l| l.path)
                .collect();
            paths.sort();
            let nested = Path::new("sub")
                .join("b.vortex")
                .to_string_lossy()
                .into_owned();
            assert_eq!(paths, vec!["a.vortex".to_owned(), nested]);
            assert_eq!(fs_ref.head("a.vortex").await?.unwrap().size, Some(1));
            Ok(())
        })
    }
}
