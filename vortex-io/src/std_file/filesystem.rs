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

    impl CurrentDirGuard {
        fn enter(path: &Path) -> io::Result<Self> {
            let previous = env::current_dir()?;
            env::set_current_dir(path)?;
            Ok(Self(previous))
        }
    }

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            drop(env::set_current_dir(&self.0));
        }
    }

    #[test]
    fn test_std_fs_empty_prefix_list_and_glob() -> VortexResult<()> {
        let dir = tempdir()?;
        let sub = dir.path().join("sub");
        fs::create_dir(&sub)?;
        fs::write(dir.path().join("a.vortex"), b"1")?;
        fs::write(dir.path().join("notes.txt"), b"22")?;
        fs::write(sub.join("b.vortex"), b"333")?;

        let _cwd = CurrentDirGuard::enter(dir.path())?;
        let runtime = CurrentThreadRuntime::new();
        let fs_ref: FileSystemRef = Arc::new(StdFileSystem::new(runtime.handle()));
        let prefixed = Arc::clone(&fs_ref).with_prefix(String::new());
        let nested_path = Path::new("sub")
            .join("b.vortex")
            .to_string_lossy()
            .into_owned();

        runtime.block_on(async {
            let mut listed = fs_ref.list("").try_collect::<Vec<_>>().await?;
            listed.sort();
            let mut expected = vec![
                FileListing {
                    path: "a.vortex".to_owned(),
                    size: Some(1),
                },
                FileListing {
                    path: "notes.txt".to_owned(),
                    size: Some(2),
                },
                FileListing {
                    path: nested_path.clone(),
                    size: Some(3),
                },
            ];
            expected.sort();
            assert_eq!(listed, expected);

            let head = prefixed.head("a.vortex").await?.unwrap();
            assert_eq!(head.path, "a.vortex");
            assert_eq!(head.size, Some(1));

            let mut globbed = prefixed.glob("*.vortex")?.try_collect::<Vec<_>>().await?;
            globbed.sort();
            let mut expected_glob = vec![
                head,
                FileListing {
                    path: nested_path,
                    size: Some(3),
                },
            ];
            expected_glob.sort();
            assert_eq!(globbed, expected_glob);
            Ok(())
        })
    }
}
