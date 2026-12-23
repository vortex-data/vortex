// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![doc = include_str!("../README.md")]

use std::sync::Arc;

use futures::TryStreamExt;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;

mod config;
mod model;
mod network;
mod pacing;
mod store;

pub use config::Config;
pub use config::Mode;
pub use config::Network;
pub use store::Metrics;
pub use store::SimulatedStore;

/// Map one bucket to a directory. Preload only when explicitly requested.
pub async fn backing(root: &std::path::Path, memory: bool) -> anyhow::Result<Arc<dyn ObjectStore>> {
    let disk = LocalFileSystem::new_with_prefix(root)?;
    if !memory {
        return Ok(Arc::new(disk));
    }
    let ram = InMemory::new();
    let mut keys = disk.list(None);
    while let Some(meta) = keys.try_next().await? {
        let bytes = disk.get(&meta.location).await?.bytes().await?;
        ram.put(&meta.location, bytes.into()).await?;
    }
    Ok(Arc::new(ram))
}

#[cfg(test)]
mod tests {
    use object_store::path::Path;

    use super::*;

    #[tokio::test]
    async fn backings_preserve_object_keys_and_ranges() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        std::fs::create_dir(root.path().join("prefix"))?;
        std::fs::write(root.path().join("prefix/key"), b"abcd")?;
        let key = Path::from("prefix/key");
        for memory in [false, true] {
            let store = backing(root.path(), memory).await?;
            assert_eq!(store.head(&key).await?.size, 4);
            assert_eq!(store.get_range(&key, 1..3).await?.as_ref(), b"bc");
            let listing = store
                .list(Some(&Path::from("prefix")))
                .try_collect::<Vec<_>>()
                .await?;
            assert_eq!(listing.len(), 1);
            assert_eq!(listing[0].location, key);
        }
        Ok(())
    }
}
