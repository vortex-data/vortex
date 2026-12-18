// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::OsString;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use object_store::ObjectStore;
use object_store::aws::AmazonS3Builder;
use s3_sim::Config;
use s3_sim::SimulatedStore;
use url::Url;

/// Construct independent clients over a single bucket snapshot.
pub type StoreFactory = Box<dyn Fn() -> Result<Arc<dyn ObjectStore>> + Send + Sync>;

/// Open a single client for callers with one session.
pub async fn open_s3(url: &Url) -> Result<Arc<dyn ObjectStore>> {
    s3_clients(url).await?()
}

/// Preload local data once, keeping connection pools scoped to each client.
pub async fn s3_clients(url: &Url) -> Result<StoreFactory> {
    resolve_s3(url, |key| std::env::var_os(key)).await
}

async fn resolve_s3(url: &Url, env: impl Fn(&str) -> Option<OsString>) -> Result<StoreFactory> {
    match url.scheme() {
        "s3" => {
            let bucket = url.host_str().context("Missing S3 bucket")?.to_owned();
            Ok(Box::new(move || {
                Ok(Arc::new(
                    AmazonS3Builder::from_env()
                        .with_bucket_name(&bucket)
                        .build()?,
                ))
            }))
        }
        "sim-s3" => {
            let root = env("VORTEX_SIM_S3_ROOT").context("Missing VORTEX_SIM_S3_ROOT")?;
            let memory = match env("VORTEX_SIM_S3_BACKING").as_deref() {
                Some(value) if value == "memory" => true,
                None => false,
                Some(value) if value == "disk" => false,
                _ => anyhow::bail!("VORTEX_SIM_S3_BACKING must be memory or disk"),
            };
            let mut config = match env("VORTEX_SIM_S3_CONFIG") {
                Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
                None => Config::default(),
            };
            if env("VORTEX_SIM_S3_METRICS").is_some() {
                config.on_finish = Some(|metrics| {
                    if let Ok(json) = serde_json::to_string(metrics) {
                        eprintln!("sim-s3-metrics {json}");
                    }
                });
            }
            let inner = s3_sim::backing(root.as_ref(), memory).await?;
            Ok(Box::new(move || {
                Ok(Arc::new(SimulatedStore::new(
                    Arc::clone(&inner),
                    config.clone(),
                )?))
            }))
        }
        other => anyhow::bail!("unsupported remote data dir scheme: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use object_store::ObjectStoreExt;
    use object_store::path::Path;

    use super::*;

    #[tokio::test]
    async fn resolves_simulated_bucket_and_backing() -> Result<()> {
        let root = tempfile::tempdir()?;
        std::fs::create_dir(root.path().join("prefix"))?;
        let file = root.path().join("prefix/key");
        std::fs::write(&file, b"original")?;
        let url = Url::parse("sim-s3://local/prefix/")?;
        let key = Path::from(url.path()).join("key");
        let root = root.path();
        let open = |backing: Option<&'static str>| {
            resolve_s3(&url, move |name| match name {
                "VORTEX_SIM_S3_ROOT" => Some(root.into()),
                "VORTEX_SIM_S3_BACKING" => backing.map(OsString::from),
                _ => None,
            })
        };
        let memory = open(Some("memory")).await?;
        let disk = open(None).await?;
        let first = memory()?;
        assert!(!Arc::ptr_eq(&first, &memory()?));
        std::fs::write(&file, b"changed")?;
        assert_eq!(first.get(&key).await?.bytes().await?.as_ref(), b"original");
        assert_eq!(
            memory()?.get(&key).await?.bytes().await?.as_ref(),
            b"original"
        );
        assert_eq!(disk()?.get(&key).await?.bytes().await?.as_ref(), b"changed");
        assert!(open(Some("unknown")).await.is_err());
        Ok(())
    }
}
