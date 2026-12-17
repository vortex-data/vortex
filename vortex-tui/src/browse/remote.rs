// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Download HTTP(S) files once for both layout inspection and DataFusion queries.

use std::path::Path;
use std::time::Duration;

use indicatif::ProgressBar;
use indicatif::ProgressStyle;
use reqwest::Client;
use reqwest::Url;
use tempfile::NamedTempFile;
use tempfile::TempPath;
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tokio::io::BufWriter;
use vortex::error::VortexError;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;

pub(crate) fn http_url(path: &Path) -> Option<&str> {
    let value = path.to_str()?;
    let (scheme, _) = value.split_once("://")?;
    (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")).then_some(value)
}

pub(super) struct Download {
    pub(super) path: TempPath,
    pub(super) name: String,
}

// Signed URLs may contain credentials in the query string.
fn download_error(error: reqwest::Error) -> VortexError {
    VortexError::external(error.without_url()).with_context("Failed to download Vortex file")
}

impl Download {
    pub(super) async fn fetch(url: &str) -> VortexResult<Self> {
        let client = Client::builder()
            .referer(false)
            .read_timeout(Duration::from_secs(60))
            .build()
            .map_err(download_error)?;
        Self::fetch_with(&client, url).await
    }

    async fn fetch_with(client: &Client, url: &str) -> VortexResult<Self> {
        let url = Url::parse(url).map_err(VortexError::external)?;
        let name = url
            .path_segments()
            .and_then(|mut parts| parts.next_back())
            .filter(|name| !name.is_empty())
            .unwrap_or("remote.vortex")
            .to_string();
        let mut response = client.get(url).send().await.map_err(download_error)?;
        vortex_ensure!(
            response.status().is_success(),
            "Vortex download returned HTTP {}",
            response.status()
        );
        let progress = match response.content_length() {
            Some(size) => ProgressBar::new(size).with_style(
                ProgressStyle::with_template("Downloading {bytes}/{total_bytes} {wide_bar}")
                    .map_err(VortexError::external)?,
            ),
            None => ProgressBar::new_spinner().with_style(
                ProgressStyle::with_template("Downloading {bytes} {spinner}")
                    .map_err(VortexError::external)?,
            ),
        };
        let (file, path) = NamedTempFile::new()?.into_parts();
        let mut output = BufWriter::with_capacity(128 * 1024, File::from_std(file));
        while let Some(chunk) = response.chunk().await.map_err(download_error)? {
            output.write_all(&chunk).await?;
            progress.inc(chunk.len() as u64);
        }
        output.flush().await?;
        progress.finish_and_clear();
        Ok(Self { path, name })
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncBufReadExt;
    use tokio::io::BufReader;
    use tokio::net::TcpListener;
    use vortex::error::vortex_err;

    use super::*;

    async fn download(response: &str) -> VortexResult<Download> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/demo.vtx?token=secret", listener.local_addr()?);
        let client = Client::builder().no_proxy().build().map_err(download_error)?;
        let serve = async {
            let (mut stream, _) = listener.accept().await?;
            let mut lines = BufReader::new(&mut stream).lines();
            while let Some(line) = lines.next_line().await? {
                if line.is_empty() {
                    break;
                }
            }
            stream.write_all(response.as_bytes()).await?;
            VortexResult::Ok(())
        };
        let (_, file) = tokio::try_join!(serve, Download::fetch_with(&client, &url))?;
        Ok(file)
    }

    #[tokio::test]
    async fn chunked_download_is_temporary_and_hides_query_parameters() -> VortexResult<()> {
        let file = download(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nVT\r\n2\r\nXF\r\n0\r\n\r\n",
        )
        .await?;
        let path = file.path.to_path_buf();
        assert_eq!(file.name, "demo.vtx");
        assert_eq!(std::fs::read(&path)?, b"VTXF");
        drop(file);
        assert!(!path.try_exists()?);
        Ok(())
    }

    #[tokio::test]
    async fn failed_download_reports_status_without_the_url() -> VortexResult<()> {
        let error = download("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            .await
            .err()
            .ok_or_else(|| vortex_err!("Expected failed download"))?;
        assert!(error.to_string().contains("403"));
        assert!(!error.to_string().contains("secret"));
        Ok(())
    }
}
