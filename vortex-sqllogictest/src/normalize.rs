// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::process::Command;
use std::time::Duration;

use async_trait::async_trait;
use sqllogictest::DBOutput;
use sqllogictest::runner::AsyncDB;

pub const WORK_DIR_VAR: &str = "WORK_DIR";
pub const WORK_DIR_TOKEN: &str = "${WORK_DIR}";
pub const TMP_FILE_VAR: &str = "TMP_FILE";
pub const TMP_FILE_TOKEN: &str = "${TMP_FILE}";
pub const TMP_FILE_NAME: &str = "tmp.vortex";

pub fn normalize_work_dir(cell: &str, work_dir: &str) -> String {
    // Windows hands us backslashes but duckdb provides forward slashes
    let (cell, work_dir) = if cfg!(windows) {
        (cell.replace('\\', "/"), work_dir.replace('\\', "/"))
    } else {
        (cell.to_owned(), work_dir.to_owned())
    };
    // This is a hack that is only useful when testing on a non-Windows box,
    // i.e. cross-compiling for windows-arm64 from a Debian VM on MacOS. Yes,
    // my tastes are very singular. In this case, the drive letter is "unix"
    // without ":" and datafusion adds the drive before it when making the path
    // absolute, i.e. C:/unix ... which is incorrect.
    let cell = if cfg!(windows)
        && !env!("CARGO_MANIFEST_DIR").contains(':')
        && let Ok(cwd) = std::env::current_dir()
        && let Some(drive) = cwd.to_string_lossy().get(..2).filter(|d| d.ends_with(':'))
    {
        cell.replace(&format!("{drive}{work_dir}"), WORK_DIR_TOKEN)
    } else {
        cell
    };
    // Replace absolute paths first so their leading slash does not survive.
    let mut normalized = cell.replace(&work_dir, WORK_DIR_TOKEN);
    if let Some(object_store_path) = work_dir.strip_prefix('/')
        && !object_store_path.is_empty()
    {
        normalized = normalized.replace(object_store_path, WORK_DIR_TOKEN);
    }
    normalized.replace(&format!("{WORK_DIR_TOKEN}/{TMP_FILE_NAME}"), TMP_FILE_TOKEN)
}

pub struct PathNormalizing<D> {
    inner: D,
    work_dir: String,
}

impl<D> PathNormalizing<D> {
    /// Wraps `inner`, rewriting `work_dir` to `${WORK_DIR}` in its output.
    pub fn new(inner: D, work_dir: impl Into<String>) -> Self {
        Self {
            inner,
            work_dir: work_dir.into(),
        }
    }
}

#[async_trait]
impl<D: AsyncDB + Send> AsyncDB for PathNormalizing<D> {
    type Error = D::Error;
    type ColumnType = D::ColumnType;

    async fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>, Self::Error> {
        Ok(match self.inner.run(sql).await? {
            DBOutput::Rows { types, rows } => DBOutput::Rows {
                types,
                rows: rows
                    .into_iter()
                    .map(|row| {
                        row.iter()
                            .map(|cell| normalize_work_dir(cell, &self.work_dir))
                            .collect()
                    })
                    .collect(),
            },
            other => other,
        })
    }

    async fn shutdown(&mut self) {
        self.inner.shutdown().await
    }

    fn engine_name(&self) -> &str {
        self.inner.engine_name()
    }

    async fn sleep(dur: Duration) {
        D::sleep(dur).await
    }

    async fn run_command(command: Command) -> std::io::Result<std::process::Output> {
        D::run_command(command).await
    }

    fn error_sql_state(err: &Self::Error) -> Option<String> {
        D::error_sql_state(err)
    }
}
