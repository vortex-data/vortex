// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex TUI library for interactively browsing and inspecting Vortex files.
//!
//! This crate provides both a CLI tool (`vx`) and a library API for working with Vortex files.
//! Users can bring their own `VortexSession` to enable custom encodings and extensions.
//!
//! # Example
//!
//! ```ignore
//! use vortex::session::VortexSession;
//! use vortex::io::session::RuntimeSessionExt;
//! use vortex_tui::browse;
//!
//! #[tokio::main]
//! async fn main() -> anyhow::Result<()> {
//!     let session = VortexSession::default().with_tokio();
//!     browse::exec_tui(&session, "my_file.vortex").await?;
//!     Ok(())
//! }
//! ```

#![deny(clippy::missing_errors_doc)]
#![deny(clippy::missing_panics_doc)]
#![deny(clippy::missing_safety_doc)]
#![deny(missing_docs)]

#[cfg_attr(
    all(not(feature = "native"), not(target_arch = "wasm32")),
    allow(dead_code, unused_imports)
)]
pub mod browse;
pub mod segment_tree;

#[cfg(feature = "native")]
pub mod convert;
#[cfg(feature = "native")]
pub mod datafusion_helper;
#[cfg(feature = "native")]
pub mod inspect;
#[cfg(feature = "native")]
pub mod query;
#[cfg(feature = "native")]
pub mod segments;
#[cfg(feature = "native")]
pub mod tree;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(feature = "native")]
mod native_cli {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use clap::CommandFactory;
    use clap::Parser;
    use vortex::error::VortexExpect;
    use vortex::session::VortexSession;

    #[derive(clap::Parser)]
    #[command(version)]
    struct Cli {
        #[clap(subcommand)]
        command: Commands,
    }

    #[derive(Debug, clap::Subcommand)]
    enum Commands {
        /// Print tree views of a Vortex file (layout tree or array tree)
        Tree(super::tree::TreeArgs),
        /// Convert a Parquet file to a Vortex file. Chunking occurs on Parquet RowGroup boundaries.
        Convert(#[command(flatten)] super::convert::ConvertArgs),
        /// Interactively browse the Vortex file.
        Browse { file: PathBuf },
        /// Inspect Vortex file footer and metadata
        Inspect(super::inspect::InspectArgs),
        /// Execute a SQL query against a Vortex file using DataFusion
        Query(super::query::QueryArgs),
        /// Display segment information for a Vortex file
        Segments(super::segments::SegmentsArgs),
    }

    impl Commands {
        fn file_path(&self) -> &PathBuf {
            match self {
                Commands::Tree(args) => match &args.mode {
                    super::tree::TreeMode::Array { file, .. } => file,
                    super::tree::TreeMode::Layout { file, .. } => file,
                },
                Commands::Browse { file } => file,
                Commands::Convert(flags) => &flags.file,
                Commands::Inspect(args) => &args.file,
                Commands::Query(args) => &args.file,
                Commands::Segments(args) => &args.file,
            }
        }
    }

    /// Main entrypoint for `vx` that launches a [`VortexSession`].
    ///
    /// Parses arguments from [`std::env::args_os`]. See [`launch_from`] to supply explicit arguments.
    ///
    /// # Errors
    ///
    /// Raises any errors from subcommands.
    pub async fn launch(session: &VortexSession) -> anyhow::Result<()> {
        launch_from(session, std::env::args_os()).await
    }

    /// Launch `vx` with explicit command-line arguments.
    ///
    /// This is useful when embedding the TUI inside another process (e.g. Python) where
    /// [`std::env::args`] may not reflect the intended arguments.
    ///
    /// # Errors
    ///
    /// Raises any errors from subcommands.
    pub async fn launch_from(
        session: &VortexSession,
        args: impl IntoIterator<Item = impl Into<OsString> + Clone>,
    ) -> anyhow::Result<()> {
        let _ = env_logger::try_init();

        // Use `try_parse_from` rather than `parse_from` so we never call
        // `std::process::exit` from library code — that segfaults when
        // `launch_from` runs inside a Python-loaded dylib.
        // See https://github.com/vortex-data/vortex/issues/7910.
        let cli = Cli::try_parse_from(args)?;

        let path = cli.command.file_path();
        if !std::fs::exists(path)? {
            return Err(Cli::command()
                .error(
                    clap::error::ErrorKind::Io,
                    format!(
                        "File '{}' does not exist.",
                        path.to_str().vortex_expect("file path")
                    ),
                )
                .into());
        }

        match cli.command {
            Commands::Tree(args) => super::tree::exec_tree(session, args).await?,
            Commands::Convert(flags) => super::convert::exec_convert(session, flags).await?,
            Commands::Browse { file } => super::browse::exec_tui(session, file).await?,
            Commands::Inspect(args) => super::inspect::exec_inspect(session, args).await?,
            Commands::Query(args) => super::query::exec_query(session, args).await?,
            Commands::Segments(args) => super::segments::exec_segments(session, args).await?,
        };

        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use vortex::VortexSessionDefault;
        use vortex::session::VortexSession;

        #[tokio::test]
        async fn convert_preserves_content_defined_boundaries() -> anyhow::Result<()> {
            use std::ffi::OsString;
            use std::sync::Arc;

            use arrow_array::ArrayRef;
            use arrow_array::Int64Array;
            use arrow_array::RecordBatch;
            use parquet::arrow::ArrowWriter;
            use vortex::buffer::ByteBuffer;
            use vortex::file::OpenOptionsSessionExt;
            use vortex::io::session::RuntimeSessionExt;

            let session = VortexSession::default().with_tokio();
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("rows.parquet");
            let values: ArrayRef = Arc::new(Int64Array::from_iter_values(0..50_000i64));
            let batch = RecordBatch::try_from_iter([("id", values)])?;
            let mut writer =
                ArrowWriter::try_new(std::fs::File::create(&path)?, batch.schema(), None)?;
            writer.write(&batch)?;
            writer.close()?;

            for compact in [false, true] {
                let mut args = vec!["vx", "convert", "--quiet", "--content-defined-chunking"];
                if compact {
                    args.extend(["--strategy", "compact"]);
                }
                let args = args
                    .into_iter()
                    .map(OsString::from)
                    .chain([path.clone().into_os_string()]);
                super::launch_from(&session, args).await?;
                let bytes = ByteBuffer::from(std::fs::read(path.with_extension("vortex"))?);
                let file = session.open_options().open_buffer(bytes)?;
                // The first GEAR cut is inside a Parquet input batch.
                assert_eq!(file.splits()?, [0..36_162, 36_162..50_000]);
            }
            Ok(())
        }

        /// Regression test for https://github.com/vortex-data/vortex/issues/7910:
        /// `vx --help` must surface as a `clap::Error` rather than calling
        /// `std::process::exit`, which segfaults when invoked via the Python
        /// binding.
        #[tokio::test]
        async fn help_flag_surfaces_clap_error() {
            let err = super::launch_from(&VortexSession::default(), ["vx", "--help"])
                .await
                .expect_err("--help must surface as a clap::Error");
            assert_eq!(
                err.downcast_ref::<clap::Error>().map(clap::Error::kind),
                Some(clap::error::ErrorKind::DisplayHelp),
            );
        }

        /// `vx tree array` advertised `--json` but bound it to `_json` and printed the
        /// human-readable tree anyway, so a JSON consumer parsed prose and saw exit 0.
        /// `docs/getting-started/query.md` documents `--json` as supported by `vx inspect`
        /// and `vx tree layout` only.
        #[tokio::test]
        async fn tree_array_rejects_json_flag() {
            let err = super::launch_from(
                &VortexSession::default(),
                ["vx", "tree", "array", "missing.vortex", "--json"],
            )
            .await
            .expect_err("`tree array` does not support --json");
            assert_eq!(
                err.downcast_ref::<clap::Error>().map(clap::Error::kind),
                Some(clap::error::ErrorKind::UnknownArgument),
            );
        }

        /// The sibling subcommand does honour `--json`, so the flag must still parse there.
        #[tokio::test]
        async fn tree_layout_still_accepts_json_flag() {
            let err = super::launch_from(
                &VortexSession::default(),
                ["vx", "tree", "layout", "missing.vortex", "--json"],
            )
            .await
            .expect_err("opening a missing file must fail");
            // Reaching the missing-file check means the flag parsed; `launch_from`
            // reports that as a `clap::Error` of kind `Io`.
            assert_eq!(
                err.downcast_ref::<clap::Error>().map(clap::Error::kind),
                Some(clap::error::ErrorKind::Io),
            );
        }
    }
}

#[cfg(feature = "native")]
pub use native_cli::launch;
#[cfg(feature = "native")]
pub use native_cli::launch_from;
