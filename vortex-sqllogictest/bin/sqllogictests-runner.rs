// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::LazyLock;

use datafusion::common::GetExt;
use datafusion::datasource::provider::DefaultTableFactory;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use datafusion::prelude::SessionContext;
use datafusion_sqllogictest::DataFusion;
use datafusion_sqllogictest::df_value_validator;
use datafusion_sqllogictest::value_normalizer;
use indicatif::ProgressBar;
use sqllogictest::Control;
use sqllogictest::Record;
use sqllogictest::Runner;
use sqllogictest::harness::Arguments;
use sqllogictest::harness::Failed;
use sqllogictest::harness::Trial;
use sqllogictest::strict_column_validator;
use vortex::VortexSessionDefault;
use vortex::editions::CORE_2026_08_3;
use vortex::editions::EditionSessionExt;
use vortex::editions::UNSTABLE;
use vortex::session::VortexSession;
use vortex::utils::parallelism::get_available_parallelism;
use vortex_datafusion::VortexFormatFactory;
use vortex_datafusion::VortexTableOptions;
use vortex_sqllogictest::duckdb::DuckDB;
use vortex_sqllogictest::duckdb::duckdb_validator;
use vortex_sqllogictest::normalize::PathNormalizing;
use vortex_sqllogictest::normalize::TMP_FILE_NAME;
use vortex_sqllogictest::normalize::TMP_FILE_VAR;
use vortex_sqllogictest::normalize::WORK_DIR_VAR;
use vortex_sqllogictest::scratch::WorkDirGuard;
use vortex_sqllogictest::scratch::reset_dir;
use vortex_sqllogictest::scratch::work_dir_for;
use vortex_sqllogictest::utils::list_files;

static SLT_ROOT: LazyLock<PathBuf> = LazyLock::new(|| {
    let crate_path = Path::new(env!("CARGO_MANIFEST_DIR"));
    crate_path.join("slt")
});

const TEST_THREADS: usize = 4;

/// Whether to verify a file against its expected output or rewrite it.
#[derive(Clone, Copy)]
enum Mode {
    Run,
    Complete,
}

/// Which Vortex scan executor to exercise for a trial.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanVersion {
    V1,
    V2,
}

impl ScanVersion {
    fn is_v2(self) -> bool {
        matches!(self, Self::V2)
    }
}

/// Builds a multi-threaded Tokio runtime for one DataFusion test file.
///
/// Each file gets its own runtime, so files stay isolated from each other. The
/// runtime is multi-threaded so that DataFusion executes a query's partitions in
/// parallel: on a current-thread runtime the TPC-DS and ClickBench files, which
/// run hundreds of queries back to back, take about 1.5x as long.
fn build_runtime() -> anyhow::Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .worker_threads(TEST_THREADS)
        .enable_all()
        .build()?)
}

/// Runs or completes a single `.slt` file against DataFusion.
fn drive_datafusion(
    path: &Path,
    work_dir: &Path,
    mode: Mode,
    scan_version: ScanVersion,
) -> anyhow::Result<()> {
    reset_dir(work_dir)?;
    let _guard = WorkDirGuard::new(work_dir.to_path_buf());
    // Windows get us backslashes slashes but Duckdb produces forward slashes
    let work_dir = work_dir.to_string_lossy().replace('\\', "/");

    let rt = build_runtime()?;
    rt.block_on(async {
        // Keep EXPLAIN plans independent of the host's CPU count.
        let mut options = VortexTableOptions::default();
        options.scan_v2 = scan_version.is_v2();
        let config = SessionConfig::default()
            .with_target_partitions(TEST_THREADS)
            .with_option_extension(options);
        let vortex_session = VortexSession::default();
        vortex_session.enable_edition(CORE_2026_08_3)?;
        // Needed for `vortex.duration` in `datafusion/13_duration.slt` (currently the only `UNSTABLE` member).
        vortex_session.enable_edition(UNSTABLE)?;
        let factory = Arc::new(VortexFormatFactory::new_with_session(vortex_session));
        let session_state_builder = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features()
            .with_table_factory(
                factory.get_ext().to_uppercase(),
                Arc::new(DefaultTableFactory::new()),
            );
        let mut session_state = session_state_builder.build();
        session_state.register_file_format(factory, false)?;
        // The workspace builds `datafusion` without the `nested_expressions` feature, so array
        // functions (e.g. `make_array`, `array_length`) are not registered by default. Register
        // them explicitly so SLT files can construct and query list columns.
        datafusion_functions_nested::register_all(&mut session_state)?;
        let session = SessionContext::new_with_state(session_state).enable_url_table();

        let mut runner = Runner::new(|| async {
            Ok(PathNormalizing::new(
                DataFusion::new(session.clone(), path.to_path_buf(), ProgressBar::hidden()),
                work_dir.clone(),
            ))
        });
        runner.set_var(WORK_DIR_VAR.to_string(), work_dir.clone());
        runner.set_var(
            TMP_FILE_VAR.to_string(),
            format!("{work_dir}/{TMP_FILE_NAME}"),
        );
        runner.add_label("datafusion");
        runner.with_column_validator(strict_column_validator);
        runner.with_normalizer(value_normalizer);
        runner.with_validator(df_value_validator);

        run_or_complete(&mut runner, path, mode, df_value_validator).await
    })
}

/// Runs or completes a single `.slt` file against DuckDB.
fn drive_duckdb(
    path: &Path,
    work_dir: &Path,
    mode: Mode,
    scan_version: ScanVersion,
) -> anyhow::Result<()> {
    reset_dir(work_dir)?;
    let _guard = WorkDirGuard::new(work_dir.to_path_buf());
    // Windows get us backslashes slashes but Duckdb produces forward slashes
    let work_dir = work_dir.to_string_lossy().replace('\\', "/");

    // Deliberately not a Tokio runtime. DuckDB scans drive Vortex's own runtime, and a Vortex
    // runtime driven from a thread inside `tokio::runtime::Runtime::block_on` loses the wakeups
    // that complete its I/O and stalls forever (#9817). `AsyncDB::run` for DuckDB is synchronous
    // and no DuckDB `.slt` uses the `sleep` or `system` directives, so nothing here needs Tokio.
    let rel = path.strip_prefix(SLT_ROOT.as_path()).unwrap_or(path);
    let threads = (!is_generated_dataset(rel)).then_some(TEST_THREADS);
    futures::executor::block_on(async {
        let scan_v2 = scan_version.is_v2();
        let mut runner = Runner::new(|| async {
            DuckDB::try_new_with_scan_v2(threads, scan_v2)
                .map(|db| PathNormalizing::new(db, work_dir.clone()))
        });
        runner.set_var(WORK_DIR_VAR.to_string(), work_dir.clone());
        runner.set_var(
            TMP_FILE_VAR.to_string(),
            format!("{work_dir}/{TMP_FILE_NAME}"),
        );
        runner.add_label("duckdb");
        runner.with_column_validator(strict_column_validator);
        runner.with_normalizer(value_normalizer);
        runner.with_validator(duckdb_validator);

        run_or_complete(&mut runner, path, mode, duckdb_validator).await
    })
}

/// Either validates `path` or rewrites its expected output, depending on `mode`.
async fn run_or_complete<D, M>(
    runner: &mut Runner<D, M>,
    path: &Path,
    mode: Mode,
    validator: sqllogictest::Validator,
) -> anyhow::Result<()>
where
    D: sqllogictest::runner::AsyncDB,
    M: sqllogictest::connection::MakeConnection<Conn = D>,
{
    runner
        .run_async(Record::Control(Control::Substitution(true)))
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    match mode {
        Mode::Run => runner
            .run_file_async(path)
            .await
            .map_err(|e| anyhow::anyhow!("{e}")),
        // Completion rewrites the file's expected output in place.
        Mode::Complete => runner
            .update_test_file(
                path,
                " ",
                validator,
                value_normalizer,
                strict_column_validator,
            )
            .await
            .map_err(|e| anyhow::anyhow!("{e}")),
    }
}

/// Determines which engines a file runs on from its `SLT_ROOT`-relative path:
/// a `duckdb/` directory is DuckDB-only, a `datafusion/` directory is DataFusion-only, else both.
fn engines_for(rel: &Path) -> (bool, bool) {
    let in_dir = |dir: &str| rel.components().any(|c| c.as_os_str() == dir);
    let datafusion = !in_dir("duckdb");
    let duckdb = !in_dir("datafusion");
    (datafusion, duckdb)
}

/// Suites whose tables come from a `generate_data.sh` script rather than the
/// test itself: the `slt/` subdirectory holding the suite, and a file whose
/// Vortex and Parquet versions both have to exist for the suite to run.
const GENERATED_DATASETS: &[(&str, &str)] = &[
    ("tpch", "tpch/data/lineitem"),
    ("tpcds", "tpcds/data/store_sales"),
    ("clickbench", "clickbench/data/hits"),
    ("statpopgen", "statpopgen/data/statpopgen"),
    ("job", "job/data/cast_info"),
];

/// Whether `rel` (relative to `SLT_ROOT`) belongs to one of the generated benchmark suites.
fn is_generated_dataset(rel: &Path) -> bool {
    GENERATED_DATASETS
        .iter()
        .any(|(dir, _)| rel.components().any(|c| c.as_os_str() == *dir))
}

/// Whether `rel` (relative to `SLT_ROOT`) belongs to a generated-data suite whose data is absent.
fn missing_generated_data(rel: &Path) -> bool {
    GENERATED_DATASETS.iter().any(|(dir, fixture)| {
        rel.components().any(|c| c.as_os_str() == *dir)
            && !["vortex", "parquet"]
                .into_iter()
                .all(|format| SLT_ROOT.join(format!("{fixture}.{format}")).exists())
    })
}

/// Rewrites the expected output of each file in place, completing from a single
/// reference engine per file (DuckDB for `duckdb/` files, DataFusion otherwise).
fn complete_files(args: &Arguments, files: &[PathBuf], slt_root: &Path) -> anyhow::Result<()> {
    for path in files {
        let rel = path.strip_prefix(slt_root).unwrap_or(path);
        if missing_generated_data(rel) {
            continue;
        }
        let name = rel.display().to_string();
        if let Some(filter) = &args.filter
            && !name.contains(filter)
        {
            continue;
        }

        // A `duckdb/` file completes from DuckDB; DataFusion is the reference for
        // everything else (including files that also run on DuckDB).
        if rel.components().any(|c| c.as_os_str() == "duckdb") {
            let test_name = format!("slt::duckdb::{name}");
            drive_duckdb(
                path,
                &work_dir_for(&test_name),
                Mode::Complete,
                ScanVersion::V1,
            )?;
        } else {
            let test_name = format!("slt::datafusion::{name}");
            drive_datafusion(
                path,
                &work_dir_for(&test_name),
                Mode::Complete,
                ScanVersion::V1,
            )?;
        }
        eprintln!("completed {name}");
    }
    Ok(())
}

fn main() -> anyhow::Result<ExitCode> {
    drop(
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init(),
    );
    let mut raw_args: Vec<String> = std::env::args().collect();
    // We remove the `--complete` flag that isn't standard before we pass the rest.
    let complete = {
        let flag = "--complete";
        let present = raw_args.iter().any(|arg| arg == flag);
        raw_args.retain(|arg| arg != flag);
        present
    };
    let mut args = Arguments::from_iter(raw_args);

    let mut files = list_files(SLT_ROOT.as_path())?;
    files.sort();

    if complete {
        complete_files(&args, &files, SLT_ROOT.as_path())?;
        return Ok(ExitCode::SUCCESS);
    }

    let mut trials = Vec::new();
    for path in files {
        let rel = path.strip_prefix(SLT_ROOT.as_path()).unwrap_or(&path);
        let (run_datafusion, run_duckdb) = engines_for(rel);
        // Generated-data trials (TPC-H, TPC-DS, ClickBench, StatPopGen, JOB) are ignored (rather
        // than removed) when the data is absent, so `--list` and the run summary
        // still account for them.
        let ignored = missing_generated_data(rel);
        let scan_versions: &[ScanVersion] = if is_generated_dataset(rel) {
            &[ScanVersion::V1]
        } else {
            &[ScanVersion::V1, ScanVersion::V2]
        };
        let name = rel.display().to_string();

        for &scan_version in scan_versions {
            let prefix = match scan_version {
                ScanVersion::V1 => "",
                ScanVersion::V2 => "scan_v2::",
            };

            if run_datafusion {
                let path = path.clone();
                let test_name = format!("slt::datafusion::{prefix}{name}");
                let work_dir = work_dir_for(&test_name);
                trials.push(
                    Trial::test(test_name, move || {
                        drive_datafusion(&path, &work_dir, Mode::Run, scan_version)
                            .map_err(|e| Failed::from(e.to_string()))
                    })
                    .with_ignored_flag(ignored),
                );
            }

            if run_duckdb {
                let path = path.clone();
                let test_name = format!("slt::duckdb::{prefix}{name}");
                let work_dir = work_dir_for(&test_name);
                trials.push(
                    Trial::test(test_name, move || {
                        drive_duckdb(&path, &work_dir, Mode::Run, scan_version)
                            .map_err(|e| Failed::from(e.to_string()))
                    })
                    .with_ignored_flag(ignored),
                );
            }
        }
    }

    if args.test_threads.is_none() && !args.list {
        let selected = trials
            .iter()
            .filter(|trial| !args.is_filtered_out(trial))
            .count();
        let cpus = get_available_parallelism().unwrap_or(1);
        args.test_threads = Some(selected.clamp(1, cpus));
    }

    Ok(sqllogictest::harness::run(&args, trials).exit_code())
}
