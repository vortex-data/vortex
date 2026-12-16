// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::unwrap_used)]
// exit(1) + cargo:error= doesn't provide a double-traceback like panic!()
#![expect(clippy::exit)]

use std::env;
use std::fs;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::symlink;
#[cfg(windows)]
use std::os::windows::fs::symlink_dir as symlink;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::exit;

use bindgen::Abi;
use bindgen::callbacks::ParseCallbacks;

// You can substitute this URL for https://github.com/duckdb/duckdb/releases/download
// We use own infrastructure for testing pre-release and sanitizer builds.
const DUCKDB_RELEASES_URL: &str = "https://ci-builds.vortex.dev";

const DUCKDB_SOURCE_RELEASE_URL: &str = "https://github.com/duckdb/duckdb/archive/refs/tags";
const DUCKDB_SOURCE_COMMIT_URL: &str = "https://github.com/duckdb/duckdb/archive";
const DEFAULT_DUCKDB_VERSION: &str = "v2.0.0";

const BUILD_ARTIFACTS: [&str; 3] = ["libduckdb.dylib", "libduckdb.so", "libduckdb_static.a"];
const BUILD_MARKER: &str = ".vx-build-complete";
const DUCKDB_CACHE_DIR: &str = "vortex-duckdb-cache";
const EXTRACT_MARKER: &str = ".vx-extract-complete";
/// Marks a source tree extracted by [`extract_prebuilt_source`].
const PARTIAL_EXTRACT_MARKER: &str = ".vx-extract-partial-complete";

const SOURCE_FILES: [&str; 9] = [
    "cpp/vortex_duckdb.cpp",
    "cpp/copy_function.cpp",
    "cpp/expr.cpp",
    "cpp/spatial_overrides.cpp",
    "cpp/aggregate_fn_pushdown.cpp",
    "cpp/table_filter.cpp",
    "cpp/multi_file_reader.cpp",
    "cpp/table_function.cpp",
    "cpp/vector.cpp",
];

// Duckdb C API function we use.
// This lowers codegen'd src/cpp.rs by four times.
const DUCKDB_C_API_FUNCTIONS: [&str; 141] = [
    "duckdb_array_type_array_size",
    "duckdb_array_type_child_type",
    "duckdb_array_vector_get_child",
    "duckdb_client_context_try_get_current_setting",
    "duckdb_close",
    "duckdb_column_count",
    "duckdb_column_logical_type",
    "duckdb_column_name",
    "duckdb_column_type",
    "duckdb_config_count",
    "duckdb_connect",
    "duckdb_create_array_type",
    "duckdb_create_array_value",
    "duckdb_create_blob",
    "duckdb_create_bool",
    "duckdb_create_config",
    "duckdb_create_data_chunk",
    "duckdb_create_date",
    "duckdb_create_decimal",
    "duckdb_create_decimal_type",
    "duckdb_create_double",
    "duckdb_create_float",
    "duckdb_create_hugeint",
    "duckdb_create_int16",
    "duckdb_create_int32",
    "duckdb_create_int64",
    "duckdb_create_int8",
    "duckdb_create_list_type",
    "duckdb_create_list_value",
    "duckdb_create_logical_type",
    "duckdb_create_map_type",
    "duckdb_create_map_value",
    "duckdb_create_null_value",
    "duckdb_create_selection_vector",
    "duckdb_create_struct_type",
    "duckdb_create_struct_value",
    "duckdb_create_time",
    "duckdb_create_time_ns",
    "duckdb_create_timestamp",
    "duckdb_create_timestamp_ms",
    "duckdb_create_timestamp_ns",
    "duckdb_create_timestamp_s",
    "duckdb_create_timestamp_tz",
    "duckdb_create_timestamp_tz_ns",
    "duckdb_create_uint16",
    "duckdb_create_uint32",
    "duckdb_create_uint64",
    "duckdb_create_uint8",
    "duckdb_create_union_type",
    "duckdb_create_varchar_length",
    "duckdb_create_vector",
    "duckdb_data_chunk_get_column_count",
    "duckdb_data_chunk_get_size",
    "duckdb_data_chunk_get_vector",
    "duckdb_data_chunk_reset",
    "duckdb_data_chunk_set_size",
    "duckdb_data_chunk_to_string",
    "duckdb_data_chunk_verify",
    "duckdb_decimal_scale",
    "duckdb_decimal_width",
    "duckdb_destroy_client_context",
    "duckdb_destroy_config",
    "duckdb_destroy_data_chunk",
    "duckdb_destroy_logical_type",
    "duckdb_destroy_result",
    "duckdb_destroy_selection_vector",
    "duckdb_destroy_value",
    "duckdb_destroy_vector",
    "duckdb_disconnect",
    "duckdb_fetch_chunk",
    "duckdb_free",
    "duckdb_geometry_type_get_crs",
    "duckdb_get_blob",
    "duckdb_get_bool",
    "duckdb_get_config_flag",
    "duckdb_get_date",
    "duckdb_get_decimal",
    "duckdb_get_double",
    "duckdb_get_float",
    "duckdb_get_hugeint",
    "duckdb_get_int16",
    "duckdb_get_int32",
    "duckdb_get_int64",
    "duckdb_get_int8",
    "duckdb_get_list_child",
    "duckdb_get_list_size",
    "duckdb_get_struct_child",
    "duckdb_get_time",
    "duckdb_get_time_ns",
    "duckdb_get_timestamp",
    "duckdb_get_timestamp_ms",
    "duckdb_get_timestamp_ns",
    "duckdb_get_timestamp_s",
    "duckdb_get_timestamp_tz",
    "duckdb_get_timestamp_tz_ns",
    "duckdb_get_type_id",
    "duckdb_get_uhugeint",
    "duckdb_get_uint16",
    "duckdb_get_uint32",
    "duckdb_get_uint64",
    "duckdb_get_uint8",
    "duckdb_get_value_type",
    "duckdb_get_varchar",
    "duckdb_is_null_value",
    "duckdb_library_version",
    "duckdb_list_type_child_type",
    "duckdb_list_vector_get_child",
    "duckdb_list_vector_get_size",
    "duckdb_list_vector_reserve",
    "duckdb_list_vector_set_size",
    "duckdb_malloc",
    "duckdb_map_type_key_type",
    "duckdb_map_type_value_type",
    "duckdb_open",
    "duckdb_open_ext",
    "duckdb_query",
    "duckdb_result_error",
    "duckdb_row_count",
    "duckdb_rows_changed",
    "duckdb_selection_vector_get_data_ptr",
    "duckdb_set_config",
    "duckdb_string_t_data",
    "duckdb_string_t_length",
    "duckdb_struct_type_child_count",
    "duckdb_struct_type_child_name",
    "duckdb_struct_type_child_type",
    "duckdb_struct_vector_get_child",
    "duckdb_union_type_member_count",
    "duckdb_union_type_member_name",
    "duckdb_union_type_member_type",
    "duckdb_value_to_string",
    "duckdb_vector_assign_string_element",
    "duckdb_vector_assign_string_element_len",
    "duckdb_vector_ensure_validity_writable",
    "duckdb_vector_flatten",
    "duckdb_vector_get_column_type",
    "duckdb_vector_get_data",
    "duckdb_vector_get_validity",
    "duckdb_vector_reference_value",
    "duckdb_vector_reference_vector",
    "duckdb_vector_size",
];

const DUCKDB_C_API_HEADERS: [&str; 7] = [
    "cpp/include/vortex_duckdb.h",
    "cpp/include/expr.h",
    "cpp/include/spatial_overrides.h",
    "cpp/include/table_filter.h",
    "cpp/include/vector.h",
    "cpp/include/copy_function.h",
    "cpp/include/table_function.h",
];

const DOWNLOAD_MAX_RETRIES: i32 = 3;
const DOWNLOAD_TIMEOUT: u64 = 90;

#[derive(Debug)]
struct BindgenCargoCallbacks;

impl ParseCallbacks for BindgenCargoCallbacks {
    fn read_env_var(&self, key: &str) {
        println!("cargo:rerun-if-env-changed={key}");
    }

    fn header_file(&self, filename: &str) {
        println!("cargo:rerun-if-changed={filename}");
    }

    fn include_file(&self, _filename: &str) {
        // We do not want to let bindgen add DuckDB headers from OUT_DIR to Cargo's fingerprint.
        // Those files are extracted during this build script, so their mtimes are newer than
        // Cargo's build-script output timestamp and would force one extra
        // rebuild after a clean build.
    }
}

#[derive(Debug, Clone)]
enum DuckDBVersion {
    Release(String), // i.e. X.Y.Z. Download precompiled libraries from R2.
    Commit(String),  // Download precompiled libraries from R2, build from source on a miss.
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sanitizer {
    Address,
    Thread,
}

impl Sanitizer {
    fn from_env() -> Option<Self> {
        let enabled = env::var("CARGO_CFG_SANITIZE").unwrap_or_default();
        [Sanitizer::Address, Sanitizer::Thread]
            .into_iter()
            .find(|sanitizer| enabled.split(',').any(|name| name == sanitizer.name()))
    }

    fn name(self) -> &'static str {
        match self {
            Sanitizer::Address => "address",
            Sanitizer::Thread => "thread",
        }
    }

    fn flags(self) -> &'static [&'static str] {
        match self {
            Sanitizer::Address => &[
                "-fsanitize=address,undefined",
                "-fno-sanitize=vptr",
                "-fno-sanitize-recover=all",
            ],
            Sanitizer::Thread => &["-fsanitize=thread"],
        }
    }
}

impl std::fmt::Display for DuckDBVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DuckDBVersion::Release(v) => write!(f, "v{v}"),
            DuckDBVersion::Commit(c) => write!(f, "{c}"),
        }
    }
}

impl DuckDBVersion {
    /// Returns the name of the extracted source directory inside the zip archive.
    /// GitHub archives extract to `duckdb-{version}` for tags and `duckdb-{commit}` for commits.
    fn archive_inner_dir_name(&self) -> String {
        match self {
            DuckDBVersion::Release(v) => format!("duckdb-{v}"),
            DuckDBVersion::Commit(c) => format!("duckdb-{c}"),
        }
    }
}

impl From<&String> for DuckDBVersion {
    fn from(s: &String) -> Self {
        let s = s.trim();
        let version_str = s.strip_prefix('v').unwrap_or(s);
        let parts: Vec<&str> = version_str.split('.').collect();
        if parts.len() >= 2 && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
            DuckDBVersion::Release(version_str.to_owned())
        } else {
            DuckDBVersion::Commit(version_str.to_owned())
        }
    }
}

/// Returns false on a non-retryable client error (4xx) or after failing retries
fn try_download_url(url: &str, path: &Path) -> bool {
    if path.exists() {
        return true;
    }
    println!("cargo:info=Downloading DuckDB from {url}");

    let timeout_secs = env::var("CARGO_HTTP_TIMEOUT")
        .or_else(|_| env::var("HTTP_TIMEOUT"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DOWNLOAD_TIMEOUT);
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .build()
        .unwrap();

    for attempt in 1..=DOWNLOAD_MAX_RETRIES {
        match client.get(url).send() {
            Ok(response) if response.status().is_success() => {
                let bytes = response.bytes().unwrap().to_vec();
                fs::write(path, bytes).unwrap();
                println!("cargo:info=Downloaded to {url}");
                return true;
            }
            Ok(response) if response.status().is_server_error() => {
                let status = response.status();
                println!(
                    "cargo:warning=Download attempt \
                    {attempt}/{DOWNLOAD_MAX_RETRIES} failed: HTTP {status} for {url}"
                );
            }
            Err(e) => {
                println!(
                    "cargo:warning=Download attempt \
                    {attempt}/{DOWNLOAD_MAX_RETRIES} failed: {e}"
                );
            }
            // Client errors (4xx) are not retryable
            Ok(response) => {
                let status = response.status();
                println!("cargo:warning=Failed to download {url}: HTTP {status}");
                return false;
            }
        }

        if attempt < DOWNLOAD_MAX_RETRIES {
            let delay = std::time::Duration::from_secs(2u64.pow(attempt as u32));
            println!("cargo:warning=Retrying in {}s...", delay.as_secs());
            std::thread::sleep(delay);
        }
    }

    println!("cargo:warning=Failed to download {url} after {DOWNLOAD_MAX_RETRIES} attempts");
    false
}

fn download_url(url: &str, path: &Path) {
    if !try_download_url(url, path) {
        println!("cargo:error=Failed to download {url}");
        exit(1);
    }
}

fn env_true(key: &str) -> bool {
    env::var(key).is_ok_and(|v| matches!(v.as_str(), "1" | "true"))
}

fn duckdb_cache_root(out_dir: &Path) -> PathBuf {
    out_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(DUCKDB_CACHE_DIR)
}

fn clear_dir(dir: &Path) {
    if let Err(err) = fs::remove_dir_all(dir)
        && err.kind() != io::ErrorKind::NotFound
    {
        println!("cargo:error=Failed to clear {}: {err}", dir.display());
        exit(1);
    }
    fs::create_dir_all(dir).unwrap();
}

fn extract(archive: &Path, dest: &Path) {
    println!(
        "cargo:info=Extracting {} to {}",
        archive.display(),
        dest.display()
    );
    let file = fs::File::open(archive).unwrap();
    zip::ZipArchive::new(file).unwrap().extract(dest).unwrap();
}

/// Whether source path is needed to build against a prebuilt DuckDB
fn is_prebuilt_source_entry(path: &Path) -> bool {
    let mut components = path.components().map(|c| c.as_os_str());
    match components.next().and_then(|c| c.to_str()) {
        Some("src") => components.next().is_some_and(|c| c == "include"),
        Some("third_party") => components.nth(1).is_some_and(|c| c == "include"),
        Some("extension") => path.starts_with("extension/tpch/dbgen/queries"),
        _ => false,
    }
}

/// Extracts only the entries [`is_prebuilt_source_entry`] keeps.
fn extract_prebuilt_source(archive: &Path, dest: &Path) {
    println!(
        "cargo:info=Extracting the headers in {} to {}",
        archive.display(),
        dest.display()
    );
    let file = fs::File::open(archive).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        let Some(path) = entry.enclosed_name() else {
            continue;
        };
        // Skip the top-level `duckdb-<version>` directory.
        let mut components = path.components();
        components.next();
        if !is_prebuilt_source_entry(components.as_path()) {
            continue;
        }
        let out_path = dest.join(&path);
        if entry.is_dir() {
            fs::create_dir_all(&out_path).unwrap();
        } else if entry.is_file() {
            fs::create_dir_all(out_path.parent().unwrap()).unwrap();
            let mut out = fs::File::create(&out_path).unwrap();
            io::copy(&mut entry, &mut out).unwrap();
        }
    }
}

/// Download DuckDB library archive from R2 and extract it.
/// Return false if archive is not available or download failed
fn download_prebuilt(
    version: &DuckDBVersion,
    library_dir: &Path,
    target: &str,
    sanitizer: Option<Sanitizer>,
) -> bool {
    let (platform, arch) = match target {
        "aarch64-apple-darwin" | "x86_64-apple-darwin" => ("osx", "universal"),
        "x86_64-unknown-linux-gnu" => ("linux", "amd64"),
        "aarch64-unknown-linux-gnu" => ("linux", "arm64"),
        "x86_64-pc-windows-msvc" => ("windows", "amd64"),
        "aarch64-pc-windows-msvc" => ("windows", "arm64"),
        _ => {
            println!("cargo:error=Unsupported target {target}");
            exit(1);
        }
    };

    // This isn't exactly required, but a separate name IMO is better since
    // windows builds require static libs
    let archive_name = match sanitizer {
        Some(sanitizer) => format!("libduckdb-{platform}-{arch}-{}.zip", sanitizer.name()),
        None if platform == "windows" => format!("libduckdb-{platform}-{arch}-static.zip"),
        None => format!("libduckdb-{platform}-{arch}.zip"),
    };
    let url = format!("{DUCKDB_RELEASES_URL}/{version}/{archive_name}");
    let archive_path = library_dir.join(&archive_name);
    let extract_marker = library_dir.join(EXTRACT_MARKER);

    if extract_marker.exists() {
        drop(fs::remove_file(&archive_path));
        return true;
    }

    clear_dir(library_dir);
    if !try_download_url(&url, &archive_path) {
        return false;
    }

    extract(&archive_path, library_dir);
    fs::remove_file(&archive_path).unwrap();
    fs::write(&extract_marker, format!("{version}\n{target}\n")).unwrap();
    true
}

fn build_duckdb(version: &DuckDBVersion, duckdb_repo_dir: &Path, sanitizer: Option<Sanitizer>) {
    if let Err(e) = Command::new("make").arg("--version").output() {
        println!("cargo:error=make is required to build DuckDB: {e}");
        exit(1);
    }
    if let Err(e) = Command::new("ninja").arg("--version").output() {
        println!("cargo:error=ninja is required to build DuckDB: {e}");
        exit(1);
    }

    println!("cargo:info=Building DuckDB from source");
    let (asan_option, tsan_option) = match sanitizer {
        Some(Sanitizer::Address) => ("0", "0"),
        Some(Sanitizer::Thread) => ("1", "1"),
        None => ("1", "0"),
    };

    // If we're building from a commit we need to build some extensions
    // statically, otherwise DuckDB tries to load them from an http endpoint
    // with version 0.0.1 (all non-tagged builds) which doesn't exist.
    let (static_extensions, link_extensions) = match (version, sanitizer) {
        (_, Some(_)) => ("parquet;tpch;tpcds;icu", "1"),
        (DuckDBVersion::Release(_), None) => ("parquet", "0"),
        // tpch/tpcds/parquet needed for benchmarks
        // icu needed for timestamptz tests
        // httpfs needed for s3 write test
        (DuckDBVersion::Commit(_), None) => ("parquet;tpch;tpcds;icu;httpfs", "1"),
    };

    let envs = [
        ("GEN", "ninja"),
        ("DISABLE_SANITIZER", asan_option),
        ("THREADSAN", tsan_option),
        ("BUILD_SHELL", "false"),
        ("BUILD_UNITTESTS", "false"),
        ("ENABLE_UNITTEST_CPP_TESTS", "false"),
        ("BUILD_EXTENSIONS", static_extensions),
        ("LINK_CORE_EXTENSIONS", link_extensions),
    ];

    let mut make = Command::new("make");
    make.current_dir(duckdb_repo_dir).envs(envs);
    if let Some(sanitizer) = sanitizer {
        make.env("RELEASE_SANITIZER", "1")
            .env("DISABLE_UBSAN", "1")
            .env("DISABLE_SHELL", "1")
            .env("DISABLE_CPP_UNITTESTS", "1")
            .env(
                "EXTRA_CMAKE_VARIABLES",
                // jemalloc allocations aren't accounted by asan
                "-DBUILD_UNITTESTS=0 -DENABLE_JEMALLOC=0",
            )
            .env("CXXFLAGS", sanitizer.flags().join(" "));
        for (key, compiler) in [("CC", "clang"), ("CXX", "clang++")] {
            if env::var_os(key).is_none() {
                make.env(key, compiler);
            }
        }
        if let DuckDBVersion::Release(_) = version {
            make.env("OVERRIDE_GIT_DESCRIBE", version.to_string());
        }
    }
    let output = make.output().unwrap();
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("cargo:error=Failed to build DuckDB:\nstdout: {stdout}\nstderr: {stderr}");
        exit(1);
    }

    println!("cargo:info=DuckDB build completed");
}

fn try_build_duckdb(
    source_dir: &Path,
    library_dir: &Path,
    version: &DuckDBVersion,
    build_type: &str,
    sanitizer: Option<Sanitizer>,
) {
    let repo_dir = source_dir.join(version.archive_inner_dir_name());
    let library_marker = library_dir.join(BUILD_MARKER);
    if library_marker.exists() {
        return;
    }

    build_duckdb(version, &repo_dir, sanitizer);
    clear_dir(library_dir);

    let build_src_dir = repo_dir.join("build").join(build_type).join("src");
    let mut found_artifact = false;
    for artifact in BUILD_ARTIFACTS {
        let src = build_src_dir.join(artifact);
        if !src.exists() {
            continue;
        }
        let dest = library_dir.join(artifact);
        fs::copy(&src, &dest).unwrap();
        found_artifact = true;
    }

    if !found_artifact {
        let artifacts = BUILD_ARTIFACTS.join(",");
        println!("cargo:error=Failed to find any of {artifacts} after build");
        exit(1);
    }
    fs::write(&library_marker, format!("{version}\n{build_type}\n")).unwrap();
}

fn prepare_source(version: &DuckDBVersion, cache_root: &Path, source_dir: &Path, full: bool) {
    let source_archive_url = match version {
        DuckDBVersion::Release(v) => format!("{DUCKDB_SOURCE_RELEASE_URL}/v{v}.zip"),
        DuckDBVersion::Commit(c) => format!("{DUCKDB_SOURCE_COMMIT_URL}/{c}.zip"),
    };
    let extract_marker = source_dir.join(EXTRACT_MARKER);
    let partial_extract_marker = source_dir.join(PARTIAL_EXTRACT_MARKER);
    let source_archive_path = cache_root.join(format!("duckdb-source-{version}.zip"));
    if extract_marker.exists() || (!full && partial_extract_marker.exists()) {
        drop(fs::remove_file(&source_archive_path));
        return;
    }
    download_url(&source_archive_url, &source_archive_path);
    clear_dir(source_dir);
    if full {
        extract(&source_archive_path, source_dir);
        fs::write(&extract_marker, version.to_string()).unwrap();
    } else {
        extract_prebuilt_source(&source_archive_path, source_dir);
        fs::write(&partial_extract_marker, version.to_string()).unwrap();
    }
    fs::remove_file(&source_archive_path).unwrap();
}

/// Generate rust functions with bindgen from C sources.
fn bindgen_c2rust(crate_dir: &Path, duckdb_include_dir: &Path) {
    let mut builder = bindgen::Builder::default()
        .headers(DUCKDB_C_API_HEADERS)
        .override_abi(Abi::CUnwind, ".*")
        .raw_line("#![allow(dead_code)]")
        .raw_line("#![allow(non_camel_case_types)]")
        .raw_line("#![allow(non_upper_case_globals)]")
        .raw_line("#![allow(non_snake_case)]")
        .raw_line("#![allow(clippy::absolute_paths)]")
        .raw_line("#![allow(clippy::suspicious_doc_comments)]")
        .raw_line("#![allow(clippy::enum_variant_names)]")
        .allowlist_function("duckdb_vx_.*")
        .allowlist_type("duckdb_vx_.*")
        .allowlist_type("DUCKDB_VX_.*")
        .allowlist_var("DUCKDB_VX_.*")
        // Two types read from raw vector data
        .allowlist_type("duckdb_list_entry")
        .allowlist_type("duckdb_column_statistics")
        // Add the #[must_use] attribute to FFI functions that return results.
        .must_use_type("duckdb_state")
        .rustified_enum("duckdb_state")
        .rustified_enum("DUCKDB_VX_EXPR_CLASS")
        .rustified_enum("DUCKDB_VX_EXPR_TYPE")
        .rustified_enum("DUCKDB_VX_TABLE_FILTER_TYPE")
        .rustified_non_exhaustive_enum("DUCKDB_TYPE")
        .size_t_is_usize(true)
        .clang_arg(format!("-I{}", duckdb_include_dir.display()))
        .clang_arg(format!("-I{}", crate_dir.join("cpp/include").display()))
        .generate_comments(true)
        .parse_callbacks(Box::new(BindgenCargoCallbacks));

    for function in DUCKDB_C_API_FUNCTIONS {
        builder = builder.allowlist_function(function);
    }

    let bindings = builder.generate();

    let bindings = match bindings {
        Ok(b) => b,
        Err(e) => {
            println!("cargo:error=Failed to generate Rust bindings: {e}");
            exit(1);
        }
    };
    let out_path = crate_dir.join("src/cpp.rs");
    if let Err(e) = fs::write(&out_path, bindings.to_string()) {
        println!("cargo:error=Failed to write Rust bindings: {e}");
        exit(1);
    }
}

/// Generate libvortex_duckdb.*
fn compile_cpp(duckdb_include_dir: &Path, sanitizer: Option<Sanitizer>) {
    let mut build = cc::Build::new();

    if let Some(sanitizer) = sanitizer {
        build.flags(sanitizer.flags());
    }

    let has_debuginfo = env::var("DEBUG")
        .map(|v| !matches!(v.as_str(), "false" | "0" | "none" | ""))
        .unwrap_or(false);
    if env_true("VX_DUCKDB_DEBUG") || has_debuginfo {
        build.define("DEBUG", None);
    } else {
        build.define("NDEBUG", None);
    }

    if build.get_compiler().is_like_msvc() {
        build.flag("/W4").flag("/EHsc").include(duckdb_include_dir);
    } else {
        build
            .flags(["-Wall", "-Wextra", "-Wpedantic", "-Werror"])
            // We don't want compiler warnings inside duckdb headers, pass as flags
            .flag("-isystem")
            .flag(duckdb_include_dir);
    }

    build.std("c++20").cpp(true);

    if let Some(root) = duckdb_include_dir.parent().and_then(Path::parent) {
        let third_party = root.join("third_party");
        if let Ok(entries) = fs::read_dir(&third_party) {
            for entry in entries.flatten() {
                let include = entry.path().join("include");
                if include.is_dir() {
                    if build.get_compiler().is_like_msvc() {
                        build.include(include);
                    } else {
                        build.flag("-isystem").flag(include);
                    }
                }
            }
        }
    }

    build
        .include("include")
        .include("cpp/include")
        .files(SOURCE_FILES)
        .compile("vortex-duckdb-extras");
    for e in SOURCE_FILES {
        println!("cargo:rerun-if-changed={e}");
    }
}

/// Generate include/vortex.h from rust sources
fn cbindgen_rust2c(crate_dir: &Path) {
    let header = crate_dir.join("include/vortex.h");
    let output = cbindgen::Builder::new()
        .with_config(cbindgen::Config::from_file(crate_dir.join("cbindgen.toml")).unwrap())
        .with_crate(crate_dir)
        .with_no_includes()
        .generate();
    match output {
        Ok(bindings) => bindings.write_to_file(&header),
        Err(e) => {
            println!("cargo:error=Failed to generate cbindgen bindings for vortex.h: {e}");
            exit(1);
        }
    };

    let mut cmd = Command::new("clang-format");
    let format = cmd.arg("-i").arg("--style=file").arg(&header);
    if let Ok(status) = format.status() {
        if !status.success() {
            println!("cargo:warning=clang-format exited with status {status}");
        }
    } else {
        println!("cargo:warning=clang-format not found, skipping formatting of generated header");
    }
}

fn git(crate_dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(crate_dir)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let stdout = stdout.trim();
    (!stdout.is_empty()).then(|| stdout.to_owned())
}

fn vortex_version(crate_dir: &Path) {
    println!("cargo:rerun-if-env-changed=VORTEX_VERSION");
    let version = env::var("VORTEX_VERSION")
        .ok()
        .filter(|version| !version.is_empty())
        // If this commit belongs to a tag
        .or_else(|| git(crate_dir, &["describe", "--tags", "--exact-match", "HEAD"]))
        // If this commit doesn't belong to a tag
        .or_else(|| git(crate_dir, &["rev-parse", "HEAD"]))
        // No version, can't build
        .unwrap();
    println!("cargo:rustc-env=VORTEX_VERSION={version}");
}

fn main() {
    println!("cargo:rerun-if-changed=cpp/include");
    println!("cargo:rerun-if-env-changed=VX_DUCKDB_DEBUG");
    println!("cargo:rerun-if-env-changed=DEBUG");
    println!("cargo:rerun-if-env-changed=CARGO_HTTP_TIMEOUT");
    println!("cargo:rerun-if-env-changed=HTTP_TIMEOUT");
    println!("cargo:rerun-if-env-changed=TARGET");

    println!("cargo:rustc-check-cfg=cfg(duckdb_release)");

    // These two variables are set in duckdb-vortex's CI. Don't download
    // duckdb if they are present
    println!("cargo:rerun-if-env-changed=DUCKDB_SOURCE_DIR");
    println!("cargo:rerun-if-env-changed=DUCKDB_VERSION");

    // sanity check that either none or both are provided
    assert_eq!(
        env::var("DUCKDB_VERSION").is_ok(),
        env::var("DUCKDB_SOURCE_DIR").is_ok()
    );
    // If variables are not set, we are either running locally or
    // in vortex's CI.

    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    vortex_version(&crate_dir);
    if let Some(source_dir) = env::var_os("DUCKDB_SOURCE_DIR") {
        let source_dir = PathBuf::from(source_dir);
        let duckdb_include_dir = source_dir.join("src").join("include");
        println!(
            "cargo:info=Using DuckDB source from DUCKDB_SOURCE_DIR={}",
            source_dir.display()
        );
        bindgen_c2rust(&crate_dir, &duckdb_include_dir);
        cbindgen_rust2c(&crate_dir);
        compile_cpp(&duckdb_include_dir, Sanitizer::from_env());
        return;
    }

    let version = env::var("DUCKDB_VERSION")
        // You can also change this version to a commit hash
        .unwrap_or_else(|_| DEFAULT_DUCKDB_VERSION.to_owned());
    let version = DuckDBVersion::from(&version);
    match &version {
        DuckDBVersion::Release(v) => {
            println!("cargo:info=Using DuckDB release version: {v}");
            println!("cargo:rustc-cfg=duckdb_release");
        }
        DuckDBVersion::Commit(c) => println!("cargo:info=Using DuckDB commit: {c}"),
    }

    let duckdb_dir = crate_dir.join("duckdb");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let cache_root = duckdb_cache_root(&out_dir);
    fs::create_dir_all(&cache_root).unwrap();

    let debug_duckdb = env_true("VX_DUCKDB_DEBUG");
    let build_type = if debug_duckdb { "debug" } else { "release" };
    let sanitizer = Sanitizer::from_env();
    let sanitizer_suffix = sanitizer.map_or(String::new(), |s| format!("-{}", s.name()));

    let source_dir = cache_root.join(format!("duckdb-source-{version}"));
    let inner_dir = source_dir.join(version.archive_inner_dir_name());
    // Only building DuckDB from source needs the whole tree.
    let needs_full_source = debug_duckdb || matches!(version, DuckDBVersion::Commit(_));
    prepare_source(&version, &cache_root, &source_dir, needs_full_source);

    drop(fs::remove_file(&duckdb_dir));
    drop(fs::remove_dir_all(&duckdb_dir));
    symlink(&source_dir, &duckdb_dir).unwrap();

    println!("cargo:info=building DuckDB in {build_type} mode");

    // windows builds should be separate entries in the cache as they use
    // static libraries
    let prebuilt_kind = if target.contains("windows") {
        "static-prebuilt"
    } else {
        "prebuilt"
    };
    let prebuilt_library_dir = cache_root.join(format!(
        "duckdb-lib-{version}-{target}-{prebuilt_kind}{sanitizer_suffix}"
    ));
    let source_library_dir = cache_root.join(format!(
        "duckdb-lib-{version}-{target}-{build_type}{sanitizer_suffix}"
    ));

    let library_dir = if debug_duckdb {
        try_build_duckdb(
            &source_dir,
            &source_library_dir,
            &version,
            build_type,
            sanitizer,
        );
        source_library_dir
    } else if download_prebuilt(&version, &prebuilt_library_dir, &target, sanitizer) {
        prebuilt_library_dir
    } else if matches!(version, DuckDBVersion::Release(_)) && sanitizer.is_none() {
        println!("cargo:error=DuckDB release {version} not available in R2");
        exit(1);
    } else {
        println!("cargo:info=DuckDB {version} not in R2, building from source");
        prepare_source(&version, &cache_root, &source_dir, true);
        try_build_duckdb(
            &source_dir,
            &source_library_dir,
            &version,
            build_type,
            sanitizer,
        );
        source_library_dir
    };

    let library_dir_str = library_dir.display();
    println!("cargo:rustc-link-search=native={library_dir_str}");
    if target.contains("windows") {
        // If we got here, we're not building inside duckdb-vortex.
        // Running tests under Linux requires linking a single .so because ELF
        // has public visibility by default. Windows, however, has multiple
        // static libraries each exporting a subset of symbols we need
        println!("cargo:rustc-link-lib=static=duckdb_loadable_extensions");
        println!("cargo:rustc-link-lib=static=duckdb_httplib");
        println!("cargo:rustc-link-lib=static=core_functions_extension");
        println!("cargo:rustc-link-lib=static=icu_extension");
        println!("cargo:rustc-link-lib=static=duckdb_static");
        // We also need symbols from standard library runtime
        println!("cargo:rustc-link-lib=libcpmt");
        // And this is needed by duckdb_static
        println!("cargo:rustc-link-lib=rstrtmgr");
    } else {
        println!("cargo:rustc-link-lib=dylib=duckdb");

        // Set rpath for binaries built directly from this crate. This is not
        // inherited by downstream crates.
        println!("cargo:rustc-link-arg=-Wl,-rpath,{library_dir_str}");
    }

    println!("cargo:lib_dir={library_dir_str}");

    let duckdb_include_dir = inner_dir.join("src").join("include");
    bindgen_c2rust(&crate_dir, &duckdb_include_dir);
    cbindgen_rust2c(&crate_dir);
    compile_cpp(&duckdb_include_dir, sanitizer);
}
