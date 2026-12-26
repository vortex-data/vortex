// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::process::Command;

#[cfg(feature = "arrow")]
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

const CHILD_ENV: &str = "VORTEX_ERROR_FMT_CHILD";

/// Runs `body` in a fresh subprocess with `RUST_BACKTRACE` set to `backtrace`, because
/// `std::backtrace::Backtrace::capture` caches `RUST_BACKTRACE` / `RUST_LIB_BACKTRACE` once per
/// process and other tests in this binary construct `VortexError` values first under `cargo test`.
fn with_isolated_backtrace(
    test_name: &str,
    backtrace: &str,
    body: impl FnOnce(),
) -> VortexResult<()> {
    if env::var_os(CHILD_ENV).is_some() {
        body();
        return Ok(());
    }

    let exe = env::current_exe()?;
    let output = Command::new(exe)
        .args(["--exact", test_name, "--nocapture"])
        .env(CHILD_ENV, "1")
        .env("RUST_BACKTRACE", backtrace)
        .env_remove("RUST_LIB_BACKTRACE")
        .output()?;
    assert!(
        output.status.success(),
        "isolated test `{test_name}` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

#[test]
#[inline(never)]
fn test_basic_display() -> VortexResult<()> {
    with_isolated_backtrace("integration::fmt::test_basic_display", "1", || {
        let err = vortex_err!("this is bad");
        let display = err.to_string();

        assert!(
            display.contains("this is bad"),
            "should contain error message"
        );
        assert!(
            display.contains("Backtrace:"),
            "should contain backtrace header"
        );

        #[cfg(not(windows))] // for some reason, the windows backtrace is different
        assert!(
            display.contains("test_basic_display"),
            "backtrace should include test function"
        );
    })
}

#[cfg(feature = "arrow")]
#[test]
fn test_from_arrow_with_backtrace() -> VortexResult<()> {
    with_isolated_backtrace(
        "integration::fmt::test_from_arrow_with_backtrace",
        "1",
        || {
            let arrow_error = arrow_schema::ArrowError::NotYetImplemented(
                "This feature isn't implemented yet".to_string(),
            );

            let vx_error = VortexError::from(arrow_error);
            let display = vx_error.to_string();

            assert!(
                display.contains("Not yet implemented: This feature isn't implemented yet"),
                "should contain arrow error message"
            );
            assert!(
                display.contains("Backtrace:"),
                "should contain backtrace header"
            );
        },
    )
}

#[cfg(feature = "arrow")]
#[test]
fn test_from_arrow_no_backtrace() -> VortexResult<()> {
    with_isolated_backtrace(
        "integration::fmt::test_from_arrow_no_backtrace",
        "0",
        || {
            let arrow_error = arrow_schema::ArrowError::NotYetImplemented(
                "This feature isn't implemented yet".to_string(),
            );

            let vx_error = VortexError::from(arrow_error);
            let display = vx_error.to_string();

            assert!(
                display.contains("Not yet implemented: This feature isn't implemented yet"),
                "should contain arrow error message"
            );
            assert!(
                !display.contains("Backtrace:"),
                "should not contain backtrace when RUST_BACKTRACE=0"
            );
        },
    )
}
