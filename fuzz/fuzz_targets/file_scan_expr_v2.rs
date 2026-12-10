// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex::layout::scan::v2::ScanBuilder;
use vortex_file::v2::ScanDriver;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::scan_expr::run_file_scan_expr;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::session::RuntimeSessionExt;

fuzz_target!(|data: &[u8]| -> Corpus {
    run_file_scan_expr(data, |file, projection, filter| {
        if let Some(filter) = &filter {
            tracing::debug!(%projection, %filter);
        } else {
            tracing::debug!(%projection);
        }
        let scan = ScanBuilder::new(SESSION.clone(), file.scan_file())
            .with_projection(projection)
            .with_some_filter(filter);
        let driver = ScanDriver::new(SESSION.handle(), 2, true);
        Ok(RUNTIME.block_on_stream(driver.run(scan)))
    })
});
