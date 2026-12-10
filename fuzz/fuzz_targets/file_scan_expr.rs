// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::scan_expr::run_file_scan_expr;

fuzz_target!(|data: &[u8]| -> Corpus {
    run_file_scan_expr(data, |file, projection, filter| {
        if let Some(filter) = &filter {
            tracing::debug!(%projection, %filter);
        } else {
            tracing::debug!(%projection);
        }
        file.scan()?
            .with_projection(projection)
            .with_some_filter(filter)
            .into_array_iter(&*RUNTIME)
    })
});
