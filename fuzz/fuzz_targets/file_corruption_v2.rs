// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex::layout::scan::v2::ScanBuilder;
use vortex::scan::execution::driver::ScanDriver;
use vortex_array::ExecutionCtx;
use vortex_array::RecursiveCanonical;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_file::OpenOptionsSessionExt;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::corruption::FuzzFileCorruption;
use vortex_fuzz::corruption::run_file_corruption;
use vortex_io::runtime::BlockingRuntime;

fn read_corrupted(ctx: &mut ExecutionCtx, file: Vec<u8>, mut unread_rows: u64) -> VortexResult<()> {
    let file = SESSION.open_options().open_buffer(file)?;
    let scan = ScanBuilder::new(SESSION.clone(), file.scan_file());
    let stream = ScanDriver::new(RUNTIME.handle(), 1, true).run(scan);

    for batch in RUNTIME.block_on_stream(stream) {
        let batch = batch?;
        let batch_rows = batch.len() as u64;
        let _canonical = batch.execute::<RecursiveCanonical>(ctx);

        let Some(rest) = unread_rows.checked_sub(batch_rows) else {
            return Ok(());
        };
        unread_rows = rest;
    }

    Ok(())
}

fuzz_target!(|input: FuzzFileCorruption| -> Corpus {
    match run_file_corruption(input, read_corrupted) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!("{e}"),
    }
});
