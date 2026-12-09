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

// Cap rows and batches drained per corrupted scan so a valid zero-byte layout (such as an empty
// struct or constant array) with a bit-flipped huge `row_count` still exercises planning,
// chunking, and decoding of the leading chunks without timing out the fuzzer.
const MAX_SCANNED_ROWS: usize = 256 * 1024;
const MAX_SCANNED_BATCHES: usize = 1024;

fn read_corrupted(ctx: &mut ExecutionCtx, file: Vec<u8>) -> VortexResult<()> {
    let file = SESSION.open_options().open_buffer(file)?;
    let scan = ScanBuilder::new(SESSION.clone(), file.scan_file());
    let stream = ScanDriver::new(RUNTIME.handle(), 1, true).run(scan);
    let mut rows_read = 0usize;
    for (batches_read, batch) in RUNTIME.block_on_stream(stream).enumerate() {
        let batch = batch?;
        rows_read = rows_read.saturating_add(batch.len());
        let _canonical = batch.execute::<RecursiveCanonical>(ctx);
        if rows_read >= MAX_SCANNED_ROWS || batches_read + 1 >= MAX_SCANNED_BATCHES {
            break;
        }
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
