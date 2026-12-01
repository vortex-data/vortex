// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_array::ExecutionCtx;
use vortex_array::RecursiveCanonical;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_file::OpenOptionsSessionExt;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::corruption::FuzzFileCorruption;
use vortex_fuzz::corruption::run_file_corruption;

fn read_corrupted(ctx: &mut ExecutionCtx, file: Vec<u8>) -> VortexResult<()> {
    let iter = SESSION
        .open_options()
        .open_buffer(file)?
        .scan()?
        .into_array_iter(&*RUNTIME)?;
    for batch in iter {
        let _canonical = batch?.execute::<RecursiveCanonical>(ctx);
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
