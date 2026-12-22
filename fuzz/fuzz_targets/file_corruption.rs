// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_array::ExecutionCtx;
use vortex_array::RecursiveCanonical;
use vortex_error::VortexResult;
use vortex_file::OpenOptionsSessionExt;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::corruption::run_prepared_corruption;
use vortex_fuzz::init_tracing;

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

fuzz_target!(
    init: init_tracing(),
    |data: &[u8]| -> Corpus { run_prepared_corruption(data, read_corrupted) });
