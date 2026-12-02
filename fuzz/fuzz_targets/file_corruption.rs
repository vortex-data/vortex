// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::fuzz_target;
use vortex_array::ExecutionCtx;
use vortex_array::RecursiveCanonical;
use vortex_error::VortexResult;
use vortex_file::OpenOptionsSessionExt;
use vortex_fuzz::RUNTIME;
use vortex_fuzz::SESSION;
use vortex_fuzz::corruption::run_prepared_corruption;

fn read_corrupted(ctx: &mut ExecutionCtx, file: Vec<u8>, mut unread_rows: u64) -> VortexResult<()> {
    let iter = SESSION
        .open_options()
        .open_buffer(file)?
        .scan()?
        .into_array_iter(&*RUNTIME)?;

    // A corrupted row count can declare up to `u64::MAX` rows. Stop once the lazy scan has
    // returned more rows than the original file held.
    for batch in iter {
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

fuzz_target!(|data: &[u8]| run_prepared_corruption(data, read_corrupted));
