// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use std::slice;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex_error::vortex_panic;
use vortex_fuzz::array::FuzzArrayAction;
use vortex_fuzz::array::run_fuzz_action;

#[unsafe(no_mangle)]
unsafe extern "C" fn LLVMFuzzerTestOneInput(data: *const u8, size: usize) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(data, size) };
    let Ok(action) = FuzzArrayAction::arbitrary(&mut Unstructured::new(bytes)) else {
        return -1;
    };
    match run_fuzz_action(action) {
        Ok(true) => 0,
        Ok(false) => -1,
        Err(e) => vortex_panic!("{e}"),
    }
}
