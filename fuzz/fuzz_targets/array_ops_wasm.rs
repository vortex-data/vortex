// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use std::slice;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex_error::vortex_panic;
use vortex_fuzz::array::Input;
use vortex_fuzz::array::fuzz;

#[unsafe(no_mangle)]
unsafe extern "C" fn LLVMFuzzerTestOneInput(data: *const u8, size: usize) -> i32 {
    let bytes = unsafe { slice::from_raw_parts(data, size) };
    let Ok(input) = Input::arbitrary(&mut Unstructured::new(bytes)) else {
        return -1;
    };
    match fuzz(input) {
        Ok(true) => 0,
        Ok(false) => -1,
        Err(e) => vortex_panic!(e),
    }
}
