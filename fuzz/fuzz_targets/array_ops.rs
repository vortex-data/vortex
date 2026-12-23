// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_error::vortex_panic;
use vortex_fuzz::array::Input;
use vortex_fuzz::array::fuzz;
use vortex_fuzz::init_tracing;

fuzz_target!(
    init: init_tracing(),
    |input: Input| -> Corpus {
    match fuzz(input) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!(e),
    }
});
