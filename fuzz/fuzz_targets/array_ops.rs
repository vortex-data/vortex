// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]
#![expect(clippy::unwrap_used)]

use std::str::FromStr;

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;
use vortex_error::vortex_panic;
use vortex_fuzz::array::FuzzArrayAction;
use vortex_fuzz::array::run_fuzz_action;
use vortex_fuzz::init_tracing;

fuzz_target!(
    init: init_tracing(),
    |fuzz_action: FuzzArrayAction| -> Corpus {
    match run_fuzz_action(fuzz_action) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!("{e}"),
    }
});
