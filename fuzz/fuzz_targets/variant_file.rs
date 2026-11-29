// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![no_main]

use libfuzzer_sys::fuzz_target;
use vortex_error::VortexExpect;
use vortex_fuzz::FuzzVariantFile;
use vortex_fuzz::run_variant_file_roundtrip;

fuzz_target!(|case: FuzzVariantFile| {
    run_variant_file_roundtrip(case).vortex_expect("valid Variant chunks should round-trip");
});
