// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Integration tests for [`vortex_btrblocks::BtrBlocksCompressor`].

#![allow(clippy::cast_possible_truncation, clippy::tests_outside_test_module)]

use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

fn core_2026_08_3_session() -> VortexSession {
    let session = VortexSession::empty().with::<EditionSession>();
    for family in EDITION_FAMILIES {
        session
            .editions()
            .declare_family(family)
            .vortex_expect("first-party edition family");
    }
    for declaration in EDITION_DECLARATIONS {
        session
            .register_edition(declaration)
            .vortex_expect("first-party edition");
    }
    session
        .enable_edition(CORE_2026_08_3)
        .vortex_expect("core edition is registered");
    session
}

mod compressor {
    mod bitpacking_config;
    mod decimal_config;
    mod for_config;
    mod hegel_compressor;
    mod string_dict_selection;
}
