// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The December 2026 core edition adding FixedSizeBinary.

use crate::Edition;
use crate::EditionDeclaration;
use crate::EditionId;
use crate::EditionMember;

/// The first December 2026 edition of the `core` family.
pub const CORE_2026_12_0: EditionId = EditionId::new("core", 2026, 12, 0);

/// The declaration of [`CORE_2026_12_0`] and the components that join the family at it.
pub static DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: CORE_2026_12_0,
        immutable: true,
        min_library_version: None,
    },
    added: &[EditionMember::array(&"vortex.fixed_size_binary")],
};
