// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The rolling `preview` edition for opt-in components awaiting adoption into `core`.
//!
//! Writers can exercise settled wire contracts before the default writer adopts them.

use crate::Edition;
use crate::EditionDeclaration;
use crate::EditionFamily;
use crate::EditionId;
use crate::EditionMember;

/// The `preview` family: tested opt-in components not yet available by default.
pub static FAMILY: EditionFamily = EditionFamily {
    name: "preview",
    origin: "vortex",
    doc: "Opt-in components with settled wire contracts enter preview for broader testing. \
The preview edition never freezes. Components join core with the same IDs and wire contracts. \
Formats whose contracts are still changing belong in unstable.",
};

/// The rolling edition for testing components before they enter `core`.
pub const PREVIEW: EditionId = EditionId::undated(FAMILY.name);

/// The components available to writers that enable [`PREVIEW`].
pub static DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: PREVIEW,
        immutable: false,
        min_library_version: None,
    },
    added: &[
        EditionMember::array(&"fastlanes.delta"),
        EditionMember::array(&"vortex.decimal_byte_parts.v2"),
        EditionMember::array(&"vortex.fixed_size_binary"),
        EditionMember::array(&"vortex.widen"),
        EditionMember::aggregate(&"vortex.uncompressed_size_in_bytes"),
    ],
};
