// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The opt-in edition for formats awaiting adoption into `core`.
//!
//! Once a format's wire contract is settled, it moves from [`crate::UNSTABLE`] to [`PREVIEW`]
//! for broader testing. It keeps its ID and wire contract when it joins `core`.

use crate::Edition;
use crate::EditionDeclaration;
use crate::EditionFamily;
use crate::EditionId;
use crate::EditionMember;

/// The family containing the single [`PREVIEW`] edition.
pub static FAMILY: EditionFamily = EditionFamily {
    name: "preview",
    origin: "vortex",
    doc: "Opt-in formats with settled wire contracts awaiting adoption into core. PREVIEW never \
freezes. Its membership can change as formats leave UNSTABLE for broader testing and join core \
with the same IDs and wire contracts.",
};

/// The opt-in preview edition. Its ID stays fixed as its membership changes.
pub const PREVIEW: EditionId = EditionId::new("preview", 2026, 11, 0);

/// The formats currently available in [`PREVIEW`].
pub static DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: PREVIEW,
        immutable: false,
        min_library_version: None,
    },
    added: &[
        EditionMember::array(&"fastlanes.delta"),
        EditionMember::array(&"vortex.decimal_byte_parts.v2"),
        EditionMember::array(&"vortex.widen"),
        EditionMember::aggregate(&"vortex.uncompressed_size_in_bytes"),
    ],
};
