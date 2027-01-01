// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The rolling `unstable` edition for experimental components with mutable wire contracts.
//!
//! Vortex and third-party plugins share this edition while their formats are under development.

use crate::Edition;
use crate::EditionDeclaration;
use crate::EditionFamily;
use crate::EditionId;
use crate::EditionMember;

/// The shared family for experimental components, including third-party plugins.
pub static FAMILY: EditionFamily = EditionFamily {
    name: "unstable",
    origin: "vortex",
    doc: "Opt-in experimental formats in a draft edition that never freezes, so they have no \
compatibility guarantee. Membership and wire contracts may change under existing IDs. Plugins \
can register additional members using ordinary edition inclusions. Settled formats move into \
preview or a plugin edition before freezing; earlier experimental files acquire no compatibility \
guarantee.",
};

/// The rolling edition for experimental formats with no compatibility guarantee.
pub const UNSTABLE: EditionId = EditionId::undated(FAMILY.name);

/// The edition declaration that lets plugins add experimental formats to [`UNSTABLE`].
///
/// It also holds the Vortex-maintained formats whose wire contracts are still being settled.
pub static DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: UNSTABLE,
        immutable: false,
        min_library_version: None,
    },
    added: &[
        EditionMember::aggregate(&"vortex.approx_distinct.hll"),
        EditionMember::aggregate(&"vortex.variant_keys"),
        EditionMember::array(&"vortex.binned"),
        EditionMember::array(&"vortex.bitmap_indices"),
        EditionMember::array(&"vortex.patched.bool"),
        EditionMember::array(&"vortex.patched.float"),
        EditionMember::array(&"vortex.patched.integer"),
        EditionMember::array(&"vortex.piecewise-sequence"),
        EditionMember::array(&"vortex.pivco"),
        EditionMember::dtype(&"vortex.duration"),
        EditionMember::dtype(&"vortex.enum"),
        EditionMember::layout(&"vortex.variant"),
        EditionMember::layout(&"vortex.zoned.v2"),
    ],
};
