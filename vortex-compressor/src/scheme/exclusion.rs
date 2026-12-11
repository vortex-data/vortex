// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exclusion rules that keep incompatible schemes out of a cascade chain.

use crate::scheme::SchemeId;

/// Selects which children of a cascading scheme a rule applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildSelection {
    /// Rule applies to all children.
    All,
    /// Rule applies to a single child.
    One(usize),
    /// Rule applies to multiple specific children.
    Many(&'static [usize]),
}

impl ChildSelection {
    /// Returns `true` if this selection includes the given child index.
    pub fn contains(&self, child_index: usize) -> bool {
        match self {
            ChildSelection::All => true,
            ChildSelection::One(idx) => *idx == child_index,
            ChildSelection::Many(indices) => indices.contains(&child_index),
        }
    }
}

/// Push rule: declared by a cascading scheme to exclude another scheme from the subtree
/// rooted at the specified children.
///
/// Use this when the declaring scheme (the ancestor) knows about the excluded scheme. For example,
/// `ZigZag` excludes `Dict` from all its children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescendantExclusion {
    /// The scheme to exclude from descendants.
    pub excluded: SchemeId,
    /// Which children of the declaring scheme this rule applies to.
    pub children: ChildSelection,
}

/// How far down the cascade chain an [`AncestorExclusion`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AncestorScope {
    /// Applies anywhere in the subtree under the matching ancestor child.
    #[default]
    AnyAncestor,
    /// Applies only when the matching ancestor child is the immediate parent.
    DirectParent,
}

/// Pull rule: declared by a scheme to exclude itself when a matching ancestor is in the
/// cascade chain.
///
/// Use this when the excluded scheme (the descendant) knows about the ancestor. For example,
/// `Sequence` excludes itself anywhere under `IntDict`'s codes child, while `Delta` excludes
/// itself only directly on `IntDict`'s codes child so deeper monotone descendants (such as
/// `RunEnd` ends or `RLE` indices) remain eligible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AncestorExclusion {
    /// The ancestor scheme that makes the declaring scheme ineligible.
    pub ancestor: SchemeId,
    /// Which children of the ancestor this rule applies to.
    pub children: ChildSelection,
    /// Whether this rule applies to the entire subtree or only to the immediate parent.
    pub scope: AncestorScope,
}

impl AncestorExclusion {
    /// Excludes the declaring scheme anywhere in the subtree under `ancestor`'s selected children.
    pub const fn any_ancestor(ancestor: SchemeId, children: ChildSelection) -> Self {
        Self {
            ancestor,
            children,
            scope: AncestorScope::AnyAncestor,
        }
    }

    /// Excludes the declaring scheme only when `ancestor`'s selected child is its immediate parent.
    pub const fn direct_parent(ancestor: SchemeId, children: ChildSelection) -> Self {
        Self {
            ancestor,
            children,
            scope: AncestorScope::DirectParent,
        }
    }

    /// Returns `true` if this rule excludes a candidate at the end of `cascade_history`.
    pub fn matches(&self, cascade_history: &[(SchemeId, usize)]) -> bool {
        match self.scope {
            AncestorScope::AnyAncestor => cascade_history
                .iter()
                .any(|&(sid, cidx)| sid == self.ancestor && self.children.contains(cidx)),
            AncestorScope::DirectParent => cascade_history
                .last()
                .is_some_and(|&(sid, cidx)| sid == self.ancestor && self.children.contains(cidx)),
        }
    }
}
