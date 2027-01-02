// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-node byte-valued metadata attached to nodes of a [`DType`](crate::dtype::DType) tree.

use std::iter::FusedIterator;
use std::slice;

use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_utils::aliases::hash_map::HashMap;

/// Child metadata storage for a [`FieldMeta`] node.
///
/// Invariants:
/// - `Dense` always contains at least one `Some` entry, has no trailing `None` entries, and has
///   `len <= u32::MAX as usize + 1`.
/// - `Sparse` is non-empty and sorted by strictly increasing logical child index.
#[derive(Clone, Debug, Default)]
enum FieldMetaChildren {
    #[default]
    Empty,
    Dense(Vec<Option<FieldMeta>>),
    Sparse(Vec<(u32, FieldMeta)>),
}

impl FieldMetaChildren {
    /// Selects dense storage when at least half of the positional range `0..dense_len` is
    /// populated, trading a bounded memory overhead for `O(1)` indexing.
    fn should_use_dense(annotated_count: usize, dense_len: usize) -> bool {
        annotated_count > 0 && dense_len <= annotated_count.saturating_mul(2)
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn get(&self, index: u32) -> Option<&FieldMeta> {
        match self {
            Self::Empty => None,
            Self::Dense(slots) => slots.get(usize::try_from(index).ok()?)?.as_ref(),
            Self::Sparse(entries) => {
                let pos = entries
                    .binary_search_by_key(&index, |(candidate, _)| *candidate)
                    .ok()?;
                Some(&entries[pos].1)
            }
        }
    }

    fn iter(&self) -> FieldMetaChildrenIter<'_> {
        match self {
            Self::Empty => FieldMetaChildrenIter::Empty,
            Self::Dense(slots) => FieldMetaChildrenIter::Dense { slots, index: 0 },
            Self::Sparse(entries) => FieldMetaChildrenIter::Sparse(entries.iter()),
        }
    }
}

impl PartialEq for FieldMetaChildren {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (Self::Dense(lhs), Self::Dense(rhs)) => lhs == rhs,
            (Self::Sparse(lhs), Self::Sparse(rhs)) => lhs == rhs,
            (Self::Dense(_), Self::Sparse(_)) | (Self::Sparse(_), Self::Dense(_)) => {
                self.iter().eq(other.iter())
            }
            (Self::Empty, _) | (_, Self::Empty) => false,
        }
    }
}

impl Eq for FieldMetaChildren {}

enum FieldMetaChildrenIter<'a> {
    Empty,
    Dense {
        slots: &'a [Option<FieldMeta>],
        index: usize,
    },
    Sparse(slice::Iter<'a, (u32, FieldMeta)>),
}

impl<'a> Iterator for FieldMetaChildrenIter<'a> {
    type Item = (u32, &'a FieldMeta);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Dense { slots, index } => {
                while *index < slots.len() {
                    let idx = *index;
                    *index += 1;
                    if let Some(meta) = &slots[idx] {
                        let child_idx = u32::try_from(idx)
                            .vortex_expect("dense child index always fits in u32");
                        return Some((child_idx, meta));
                    }
                }
                None
            }
            Self::Sparse(iter) => iter.next().map(|(index, meta)| (*index, meta)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::Dense { slots, index } => (0, Some(slots.len() - *index)),
            Self::Sparse(iter) => iter.size_hint(),
        }
    }
}

impl FusedIterator for FieldMetaChildrenIter<'_> {}

/// Generic byte-valued metadata attached to a single [`DType`](crate::dtype::DType) node and its
/// descendants.
///
/// Child entries are keyed by logical child index of the paired [`DType`](crate::dtype::DType) and
/// stored densely or sparsely per level:
///
/// - Struct and union: `0..fields.len()` (or `0..variants.len()`).
/// - List and fixed-size list: `0` for the element type.
/// - Map: `0` for the key type and `1` for the value type.
/// - Extension: delegates child indices to its storage dtype.
/// - Leaf types and variant: no children permitted.
///
/// Fields are private so the internal representation and wire format can evolve without changing
/// callers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FieldMeta {
    metadata: HashMap<String, ByteBuffer>,
    /// Positional child metadata stored densely or sparsely per level.
    children: FieldMetaChildren,
}

impl FieldMeta {
    /// Creates a [`FieldMeta`] node with `metadata` and no children.
    pub fn new(metadata: HashMap<String, ByteBuffer>) -> Self {
        Self {
            metadata,
            children: FieldMetaChildren::Empty,
        }
    }

    /// Creates a [`FieldMeta`] node with sparse child entries, validating that `children` is
    /// sorted by strictly increasing logical child index.
    ///
    /// Preserves the sparse representation without converting to dense storage.
    ///
    /// # Errors
    ///
    /// Returns an error if `children` is not sorted by strictly increasing child index.
    pub fn try_new_sparse(
        metadata: HashMap<String, ByteBuffer>,
        children: Vec<(u32, FieldMeta)>,
    ) -> VortexResult<Self> {
        for pair in children.windows(2) {
            vortex_ensure!(
                pair[0].0 < pair[1].0,
                "sparse field metadata child indices must be strictly increasing, got {} then {}",
                pair[0].0,
                pair[1].0
            );
        }

        let children = if children.is_empty() {
            FieldMetaChildren::Empty
        } else {
            FieldMetaChildren::Sparse(children)
        };

        Ok(Self { metadata, children })
    }

    /// Creates a [`FieldMeta`] node with dense positional children `0..children.len()`, using
    /// `None` for unannotated gaps and trimming trailing `None` entries.
    ///
    /// Preserves the dense representation without converting to sparse storage.
    ///
    /// # Errors
    ///
    /// Returns an error if `children.len()` exceeds `u32::MAX as usize + 1`.
    pub fn try_new_dense(
        metadata: HashMap<String, ByteBuffer>,
        mut children: Vec<Option<FieldMeta>>,
    ) -> VortexResult<Self> {
        if let Some(last_idx) = children.len().checked_sub(1) {
            vortex_ensure!(
                u32::try_from(last_idx).is_ok(),
                "dense field metadata child index {} exceeds u32::MAX",
                last_idx
            );
        }

        while children.last().is_some_and(Option::is_none) {
            children.pop();
        }
        let children = if children.is_empty() {
            FieldMetaChildren::Empty
        } else {
            FieldMetaChildren::Dense(children)
        };

        Ok(Self { metadata, children })
    }

    /// Convenience heuristic that sorts `children` by logical child index, rejects duplicates,
    /// and selects dense storage when at least half of `0..=max_index` is populated (otherwise
    /// sparse).
    ///
    /// # Errors
    ///
    /// Returns an error if `children` contains duplicate child indices.
    pub fn try_new_auto(
        metadata: HashMap<String, ByteBuffer>,
        mut children: Vec<(u32, FieldMeta)>,
    ) -> VortexResult<Self> {
        children.sort_unstable_by_key(|(index, _)| *index);
        for pair in children.windows(2) {
            vortex_ensure!(
                pair[0].0 != pair[1].0,
                "field metadata child indices must be unique, got duplicate index {}",
                pair[0].0
            );
        }

        let Some(&(max_index, _)) = children.last() else {
            return Ok(Self::new(metadata));
        };

        let dense_len = usize::try_from(max_index)
            .ok()
            .and_then(|idx| idx.checked_add(1));
        if let Some(dense_len) = dense_len
            && FieldMetaChildren::should_use_dense(children.len(), dense_len)
        {
            let mut dense = Vec::with_capacity(dense_len);
            dense.resize_with(dense_len, || None);
            for (index, meta) in children {
                let slot = usize::try_from(index)
                    .vortex_expect("dense_len checked that every child index fits in usize");
                dense[slot] = Some(meta);
            }
            return Ok(Self {
                metadata,
                children: FieldMetaChildren::Dense(dense),
            });
        }

        Ok(Self {
            metadata,
            children: FieldMetaChildren::Sparse(children),
        })
    }

    /// Iterates over the key-value metadata entries in unspecified order.
    pub fn metadata(&self) -> impl ExactSizeIterator<Item = (&str, &ByteBuffer)> {
        self.metadata
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    /// Returns `true` if this node has at least one metadata entry directly attached to it.
    pub fn has_metadata(&self) -> bool {
        !self.metadata.is_empty()
    }

    /// Returns the metadata value for `key`, if present.
    pub fn metadata_value(&self, key: &str) -> Option<&ByteBuffer> {
        self.metadata.get(key)
    }

    /// Returns `true` if this node has at least one child metadata entry.
    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }

    /// Iterates over child metadata entries sorted by ascending logical child index.
    pub fn children(&self) -> impl Iterator<Item = (u32, &FieldMeta)> {
        self.children.iter()
    }

    /// Returns the child metadata at logical child `index`, if present.
    pub fn child(&self, index: u32) -> Option<&FieldMeta> {
        self.children.get(index)
    }

    /// Returns the child metadata for struct field `index`, if present.
    pub fn struct_child(&self, index: usize) -> Option<&FieldMeta> {
        self.child(u32::try_from(index).ok()?)
    }

    /// Returns the child metadata for a list or fixed-size list element, if present.
    pub fn list_element(&self) -> Option<&FieldMeta> {
        self.child(0)
    }

    /// Returns the child metadata for a map key, if present.
    pub fn map_key(&self) -> Option<&FieldMeta> {
        self.child(0)
    }

    /// Returns the child metadata for a map value, if present.
    pub fn map_value(&self) -> Option<&FieldMeta> {
        self.child(1)
    }

    /// Removes empty child subtrees in a single pass while preserving each node's dense/sparse
    /// representation.
    pub(super) fn prune_empty(mut self) -> Option<Self> {
        self.children = match std::mem::take(&mut self.children) {
            FieldMetaChildren::Empty => FieldMetaChildren::Empty,
            FieldMetaChildren::Dense(mut slots) => {
                for slot in &mut slots {
                    if let Some(child) = slot.take() {
                        *slot = child.prune_empty();
                    }
                }
                while slots.last().is_some_and(Option::is_none) {
                    slots.pop();
                }
                if slots.is_empty() {
                    FieldMetaChildren::Empty
                } else {
                    FieldMetaChildren::Dense(slots)
                }
            }
            FieldMetaChildren::Sparse(mut entries) => {
                entries.retain_mut(|(_, child)| {
                    let taken = std::mem::take(child);
                    match taken.prune_empty() {
                        Some(pruned) => {
                            *child = pruned;
                            true
                        }
                        None => false,
                    }
                });
                if entries.is_empty() {
                    FieldMetaChildren::Empty
                } else {
                    FieldMetaChildren::Sparse(entries)
                }
            }
        };

        if self.metadata.is_empty() && self.children.is_empty() {
            None
        } else {
            Some(self)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(key: &str, value: &[u8]) -> FieldMeta {
        let mut map = HashMap::new();
        map.insert(key.to_owned(), ByteBuffer::copy_from(value));
        FieldMeta::new(map)
    }

    #[track_caller]
    fn assert_err<T>(result: VortexResult<T>, needle: &str) {
        let err = result.err().expect("expected error");
        assert!(err.to_string().contains(needle), "{err}");
    }

    #[test]
    fn explicit_constructors_preserve_representation_and_validate() -> VortexResult<()> {
        assert_eq!(size_of::<Option<FieldMeta>>(), size_of::<FieldMeta>());

        // `try_new_sparse` stays sparse even for contiguous `0..n`, and rejects unsorted/duplicate.
        let sparse = FieldMeta::try_new_sparse(
            HashMap::new(),
            vec![(0, kv("id", b"0")), (2, kv("id", b"2"))],
        )?;
        assert!(matches!(sparse.children, FieldMetaChildren::Sparse(_)));
        assert_err(
            FieldMeta::try_new_sparse(
                HashMap::new(),
                vec![(2, FieldMeta::default()), (0, FieldMeta::default())],
            ),
            "strictly increasing",
        );
        assert_err(
            FieldMeta::try_new_sparse(
                HashMap::new(),
                vec![(1, FieldMeta::default()), (1, FieldMeta::default())],
            ),
            "strictly increasing",
        );

        // `try_new_dense` stays dense even with gaps and trims trailing `None`s.
        let dense = FieldMeta::try_new_dense(
            HashMap::new(),
            vec![Some(kv("id", b"0")), None, Some(kv("id", b"2")), None],
        )?;
        assert!(matches!(
            &dense.children,
            FieldMetaChildren::Dense(slots) if slots.len() == 3
        ));
        assert_eq!(
            FieldMeta::try_new_dense(HashMap::new(), vec![None, None])?,
            FieldMeta::default()
        );

        // Dense and Sparse with identical logical children compare equal and iterate identically.
        assert_eq!(dense, sparse);
        assert_eq!(dense.child(0), sparse.child(0));
        assert_eq!(dense.child(1), None);
        assert_eq!(
            dense.children().collect::<Vec<_>>(),
            sparse.children().collect::<Vec<_>>()
        );

        Ok(())
    }

    #[test]
    fn auto_heuristic_selects_dense_or_sparse_and_rejects_duplicates() -> VortexResult<()> {
        let auto_dense = FieldMeta::try_new_auto(
            HashMap::new(),
            vec![(2, kv("id", b"2")), (0, kv("id", b"0"))],
        )?;
        assert!(matches!(auto_dense.children, FieldMetaChildren::Dense(_)));

        let auto_sparse = FieldMeta::try_new_auto(HashMap::new(), vec![(4, kv("id", b"4"))])?;
        assert!(matches!(auto_sparse.children, FieldMetaChildren::Sparse(_)));

        assert_err(
            FieldMeta::try_new_auto(
                HashMap::new(),
                vec![(1, FieldMeta::default()), (1, FieldMeta::default())],
            ),
            "duplicate index 1",
        );

        Ok(())
    }
}
