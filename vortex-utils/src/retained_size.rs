// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Accumulates projected retained heap bytes across borrowed values.
//!
//! [`RetainedSize`] owns the shared identity tables, while [`ProjectRetainedSize`] supplies
//! type-specific traversal. Arc control blocks, allocator bookkeeping, and buffer capacity beyond
//! the longest visible slice at a start address are omitted. Address identities remain valid
//! because each visit borrows its owners for the accumulator's lifetime.

use std::marker::PhantomData;
use std::mem::size_of_val;
use std::sync::Arc;

use crate::aliases::hash_map::HashMap;
use crate::aliases::hash_set::HashSet;

/// Adds heap-owned state to a shared retained-size estimate.
///
/// Implementations visit reachable allocations but do not charge the inline bytes of `self`.
/// The owner that establishes the estimate's root decides whether to add those bytes.
/// Implementations that inspect interior-mutable state must provide their own synchronization.
pub trait ProjectRetainedSize {
    /// Visits the heap-owned state reachable from `self`.
    fn visit_retained<'a>(&'a self, size: &mut RetainedSize<'a>);
}

/// Accumulates retained-size contributions while borrowed owners remain alive.
///
/// [`Self::visit_arc`] counts each Arc payload once, excluding its control block. Its callback
/// visits only additional owned allocations, including their capacities, and must not count the
/// payload again.
///
/// Buffer visits count the longest visible slice for each start address. They do not suppress
/// traversal of values represented by those bytes.
///
/// Arc and buffer identities use separate tables. Callers must not visit the same allocation
/// through both paths.
///
/// The borrow lifetime prevents an owner from being dropped while its address remains in the
/// accumulator.
///
/// ```compile_fail
/// use std::sync::Arc;
///
/// use vortex_utils::RetainedSize;
///
/// fn project<'a>(root: &'a Arc<usize>) -> RetainedSize<'a> {
///     let mut size = RetainedSize::new();
///     size.visit_arc(root, |_, _| {});
///     size
/// }
///
/// let root = Arc::new(1);
/// let size = project(&root);
/// drop(root);
/// let _ = size.total_bytes();
/// ```
pub struct RetainedSize<'a> {
    bytes: usize,
    shared_allocations: HashSet<usize>,
    buffers: HashMap<usize, usize>,
    _borrowed: PhantomData<&'a ()>,
}

impl<'a> RetainedSize<'a> {
    /// Creates an empty retained-size estimate.
    pub fn new() -> Self {
        Self {
            bytes: 0,
            shared_allocations: HashSet::new(),
            buffers: HashMap::new(),
            _borrowed: PhantomData,
        }
    }

    /// Returns the accumulated byte estimate.
    pub fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Adds bytes to the estimate, saturating at [`usize::MAX`].
    pub fn add_bytes(&mut self, bytes: usize) {
        self.bytes = self.bytes.saturating_add(bytes);
    }

    /// Accounts for the longest visible slice at this address.
    ///
    /// This uses slice length, not the backing allocation's capacity. Slices with different start
    /// addresses are counted independently, even when they overlap.
    pub fn visit_buffer(&mut self, bytes: &'a [u8]) {
        let address = bytes.as_ptr() as usize;
        let previous_length = self.buffers.get(&address).copied().unwrap_or_default();

        if bytes.len() > previous_length {
            self.buffers.insert(address, bytes.len());
            self.add_bytes(bytes.len() - previous_length);
        }
    }

    /// Counts an Arc payload once, then visits its additional owned allocations.
    ///
    /// The payload contributes [`std::mem::size_of_val`] exactly once before `visit_contents` runs. Arc
    /// control blocks and allocator bookkeeping are omitted. The callback must not add the payload
    /// again.
    pub fn visit_arc<T: ?Sized>(
        &mut self,
        value: &'a Arc<T>,
        visit_contents: impl FnOnce(&'a T, &mut Self),
    ) {
        let address = Arc::as_ptr(value) as *const () as usize;
        if !self.shared_allocations.insert(address) {
            return;
        }

        let contents = value.as_ref();
        self.add_bytes(size_of_val(contents));
        visit_contents(contents, self);
    }
}

impl<'a> Default for RetainedSize<'a> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of_val;
    use std::sync::Arc;

    use super::RetainedSize;

    #[test]
    fn test_visit_arc_counts_payload_before_contents_once() {
        let value: Arc<[u8]> = Arc::from(vec![1, 2, 3]);
        let shared = Arc::clone(&value);
        let mut size = RetainedSize::new();
        let mut callback_count = 0;

        size.visit_arc(&value, |payload, size| {
            callback_count += 1;
            assert_eq!(size.total_bytes(), size_of_val(payload));
            size.add_bytes(7);
        });
        size.visit_arc(&shared, |_, size| {
            callback_count += 1;
            size.add_bytes(11);
        });

        assert_eq!(callback_count, 1);
        assert_eq!(size.total_bytes(), size_of_val(value.as_ref()) + 7);
    }

    #[test]
    fn test_visit_arc_visits_equal_but_distinct_owners_separately() {
        let first = Arc::new(());
        let second = Arc::new(());
        assert!(!Arc::ptr_eq(&first, &second));

        let mut size = RetainedSize::new();
        let mut callback_count = 0;
        for owner in [&first, &second] {
            size.visit_arc(owner, |_, size| {
                callback_count += 1;
                size.add_bytes(1);
            });
        }

        assert_eq!(callback_count, 2);
        assert_eq!(size.total_bytes(), 2);
    }

    #[test]
    fn test_visit_buffer_tracks_maximum_length_at_same_start() {
        let bytes = [0; 8];
        let mut short_then_long = RetainedSize::new();
        short_then_long.visit_buffer(&bytes[..3]);
        short_then_long.visit_buffer(&bytes[..6]);
        short_then_long.visit_buffer(&bytes[..4]);

        let mut long_then_short = RetainedSize::new();
        long_then_short.visit_buffer(&bytes[..6]);
        long_then_short.visit_buffer(&bytes[..3]);

        assert_eq!(short_then_long.total_bytes(), 6);
        assert_eq!(long_then_short.total_bytes(), 6);
    }

    #[test]
    fn test_add_bytes_saturates() {
        let mut size = RetainedSize::new();
        size.add_bytes(usize::MAX - 1);
        size.add_bytes(2);

        assert_eq!(size.total_bytes(), usize::MAX);
    }
}
