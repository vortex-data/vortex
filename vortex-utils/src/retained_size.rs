// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Accumulates projected heap bytes across borrowed values.

use std::marker::PhantomData;
use std::mem::size_of_val;
use std::sync::Arc;

use crate::aliases::hash_map::HashMap;
use crate::aliases::hash_set::HashSet;

/// Visits heap-owned state reachable from a value, excluding its inline bytes.
pub trait ProjectRetainedSize {
    /// Visits the heap-owned state reachable from `self`.
    fn visit_retained<'a>(&'a self, size: &mut RetainedSize<'a>);
}

/// Accumulates bytes while borrowed owners remain alive.
///
/// Arc payloads are counted once before callbacks. Buffer views count the longest visible slice at
/// each start address without suppressing traversal. Arc control blocks and buffer capacity are
/// omitted. Do not count the same allocation through both Arc and buffer visits.
///
/// ```compile_fail
/// use vortex_utils::RetainedSize;
///
/// let root = vec![1u8];
/// let mut size = RetainedSize::new();
/// size.visit_buffer(&root);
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

    /// Counts newly visible bytes at this start address.
    pub fn visit_buffer(&mut self, bytes: &'a [u8]) {
        let address = bytes.as_ptr() as usize;
        let previous_length = self.buffers.get(&address).copied().unwrap_or_default();

        if bytes.len() > previous_length {
            self.buffers.insert(address, bytes.len());
            self.add_bytes(bytes.len() - previous_length);
        }
    }

    /// Counts this Arc payload once before visiting its additional owned allocations.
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
    fn test_arc_identity_counts_payload_once() {
        let value: Arc<[u8]> = Arc::from(vec![1, 2, 3]);
        let shared = Arc::clone(&value);
        let first = Arc::new(());
        let first_clone = Arc::clone(&first);
        let distinct = Arc::new(());
        let mut size = RetainedSize::new();
        let mut callback_count = 0;

        size.visit_arc(&value, |payload, size| {
            callback_count += 1;
            assert_eq!(size.total_bytes(), size_of_val(payload));
        });
        size.visit_arc(&shared, |_, _| panic!("shared owner visited twice"));
        for owner in [&first, &first_clone, &distinct] {
            size.visit_arc(owner, |_, size| {
                callback_count += 1;
                size.add_bytes(1);
            });
        }

        assert_eq!(callback_count, 3);
        assert_eq!(size.total_bytes(), size_of_val(value.as_ref()) + 2);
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
        short_then_long.add_bytes(usize::MAX);
        short_then_long.add_bytes(1);
        assert_eq!(short_then_long.total_bytes(), usize::MAX);
    }
}
