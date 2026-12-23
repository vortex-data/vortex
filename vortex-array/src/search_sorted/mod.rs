// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod decoded;
mod primitive;
mod scalar;

use std::cmp::Ordering;
use std::cmp::Ordering::Equal;
use std::cmp::Ordering::Greater;
use std::cmp::Ordering::Less;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hint;

pub(crate) use decoded::*;
pub use primitive::*;
pub use scalar::*;
use vortex_error::VortexResult;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SearchSortedSide {
    Left,
    Right,
}

impl Display for SearchSortedSide {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            SearchSortedSide::Left => write!(f, "left"),
            SearchSortedSide::Right => write!(f, "right"),
        }
    }
}

/// Result of performing search_sorted on an Array
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SearchResult {
    /// Result for a found element was found in the array and another one could be inserted at the given position
    /// in the sorted order
    Found(usize),

    /// Result for an element not found, but that could be inserted at the given position
    /// in the sorted order.
    NotFound(usize),
}

impl SearchResult {
    /// Convert search result to an index only if the value have been found
    pub fn to_found(self) -> Option<usize> {
        match self {
            Self::Found(i) => Some(i),
            Self::NotFound(_) => None,
        }
    }

    /// Extract index out of search result regardless of whether the value have been found or not
    pub fn to_index(self) -> usize {
        match self {
            Self::Found(i) => i,
            Self::NotFound(i) => i,
        }
    }

    /// Convert search result into an index suitable for searching array of offset indices, i.e. first element starts at 0.
    ///
    /// For example for a ChunkedArray with chunk offsets array [0, 3, 8, 10] you can use this method to
    /// obtain index suitable for indexing into it after performing a search
    pub fn to_offsets_index(self, len: usize, side: SearchSortedSide) -> usize {
        match self {
            SearchResult::Found(i) => {
                if side == SearchSortedSide::Right || i == len {
                    i.saturating_sub(1)
                } else {
                    i
                }
            }
            SearchResult::NotFound(i) => i.saturating_sub(1),
        }
    }

    /// Convert search result into an index suitable for searching array of end indices without 0 offset,
    /// i.e. first element implicitly covers 0..0th-element range.
    ///
    /// For example for a RunEndArray with ends array [3, 8, 10], you can use this method to obtain index suitable for
    /// indexing into it after performing a search
    pub fn to_ends_index(self, len: usize) -> usize {
        let idx = self.to_index();
        if idx == len { idx - 1 } else { idx }
    }
}

impl Display for SearchResult {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            SearchResult::Found(i) => write!(f, "Found({i})"),
            SearchResult::NotFound(i) => write!(f, "NotFound({i})"),
        }
    }
}

/// Indexed comparisons for [`SearchSorted`]. Use [`SearchSorted::search_sorted`] to let the
/// search establish the bounds of each comparison.
///
/// ```compile_fail,E0133
/// use vortex_array::search_sorted::IndexOrd;
///
/// let values = [10, 20, 30];
/// let _ = values.index_cmp(1, &20);
/// ```
///
/// # Safety
///
/// During a search, `index_len()` must stay constant and every index below it must remain
/// valid for all comparison methods, even if comparisons use interior mutability.
pub unsafe trait IndexOrd<V> {
    /// Compares the value at `idx` with `elem`, returning `None` for incomparable values.
    ///
    /// # Safety
    ///
    /// `idx` must be less than `self.index_len()`.
    unsafe fn index_cmp(&self, idx: usize, elem: &V) -> VortexResult<Option<Ordering>>;

    /// Returns whether the value at `idx` is less than `elem`.
    ///
    /// # Safety
    ///
    /// `idx` must be less than `self.index_len()`.
    #[inline]
    unsafe fn index_lt(&self, idx: usize, elem: &V) -> VortexResult<bool> {
        // SAFETY: The caller guarantees that `idx` is in bounds.
        let cmp = unsafe { self.index_cmp(idx, elem)? };
        Ok(matches!(cmp, Some(Less)))
    }

    /// Returns whether the value at `idx` is less than or equal to `elem`.
    ///
    /// # Safety
    ///
    /// `idx` must be less than `self.index_len()`.
    #[inline]
    unsafe fn index_le(&self, idx: usize, elem: &V) -> VortexResult<bool> {
        // SAFETY: The caller guarantees that `idx` is in bounds.
        let cmp = unsafe { self.index_cmp(idx, elem)? };
        Ok(matches!(cmp, Some(Less | Equal)))
    }

    /// Returns whether the value at `idx` is greater than `elem`.
    ///
    /// # Safety
    ///
    /// `idx` must be less than `self.index_len()`.
    #[inline]
    unsafe fn index_gt(&self, idx: usize, elem: &V) -> VortexResult<bool> {
        // SAFETY: The caller guarantees that `idx` is in bounds.
        let cmp = unsafe { self.index_cmp(idx, elem)? };
        Ok(matches!(cmp, Some(Greater)))
    }

    /// Returns whether the value at `idx` is greater than or equal to `elem`.
    ///
    /// # Safety
    ///
    /// `idx` must be less than `self.index_len()`.
    #[inline]
    unsafe fn index_ge(&self, idx: usize, elem: &V) -> VortexResult<bool> {
        // SAFETY: The caller guarantees that `idx` is in bounds.
        let cmp = unsafe { self.index_cmp(idx, elem)? };
        Ok(matches!(cmp, Some(Greater | Equal)))
    }

    /// Returns the length of the underlying ordered collection.
    fn index_len(&self) -> usize;
}

/// Searches for value assuming the array is sorted.
///
/// Returned indices satisfy following condition if the search for value was to be inserted into the array at found positions
///
/// |side |result satisfies|
/// |-----|----------------|
/// |left |array\[i-1\] < value <= array\[i\]|
/// |right|array\[i-1\] <= value < array\[i\]|
pub trait SearchSorted<T> {
    #[inline]
    fn search_sorted(&self, value: &T, side: SearchSortedSide) -> VortexResult<SearchResult>
    where
        Self: IndexOrd<T>,
    {
        let len = self.index_len();
        let find = |idx| {
            // SAFETY: search_sorted_by probes only 0..len. IndexOrd guarantees that
            // this range stays valid throughout the search.
            let cmp = unsafe { self.index_cmp(idx, value)? };
            Ok(cmp.unwrap_or(Less))
        };
        match side {
            SearchSortedSide::Left => search_sorted_by(
                len,
                find,
                |idx| {
                    // SAFETY: The left pass probes only 0..found, a subset of 0..len.
                    let before = unsafe { self.index_lt(idx, value)? };
                    Ok(if before { Less } else { Greater })
                },
                side,
            ),
            SearchSortedSide::Right => search_sorted_by(
                len,
                find,
                |idx| {
                    // SAFETY: The right pass probes only found..len.
                    let before = unsafe { self.index_le(idx, value)? };
                    Ok(if before { Less } else { Greater })
                },
                side,
            ),
        }
    }

    /// find function is used to find the element if it exists, if element exists side_find will be
    /// used to find desired index amongst equal values
    fn search_sorted_by<
        F: FnMut(usize) -> VortexResult<Ordering>,
        N: FnMut(usize) -> VortexResult<Ordering>,
    >(
        &self,
        find: F,
        side_find: N,
        side: SearchSortedSide,
    ) -> VortexResult<SearchResult>;
}

// Default implementation for types that implement IndexOrd.
impl<S, T> SearchSorted<T> for S
where
    S: IndexOrd<T> + ?Sized,
{
    #[inline]
    fn search_sorted_by<
        F: FnMut(usize) -> VortexResult<Ordering>,
        N: FnMut(usize) -> VortexResult<Ordering>,
    >(
        &self,
        find: F,
        side_find: N,
        side: SearchSortedSide,
    ) -> VortexResult<SearchResult> {
        search_sorted_by(self.index_len(), find, side_find, side)
    }
}

/// Calls both comparators only with indices in `0..len`.
#[inline]
fn search_sorted_by(
    len: usize,
    find: impl FnMut(usize) -> VortexResult<Ordering>,
    side_find: impl FnMut(usize) -> VortexResult<Ordering>,
    side: SearchSortedSide,
) -> VortexResult<SearchResult> {
    match search_sorted_side_idx(find, 0, len)? {
        SearchResult::Found(found) => {
            let idx_search = match side {
                SearchSortedSide::Left => search_sorted_side_idx(side_find, 0, found)?,
                SearchSortedSide::Right => search_sorted_side_idx(side_find, found, len)?,
            };
            match idx_search {
                SearchResult::NotFound(i) => Ok(SearchResult::Found(i)),
                _ => {
                    unreachable!("searching amongst equal values should never return Found result")
                }
            }
        }
        s => Ok(s),
    }
}

// Code adapted from Rust standard library slice::binary_search_by
#[inline]
fn search_sorted_side_idx<F: FnMut(usize) -> VortexResult<Ordering>>(
    mut find: F,
    from: usize,
    to: usize,
) -> VortexResult<SearchResult> {
    let mut size = to - from;
    if size == 0 {
        return Ok(SearchResult::NotFound(0));
    }
    let mut base = from;

    // This loop intentionally doesn't have an early exit if the comparison
    // returns Equal. We want the number of loop iterations to depend *only*
    // on the size of the input slice so that the CPU can reliably predict
    // the loop count.
    while size > 1 {
        let half = size / 2;
        let mid = base + half;

        // The search maintains from <= base and base + size <= to. Since half < size,
        // mid is in from..to. Advancing base by at most half and shrinking size by half
        // preserves both bounds regardless of the comparison result.
        let cmp = find(mid)?;

        // Binary search interacts poorly with branch prediction, so force
        // the compiler to use conditional moves if supported by the target
        // architecture.
        base = hint::select_unpredictable(cmp == Greater, base, mid);

        // This is imprecise in the case where `size` is odd and the
        // comparison returns Greater: the mid element still gets included
        // by `size` even though it's known to be larger than the element
        // being searched for.
        // This is fine though: we gain more performance by keeping the
        // loop iteration count invariant (and thus predictable) than we
        // lose from considering one additional element.
        size -= half;
    }

    // The remaining range has size one, so base is in from..to.
    let cmp = find(base)?;
    if cmp == Equal {
        // SAFETY: base + size <= to and size is one.
        unsafe { hint::assert_unchecked(base < to) };
        Ok(SearchResult::Found(base))
    } else {
        let result = base + (cmp == Less) as usize;
        // SAFETY: base < to and the insertion point is at most base + 1.
        unsafe { hint::assert_unchecked(result <= to) };
        Ok(SearchResult::NotFound(result))
    }
}

// SAFETY: A shared slice has a fixed length and every index below it is valid.
unsafe impl<T: PartialOrd> IndexOrd<T> for [T] {
    #[inline]
    unsafe fn index_cmp(&self, idx: usize, elem: &T) -> VortexResult<Option<Ordering>> {
        // SAFETY: The caller guarantees idx < self.index_len(), which is the slice length.
        Ok(unsafe { self.get_unchecked(idx) }.partial_cmp(elem))
    }

    #[inline]
    fn index_len(&self) -> usize {
        self.len()
    }
}

#[cfg(test)]
mod tests {
    use vortex_error::VortexResult;

    use crate::search_sorted::SearchResult;
    use crate::search_sorted::SearchSorted;
    use crate::search_sorted::SearchSortedSide;

    #[test]
    fn left_side_equal() -> VortexResult<()> {
        let arr = [0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9];
        let res = arr.search_sorted(&2, SearchSortedSide::Left)?;
        assert_eq!(arr[res.to_index()], 2);
        assert_eq!(res, SearchResult::Found(2));
        Ok(())
    }

    #[test]
    fn right_side_equal() -> VortexResult<()> {
        let arr = [0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9];
        let res = arr.search_sorted(&2, SearchSortedSide::Right)?;
        assert_eq!(arr[res.to_index() - 1], 2);
        assert_eq!(res, SearchResult::Found(6));
        Ok(())
    }

    #[test]
    fn left_side_equal_beginning() -> VortexResult<()> {
        let arr = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let res = arr.search_sorted(&0, SearchSortedSide::Left)?;
        assert_eq!(arr[res.to_index()], 0);
        assert_eq!(res, SearchResult::Found(0));
        Ok(())
    }

    #[test]
    fn right_side_equal_beginning() -> VortexResult<()> {
        let arr = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let res = arr.search_sorted(&0, SearchSortedSide::Right)?;
        assert_eq!(arr[res.to_index() - 1], 0);
        assert_eq!(res, SearchResult::Found(4));
        Ok(())
    }

    #[test]
    fn left_side_equal_end() -> VortexResult<()> {
        let arr = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9];
        let res = arr.search_sorted(&9, SearchSortedSide::Left)?;
        assert_eq!(arr[res.to_index()], 9);
        assert_eq!(res, SearchResult::Found(9));
        Ok(())
    }

    #[test]
    fn right_side_equal_end() -> VortexResult<()> {
        let arr = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9];
        let res = arr.search_sorted(&9, SearchSortedSide::Right)?;
        assert_eq!(arr[res.to_index() - 1], 9);
        assert_eq!(res, SearchResult::Found(13));
        Ok(())
    }
}
