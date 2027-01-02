// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use hegel::TestCase;
use hegel::generators as gs;
use rstest::rstest;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::filter::filter_buffer;

use crate::AllOr;
use crate::Mask;
use crate::MaskIter;

const MAX_LEN: usize = 200;

fn draw_len(tc: &TestCase) -> usize {
    tc.draw(gs::integers::<usize>().max_value(MAX_LEN))
}

fn draw_bits(tc: &TestCase, len: usize) -> Vec<bool> {
    match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => vec![true; len],
        1 => vec![false; len],
        _ => tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len)),
    }
}

fn split_slices_randomly(tc: &TestCase, slices: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut uncoalesced = Vec::with_capacity(slices.len());
    for (start, end) in slices {
        let mut cursor = start;
        while end - cursor > 1 && tc.draw(gs::booleans()) {
            let mid = tc.draw(
                gs::integers::<usize>()
                    .min_value(cursor + 1)
                    .max_value(end - 1),
            );
            uncoalesced.push((cursor, mid));
            cursor = mid;
        }
        uncoalesced.push((cursor, end));
    }
    uncoalesced
}

fn build_mask(tc: &TestCase, bits: &[bool]) -> Mask {
    let len = bits.len();
    match tc.draw(gs::integers::<u8>().max_value(5)) {
        0 if bits.iter().all(|&b| b) => Mask::new_true(len),
        0 if !bits.iter().any(|&b| b) => Mask::new_false(len),
        0 | 1 => Mask::from_iter(bits.iter().copied()),
        2 => Mask::from_indices(len, model_indices(bits)),
        3 => Mask::from_slices(len, split_slices_randomly(tc, model_slices(bits))),
        4 => {
            let slices = split_slices_randomly(tc, model_slices(bits));
            Mask::from_buffer_with_slices(BitBuffer::from(bits), slices)
        }
        _ => {
            let offset = tc.draw(gs::integers::<usize>().max_value(63));
            let mut source = vec![true; offset];
            source.extend_from_slice(bits);
            source.extend([false, true, false]);
            Mask::from_buffer(BitBuffer::from(source).slice(offset..offset + len))
        }
    }
}

fn draw_mask_of_len(tc: &TestCase, len: usize) -> (Mask, Vec<bool>) {
    let bits = draw_bits(tc, len);
    (build_mask(tc, &bits), bits)
}

fn draw_mask(tc: &TestCase) -> (Mask, Vec<bool>) {
    let len = draw_len(tc);
    draw_mask_of_len(tc, len)
}

fn model_indices(bits: &[bool]) -> Vec<usize> {
    bits.iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect()
}

fn model_slices(bits: &[bool]) -> Vec<(usize, usize)> {
    let mut slices: Vec<(usize, usize)> = Vec::new();
    for i in model_indices(bits) {
        match slices.last_mut() {
            Some((_, end)) if *end == i => *end += 1,
            _ => slices.push((i, i + 1)),
        }
    }
    slices
}

fn assert_matches_model(mask: &Mask, bits: &[bool]) {
    let indices = model_indices(bits);
    let slices = model_slices(bits);
    assert_counts_match(mask, bits.len(), &indices);
    assert_elements_match(mask, bits, &indices);
    assert_representations_match(mask, bits, &indices, &slices);
    assert_values_match(mask, bits, &indices, &slices);
}

fn assert_counts_match(mask: &Mask, len: usize, indices: &[usize]) {
    assert_eq!(mask.len(), len);
    assert_eq!(mask.is_empty(), len == 0);
    assert_eq!(mask.true_count(), indices.len());
    assert_eq!(mask.false_count(), len - indices.len());
    assert_eq!(mask.all_true(), indices.len() == len);
    assert_eq!(mask.all_false(), indices.is_empty());
    if len > 0 {
        #[expect(clippy::cast_precision_loss)]
        let density = indices.len() as f64 / len as f64;
        assert!((mask.density() - density).abs() < 1e-10);
    }
}

fn assert_elements_match(mask: &Mask, bits: &[bool], indices: &[usize]) {
    let len = bits.len();
    assert_eq!(mask.iter().collect::<Vec<_>>(), bits);
    assert_eq!(mask.iter().len(), len);
    assert_eq!((0..len).map(|i| mask.value(i)).collect::<Vec<_>>(), bits);
    assert_eq!(mask.first(), indices.first().copied());
    assert_eq!(mask.last(), indices.last().copied());
    for (n, &idx) in indices.iter().enumerate() {
        assert_eq!(mask.rank(n), idx);
    }
}

fn assert_representations_match(
    mask: &Mask,
    bits: &[bool],
    indices: &[usize],
    slices: &[(usize, usize)],
) {
    let len = bits.len();
    let mask_indices = match mask.indices() {
        AllOr::All => (0..len).collect(),
        AllOr::None => Vec::new(),
        AllOr::Some(indices) => indices.to_vec(),
    };
    assert_eq!(mask_indices, indices);

    let mask_slices = match mask.slices() {
        AllOr::All if len > 0 => vec![(0, len)],
        AllOr::All | AllOr::None => Vec::new(),
        AllOr::Some(slices) => slices.to_vec(),
    };
    assert_eq!(mask_slices, slices);

    let buffer_bits = match mask.bit_buffer() {
        AllOr::All => vec![true; len],
        AllOr::None => vec![false; len],
        AllOr::Some(buffer) => buffer.iter().collect(),
    };
    assert_eq!(buffer_bits, bits);
    assert_eq!(mask.to_bit_buffer().iter().collect::<Vec<_>>(), bits);
}

fn assert_values_match(mask: &Mask, bits: &[bool], indices: &[usize], slices: &[(usize, usize)]) {
    let len = bits.len();
    let Some(values) = mask.values() else {
        return;
    };
    assert!(!values.is_empty());
    assert_eq!(values.len(), len);
    assert_eq!(values.true_count(), indices.len());
    assert_eq!(values.indices(), indices);
    assert_eq!(values.slices(), slices);
    assert_eq!(values.bit_buffer().iter().collect::<Vec<_>>(), bits);
    assert_eq!((0..len).map(|i| values.value(i)).collect::<Vec<_>>(), bits);
}

#[vortex_hegel::test]
fn mask(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    assert_matches_model(&mask, &bits);
}

#[vortex_hegel::test]
fn mask_eq(tc: TestCase) {
    let (lhs, lhs_bits) = draw_mask(&tc);
    let rhs_bits = if tc.draw(gs::booleans()) {
        lhs_bits.clone()
    } else {
        let len = if tc.draw(gs::booleans()) {
            lhs_bits.len()
        } else {
            draw_len(&tc)
        };
        draw_bits(&tc, len)
    };
    let rhs = build_mask(&tc, &rhs_bits);

    assert_eq!(lhs == rhs, lhs_bits == rhs_bits);
    assert_eq!(rhs == lhs, lhs_bits == rhs_bits);
    if lhs == rhs && !lhs.is_empty() {
        assert_eq!(lhs.slices(), rhs.slices());
    }
}

#[test]
fn test_adjacent_slices_coalesce_canonically() {
    let from_slices = Mask::from_slices(6, vec![(1, 3), (3, 4), (4, 5)]);
    let canonical = Mask::from_slices(6, vec![(1, 5)]);
    assert_eq!(from_slices, canonical);
    assert_eq!(from_slices.slices(), canonical.slices());
    assert_eq!(from_slices.slices(), AllOr::Some(&[(1, 5)][..]));

    let from_buffer =
        Mask::from_buffer_with_slices(canonical.to_bit_buffer(), vec![(1, 2), (2, 4), (4, 5)]);
    assert_eq!(from_buffer, canonical);
    assert_eq!(from_buffer.slices(), canonical.slices());
}

#[vortex_hegel::test]
fn mask_slice(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    let end = tc.draw(gs::integers::<usize>().max_value(bits.len()));
    let start = tc.draw(gs::integers::<usize>().max_value(end));
    assert_matches_model(&mask.slice(start..end), &bits[start..end]);
}

#[vortex_hegel::test]
fn mask_limit(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    let limit = tc.draw(gs::integers::<usize>().max_value(bits.len() + 2));
    let mut remaining = limit;
    let expected: Vec<bool> = bits
        .iter()
        .map(|&b| {
            let keep = b && remaining > 0;
            if keep {
                remaining -= 1;
            }
            keep
        })
        .collect();
    assert_matches_model(&mask.limit(limit), &expected);
}

#[vortex_hegel::test]
fn mask_sample_evenly(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    let rows = tc.draw(gs::integers::<usize>().max_value(bits.len() + 2));
    let indices = model_indices(&bits);
    let size = rows.min(indices.len());
    let mut expected = vec![false; bits.len()];
    for i in 0..size {
        expected[indices[i * indices.len() / size]] = true;
    }
    assert_matches_model(&mask.sample_evenly(rows), &expected);
}

#[vortex_hegel::test]
fn mask_bitops(tc: TestCase) {
    let len = draw_len(&tc);
    let (lhs, lhs_bits) = draw_mask_of_len(&tc, len);
    let (rhs, rhs_bits) = draw_mask_of_len(&tc, len);
    let zip = |f: fn(bool, bool) -> bool| -> Vec<bool> {
        lhs_bits
            .iter()
            .zip(&rhs_bits)
            .map(|(&l, &r)| f(l, r))
            .collect()
    };

    let and = zip(|l, r| l & r);
    let or = zip(|l, r| l | r);
    let and_not = zip(|l, r| l & !r);
    let not: Vec<bool> = lhs_bits.iter().map(|&b| !b).collect();

    assert_matches_model(&(&lhs & &rhs), &and);
    assert_matches_model(&(lhs.clone() & &rhs), &and);
    assert_matches_model(&(&lhs | &rhs), &or);
    assert_matches_model(&(lhs.clone() | &rhs), &or);
    assert_matches_model(&lhs.clone().bitand_not(&rhs), &and_not);
    assert_matches_model(&!&lhs, &not);
    assert_matches_model(&!lhs, &not);
}

#[vortex_hegel::test]
fn mask_concat(tc: TestCase) {
    let count = tc.draw(gs::integers::<usize>().max_value(4));
    let (masks, bits): (Vec<Mask>, Vec<Vec<bool>>) = (0..count)
        .map(|_| {
            let len = tc.draw(gs::integers::<usize>().max_value(MAX_LEN / 4));
            draw_mask_of_len(&tc, len)
        })
        .unzip();
    let expected = bits.concat();

    assert_matches_model(&Mask::concat(masks.iter()).unwrap(), &expected);
    assert_matches_model(&Mask::from_iter(masks), &expected);
}

#[vortex_hegel::test]
fn mask_from_excluded(tc: TestCase) {
    let len = draw_len(&tc);
    let bits = draw_bits(&tc, len);
    let mut excluded = Vec::new();
    for (i, _) in bits.iter().enumerate().filter(|&(_, &b)| !b) {
        let copies = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
        for _ in 0..copies {
            let pos = tc.draw(gs::integers::<usize>().max_value(excluded.len()));
            excluded.insert(pos, i);
        }
    }
    assert_matches_model(&Mask::from_excluded_indices(len, excluded), &bits);
}

#[vortex_hegel::test]
fn mask_from_intersection(tc: TestCase) {
    let len = draw_len(&tc);
    let lhs = draw_bits(&tc, len);
    let rhs = draw_bits(&tc, len);
    let expected: Vec<bool> = lhs.iter().zip(&rhs).map(|(&l, &r)| l && r).collect();
    let mask = Mask::from_intersection_indices(
        len,
        model_indices(&lhs).into_iter(),
        model_indices(&rhs).into_iter(),
    );
    assert_matches_model(&mask, &expected);
}

#[vortex_hegel::test]
fn mask_valid_counts(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    let mut indices: Vec<usize> =
        tc.draw(gs::vecs(gs::integers::<usize>().max_value(bits.len())).max_size(MAX_LEN));
    indices.sort_unstable();
    let expected: Vec<usize> = indices
        .iter()
        .map(|&idx| bits[..idx].iter().filter(|&&b| b).count())
        .collect();
    assert_eq!(mask.valid_counts_for_indices(&indices), expected);
}

#[vortex_hegel::test]
fn mask_intersect_by_rank(tc: TestCase) {
    let (mask, bits) = draw_mask(&tc);
    let (rank, rank_bits) = draw_mask_of_len(&tc, mask.true_count());
    let mut ranks = rank_bits.iter();
    let expected: Vec<bool> = bits
        .iter()
        .map(|&b| b && *ranks.next().unwrap_or(&false))
        .collect();
    assert_matches_model(&mask.intersect_by_rank(&rank), &expected);
}

#[rstest]
#[case::all_true(Mask::new_true(4), vec![true, true, true, true])]
#[case::all_false(Mask::new_false(3), vec![false, false, false])]
#[case::values(
    Mask::from_buffer(BitBuffer::from_iter([true, false, true, true, false])),
    vec![true, false, true, true, false]
)]
#[case::empty(Mask::new_true(0), vec![])]
fn mask_iter_matches_value(#[case] mask: Mask, #[case] expected: Vec<bool>) {
    let collected: Vec<bool> = mask.iter().collect();
    assert_eq!(collected, expected);

    let by_value: Vec<bool> = (0..mask.len()).map(|i| mask.value(i)).collect();
    assert_eq!(collected, by_value);

    let mut it = mask.iter();
    assert_eq!(it.len(), mask.len());
    if it.next().is_some() {
        assert_eq!(it.len(), mask.len() - 1);
    }
}

#[test]
#[should_panic]
fn test_mask_slice_out_of_bounds() {
    let mask = Mask::new_true(5);
    mask.slice(3..8); // offset + length > len
}

#[test]
#[should_panic(expected = "Masks must have the same length")]
fn test_bitand_different_lengths() {
    let mask1 = Mask::new_true(5);
    let mask2 = Mask::new_true(3);
    let _unused = &mask1 & &mask2;
}

#[test]
fn test_mask_values_threshold_iter() {
    let mask = Mask::from_buffer(BitBuffer::from_iter([true, false, true, true, false]));
    let values = mask.values().unwrap();

    // With low threshold, should prefer indices
    match values.threshold_iter(0.7) {
        MaskIter::Indices(indices) => {
            assert_eq!(indices, &[0, 2, 3]);
        }
        _ => panic!("Expected indices iterator"),
    }

    // With high threshold, should prefer slices
    match values.threshold_iter(0.5) {
        MaskIter::Slices(slices) => {
            assert_eq!(slices, &[(0, 1), (2, 4)]);
        }
        _ => panic!("Expected slices iterator"),
    }
}

#[test]
fn test_mask_values_cached_representations() {
    let from_buffer = Mask::from_buffer(BitBuffer::from_iter([true, false, true]));
    let values = from_buffer.values().unwrap();
    assert!(values.cached_indices().is_none());
    assert!(values.cached_slices().is_none());

    let from_indices = Mask::from_indices(5, [1, 3]);
    let values = from_indices.values().unwrap();
    assert_eq!(values.cached_indices(), Some([1, 3].as_slice()));
    assert!(values.cached_slices().is_none());

    let from_slices = Mask::from_slices(6, vec![(1, 3), (5, 6)]);
    let values = from_slices.values().unwrap();
    assert!(values.cached_indices().is_none());
    assert_eq!(values.cached_slices(), Some([(1, 3), (5, 6)].as_slice()));
}

#[rstest]
#[case::adjacent_runs(vec![(1, 3), (3, 4), (6, 8)], vec![(1, 4), (6, 8)])]
#[case::all_false(vec![], vec![])]
#[case::all_true(vec![(0, 8)], vec![(0, 8)])]
fn mask_from_buffer_with_slices(
    #[case] slices: Vec<(usize, usize)>,
    #[case] expected_slices: Vec<(usize, usize)>,
) {
    let buffer =
        BitBuffer::from_iter((0..8).map(|i| slices.iter().any(|&(s, e)| (s..e).contains(&i))));
    let mask = Mask::from_buffer_with_slices(buffer.clone(), slices);
    assert_eq!(mask, Mask::from_buffer(buffer));
    if let Some(values) = mask.values() {
        assert_eq!(values.cached_slices(), Some(expected_slices.as_slice()));
    }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic]
fn mask_from_buffer_with_slices_missing_set_bit() {
    Mask::from_buffer_with_slices(
        BitBuffer::from_iter([true, true, false, true]),
        vec![(0, 2)],
    );
}

#[test]
#[cfg(debug_assertions)]
#[should_panic]
fn mask_from_buffer_with_slices_unset_bit() {
    Mask::from_buffer_with_slices(
        BitBuffer::from_iter([true, false, false, true]),
        vec![(0, 2)],
    );
}

#[test]
#[should_panic]
fn test_mask_valid_counts_for_indices_error() {
    let mask = Mask::from_buffer(BitBuffer::from_iter([true, false, true]));
    let indices = vec![0, 2, 5]; // 5 is out of bounds
    mask.valid_counts_for_indices(&indices);
}

#[test]
#[should_panic]
fn test_mask_from_indices_unsorted() {
    Mask::from_indices(5, vec![2, 0, 3]); // Not sorted
}

#[test]
#[should_panic]
fn test_mask_from_indices_duplicate() {
    Mask::from_indices(5, vec![0, 2, 2]); // Not unique
}

#[test]
#[should_panic]
fn test_mask_from_indices_out_of_bounds() {
    Mask::from_indices(5, vec![0, 2, 5]); // 5 is out of bounds
}

#[test]
#[should_panic]
fn test_mask_from_slices_invalid_range() {
    Mask::from_slices(5, vec![(2, 2)]); // Invalid range where start == end
}

#[test]
#[should_panic]
fn test_mask_from_slices_out_of_bounds() {
    Mask::from_slices(5, vec![(0, 6)]); // end > len
}

#[test]
#[should_panic]
fn test_mask_from_slices_unsorted() {
    Mask::from_slices(5, vec![(2, 3), (0, 1)]); // Not sorted
}

#[test]
#[should_panic]
fn test_mask_from_slices_overlapping() {
    Mask::from_slices(5, vec![(0, 3), (2, 4)]); // Overlapping ranges
}

#[test]
fn test_mask_threshold_iter() {
    let all_true = Mask::new_true(5);
    assert!(matches!(all_true.threshold_iter(0.5), AllOr::All));

    let all_false = Mask::new_false(5);
    assert!(matches!(all_false.threshold_iter(0.5), AllOr::None));

    let mask = Mask::from_buffer(BitBuffer::from_iter([true, false, true, true, false]));
    if let AllOr::Some(MaskIter::Indices(indices)) = mask.threshold_iter(0.7) {
        assert_eq!(indices, &[0, 2, 3]);
    } else {
        panic!("Expected indices iterator");
    }
}

#[test]
fn test_mask_indices_caching() {
    // Test that indices are properly cached
    let mask = Mask::from_slices(10, vec![(0, 3), (5, 7), (9, 10)]);

    // First call should compute indices
    let indices1 = mask.indices();
    // Second call should return cached value
    let indices2 = mask.indices();

    match (indices1, indices2) {
        (AllOr::Some(i1), AllOr::Some(i2)) => {
            assert_eq!(i1, i2);
            assert_eq!(i1, &[0, 1, 2, 5, 6, 9]);
            // Verify they're the same reference (cached)
            assert!(std::ptr::eq(i1, i2));
        }
        _ => panic!("Expected Some variant"),
    }
}

#[test]
fn test_mask_slices_caching() {
    // Test that slices are properly cached
    let mask = Mask::from_indices(10, vec![0, 1, 2, 5, 6, 9]);

    // First call should compute slices
    let slices1 = mask.slices();
    // Second call should return cached value
    let slices2 = mask.slices();

    match (slices1, slices2) {
        (AllOr::Some(s1), AllOr::Some(s2)) => {
            assert_eq!(s1, s2);
            assert_eq!(s1, &[(0, 3), (5, 7), (9, 10)]);
            // Verify they're the same reference (cached)
            assert!(std::ptr::eq(s1, s2));
        }
        _ => panic!("Expected Some variant"),
    }
}

#[test]
fn test_allor_unwrap_or_else() {
    let all: AllOr<i32> = AllOr::All;
    assert_eq!(all.unwrap_or_else(|| 42, || 0), 42);

    let none: AllOr<i32> = AllOr::None;
    assert_eq!(none.unwrap_or_else(|| 42, || 0), 0);

    let some: AllOr<i32> = AllOr::Some(10);
    assert_eq!(some.unwrap_or_else(|| 42, || 0), 10);
}

#[test]
fn test_allor_cloned() {
    let original = vec![1, 2, 3];
    let all: AllOr<&Vec<i32>> = AllOr::All;
    assert!(matches!(all.cloned(), AllOr::All));

    let none: AllOr<&Vec<i32>> = AllOr::None;
    assert!(matches!(none.cloned(), AllOr::None));

    let some: AllOr<&Vec<i32>> = AllOr::Some(&original);
    if let AllOr::Some(cloned) = some.cloned() {
        assert_eq!(cloned, original);
    } else {
        panic!("Expected Some variant");
    }
}

#[test]
fn test_allor_eq() {
    let all1: AllOr<i32> = AllOr::All;
    let all2: AllOr<i32> = AllOr::All;
    assert_eq!(all1, all2);

    let none1: AllOr<i32> = AllOr::None;
    let none2: AllOr<i32> = AllOr::None;
    assert_eq!(none1, none2);

    let some1: AllOr<i32> = AllOr::Some(42);
    let some2: AllOr<i32> = AllOr::Some(42);
    let some3: AllOr<i32> = AllOr::Some(43);
    assert_eq!(some1, some2);
    assert_ne!(some1, some3);

    assert_ne!(all1, none1);
    assert_ne!(all1, some1);
    assert_ne!(none1, some1);
}

/// The representation that a test mask caches before [`MaskValues::selection`] reads it.
#[derive(Clone, Copy, Debug)]
enum Cached {
    Nothing,
    Indices,
    Slices,
}

/// Every cached representation, at densities and run lengths on both sides of the selection
/// thresholds, filters to the same values as the bitmap.
#[rstest]
fn selection_filters_like_bitmap(
    #[values(Cached::Nothing, Cached::Indices, Cached::Slices)] cached: Cached,
    #[values(|i| i % 10 == 0, |i| i % 10 != 0, |i| i % 32 < 4, |i| i % 32 < 16)]
    pattern: fn(usize) -> bool,
) {
    let mask = Mask::from_buffer((0..1000).map(pattern).collect::<BitBuffer>());
    let Mask::Values(values) = &mask else {
        unreachable!("the patterns select some but not all values")
    };
    match cached {
        Cached::Nothing => {}
        Cached::Indices => {
            values.indices();
        }
        Cached::Slices => {
            values.slices();
        }
    }

    let selection = values.selection();
    assert_eq!(selection.len(), 1000);
    assert_eq!(selection.true_count(), values.true_count());

    let data = (0..1000u32).collect::<Buffer<_>>();
    let expected = data
        .iter()
        .zip(values.bit_buffer().iter())
        .filter_map(|(&value, selected)| selected.then_some(value))
        .collect::<Vec<_>>();
    let filtered = filter_buffer(data, selection, BufferAllocatorRef::static_ref());
    assert_eq!(filtered.as_slice(), expected.as_slice());
}

#[test]
fn take_fast_paths() {
    let indices = [0u32, 2, 1, 0];
    let all_true = Mask::new_true(4);
    let all_false = Mask::new_false(4);
    let mixed_validity = Mask::from_iter([true, false, true, false]);

    assert_eq!(Mask::new_true(3).take(&indices, &all_true), all_true);
    assert_eq!(Mask::new_true(3).take(&indices, &all_false), all_false);
    assert_eq!(
        Mask::new_true(3).take(&indices, &mixed_validity),
        mixed_validity
    );

    assert_eq!(Mask::new_false(3).take(&indices, &all_true), all_false);
    assert_eq!(Mask::new_false(3).take(&indices, &all_false), all_false);
    assert_eq!(
        Mask::new_false(3).take(&indices, &mixed_validity),
        all_false
    );

    let values = Mask::from_iter([true, false, true]);
    assert_eq!(values.take(&indices, &all_false), all_false);
}

#[rstest]
#[case::sel_0(0)]
#[case::sel_0_1(1)]
#[case::sel_50(512)]
#[case::sel_99_9(1023)]
#[case::sel_100(1024)]
fn take_selectivities(#[case] true_count: usize) {
    let dict_len = 1024usize;
    let num_rows = 512usize;
    let values_mask = Mask::from_iter((0..dict_len).map(|i| i < true_count));

    let mut indices = Vec::with_capacity(num_rows);
    let mut valid_bits = Vec::with_capacity(num_rows);
    for r in 0..num_rows {
        let is_valid = r % 5 != 0;
        valid_bits.push(is_valid);
        if is_valid {
            indices.push(u32::try_from((r * 37) % dict_len).unwrap());
        } else {
            // Out-of-bounds garbage at invalid positions must be ignored.
            indices.push(u32::MAX);
        }
    }

    // All-valid codes (using in-bounds indices).
    let valid_indices: Vec<u32> = (0..num_rows)
        .map(|r| u32::try_from((r * 37) % dict_len).unwrap())
        .collect();
    let expected_all_valid: Vec<bool> = valid_indices
        .iter()
        .map(|&idx| values_mask.value(idx as usize))
        .collect();
    let actual_all_valid = values_mask.take(&valid_indices, &Mask::new_true(num_rows));
    assert_eq!(actual_all_valid, Mask::from_iter(expected_all_valid));

    // Nullable codes with garbage at invalid positions.
    let validity = Mask::from_iter(valid_bits.iter().copied());
    let expected_nullable: Vec<bool> = indices
        .iter()
        .zip(valid_bits.iter())
        .map(|(&idx, &v)| v && values_mask.value(idx as usize))
        .collect();
    let actual_nullable = values_mask.take(&indices, &validity);
    assert_eq!(actual_nullable, Mask::from_iter(expected_nullable));
}

#[test]
fn take_all_integer_widths() {
    let values = Mask::from_iter([true, false, true, true, false, false, true, false]);
    let validity = Mask::from_iter([true, false, true, true, false, true]);
    let all_valid = Mask::new_true(6);

    macro_rules! check_width {
        ($ty:ty, $garbage:expr) => {{
            let valid_codes: [$ty; 6] = [0, 1, 2, 4, 6, 7];
            let taken = values.take(&valid_codes, &all_valid);
            assert_eq!(
                taken,
                Mask::from_iter([true, false, true, false, true, false])
            );

            let nullable_codes: [$ty; 6] = [0, $garbage, 2, 4, $garbage, 6];
            let taken_nullable = values.take(&nullable_codes, &validity);
            assert_eq!(
                taken_nullable,
                Mask::from_iter([true, false, true, false, false, true])
            );
        }};
    }

    check_width!(u8, u8::MAX);
    check_width!(u16, u16::MAX);
    check_width!(u32, u32::MAX);
    check_width!(u64, u64::MAX);
    check_width!(i8, -1);
    check_width!(i16, -1);
    check_width!(i32, -1);
    check_width!(i64, -1);
}

#[test]
fn take_empty_inputs() {
    let empty_indices: [u32; 0] = [];
    let empty_mask = Mask::new_false(0);
    assert_eq!(
        Mask::new_true(5).take(&empty_indices, &empty_mask),
        empty_mask
    );
    assert_eq!(
        Mask::new_false(0).take(&empty_indices, &empty_mask),
        empty_mask
    );

    // Empty source mask with all-false validity never reads indices.
    let all_false = Mask::new_false(3);
    assert_eq!(
        Mask::new_false(0).take(&[10u32, 20, 30], &all_false),
        all_false
    );
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_out_of_bounds_all_valid_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    drop(values.take(&[0u32, 4], &Mask::new_true(2)));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_out_of_bounds_nullable_valid_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    let validity = Mask::from_iter([false, true]);
    drop(values.take(&[99u32, 4], &validity));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_negative_signed_index_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    drop(values.take(&[0i32, -1], &Mask::new_true(2)));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_from_empty_mask_with_valid_index_panics() {
    drop(Mask::new_true(0).take(&[0u32], &Mask::new_true(1)));
}

#[test]
#[should_panic(expected = "validity length")]
fn take_mismatched_validity_len_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    drop(values.take(&[0u32, 1], &Mask::new_true(3)));
}

#[test]
fn take_sliced_non_zero_bit_offsets() {
    let base_values = Mask::from_iter((0..128).map(|i| i % 3 == 0));
    let sliced_values = base_values.slice(13..97);

    let base_validity = Mask::from_iter((0..128).map(|i| i % 4 != 0));
    let sliced_validity = base_validity.slice(17..81);

    let mut indices = Vec::with_capacity(sliced_validity.len());
    for i in 0..sliced_validity.len() {
        if sliced_validity.value(i) {
            indices.push(u32::try_from((i * 11) % sliced_values.len()).unwrap());
        } else {
            indices.push(u32::MAX);
        }
    }

    let expected = Mask::from_iter(
        indices
            .iter()
            .zip(sliced_validity.iter())
            .map(|(&idx, valid)| valid && sliced_values.value(idx as usize)),
    );
    assert_eq!(sliced_values.take(&indices, &sliced_validity), expected);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_single_set_bit_oob_panics() {
    let values = Mask::from_iter([false, true, false, false]);
    drop(values.take(&[0u32, 999], &Mask::new_true(2)));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_single_unset_bit_oob_panics() {
    let values = Mask::from_iter([false, true, true, true]);
    drop(values.take(&[0u32, 999], &Mask::new_true(2)));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_negative_i16_large_mask_panics() {
    let values = Mask::from_iter((0..70_000).map(|i| i % 2 == 0));
    let mut indices = [0i16; 16];
    indices[5] = -1;
    let validity = Mask::from_iter((0..16).map(|i| i != 0));
    drop(values.take(&indices, &validity));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_negative_index_nullable_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    let validity = Mask::from_iter([false, true]);
    drop(values.take(&[-99i32, -1], &validity));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn take_wide_u128_nullable_panics() {
    let values = Mask::from_iter([true, false, true, false]);
    let validity = Mask::from_iter([false, true]);
    drop(values.take(&[999u128, 1u128 << 64], &validity));
}

#[test]
fn take_custom_four_byte_unaligned_index() {
    use std::ops::Add;

    use num_traits::AsPrimitive;
    use num_traits::Zero;

    // A 4-byte, alignment-1 index type with big-endian storage so reinterpreting its bytes
    // as `&[u32]` would both be misaligned (UB) and read the wrong numeric values.
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
    struct UnalignedBeIndex([u8; 4]);

    impl UnalignedBeIndex {
        fn new(value: u32) -> Self {
            Self(value.to_be_bytes())
        }

        fn get(self) -> usize {
            u32::from_be_bytes(self.0) as usize
        }
    }

    impl Add for UnalignedBeIndex {
        type Output = Self;

        fn add(self, rhs: Self) -> Self::Output {
            Self::new(u32::from_be_bytes(self.0).wrapping_add(u32::from_be_bytes(rhs.0)))
        }
    }

    impl Zero for UnalignedBeIndex {
        fn zero() -> Self {
            Self([0; 4])
        }

        fn is_zero(&self) -> bool {
            self.0 == [0; 4]
        }
    }

    impl AsPrimitive<usize> for UnalignedBeIndex {
        fn as_(self) -> usize {
            self.get()
        }
    }

    impl From<UnalignedBeIndex> for usize {
        fn from(value: UnalignedBeIndex) -> Self {
            value.get()
        }
    }

    assert_eq!(size_of::<UnalignedBeIndex>(), 4);
    assert_eq!(align_of::<UnalignedBeIndex>(), 1);

    let values = Mask::from_iter((0..64).map(|i| i % 3 == 0));
    // Allocate a misaligned starting offset inside a byte-backed buffer.
    let mut storage = [UnalignedBeIndex::zero(); 21];
    let indices = &mut storage[1..20];
    for (i, slot) in indices.iter_mut().enumerate() {
        *slot = UnalignedBeIndex::new(u32::try_from((i * 5) % 64).unwrap());
    }

    let expected_all_valid = Mask::from_iter(indices.iter().map(|idx| values.value(idx.get())));
    assert_eq!(
        values.take(indices, &Mask::new_true(indices.len())),
        expected_all_valid
    );

    let validity = Mask::from_iter((0..indices.len()).map(|i| i % 4 != 0));
    for (i, slot) in indices.iter_mut().enumerate() {
        if !validity.value(i) {
            *slot = UnalignedBeIndex::new(u32::MAX);
        }
    }
    let expected_nullable = Mask::from_iter(
        indices
            .iter()
            .zip(validity.iter())
            .map(|(idx, valid)| valid && values.value(idx.get())),
    );
    assert_eq!(values.take(indices, &validity), expected_nullable);
}
