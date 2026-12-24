// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reduce a canonical chunk to one digest per row.
//!
//! [`row_digests`] walks a canonical array and returns a [`RowDigest`] for every row: a 64-bit
//! digest of the row's logical content, and the number of bytes that content would occupy
//! serialized. A rolling cutter rolls the digests through its GEAR hash to place chunk boundaries,
//! and spends the widths as its chunk size budget.
//!
//! Rows are reduced to digests rather than hashed from their encoded bytes because a digest must
//! depend only on the row's own logical values: identical rows then digest identically wherever
//! they appear, in this file or in a later version of it, which is what lets boundaries
//! re-synchronize after an edit shifts rows.
//!
//! Every digest is whitened through [`mix64`]. Typical columns (sequential ids, near-constant
//! timestamps, low-cardinality categories) carry very little per-byte entropy, and hashing their
//! bytes directly starves the rolling hash of boundary candidates, degrading cuts into fixed
//! strides that never re-align after a shift. Whitening restores a uniform candidate
//! distribution for any content while staying a pure function of the row.
//!
//! Null rows fold only their validity marker. The value behind a null is undefined padding that
//! need not be a function of the logical content, so letting it reach the digest would make
//! boundaries depend on how nulls happened to be encoded.

use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::decimal::DecimalArrayExt;
use vortex_array::arrays::extension::ExtensionArraySlotsExt;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::map::MapArraySlotsExt;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::union::UnionArrayExt;
use vortex_array::arrays::union::UnionArraySlotsExt;
use vortex_array::arrays::varbinview::VarBinViewArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

/// One row's digest and the serialized width of its content in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RowDigest {
    pub(super) hash: u64,
    pub(super) width: u64,
}

impl RowDigest {
    /// Fold a nested or sibling value into this row's digest.
    #[inline]
    fn fold(&mut self, other: Self) {
        // A sibling can equal the accumulated digest, e.g. (x, {x}). Keep the two
        // operands asymmetric so equal inputs do not cancel.
        self.hash = mix64(self.hash.rotate_left(23).wrapping_add(other.hash));
        self.width += other.width;
    }
}

/// A SplitMix64-style finalizer that whitens content before it reaches the rolling hash.
#[inline]
pub(super) fn mix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fold a byte string into a digest, eight little-endian bytes at a time.
#[inline]
fn fold_bytes(mut digest: u64, bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    for word in words {
        digest = mix64(digest ^ u64::from_le_bytes(*word));
    }
    if !tail.is_empty() {
        let mut word = [0u8; 8];
        word[..tail.len()].copy_from_slice(tail);
        digest = mix64(digest ^ u64::from_le_bytes(word));
    }
    digest
}

/// Digest every row of `canonical`.
pub(super) fn row_digests(
    canonical: &Canonical,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<RowDigest>> {
    let mut rows = content_digests(canonical, ctx)?;
    // Empty structs and other zero-width rows still need to advance the cutter.
    // Charge this minimum only once, after accounting for all nested fields.
    for row in &mut rows {
        row.width = row.width.max(1);
    }
    Ok(rows)
}

fn content_digests(canonical: &Canonical, ctx: &mut ExecutionCtx) -> VortexResult<Vec<RowDigest>> {
    let len = canonical.len();
    match canonical {
        // A null column has no content to distinguish its rows, so every row digests alike and
        // boundaries within it fall back to `max_chunk_bytes` strides. Rows are still charged a
        // byte apiece: a zero width would never advance the chunk budget, and the column would
        // never be cut at all.
        Canonical::Null(array) => Ok(vec![
            RowDigest {
                hash: mix64(0),
                width: 1
            };
            array.len()
        ]),

        Canonical::Bool(array) => {
            let bits = array.to_bit_buffer();
            leaf_digests(len, &BoolArrayExt::validity(array), ctx, |row, seed| {
                (mix64(seed ^ u64::from(bits.value(row))), 1)
            })
        }

        Canonical::Primitive(array) => fixed_width_digests(
            len,
            &PrimitiveArrayExt::validity(array),
            ctx,
            &array.buffer_handle().to_host_sync(),
            array.ptype().byte_width(),
        ),

        Canonical::Decimal(array) => fixed_width_digests(
            len,
            &DecimalArrayExt::validity(array),
            ctx,
            &array.buffer_handle().to_host_sync(),
            array.values_type().byte_width(),
        ),

        Canonical::FixedSizeBinary(array) => fixed_width_digests(
            len,
            &FixedSizeBinaryArrayExt::validity(array),
            ctx,
            &array.values(),
            array.byte_width() as usize,
        ),

        Canonical::VarBinView(array) => {
            let views = array.resolved_views();
            leaf_digests(len, &array.varbinview_validity(), ctx, |row, seed| {
                let bytes = views.bytes(row);
                let width = bytes.len() as u64;
                (fold_bytes(mix64(seed ^ width), bytes), 4 + width)
            })
        }

        Canonical::Struct(array) => {
            let validity = array.struct_validity();
            let mask = validity.execute_mask(len, ctx)?;
            let mut rows = masked_digests(&mask, validity.nullability(), |_, seed| (seed, 0));
            // Keep one field in memory at a time and fold it in declaration order.
            for field in array.iter_unmasked_fields() {
                fold_selected(&mut rows, field, &mask, ctx)?;
            }
            Ok(rows)
        }

        Canonical::FixedSizeList(array) => {
            let list_size = usize::try_from(array.list_size())
                .map_err(|_| vortex_err!("fixed size list size overflows usize"))?;
            nested_digests(
                len,
                &array.fixed_size_list_validity(),
                ctx,
                array.elements(),
                |row| row * list_size..(row + 1) * list_size,
            )
        }

        Canonical::List(array) => {
            // List views may overlap and need not ascend, so each row's range comes from its own
            // offset and size rather than from a cumulative scan of the offsets.
            let offsets = to_indices(array.offsets(), ctx)?;
            let sizes = to_indices(array.sizes(), ctx)?;
            nested_digests(
                len,
                &array.listview_validity(),
                ctx,
                array.elements(),
                |row| offsets[row]..offsets[row] + sizes[row],
            )
        }

        // A map is stored as a list of non-nullable {key, value} structs, and that list also
        // carries the map's validity, so its rows already digest exactly as the map's rows do.
        Canonical::Map(array) => child_digests(array.entries(), ctx),

        Canonical::Union(array) => {
            let type_ids = array.type_ids().clone().execute::<PrimitiveArray>(ctx)?;
            let tags = type_ids.as_slice::<u8>();
            let variants = array.variants();
            let validity = PrimitiveArrayExt::validity(&type_ids);
            let mask = validity.execute_mask(len, ctx)?;
            let mut rows = masked_digests(&mask, validity.nullability(), |row, seed| {
                (mix64(seed ^ u64::from(tags[row])), 1)
            });
            // Sparse children are row-aligned. Keep just the selected digest for each row.
            for (index, child) in array.iter_children().enumerate() {
                let selected = Mask::from_iter(mask.iter().enumerate().map(|(row, valid)| {
                    valid && variants.tag_to_child_index(tags[row]) == Some(index)
                }));
                fold_selected(&mut rows, child, &selected, ctx)?;
            }
            Ok(rows)
        }

        Canonical::Extension(array) => child_digests(array.storage(), ctx),

        // A variant row's value spans an arbitrary encoding plus an optional shredded tree that
        // `execute_scalar` merges, so there is no flat buffer to walk: digest the scalars
        // themselves, at the cost of materializing one per row.
        Canonical::Variant(array) => {
            let mut probe = array.clone().into_array().repeated_probe();
            (0..len)
                .map(|row| {
                    let scalar = probe.execute_scalar(row, ctx)?;
                    if scalar.is_null() {
                        return Ok(RowDigest {
                            hash: mix64(0),
                            width: 1,
                        });
                    }
                    let mut hasher = DigestHasher::default();
                    scalar.hash(&mut hasher);
                    Ok(RowDigest {
                        hash: mix64(mix64(1) ^ hasher.digest),
                        width: scalar_width(&scalar),
                    })
                })
                .collect()
        }
    }
}

/// Select before descending so a hidden list view cannot cause its elements
/// to be folded, even when many hidden rows reference the same large span.
fn fold_selected(
    rows: &mut [RowDigest],
    child: &ArrayRef,
    selected: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    match selected {
        Mask::AllFalse(_) => {}
        Mask::AllTrue(_) => {
            for (row, digest) in rows.iter_mut().zip(child_digests(child, ctx)?) {
                row.fold(digest);
            }
        }
        Mask::Values(mask) => {
            let visible = child.filter(selected.clone())?;
            for (&index, digest) in mask.indices().iter().zip(child_digests(&visible, ctx)?) {
                rows[index].fold(digest);
            }
        }
    }
    Ok(())
}

/// Digest a child array, canonicalizing it first.
fn child_digests(child: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Vec<RowDigest>> {
    let child = child.clone().execute::<Canonical>(ctx)?;
    content_digests(&child, ctx)
}

/// Digest the rows of an array.
///
/// Each row is seeded with its validity marker; `value` folds a valid row's content into that
/// seed and reports the content's serialized width. Null rows keep the bare seed.
fn leaf_digests(
    len: usize,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
    value: impl FnMut(usize, u64) -> (u64, u64),
) -> VortexResult<Vec<RowDigest>> {
    let mask = validity.execute_mask(len, ctx)?;
    Ok(masked_digests(&mask, validity.nullability(), value))
}

/// Seed row digests from an already evaluated validity mask.
fn masked_digests(
    mask: &Mask,
    nullability: Nullability,
    mut value: impl FnMut(usize, u64) -> (u64, u64),
) -> Vec<RowDigest> {
    let len = mask.len();
    // A non-nullable dtype serializes no validity marker at all.
    let marker_width = u64::from(nullability == Nullability::Nullable);
    let valid_seed = mix64(1);
    let null_digest = RowDigest {
        hash: mix64(0),
        width: marker_width,
    };
    match mask {
        Mask::AllTrue(_) => (0..len)
            .map(|row| {
                let (hash, width) = value(row, valid_seed);
                RowDigest {
                    hash,
                    width: width + marker_width,
                }
            })
            .collect(),
        Mask::AllFalse(_) => vec![null_digest; len],
        Mask::Values(mask) => mask
            .bit_buffer()
            .iter()
            .enumerate()
            .map(|(row, valid)| {
                if valid {
                    let (hash, width) = value(row, valid_seed);
                    RowDigest {
                        hash,
                        width: width + marker_width,
                    }
                } else {
                    null_digest
                }
            })
            .collect(),
    }
}

/// Digest fixed-width values stored back to back in `bytes`.
fn fixed_width_digests(
    len: usize,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
    bytes: &[u8],
    width: usize,
) -> VortexResult<Vec<RowDigest>> {
    leaf_digests(len, validity, ctx, |row, seed| {
        (
            fold_bytes(seed, &bytes[row * width..(row + 1) * width]),
            width as u64,
        )
    })
}

/// Limit temporary child digests to 128 KiB per level, even for one huge list.
const ELEMENT_BATCH: usize = 8192;

fn nested_digests(
    len: usize,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
    elements: &ArrayRef,
    range: impl Fn(usize) -> Range<usize>,
) -> VortexResult<Vec<RowDigest>> {
    let mask = validity.execute_mask(len, ctx)?;
    let mut rows = masked_digests(&mask, validity.nullability(), |row, seed| {
        (mix64(seed ^ range(row).len() as u64), 4)
    });

    fold_elements(&mut rows, &mask, range, |window| {
        child_digests(&elements.slice(window)?, ctx)
    })?;
    Ok(rows)
}

fn fold_elements(
    rows: &mut [RowDigest],
    mask: &Mask,
    range: impl Fn(usize) -> Range<usize>,
    mut load: impl FnMut(Range<usize>) -> VortexResult<Vec<RowDigest>>,
) -> VortexResult<()> {
    let count = rows.len();
    let mut window = 0..0;
    let mut batch = Vec::new();
    for (index, row) in rows.iter_mut().enumerate() {
        if !mask.value(index) {
            continue;
        }
        let mut span = range(index);
        while !span.is_empty() {
            if !window.contains(&span.start) {
                // Coalesce adjacent or overlapping spans in either direction.
                // Scattered ListViews must never digest the gaps between rows.
                window = span.start..span.end.min(span.start.saturating_add(ELEMENT_BATCH));
                if window.len() < ELEMENT_BATCH {
                    for next in index + 1..count {
                        if !mask.value(next) {
                            continue;
                        }
                        let upcoming = range(next);
                        if upcoming.is_empty() {
                            continue;
                        }
                        if upcoming.start > window.end || upcoming.end < window.start {
                            break;
                        }
                        let merged = window.start.min(upcoming.start)..window.end.max(upcoming.end);
                        if merged.len() > ELEMENT_BATCH {
                            break;
                        }
                        window = merged;
                    }
                }
                batch = load(window.clone())?;
            }
            let stop = span.end.min(window.end);
            for element in &batch[span.start - window.start..stop - window.start] {
                row.fold(*element);
            }
            span.start = stop;
        }
    }
    Ok(())
}

/// Read an offsets or sizes array into element indices.
fn to_indices(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Vec<usize>> {
    let array = array.clone().execute::<PrimitiveArray>(ctx)?;
    match_each_integer_ptype!(array.ptype(), |P| {
        collect_indices(array.as_slice::<P>())
    })
}

fn collect_indices<P: Copy + TryInto<usize>>(values: &[P]) -> VortexResult<Vec<usize>> {
    values
        .iter()
        .map(|&index| {
            index
                .try_into()
                .map_err(|_| vortex_err!("list index does not fit usize"))
        })
        .collect()
}

/// Apply the row budget rules to a Variant payload independently of its Rust
/// hash representation. Dynamic values carry a one-byte kind tag. Variable
/// lengths use four bytes. Only the outer Variant has a schema-level validity
/// marker. Shredding can change the nullability of its payload's storage.
fn scalar_width(scalar: &Scalar) -> u64 {
    if scalar.is_null() {
        return 1;
    }
    u64::from(scalar.dtype().is_nullable()) + payload_width(scalar)
}

fn payload_width(scalar: &Scalar) -> u64 {
    if scalar.is_null() {
        return 1;
    }
    match scalar.dtype() {
        DType::Null => 0,
        DType::Bool(_) => 1,
        DType::Primitive(ptype, _) => ptype.byte_width() as u64,
        DType::Decimal(dtype, _) => dtype.canonical_values_type().byte_width() as u64,
        DType::FixedSizeBinary(size, _) => u64::from(*size),
        DType::Utf8(_) | DType::Binary(_) => 4 + scalar.approx_nbytes() as u64,
        DType::List(..) | DType::FixedSizeList(..) => {
            4 + scalar
                .as_list()
                .elements()
                .into_iter()
                .flatten()
                .map(|item| payload_width(&item))
                .sum::<u64>()
        }
        DType::Map(..) => {
            4 + scalar
                .as_map()
                .entries()
                .map(|(k, v)| payload_width(&k) + payload_width(&v))
                .sum::<u64>()
        }
        DType::Struct(fields, _) => scalar
            .as_struct()
            .fields_iter()
            .into_iter()
            .flatten()
            .zip(fields.names().iter())
            // Variant objects carry dynamic keys, unlike a column with a fixed struct schema.
            .map(|(field, name)| 4 + name.as_ref().len() as u64 + payload_width(&field))
            .sum(),
        DType::Union(..) => 1 + scalar.as_union().child().as_ref().map_or(0, payload_width),
        DType::Variant(_) => 1 + scalar.as_variant().value().map_or(0, payload_width),
        DType::Extension(_) => payload_width(&scalar.as_extension().to_storage_scalar()),
    }
}

/// A [`Hasher`] that folds written bytes into a whitened digest, so values with no flat buffer
/// to walk can be digested through their [`Hash`] implementation.
#[derive(Default)]
struct DigestHasher {
    digest: u64,
}

impl Hasher for DigestHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.digest = fold_bytes(self.digest, bytes);
    }

    fn finish(&self) -> u64 {
        self.digest
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::UnionArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::UnionVariants;
    use vortex_buffer::buffer;

    use super::*;
    use crate::test::SESSION;

    #[test]
    fn digest_depends_on_logical_values_across_encodings_and_batches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let constant = ConstantArray::new(42i64, 5).into_array();
        let plain = PrimitiveArray::from_iter([0i64, 42, 42, 42, 42, 42, 0]).into_array();
        let expected = row_digests(&constant.execute::<Canonical>(&mut ctx)?, &mut ctx)?;
        let mut actual = Vec::new();
        for range in [1..3, 3..6] {
            let part = plain.slice(range)?.execute::<Canonical>(&mut ctx)?;
            actual.extend(row_digests(&part, &mut ctx)?);
        }
        assert_eq!(actual, expected);
        assert!(actual.iter().all(|row| row.width == 8));
        Ok(())
    }

    #[test]
    fn shredded_and_unshredded_variant_digests_match() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Variant(Nullability::Nullable);
        let core = |first: i32| -> VortexResult<ArrayRef> {
            let values = [
                Scalar::variant(Scalar::from(first)).cast(&dtype)?,
                Scalar::null(dtype.clone()),
                Scalar::variant(Scalar::from(3i32)).cast(&dtype)?,
            ];
            Ok(ChunkedArray::try_new(
                values.map(|s| ConstantArray::new(s, 1).into_array()),
                dtype.clone(),
            )?
            .into_array())
        };
        let plain = Canonical::Variant(VariantArray::try_new(core(10)?, None)?);
        let typed = PrimitiveArray::from_option_iter([Some(10i32), Some(20), None]);
        let shredded =
            Canonical::Variant(VariantArray::try_new(core(1)?, Some(typed.into_array()))?);
        let rows = row_digests(&plain, &mut ctx)?;
        assert_eq!(rows, row_digests(&shredded, &mut ctx)?);
        assert_ne!(rows[0].hash, rows[2].hash);
        assert_eq!(rows[1].width, 1);
        Ok(())
    }

    #[test]
    fn alternating_singletons_only_load_requested_elements() -> VortexResult<()> {
        let offsets = [0, ELEMENT_BATCH, 0, ELEMENT_BATCH];
        let mut rows = [RowDigest::default(); 4];
        let mut work = 0;
        fold_elements(
            &mut rows,
            &Mask::new_true(4),
            |row| offsets[row]..offsets[row] + 1,
            |window| {
                work += window.len();
                Ok(vec![RowDigest::default(); window.len()])
            },
        )?;
        assert_eq!(work, 4);
        Ok(())
    }

    #[test]
    fn descending_singletons_read_each_element_once() -> VortexResult<()> {
        let n = ELEMENT_BATCH * 2 + 3;
        let mut work = 0;
        let mut rows = vec![RowDigest::default(); n];
        fold_elements(
            &mut rows,
            &Mask::new_true(n),
            |i| n - i - 1..n - i,
            |window| {
                work += window.len();
                Ok(vec![RowDigest::default(); window.len()])
            },
        )?;
        assert_eq!(work, n);
        Ok(())
    }

    #[test]
    fn large_overlapping_lists_preserve_order_across_batches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let n = ELEMENT_BATCH + 17;
        let values = PrimitiveArray::from_iter(0..n as u64).into_array();
        let spans = [0..n, 5..n, 0..n, 0..n];
        let rows = nested_digests(
            4,
            &Validity::from_iter([true, true, false, true]),
            &mut ctx,
            &values,
            |i| spans[i].clone(),
        )?;
        let children = child_digests(&values, &mut ctx)?;
        for i in [0, 1, 3] {
            let mut expected = RowDigest {
                hash: mix64(mix64(1) ^ spans[i].len() as u64),
                width: 5,
            };
            for child in &children[spans[i].clone()] {
                expected.fold(*child);
            }
            assert_eq!(rows[i], expected);
        }
        assert_eq!(
            rows[2],
            RowDigest {
                hash: mix64(0),
                width: 1
            }
        );
        Ok(())
    }

    #[test]
    fn overlapping_sliced_lists_match_compact_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let view = ListViewArray::try_new(
            buffer![99i32, 2, 3, 4, 88].into_array(),
            buffer![0u32, 2, 4, 1, 4].into_array(),
            buffer![1u32, 2, 0, 2, 1].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array()
        .slice(1..4)?
        .execute::<Canonical>(&mut ctx)?;
        let compact = ListViewArray::try_new(
            buffer![3i32, 4, 2, 3].into_array(),
            buffer![0u32, 2, 2].into_array(),
            buffer![2u32, 0, 2].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        let rows = row_digests(&view, &mut ctx)?;
        assert_eq!(rows, row_digests(&Canonical::List(compact), &mut ctx)?);
        assert_eq!(
            rows.iter().map(|row| row.width).collect::<Vec<_>>(),
            [12, 4, 12]
        );
        Ok(())
    }

    #[test]
    fn variant_budget_counts_logical_payloads() {
        let number = Scalar::from(7i32);
        let list = Scalar::list(
            number.dtype().clone(),
            vec![number.clone(), number.clone()],
            Nullability::NonNullable,
        );
        assert_eq!(scalar_width(&Scalar::variant(number)), 1 + 4);
        assert_eq!(scalar_width(&Scalar::variant(list)), 1 + 4 + 8);
        let text = Scalar::utf8("abc", Nullability::Nullable);
        assert_eq!(scalar_width(&Scalar::variant(text)), 1 + 4 + 3);
        assert_eq!(
            scalar_width(&Scalar::null(DType::Variant(Nullability::Nullable))),
            1
        );
    }

    #[test]
    fn object_budget_counts_key_bytes_independently_of_storage_nullability() {
        let width = |key: &str, nullability| {
            let field = Scalar::utf8("v", nullability);
            let fields = [(key, field.dtype().clone())].into_iter().collect();
            let object = Scalar::struct_(DType::Struct(fields, nullability), vec![field]);
            scalar_width(&Scalar::variant(object))
        };
        let short = width("k", Nullability::NonNullable);
        assert_eq!(short, 1 + 4 + 1 + 4 + 1);
        assert_eq!(width("k", Nullability::Nullable), short);
        assert_eq!(width("long_key", Nullability::Nullable), short + 7);
    }

    #[test]
    fn union_tag_and_matching_value_do_not_cancel() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let left = PrimitiveArray::from_iter([5i32, 0, 6, 5]).into_array();
        let right = PrimitiveArray::from_iter([0i64, 9, 0, 101]).into_array();
        let variants = UnionVariants::try_new(
            ["left", "right"].into(),
            vec![left.dtype().clone(), right.dtype().clone()],
            vec![5, 9],
        )?;
        let array = UnionArray::try_new(
            PrimitiveArray::from_iter([5u8, 9, 5, 5]).into_array(),
            variants,
            [left, right],
        )?;
        let rows = row_digests(&Canonical::Union(array), &mut ctx)?;
        assert_ne!(rows[0].hash, rows[1].hash);
        assert_ne!(rows[0].hash, rows[2].hash);
        assert_eq!(rows[0], rows[3]);
        assert_eq!(rows[0].width, 5);
        assert_eq!(rows[1].width, 9);
        assert!(rows.iter().all(|row| row.hash != mix64(0)));
        Ok(())
    }

    #[test]
    fn decimal_width_follows_precision_across_input_buffers() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(8, 2);
        let narrow = DecimalArray::from_iter([-7i32, 8], dtype);
        let wide = DecimalArray::from_iter([-7i128, 8], dtype);
        assert_eq!(
            row_digests(&Canonical::Decimal(narrow), &mut ctx)?,
            row_digests(&Canonical::Decimal(wide), &mut ctx)?
        );
        Ok(())
    }

    #[test]
    fn repeated_nested_values_do_not_cancel() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let x = PrimitiveArray::from_iter([1i64, 2, 1]).into_array();
        let nested = StructArray::from_fields(&[("x", x.clone())])?.into_array();
        let rows = StructArray::from_fields(&[("x", x), ("nested", nested)])?;
        let digests = row_digests(&Canonical::Struct(rows), &mut ctx)?;
        assert_ne!(digests[0].hash, digests[1].hash);
        assert_eq!(digests[0], digests[2]);
        assert!(digests.iter().all(|row| row.width == 16));
        Ok(())
    }

    #[test]
    fn empty_rows_advance_the_byte_budget() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let empty = StructArray::try_new(Default::default(), [], 100, Validity::NonNullable)?;
        let digests = row_digests(&Canonical::Struct(empty), &mut ctx)?;
        assert_eq!(digests.len(), 100);
        assert!(digests.iter().all(|row| row.width == 1));
        Ok(())
    }

    #[test]
    fn null_padding_does_not_affect_digest_or_width() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut digest = |padding: i64| {
            let array =
                PrimitiveArray::new(buffer![42i64, padding], Validity::from_iter([true, false]));
            row_digests(&Canonical::Primitive(array), &mut ctx)
        };
        let rows = digest(0)?;
        assert_eq!(rows, digest(i64::MAX)?);
        assert_eq!([rows[0].width, rows[1].width], [9, 1]);
        Ok(())
    }
}
