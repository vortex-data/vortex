// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_layout::LayoutChildType;
use vortex_layout::LayoutRef;
use vortex_layout::segments::SegmentId;
use vortex_utils::aliases::hash_map::Entry;
use vortex_utils::aliases::hash_map::HashMap;

use crate::footer::SegmentSpec;

/// Compressed sizes of a file's fields, keyed by field path.
///
/// Sizes are derived from the file's layout tree and segment map: walking the tree from the root,
/// each physical segment is attributed to the deepest [`FieldPath`] whose layout subtree
/// references it. A segment referenced by more than one field is attributed to their longest
/// common ancestor, so a segment is counted exactly once and the size of a field always equals
/// the sum of its child field sizes plus the bytes attributed directly to it (e.g. struct
/// validity, or auxiliary segments such as zone maps and dictionaries written above the field
/// split).
///
/// Fields nested inside non-struct types (e.g. structs within lists) are not split into separate
/// layout subtrees by the writer, so their bytes are attributed to the enclosing field. The
/// exception is a struct-backed extension written with the [extension layout], whose storage
/// fields get their own paths, such as `point.x`. These paths do not resolve against the file's
/// logical dtype, because [`FieldPath::resolve`] cannot step into an extension.
///
/// File-level metadata, alignment padding, and the footer are not part of any segment and are
/// never attributed.
///
/// [extension layout]: vortex_layout::layouts::extension
#[derive(Debug, Clone)]
pub struct CompressedFieldSizes {
    sizes: HashMap<FieldPath, u64>,
}

impl CompressedFieldSizes {
    pub(crate) fn try_new(root: &LayoutRef, segments: &[SegmentSpec]) -> VortexResult<Self> {
        // Every segment is attributed to the deepest field path referencing it, collapsing to the
        // longest common ancestor if multiple fields reference the same segment.
        let mut attribution = HashMap::<SegmentId, FieldPath>::default();
        // Seed every field path present in the layout tree so empty fields report a zero size.
        let mut sizes = HashMap::<FieldPath, u64>::default();
        sizes.insert(FieldPath::root(), 0);

        // Unlike `children`, `visit_layouts` caches no layout, so this does not grow a cached
        // footer.
        root.visit_layouts(|layout| {
            let is_field = matches!(layout.path().last(), Some(LayoutChildType::Field(_)));
            // A layout that is not a field and references no segment changes no size, so skip it
            // before building its path.
            if !is_field && layout.segment_ids().is_empty() {
                return Ok(());
            }

            // Only field children extend the path. Chunks, zone maps and dictionaries stay in the
            // field of their parent.
            let path = layout
                .path()
                .iter()
                .filter_map(|child_type| match child_type {
                    LayoutChildType::Field(name) => Some(Field::from(name.clone())),
                    _ => None,
                })
                .collect::<FieldPath>();
            // The walk visits a parent before its children, so only a field child can have a path
            // that is not seeded yet.
            if is_field {
                sizes.entry(path.clone()).or_insert(0);
            }

            for &segment_id in layout.segment_ids() {
                match attribution.entry(segment_id) {
                    Entry::Occupied(mut entry) => {
                        let ancestor = common_prefix(entry.get(), &path);
                        entry.insert(ancestor);
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(path.clone());
                    }
                }
            }
            Ok(())
        })?;

        for (segment_id, path) in attribution {
            let segment = segments.get(*segment_id as usize).ok_or_else(|| {
                vortex_err!(
                    "layout references missing segment {} (segment count: {})",
                    *segment_id,
                    segments.len()
                )
            })?;
            // A segment counts towards its attributed field and every enclosing field.
            for len in 0..=path.parts().len() {
                *sizes
                    .entry(FieldPath::from(path.parts()[..len].to_vec()))
                    .or_insert(0) += u64::from(segment.length);
            }
        }

        Ok(Self { sizes })
    }

    /// Returns the compressed size in bytes of the field at the given path, including all of its
    /// descendants, or `None` if the layout tree contains no such field.
    ///
    /// [`FieldPath::root`] returns the same value as [`total`][Self::total].
    pub fn get(&self, path: &FieldPath) -> Option<u64> {
        self.sizes.get(path).copied()
    }

    /// Returns the total compressed size in bytes of all segments referenced by the layout tree.
    pub fn total(&self) -> u64 {
        self.get(&FieldPath::root()).unwrap_or_default()
    }

    /// Iterates over all field paths in the layout tree and their compressed sizes.
    pub fn iter(&self) -> impl Iterator<Item = (&FieldPath, u64)> {
        self.sizes.iter().map(|(path, size)| (path, *size))
    }
}

fn common_prefix(left: &FieldPath, right: &FieldPath) -> FieldPath {
    left.parts()
        .iter()
        .zip(right.parts())
        .take_while(|(l, r)| l == r)
        .map(|(l, _)| l.clone())
        .collect::<Vec<Field>>()
        .into()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::FieldPath;
    use vortex_array::field_path;
    use vortex_array::validity::Validity;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::LayoutChildType;
    use vortex_layout::LayoutRef;
    use vortex_layout::segments::SegmentId;
    use vortex_layout::session::LayoutSession;
    use vortex_session::VortexSession;

    use crate::OpenOptionsSessionExt;
    use crate::WriteOptionsSessionExt;
    use crate::footer::Footer;
    use crate::writer::WriteSummary;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        session
    });

    /// Writes the nested file, and returns the write summary and the file bytes.
    async fn write_nested() -> VortexResult<(WriteSummary, ByteBuffer)> {
        let inner = StructArray::from_fields(&[
            ("c", buffer![10i64, 20, 30, 40].into_array()),
            (
                "d",
                StructArray::from_fields(&[("e", buffer![1.0f64, 2.0, 3.0, 4.0].into_array())])?
                    .into_array(),
            ),
        ])?;
        let root = StructArray::from_fields(&[
            ("a", buffer![1u32, 2, 3, 4].into_array()),
            ("b", inner.into_array()),
        ])?;

        let mut buf = ByteBufferMut::empty();
        let summary = SESSION
            .write_options()
            .write(&mut buf, root.into_array().to_array_stream())
            .await?;
        Ok((summary, ByteBuffer::from(buf)))
    }

    /// Writes a file whose root struct holds layouts of different shapes, and returns the write
    /// summary and the file bytes.
    ///
    /// - `a` is a plain column.
    /// - `k1` and `k2` are constant columns. The writer puts a leaf for each directly under the
    ///   root struct, so a walk maps root slots to leaf children.
    /// - `s` is a nullable struct with a null row. Its validity child sits in slot 0.
    async fn write_layout_shapes() -> VortexResult<(WriteSummary, ByteBuffer)> {
        let nullable = StructArray::try_from_iter_with_validity(
            [("x", buffer![1i32, 2, 3, 4].into_array())],
            Validity::from_iter([true, false, true, true]),
        )?;
        let root = StructArray::from_fields(&[
            ("a", buffer![1u32, 2, 3, 4].into_array()),
            ("k1", buffer![7u8, 7, 7, 7].into_array()),
            ("k2", buffer![9u16, 9, 9, 9].into_array()),
            ("s", nullable.into_array()),
        ])?;

        let mut buf = ByteBufferMut::empty();
        let summary = SESSION
            .write_options()
            .write(&mut buf, root.into_array().to_array_stream())
            .await?;
        Ok((summary, ByteBuffer::from(buf)))
    }

    #[tokio::test]
    async fn nested_field_sizes() -> VortexResult<()> {
        let (summary, _) = write_nested().await?;
        let sizes = summary.footer().compressed_field_sizes()?;

        for path in [
            field_path!(a),
            field_path!(b),
            field_path!(b.c),
            field_path!(b.d),
            field_path!(b.d.e),
        ] {
            assert!(
                sizes.get(&path).is_some_and(|size| size > 0),
                "expected non-zero size for {path}, got {:?}",
                sizes.get(&path)
            );
        }
        assert_eq!(sizes.get(&field_path!(missing)), None);
        assert_eq!(sizes.get(&field_path!(b.d.e.missing)), None);

        // Attribution partitions segments: a field's size is the sum of its children plus its own
        // directly-attributed segments (none here, as the structs are non-nullable).
        let size = |path: FieldPath| sizes.get(&path).unwrap_or_default();
        assert_eq!(
            size(field_path!(b)),
            size(field_path!(b.c)) + size(field_path!(b.d))
        );
        assert_eq!(size(field_path!(b.d)), size(field_path!(b.d.e)));
        assert_eq!(sizes.total(), size(field_path!(a)) + size(field_path!(b)));

        // Every segment in the file is attributed exactly once.
        let segment_total: u64 = summary
            .footer()
            .segment_map()
            .iter()
            .map(|segment| u64::from(segment.length))
            .sum();
        assert_eq!(sizes.total(), segment_total);

        Ok(())
    }

    /// One visit: the child types on the way to a layout, and the segments it references.
    type Visit = (Vec<LayoutChildType>, Vec<SegmentId>);

    /// Collects the visits below `layout` through `slot`, which materializes and caches every
    /// child.
    fn visits_through_slot(
        layout: &LayoutRef,
        layout_path: &mut Vec<LayoutChildType>,
        visits: &mut Vec<Visit>,
    ) -> VortexResult<()> {
        for slot in 0..layout.nslots() {
            let (Some(child_type), Some(child)) = (layout.slot_type(slot), layout.slot(slot)?)
            else {
                continue;
            };
            layout_path.push(child_type);
            visits.push((layout_path.clone(), child.segment_ids()));
            visits_through_slot(&child, layout_path, visits)?;
            layout_path.pop();
        }
        Ok(())
    }

    /// Returns the field sizes of `footer`, keyed by the string form of each path, because
    /// `FieldPath` is not `Ord`.
    fn sorted_field_sizes(footer: &Footer) -> VortexResult<BTreeMap<String, u64>> {
        Ok(footer
            .compressed_field_sizes()?
            .iter()
            .map(|(path, size)| (path.to_string(), size))
            .collect())
    }

    #[tokio::test]
    async fn visit_layouts_matches_a_walk_that_builds_every_layout() -> VortexResult<()> {
        let (summary, bytes) = write_layout_shapes().await?;
        let reopened = SESSION.open_options().open_buffer(bytes)?;
        let reopened_root = reopened.footer().layout();
        assert!(
            (0..reopened_root.nslots())
                .any(|slot| reopened_root.dyn_leaf_slot_segment_ids(slot).is_some()),
            "no leaf sits directly under the root, so the slot mapping of leaves is not exercised"
        );
        // Compare before the walks below cache the reopened footer's layouts.
        assert_eq!(
            sorted_field_sizes(reopened.footer())?,
            sorted_field_sizes(summary.footer())?
        );

        // The writer's footer holds materialized layouts, so the walk materializes every child.
        // The reopened footer reads its layouts from a flatbuffer, so the walk skips its leaves.
        for footer in [summary.footer(), reopened.footer()] {
            let root = footer.layout();
            let mut visits = Vec::new();
            root.visit_layouts(|layout| {
                visits.push((layout.path().to_vec(), layout.segment_ids().to_vec()));
                Ok(())
            })?;

            let mut expected = vec![(Vec::new(), root.segment_ids())];
            visits_through_slot(root, &mut Vec::new(), &mut expected)?;
            assert!(
                expected
                    .iter()
                    .any(|(_, segment_ids)| !segment_ids.is_empty()),
                "the file has no segments, so the comparison proves nothing"
            );
            assert_eq!(visits, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn compressed_field_sizes_keeps_no_layout_in_the_footer() -> VortexResult<()> {
        let (_, bytes) = write_layout_shapes().await?;
        let reopened = SESSION.open_options().open_buffer(bytes)?;
        let root = reopened.footer().layout();
        assert!(
            (0..root.nslots()).any(|slot| {
                root.slot_type(slot).is_some() && root.dyn_leaf_slot_segment_ids(slot).is_none()
            }),
            "the walk materializes no root child, so the test proves nothing"
        );

        // Every layout below the root hangs off a root child, so a root that caches no child
        // means that the footer keeps no layout below the root.
        assert!(
            cached_slots(root)?.is_empty(),
            "a reopened footer already caches a child"
        );
        reopened.footer().compressed_field_sizes()?;
        assert!(
            cached_slots(root)?.is_empty(),
            "computing the field sizes left a child in the footer"
        );

        // `children` caches every root child, so the check must now find one.
        root.children()?;
        assert!(
            !cached_slots(root)?.is_empty(),
            "the check missed the children that `children` cached"
        );
        Ok(())
    }

    #[tokio::test]
    async fn compressed_field_sizes_caches_nothing_below_a_cached_layout() -> VortexResult<()> {
        let (_, bytes) = write_nested().await?;
        let reopened = SESSION.open_options().open_buffer(bytes)?;
        let root = reopened.footer().layout();

        // A scan that reads `b` leaves its layout in the root's cache.
        let b_slot = (0..root.nslots())
            .find(|&slot| root.slot_type(slot) == Some(LayoutChildType::Field("b".into())))
            .expect("the root has a field `b`");
        let b = root.slot(b_slot)?.expect("the slot of `b` is present");
        assert!(
            (0..b.nslots())
                .any(|slot| b.slot_type(slot).is_some()
                    && b.dyn_leaf_slot_segment_ids(slot).is_none()),
            "the walk materializes no child of `b`, so the test proves nothing"
        );
        assert_eq!(cached_slots(root)?, [b_slot]);
        assert!(
            cached_slots(&b)?.is_empty(),
            "a new `b` already caches a child"
        );

        // The walk goes through the cached `b`, but caches no other root child and no child of `b`.
        reopened.footer().compressed_field_sizes()?;
        assert_eq!(cached_slots(root)?, [b_slot]);
        assert!(
            cached_slots(&b)?.is_empty(),
            "computing the field sizes left a child of `b` in the footer"
        );
        Ok(())
    }

    /// Returns the slots whose child `layout` caches.
    ///
    /// `dyn_slot_without_caching` returns the cached child, or a new child. So two calls return the
    /// same `Arc` only for a child that `layout` caches.
    fn cached_slots(layout: &LayoutRef) -> VortexResult<Vec<usize>> {
        let mut cached = Vec::new();
        for slot in 0..layout.nslots() {
            if let (Some(first), Some(second)) = (
                layout.dyn_slot_without_caching(slot)?,
                layout.dyn_slot_without_caching(slot)?,
            ) && Arc::ptr_eq(&first, &second)
            {
                cached.push(slot);
            }
        }
        Ok(cached)
    }

    #[tokio::test]
    async fn column_sizes_in_schema_order() -> VortexResult<()> {
        let (summary, _) = write_nested().await?;
        let sizes = summary.footer().compressed_field_sizes()?;

        assert_eq!(
            summary.compressed_column_sizes()?,
            vec![
                sizes.get(&field_path!(a)).unwrap_or_default(),
                sizes.get(&field_path!(b)).unwrap_or_default(),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn non_struct_file_reports_single_column() -> VortexResult<()> {
        let mut buf = ByteBufferMut::empty();
        let summary = SESSION
            .write_options()
            .write(
                &mut buf,
                buffer![1i32, 2, 3, 4].into_array().to_array_stream(),
            )
            .await?;

        let sizes = summary.footer().compressed_field_sizes()?;
        assert!(sizes.total() > 0);
        assert_eq!(sizes.get(&FieldPath::root()), Some(sizes.total()));
        assert_eq!(summary.compressed_column_sizes()?, vec![sizes.total()]);
        Ok(())
    }
}
