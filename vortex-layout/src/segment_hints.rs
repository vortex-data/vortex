// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded metadata-only advisory segment planning. No segment data is requested.

use std::collections::BTreeSet;

use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldMask;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use crate::SplitRange;
use crate::segments::SegmentId;

/// Logical work and retained-state limits; preexisting reader/footer metadata is excluded.
#[derive(Clone, Copy, Debug)]
pub struct SegmentHintLimits {
    /// Maximum input masks, checked before examining any mask.
    pub max_fields: usize,
    /// Maximum number of components in an input field path.
    pub max_field_depth: usize,
    /// Maximum reader visits, including the root and transparent wrappers.
    pub max_visits: usize,
    /// Maximum total immediate child slots in readers considered for construction. Bounds new
    /// cache/name/dtype/expression entries, not allocator RSS or preexisting metadata bytes.
    /// Also bounds each struct field-name lookup before scanning its metadata.
    pub max_child_slots: usize,
    /// Maximum simultaneous reader depth, with the root at depth one.
    pub max_depth: usize,
    /// Maximum unique segment IDs retained.
    pub max_segments: usize,
    /// Maximum sum of encoded bytes of unique segments.
    pub max_bytes: u64,
}

/// Advisory refusal; callers may continue normal demand execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SegmentHintRefusal {
    /// A requested reader has no metadata hint implementation.
    UnsupportedLayout,
    /// A configured logical planning limit was reached.
    BudgetExceeded,
}

/// Shared sticky budget and segment collector for one planning call.
///
/// The resolver must validate segment IDs and return their encoded size without reading data.
/// Call `visit` before constructing each reader. A refusal aborts traversal via `VortexResult`,
/// while `refusal` carries its typed reason; errors without a refusal remain real errors.
pub struct SegmentHintCollector<'a> {
    limits: SegmentHintLimits,
    resolve_size: &'a mut dyn FnMut(SegmentId) -> VortexResult<u64>,
    segments: BTreeSet<SegmentId>,
    bytes: u64,
    visits: usize,
    child_slots: usize,
    depth: usize,
    refusal: Option<SegmentHintRefusal>,
}

impl<'a> SegmentHintCollector<'a> {
    /// Start one planning call with a file-specific metadata size resolver.
    pub fn new(
        limits: SegmentHintLimits,
        resolve_size: &'a mut dyn FnMut(SegmentId) -> VortexResult<u64>,
    ) -> Self {
        Self {
            limits,
            resolve_size,
            segments: BTreeSet::new(),
            bytes: 0,
            visits: 0,
            child_slots: 0,
            depth: 0,
            refusal: None,
        }
    }

    /// Validate bounded mask input before traversal. Empty masks select no fields; All selects
    /// all fields; duplicates are allowed and do not count segment bytes twice.
    pub fn validate_fields(&mut self, dtype: &DType, fields: &[FieldMask]) -> VortexResult<()> {
        if fields.len() > self.limits.max_fields {
            return self.refuse(SegmentHintRefusal::BudgetExceeded);
        }
        for mask in fields {
            let path = match mask {
                FieldMask::All => continue,
                FieldMask::Prefix(path) | FieldMask::Exact(path) => path,
            };
            if path.parts().len() > self.limits.max_field_depth {
                return self.refuse(SegmentHintRefusal::BudgetExceeded);
            }
            let mut dtype = dtype.clone();
            for field in path.parts() {
                let Field::Name(name) = field else {
                    vortex_bail!("Expected named field in segment hint mask: {field:?}");
                };
                let fields = dtype
                    .as_struct_fields_opt()
                    .ok_or_else(|| vortex_err!("Field {name} descends into non-struct dtype"))?;
                if fields.nfields() > self.limits.max_child_slots {
                    return self.refuse(SegmentHintRefusal::BudgetExceeded);
                }
                dtype = fields
                    .find(name)
                    .and_then(|idx| fields.field_by_index(idx))
                    .ok_or_else(|| vortex_err!("Unknown segment hint field: {name}"))?;
            }
        }
        Ok(())
    }

    /// Consume traversal capacity before reader construction, sharing the budget across siblings.
    pub fn visit(&mut self, f: impl FnOnce(&mut Self) -> VortexResult<()>) -> VortexResult<()> {
        if let Some(reason) = self.refusal {
            return self.refuse(reason);
        }
        if self.visits >= self.limits.max_visits || self.depth >= self.limits.max_depth {
            return self.refuse(SegmentHintRefusal::BudgetExceeded);
        }
        self.visits += 1;
        self.depth += 1;
        let result = f(self);
        self.depth -= 1;
        result
    }

    /// Account immediate child slots before constructing a reader. Cached readers may be
    /// conservatively charged again; this can refuse useful hints but cannot affect scan results.
    pub fn reserve_child_slots(&mut self, count: usize) -> VortexResult<()> {
        if let Some(reason) = self.refusal {
            return self.refuse(reason);
        }
        let Some(total) = self
            .child_slots
            .checked_add(count)
            .filter(|total| *total <= self.limits.max_child_slots)
        else {
            return self.refuse(SegmentHintRefusal::BudgetExceeded);
        };
        self.child_slots = total;
        Ok(())
    }

    /// Validate reader-relative and root-relative bounds without overflowing coordinates.
    pub fn check_range(range: &SplitRange, row_count: u64) -> VortexResult<()> {
        range.check_bounds(row_count)?;
        range
            .row_offset()
            .checked_add(range.row_range().end)
            .ok_or_else(|| vortex_err!("Segment hint row offset overflow"))?;
        Ok(())
    }

    /// Register one encoded segment, accounting its size only on the first occurrence.
    pub fn push(&mut self, id: SegmentId) -> VortexResult<()> {
        if let Some(reason) = self.refusal {
            return self.refuse(reason);
        }
        if self.segments.contains(&id) {
            return Ok(());
        }
        if self.segments.len() >= self.limits.max_segments {
            return self.refuse(SegmentHintRefusal::BudgetExceeded);
        }
        let size = (self.resolve_size)(id)?;
        let Some(bytes) = self
            .bytes
            .checked_add(size)
            .filter(|bytes| *bytes <= self.limits.max_bytes)
        else {
            return self.refuse(SegmentHintRefusal::BudgetExceeded);
        };
        self.segments.insert(id);
        self.bytes = bytes;
        Ok(())
    }

    /// Abort this entire advisory plan; partial IDs are immediately discarded.
    pub fn refuse(&mut self, reason: SegmentHintRefusal) -> VortexResult<()> {
        self.refusal.get_or_insert(reason);
        self.segments.clear();
        vortex_bail!("Segment hint plan refused: {:?}", self.refusal);
    }

    /// Typed sticky refusal, independent of diagnostic error text.
    pub fn refusal(&self) -> Option<SegmentHintRefusal> {
        self.refusal
    }

    /// Consume a successful plan. Refused plans contain no partial IDs.
    pub fn finish(self) -> Result<Vec<SegmentId>, SegmentHintRefusal> {
        match self.refusal {
            Some(reason) => Err(reason),
            None => Ok(self.segments.into_iter().collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::LayoutChildren;
    use crate::LayoutRef;
    use crate::OwnedLayoutChildren;
    use crate::layouts::chunked::ChunkedLayout;
    use crate::layouts::dict::DictLayout;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::foreign::new_foreign_layout;
    use crate::layouts::struct_::StructLayout;
    use crate::segments::SegmentFuture;
    use crate::segments::SegmentSource;

    #[derive(Default)]
    struct NoIo(AtomicUsize);
    impl SegmentSource for NoIo {
        fn request(&self, _: SegmentId) -> SegmentFuture {
            self.0.fetch_add(1, Ordering::SeqCst);
            panic!("segment hints must not request data")
        }
    }
    fn limits() -> SegmentHintLimits {
        SegmentHintLimits {
            max_fields: 16,
            max_field_depth: 8,
            max_visits: 100,
            max_child_slots: 2000,
            max_depth: 8,
            max_segments: 100,
            max_bytes: 1000,
        }
    }
    fn flat(id: u32) -> LayoutRef {
        FlatLayout::new(
            5,
            DType::Primitive(PType::U8, Nullability::NonNullable),
            id.into(),
            ReadContext::new([]),
        )
        .into_layout()
    }
    fn plan(
        layout: LayoutRef,
        fields: &[FieldMask],
        rows: Range<u64>,
        limits: SegmentHintLimits,
    ) -> VortexResult<Result<Vec<SegmentId>, SegmentHintRefusal>> {
        let source = Arc::new(NoIo::default());
        let mut size = |_| Ok(10);
        let mut hints = SegmentHintCollector::new(limits, &mut size);
        let range = SplitRange::root(rows)?;
        SegmentHintCollector::check_range(&range, layout.row_count())?;
        let result = hints
            .validate_fields(layout.dtype(), fields)
            .and_then(|()| {
                if range.is_empty() {
                    return Ok(());
                }
                hints.visit(|hints| {
                    if !layout.dyn_supports_segment_hints() {
                        hints.refuse(SegmentHintRefusal::UnsupportedLayout)?;
                    }
                    hints.reserve_child_slots(layout.nchildren())?;
                    layout
                        .new_reader(
                            "".into(),
                            Arc::<NoIo>::clone(&source),
                            &vortex_session::VortexSession::empty(),
                            &Default::default(),
                        )?
                        .register_segment_hints(fields, &range, hints)
                })
            });
        if hints.refusal().is_none() {
            result?;
        }
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        Ok(hints.finish())
    }
    fn mask(path: &[&str]) -> FieldMask {
        FieldMask::Prefix(FieldPath::from(
            path.iter()
                .map(|s| Field::Name((*s).into()))
                .collect::<Vec<_>>(),
        ))
    }
    #[test]
    fn segment_hints_flat_bounds_and_empty() -> VortexResult<()> {
        assert_eq!(
            plan(flat(1), &[FieldMask::All], 1..2, limits())?,
            Ok(vec![1.into()])
        );
        assert_eq!(plan(flat(1), &[], 0..5, limits())?, Ok(vec![]));
        let zero = SegmentHintLimits {
            max_visits: 0,
            max_depth: 0,
            max_segments: 0,
            max_bytes: 0,
            ..limits()
        };
        assert_eq!(plan(flat(1), &[FieldMask::All], 0..0, zero)?, Ok(vec![]));
        assert_eq!(
            plan(flat(1), &[FieldMask::All], 0..1, zero)?,
            Err(SegmentHintRefusal::BudgetExceeded)
        );
        assert!(plan(flat(1), &[FieldMask::All], 0..6, limits()).is_err());
        let reversed = Range { start: 3, end: 2 };
        assert!(plan(flat(1), &[FieldMask::All], reversed, limits()).is_err());
        assert!(
            SegmentHintCollector::check_range(&SplitRange::try_new(u64::MAX, 0..1)?, 1).is_err()
        );
        Ok(())
    }
    #[test]
    fn segment_hints_nested_selection_validity_duplicates_unsupported() -> VortexResult<()> {
        let nested_dtype = DType::Struct(
            StructFields::from_iter([
                ("x", flat(1).dtype().clone()),
                ("y", flat(2).dtype().clone()),
            ]),
            Nullability::NonNullable,
        );
        let nested =
            StructLayout::new(5, nested_dtype.clone(), vec![flat(1), flat(2)]).into_layout();
        let unsupported = DictLayout::new(flat(3), flat(4)).into_layout();
        assert_eq!(
            plan(Arc::clone(&unsupported), &[FieldMask::All], 0..5, limits())?,
            Err(SegmentHintRefusal::UnsupportedLayout)
        );
        let dtype = DType::Struct(
            StructFields::from_iter([("a", nested_dtype), ("b", unsupported.dtype().clone())]),
            Nullability::Nullable,
        );
        let validity = FlatLayout::new(
            5,
            DType::Bool(Nullability::NonNullable),
            0.into(),
            ReadContext::new([]),
        )
        .into_layout();
        let layout = StructLayout::new(5, dtype, vec![validity, nested, unsupported]).into_layout();
        assert_eq!(
            plan(
                Arc::clone(&layout),
                &[mask(&["a", "x"]), mask(&["a", "x"])],
                0..5,
                limits()
            )?,
            Ok(vec![0.into(), 1.into()])
        );
        assert_eq!(
            plan(Arc::clone(&layout), &[], 0..5, limits())?,
            Ok(vec![0.into()])
        );
        assert_eq!(
            plan(Arc::clone(&layout), &[FieldMask::All], 0..5, limits())?,
            Err(SegmentHintRefusal::UnsupportedLayout)
        );
        assert!(plan(Arc::clone(&layout), &[mask(&["missing"])], 0..5, limits()).is_err());
        assert!(plan(layout, &[mask(&["a", "missing"])], 0..5, limits()).is_err());
        Ok(())
    }
    #[test]
    fn segment_hints_chunk_boundaries_budgets_and_dedup() -> VortexResult<()> {
        let layout = ChunkedLayout::new(
            15,
            flat(1).dtype().clone(),
            OwnedLayoutChildren::layout_children(vec![flat(1), flat(2), flat(1)]),
        )
        .into_layout();
        assert_eq!(
            plan(Arc::clone(&layout), &[FieldMask::All], 5..10, limits())?,
            Ok(vec![2.into()])
        );
        assert_eq!(
            plan(Arc::clone(&layout), &[FieldMask::All], 4..11, limits())?,
            Ok(vec![1.into(), 2.into()])
        );
        let exact = SegmentHintLimits {
            max_visits: 4,
            max_depth: 2,
            max_segments: 2,
            max_bytes: 20,
            ..limits()
        };
        assert_eq!(
            plan(Arc::clone(&layout), &[FieldMask::All], 0..15, exact)?,
            Ok(vec![1.into(), 2.into()])
        );
        for limit in [
            SegmentHintLimits {
                max_visits: 3,
                ..exact
            },
            SegmentHintLimits {
                max_depth: 1,
                ..exact
            },
            SegmentHintLimits {
                max_segments: 1,
                ..exact
            },
            SegmentHintLimits {
                max_bytes: 19,
                ..exact
            },
            SegmentHintLimits {
                max_fields: 0,
                ..exact
            },
        ] {
            assert_eq!(
                plan(Arc::clone(&layout), &[FieldMask::All], 0..15, limit)?,
                Err(SegmentHintRefusal::BudgetExceeded)
            );
        }
        Ok(())
    }
    #[derive(Clone)]
    struct CountedChildren {
        visits: Arc<AtomicUsize>,
        len: usize,
        supported: bool,
    }
    impl LayoutChildren for CountedChildren {
        fn child_nchildren(&self, _: usize) -> Option<usize> {
            Some(0)
        }
        fn child_supports_segment_hints(&self, _: usize) -> bool {
            self.supported
        }
        fn to_arc(&self) -> Arc<dyn LayoutChildren> {
            Arc::new(self.clone())
        }
        fn child(&self, idx: usize, _: &DType) -> VortexResult<LayoutRef> {
            self.visits.fetch_add(1, Ordering::SeqCst);
            Ok(flat(u32::try_from(idx)?))
        }
        fn child_row_count(&self, _: usize) -> u64 {
            5
        }
        fn nchildren(&self) -> usize {
            self.len
        }
    }
    #[test]
    fn segment_hints_stops_before_lazy_child_construction() -> VortexResult<()> {
        let count = Arc::new(AtomicUsize::new(0));
        let layout = ChunkedLayout::new(
            5000,
            flat(0).dtype().clone(),
            Arc::new(CountedChildren {
                visits: Arc::clone(&count),
                len: 1000,
                supported: true,
            }),
        )
        .into_layout();
        count.store(0, Ordering::SeqCst);
        assert_eq!(
            plan(
                layout,
                &[FieldMask::All],
                0..5000,
                SegmentHintLimits {
                    max_visits: 2,
                    ..limits()
                }
            )?,
            Err(SegmentHintRefusal::BudgetExceeded)
        );
        assert_eq!(count.load(Ordering::SeqCst), 1);
        Ok(())
    }
    #[test]
    fn segment_hints_unsupported_child_refused_before_materialization() -> VortexResult<()> {
        let count = Arc::new(AtomicUsize::new(0));
        let layout = ChunkedLayout::new(
            5,
            flat(0).dtype().clone(),
            Arc::new(CountedChildren {
                visits: Arc::clone(&count),
                len: 1,
                supported: false,
            }),
        )
        .into_layout();
        count.store(0, Ordering::SeqCst);
        assert_eq!(
            plan(layout, &[FieldMask::All], 0..5, limits())?,
            Err(SegmentHintRefusal::UnsupportedLayout)
        );
        assert_eq!(count.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn segment_hints_unsupported_root_refused_before_constructor() -> VortexResult<()> {
        let layout = new_foreign_layout(
            flat(0).encoding_id(),
            flat(0).dtype().clone(),
            5,
            vec![],
            vec![],
            vec![],
        );
        // Foreign readers cannot be constructed; a real constructor error would escape plan().
        assert!(
            layout
                .new_reader(
                    "".into(),
                    Arc::new(NoIo::default()),
                    &vortex_session::VortexSession::empty(),
                    &Default::default()
                )
                .is_err()
        );
        assert_eq!(
            plan(layout, &[FieldMask::All], 0..5, limits())?,
            Err(SegmentHintRefusal::UnsupportedLayout)
        );
        Ok(())
    }

    #[test]
    fn segment_hints_constructor_slot_budget_before_children() -> VortexResult<()> {
        let count = Arc::new(AtomicUsize::new(0));
        let layout = ChunkedLayout::new(
            5000,
            flat(0).dtype().clone(),
            Arc::new(CountedChildren {
                visits: Arc::clone(&count),
                len: 1000,
                supported: true,
            }),
        )
        .into_layout();
        count.store(0, Ordering::SeqCst);
        assert_eq!(
            plan(
                Arc::clone(&layout),
                &[FieldMask::All],
                0..5,
                SegmentHintLimits {
                    max_child_slots: 999,
                    ..limits()
                }
            )?,
            Err(SegmentHintRefusal::BudgetExceeded)
        );
        assert_eq!(count.load(Ordering::SeqCst), 0);
        assert_eq!(
            plan(
                layout,
                &[FieldMask::All],
                0..5,
                SegmentHintLimits {
                    max_child_slots: 1000,
                    ..limits()
                }
            )?,
            Ok(vec![0.into()])
        );
        assert_eq!(count.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn segment_hints_sticky_refusal_and_overflow() -> VortexResult<()> {
        let mut resolver = |_| Ok(u64::MAX);
        let mut hints = SegmentHintCollector::new(
            SegmentHintLimits {
                max_bytes: u64::MAX,
                ..limits()
            },
            &mut resolver,
        );
        hints.push(0.into())?;
        assert!(hints.push(1.into()).is_err());
        assert!(
            hints
                .visit(|_| panic!("sticky refusal must stop traversal"))
                .is_err()
        );
        assert_eq!(hints.finish(), Err(SegmentHintRefusal::BudgetExceeded));
        let mut resolver = |_| Ok(1);
        let mut hints = SegmentHintCollector::new(
            SegmentHintLimits {
                max_field_depth: 0,
                ..limits()
            },
            &mut resolver,
        );
        assert!(
            hints
                .validate_fields(flat(0).dtype(), &[mask(&["a"])])
                .is_err()
        );
        assert_eq!(hints.finish(), Err(SegmentHintRefusal::BudgetExceeded));
        Ok(())
    }
}
