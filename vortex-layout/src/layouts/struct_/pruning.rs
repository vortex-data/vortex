// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lets the classic scan use a field's zone map beneath a nullable struct.
//!
//! Removing `s`'s validity from `s.x < 10` can expose a stored value in a row that was null.
//! This can add matches, so a zone that rules out the broader filter also rules out the original.
//! Exact filtering still applies the parent mask.
//!
//! Releases up to 0.88.0 and legacy `vortex.stats` zone maps recorded stored values, and this
//! reader does not yet check `ZonedMetadata::logical_stats`, so masks are only removed where
//! showing a hidden value cannot drop a match.

use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexResult;
use vortex_expr::traversal::Transformed;
use vortex_functions::between::Between;
use vortex_functions::dynamic::DynamicComparison;
use vortex_functions::ext_pack::ExtPack;

/// Removes masks for `parent_validity` where every original match is preserved.
///
/// Each struct reader owns the mask for its own level.
pub(in crate::layouts) fn unmask_pruning_filter(
    filter: BoundExpression,
    parent_validity: &BoundExpression,
) -> VortexResult<BoundExpression> {
    Ok(unmask(filter, parent_validity, true)?.into_inner())
}

fn unmask(
    expr: BoundExpression,
    parent_validity: &BoundExpression,
    in_filter_connectives: bool,
) -> VortexResult<Transformed<BoundExpression>> {
    // IS NOT NULL(mask(x, valid)) optimizes to IS NOT NULL(x) AND valid.
    // Dropping the parent guard can only add candidates in a positive filter.
    let guarded =
        in_filter_connectives && matches!(expr.as_opt::<Boolean>(), Some(BooleanOperator::And));
    if (expr.is::<Mask>() || guarded) && expr.child(1) == parent_validity {
        let inner = unmask(
            expr.child(0).clone(),
            parent_validity,
            in_filter_connectives,
        )?
        .into_inner();
        return Ok(Transformed::yes(inner));
    }

    let Some(scalar_fn) = expr.as_scalar() else {
        return Ok(Transformed::no(expr));
    };

    let signature = scalar_fn.signature();

    // A fallible function could error on a value previously hidden by the mask.
    if !signature.is_infallible() {
        return Ok(Transformed::no(expr));
    }

    // At the filter root or below AND/OR, exposing a hidden value under IS NOT NULL
    // can only add matches. Under NOT the same rewrite could lose a match.
    let positive_not_null = in_filter_connectives && expr.is::<IsNotNull>();
    let in_filter_connectives = in_filter_connectives
        && matches!(
            expr.as_opt::<Boolean>(),
            Some(BooleanOperator::And | BooleanOperator::Or)
        );
    let unmaskable = unmaskable_children(
        &expr,
        signature.is_strict(),
        in_filter_connectives || positive_not_null,
    );

    let mut changed = false;
    let children = expr
        .children()
        .iter()
        .enumerate()
        .map(|(idx, child)| {
            if idx >= unmaskable {
                return Ok(child.clone());
            }
            let child = unmask(child.clone(), parent_validity, in_filter_connectives)?;
            changed |= child.changed;
            Ok(child.into_inner())
        })
        .collect::<VortexResult<Vec<_>>>()?;

    if !changed {
        return Ok(Transformed::no(expr));
    }

    Ok(Transformed::yes(expr.with_children(children)?))
}

/// Returns how many leading children of `expr` can gain a stored value in a masked row without
/// removing a match of `expr`.
fn unmaskable_children(
    expr: &BoundExpression,
    is_strict: bool,
    in_filter_connectives: bool,
) -> usize {
    // The child reader rebinds a field to its stored dtype. Removing the parent mask from
    // a required field would give a nullable-only extension a non-nullable argument.
    if expr.is::<ExtPack>() && expr.dtype().try_as_nonnullable().is_none() {
        return 0;
    }

    // A strict function propagates the null from a masked input, so exposing a value can only
    // change a null result. At the top of the filter, `AND` and `OR` preserve a true result when a
    // null operand gains a value.
    if is_strict || in_filter_connectives {
        return expr.children().len();
    }

    // `Between` is not strict, because `NULL AND false` is false for a null bound. A
    // `DynamicComparison` is not strict, because it returns its default while it has no value. A
    // null in the first child, the compared value, still gives a null result or the default.
    if expr.is::<Between>() || expr.is::<DynamicComparison>() {
        return 1;
    }

    0
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use async_trait::async_trait;
    use futures::TryStreamExt;
    use futures::stream;
    use rstest::rstest;
    use vortex_aggregates::null_count::NullCount;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTable as _;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::and;
    use vortex_expr::cast;
    use vortex_expr::checked_add;
    use vortex_expr::fill_null;
    use vortex_expr::get_item;
    use vortex_expr::gt;
    use vortex_expr::gt_eq;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::mask;
    use vortex_expr::not;
    use vortex_expr::not_eq;
    use vortex_expr::or;
    use vortex_expr::root;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_functions::expr::between;
    use vortex_functions::expr::dynamic;
    use vortex_functions::expr::ext_pack;
    use vortex_functions::expr::ext_storage;
    use vortex_functions::expr::is_nan;
    use vortex_functions::expr::is_null;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::unmask_pruning_filter;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::VTable as _;
    use crate::layouts::chunked::Chunked;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::table::TableStrategy;
    use crate::layouts::zoned::LegacyStats;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::segments::CountingSegmentSource;
    use crate::segments::SegmentSinkRef;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SendableSequentialStream;
    use crate::sequence::SequenceId;
    use crate::sequence::SequencePointer;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt as _;
    use crate::test::new_session;

    const CHUNK_ROWS: usize = 1000;
    const CHUNKS: usize = 4;
    const NULLABLE_ZONE_LEAVES: usize = 4;

    fn struct_dtype() -> DType {
        DType::struct_(
            [("x", DType::Primitive(PType::I64, Nullability::NonNullable))],
            Nullability::Nullable,
        )
    }

    fn parent_masked_x() -> Expression {
        mask(get_item("x", root()), is_not_null(root()))
    }

    fn pack_nullable_only(storage: Expression) -> VortexResult<Expression> {
        let ext = ForeignExtDType::from_parts(
            *CachedId::new("test.opaque"),
            vec![],
            DType::Primitive(PType::I64, Nullability::Nullable),
        )?;

        Ok(ext_pack(ext, storage))
    }

    fn inclusive_between(value: Expression, lower: Expression, upper: Expression) -> Expression {
        between(
            value,
            lower,
            upper,
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
        )
    }

    #[rstest]
    #[case::strict_comparison(
        lt(parent_masked_x(), lit(10i64)),
        lt(get_item("x", root()), lit(10i64))
    )]
    #[case::top_level_connectives(
        or(
            and(gt_eq(parent_masked_x(), lit(0i64)), lt(parent_masked_x(), lit(10i64))),
            is_null(parent_masked_x()),
        ),
        or(
            and(
                gt_eq(get_item("x", root()), lit(0i64)),
                lt(get_item("x", root()), lit(10i64))
            ),
            is_null(parent_masked_x()),
        )
    )]
    #[case::between_unmasks_compared_input_only(
        inclusive_between(parent_masked_x(), lit(0i64), parent_masked_x()),
        inclusive_between(get_item("x", root()), lit(0i64), parent_masked_x())
    )]
    #[case::optimized_not_null(
        and(is_not_null(get_item("x", root())), is_not_null(root())),
        is_not_null(get_item("x", root()))
    )]
    #[case::negated_guard(
        not(and(is_not_null(get_item("x", root())), is_not_null(root()))),
        not(and(is_not_null(get_item("x", root())), is_not_null(root())))
    )]
    #[case::positive_not_null(is_not_null(parent_masked_x()), is_not_null(get_item("x", root())))]
    #[case::negated_not_null(
        not(is_not_null(parent_masked_x())),
        not(is_not_null(parent_masked_x()))
    )]
    #[case::non_strict_keeps_mask(is_null(parent_masked_x()), is_null(parent_masked_x()))]
    #[case::fallible_keeps_mask(
        gt(checked_add(parent_masked_x(), lit(1i64)), lit(10i64)),
        gt(checked_add(parent_masked_x(), lit(1i64)), lit(10i64))
    )]
    #[case::nested_parent_mask(
        lt(mask(parent_masked_x(), is_not_null(root())), lit(10i64)),
        lt(get_item("x", root()), lit(10i64))
    )]
    #[case::not_strict_unmasks(
        not(lt(parent_masked_x(), lit(10i64))),
        not(lt(get_item("x", root()), lit(10i64)))
    )]
    #[case::not_connective_keeps_mask(
        not(and(lt(parent_masked_x(), lit(10i64)), gt(parent_masked_x(), lit(0i64)))),
        not(and(lt(parent_masked_x(), lit(10i64)), gt(parent_masked_x(), lit(0i64))))
    )]
    #[case::foreign_mask_kept(
        lt(
            mask(get_item("x", root()), is_not_null(get_item("x", root()))),
            lit(10i64)
        ),
        lt(
            mask(get_item("x", root()), is_not_null(get_item("x", root()))),
            lit(10i64)
        )
    )]
    fn unmask_pruning_filter_cases(
        #[case] filter: Expression,
        #[case] expected: Expression,
    ) -> VortexResult<()> {
        let dtype = struct_dtype();
        let validity = is_not_null(root()).bind(&dtype)?;
        let actual = unmask_pruning_filter(filter.bind(&dtype)?, &validity)?;

        assert_eq!(actual, expected.bind(&dtype)?);
        Ok(())
    }

    #[test]
    fn pruning_keeps_mask_for_nullable_only_extension() -> VortexResult<()> {
        let dtype = struct_dtype();
        let validity = is_not_null(root()).bind(&dtype)?;
        let packed = pack_nullable_only(parent_masked_x())?;
        let filter = gt(ext_storage(packed), lit(0i64)).bind(&dtype)?;

        assert_eq!(unmask_pruning_filter(filter.clone(), &validity)?, filter);

        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    enum ZoneMapLayout {
        Zoned,
        LegacyStats,
    }

    /// Writes each column's zone map over its stored values, even beneath a nullable struct.
    struct StoredValueZones {
        layout: ZoneMapLayout,
        zoned: ZonedStrategy,
    }

    #[async_trait]
    impl LayoutStrategy for StoredValueZones {
        async fn write_stream(
            &self,
            ctx: LayoutWriterContext,
            segment_sink: SegmentSinkRef,
            stream: SendableSequentialStream,
            eof: SequencePointer,
            session: &VortexSession,
        ) -> VortexResult<LayoutRef> {
            // NB: Drop parent definedness so the zone maps aggregate stored values like
            // pre-0.89 files.
            let stored_ctx = LayoutWriterContext::new(ctx.array_ctx().clone());
            let stored_ctx = match self.layout {
                ZoneMapLayout::Zoned => stored_ctx,
                ZoneMapLayout::LegacyStats => {
                    stored_ctx.with_allowed_layouts(HashSet::from_iter([
                        LegacyStats.id(),
                        Chunked.id(),
                        Flat.id(),
                    ]))
                }
            };
            let dtype = stream.dtype().clone();
            let stored_stream = SequentialStreamAdapter::new(
                dtype,
                stream.map_ok(|chunk| {
                    let (seq, array, _) = chunk.into_parts();
                    SequentialChunk::fully_defined(seq, array)
                }),
            )
            .sendable();

            self.zoned
                .write_stream(stored_ctx, segment_sink, stored_stream, eof, session)
                .await
        }
    }

    /// A table whose zone maps include values that nullable structs hide.
    struct NullableZones {
        session: VortexSession,
        input: ArrayRef,
        segments: Arc<dyn SegmentSource>,
        layout: LayoutRef,
    }

    impl NullableZones {
        async fn write(zone_maps: ZoneMapLayout, with_nans: bool) -> VortexResult<Self> {
            let session = new_session().with_tokio();
            let chunks = (0..CHUNKS)
                .map(|zone| nullable_zone(zone, with_nans))
                .collect::<VortexResult<Vec<_>>>()?;

            let zoned = ZonedStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                FlatLayoutStrategy::default(),
                ZonedLayoutOptions::with_one_default_zone(
                    NonZeroU32::new(u32::try_from(CHUNK_ROWS)?).unwrap_or(NonZeroU32::MIN),
                ),
            );
            let strategy = TableStrategy::new(
                Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
                Arc::new(StoredValueZones {
                    layout: zone_maps,
                    zoned,
                }),
            );

            let dtype = chunks
                .first()
                .ok_or_else(|| vortex_err!("test layout requires at least one chunk"))?
                .dtype()
                .clone();
            let segments = Arc::new(TestSegments::default());
            let (mut sequence_id, eof) = SequenceId::root().split();
            let stream_chunks = chunks
                .clone()
                .into_iter()
                .map(move |chunk| Ok(SequentialChunk::fully_defined(sequence_id.advance(), chunk)));
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(dtype, stream::iter(stream_chunks)).sendable(),
                    eof,
                    &session,
                )
                .await?;
            assert_stored_zone_maps(&layout, zone_maps)?;

            let input = ChunkedArray::try_new(chunks, layout.dtype().clone())?.into_array();

            Ok(Self {
                session,
                input,
                segments,
                layout,
            })
        }

        async fn assert_scan(&self, predicate: Expression) -> VortexResult<usize> {
            let projection = get_item("id", root());
            let bound_projection = projection.bind(self.layout.dtype())?;
            let dtype = bound_projection.dtype().clone();
            let filter = predicate.bind(self.layout.dtype())?;
            let source = Arc::new(CountingSegmentSource::new(Arc::clone(&self.segments)));
            let segments: Arc<dyn SegmentSource> = Arc::<CountingSegmentSource>::clone(&source);

            let reader =
                self.layout
                    .new_reader("".into(), segments, &self.session, &Default::default())?;
            let scan = ScanBuilder::new(self.session.clone(), reader)
                .with_projection(bound_projection)
                .with_filter(filter);
            let chunks: Vec<_> = scan.into_stream()?.try_collect().await?;
            let actual = ChunkedArray::try_new(chunks, dtype)?.into_array();

            let mut ctx = self.session.create_execution_ctx();
            let keep = self
                .input
                .clone()
                .apply(&fill_null(predicate, lit(false)))?
                .execute::<Mask>(&mut ctx)?;
            let expected = self.input.clone().filter(keep)?.apply(&projection)?;
            assert_arrays_eq!(actual, expected, &mut ctx);

            Ok(source.requests())
        }
    }

    #[track_caller]
    fn assert_stored_zone_maps(layout: &LayoutRef, zone_maps: ZoneMapLayout) -> VortexResult<()> {
        let null_count = NullCount.id();
        let mut written = 0;
        for layout in layout.depth_first_traversal() {
            let layout = layout?;
            let aggregates = if let Some(zoned) = layout.as_opt::<Zoned>() {
                assert!(matches!(zone_maps, ZoneMapLayout::Zoned));
                zoned.present_aggregates()
            } else if let Some(legacy) = layout.as_opt::<LegacyStats>() {
                assert!(matches!(zone_maps, ZoneMapLayout::LegacyStats));
                legacy.present_aggregates()
            } else {
                continue;
            };
            assert!(
                aggregates
                    .iter()
                    .any(|name| name.starts_with(null_count.as_ref()))
            );
            written += 1;
        }

        assert_eq!(written, NULLABLE_ZONE_LEAVES);
        Ok(())
    }

    /// `nested` hides zone 1 and the odd rows of zone 2; `deep` also hides zone 3. Hidden values
    /// sort after visible values so they widen the stored bounds.
    fn nullable_zone(zone: usize, with_nans: bool) -> VortexResult<ArrayRef> {
        let first_row = i32::try_from(zone * CHUNK_ROWS)?;
        let rows = first_row..first_row + i32::try_from(CHUNK_ROWS)?;
        let visible = |row: i32| zone != 1 && (zone != 2 || row % 2 == 0);
        let deep_visible = |row: i32| visible(row) && zone != 3;

        let ids = Buffer::from_iter(rows.clone());
        let ints = Buffer::from_iter(rows.clone().map(|row| {
            if visible(row) {
                i64::from(row)
            } else {
                i64::MAX
            }
        }));
        let deep_ints = Buffer::from_iter(rows.clone().map(|row| {
            if deep_visible(row) {
                i64::from(row)
            } else {
                i64::MAX
            }
        }));
        let floats = Buffer::from_iter(rows.clone().map(|row| {
            if with_nans && (zone == 1 || (zone == 2 && row == first_row)) {
                f64::NAN
            } else if visible(row) {
                f64::from(row)
            } else {
                1e9_f64
            }
        }));

        let deep = StructArray::try_new(
            FieldNames::from(["int"]),
            [deep_ints.into_array()],
            CHUNK_ROWS,
            Validity::from_iter(rows.clone().map(|_| zone != 3)),
        )?;
        let nested = StructArray::try_new(
            FieldNames::from(["int", "float", "deep"]),
            [ints.into_array(), floats.into_array(), deep.into_array()],
            CHUNK_ROWS,
            Validity::from_iter(rows.map(visible)),
        )?;

        Ok(
            StructArray::from_fields(&[("id", ids.into_array()), ("nested", nested.into_array())])?
                .into_array(),
        )
    }

    fn nested_field(field: &str) -> Expression {
        get_item(field, get_item("nested", root()))
    }

    fn deep_int() -> Expression {
        get_item("int", nested_field("deep"))
    }

    fn int_below_dynamic(
        cutoff: impl Fn() -> Option<ScalarValue> + Send + Sync + 'static,
    ) -> Expression {
        dynamic(
            CompareOperator::Lt,
            cutoff,
            DType::Primitive(PType::I64, Nullability::NonNullable),
            true,
            nested_field("int"),
        )
    }

    /// Segments read by the classic scan: the field's zone map, then for each kept zone the field,
    /// each nullable struct's validity, and the IDs, plus the IDs of skipped zones.
    fn expected_reads(depth: usize, kept_zones: usize) -> usize {
        let per_kept_zone = 1 + depth + 1;
        let skipped_ids = CHUNKS - kept_zones;

        1 + kept_zones * per_kept_zone + skipped_ids
    }

    #[rstest]
    #[case::int_bound(
        ZoneMapLayout::Zoned,
        false,
        lt(nested_field("int"), lit(100i64)),
        1,
        1
    )]
    #[case::int_range(
        ZoneMapLayout::Zoned,
        false,
        and(
            gt_eq(nested_field("int"), lit(0i64)),
            lt(nested_field("int"), lit(100i64)),
        ),
        1,
        1
    )]
    #[case::deep_bound(ZoneMapLayout::Zoned, false, lt(deep_int(), lit(100i64)), 2, 1)]
    #[case::dynamic_bound(
        ZoneMapLayout::Zoned,
        false,
        int_below_dynamic(|| Some(100i64.into())),
        1,
        1,
    )]
    #[case::nan_count(ZoneMapLayout::Zoned, true, is_nan(nested_field("float")), 1, 2)]
    #[case::legacy_stats(
        ZoneMapLayout::LegacyStats,
        false,
        lt(nested_field("int"), lit(100i64)),
        1,
        1
    )]
    #[tokio::test]
    async fn skips_pruned_zones_under_nullable_structs(
        #[case] zone_maps: ZoneMapLayout,
        #[case] with_nans: bool,
        #[case] filter: Expression,
        #[case] depth: usize,
        #[case] kept_zones: usize,
    ) -> VortexResult<()> {
        let table = NullableZones::write(zone_maps, with_nans).await?;
        let reads = table.assert_scan(filter).await?;

        assert_eq!(reads, expected_reads(depth, kept_zones));
        Ok(())
    }

    #[rstest]
    #[case::single_field(lit(2_500i64))]
    #[case::two_fields(deep_int())]
    #[tokio::test]
    async fn scans_nullable_only_extension_storage(#[case] lower: Expression) -> VortexResult<()> {
        let packed = pack_nullable_only(nested_field("int"))?;

        // The outer mask prevents the optimizer from removing the pack before pruning.
        // Removing both parent masks would rebind the pack to the non-nullable `int` field.
        let masked = mask(packed, is_not_null(get_item("nested", root())));
        let filter = gt_eq(ext_storage(masked), lower);

        NullableZones::write(ZoneMapLayout::Zoned, false)
            .await?
            .assert_scan(filter)
            .await?;

        Ok(())
    }

    #[rstest]
    #[case::parent_nulls(is_null(nested_field("int")))]
    #[case::nulls_or_bounds(or(
        is_null(nested_field("float")),
        lt(nested_field("float"), lit(10.0f64)),
    ))]
    #[case::not_eq(not_eq(nested_field("int"), lit(0i64)))]
    #[case::narrow_cast(gt(
        cast(
            nested_field("int"),
            DType::Primitive(PType::I16, Nullability::Nullable),
        ),
        lit(10i16),
    ))]
    #[case::overflow(gt(checked_add(nested_field("int"), lit(1i64)), lit(10i64)))]
    #[tokio::test]
    async fn preserves_matching_rows_under_nullable_structs(
        #[case] filter: Expression,
    ) -> VortexResult<()> {
        NullableZones::write(ZoneMapLayout::Zoned, true)
            .await?
            .assert_scan(filter)
            .await?;
        Ok(())
    }
}
