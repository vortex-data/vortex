// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The legacy `vortex.stats` layout: a data child with an auxiliary table of per-zone [`Stat`]s.
//!
//! Readers before `vortex.zoned` (Vortex 0.83 and earlier) only know this layout. Its zone table
//! names its fields by [`Stat`], where a `vortex.zoned` table names them by aggregate function.
//! Readers convert the table to the aggregate schema and prune with it as with `vortex.zoned`.
//! [`ZonedStrategy`](crate::layouts::zoned::writer::ZonedStrategy) writes this layout when a write
//! permits it but not `vortex.zoned`.

mod builder;
mod plugin;
mod schema;
mod writer;

use std::num::NonZeroUsize;
use std::sync::Arc;

pub use plugin::LegacyStatsMetadata;
pub use schema::MAX_IS_TRUNCATED;
pub use schema::MIN_IS_TRUNCATED;
use schema::legacy_stats_table_dtype;
pub(crate) use schema::legacy_stats_to_aggregates;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_expr::Expression;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
pub(crate) use writer::LegacyStatsStrategy;

use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::layouts::zoned::present_aggregates;
use crate::layouts::zoned::reader::ZonedReader;
use crate::layouts::zoned::spec::ZoneMapSpec;
use crate::lowering::LegacyStats as LegacyStatsPlanEncoding;
use crate::lowering::slots_from_layout_slots;
use crate::plan::physical::PlanRef;
use crate::segments::SegmentSource;

/// Legacy `vortex.stats` layout vtable.
#[derive(Clone, Debug)]
pub struct LegacyStats;

/// Backwards-compatible plugin name.
pub use LegacyStats as LegacyStatsLayoutEncoding;

/// Legacy-stats-layout-specific data.
#[derive(Clone, Debug)]
pub struct LegacyStatsData {
    /// The stats the zone table stores, in [`Stat`] order.
    stats: Arc<[Stat]>,
    /// The dtype of the zone table as the file stores it: the fields of `stats`, named by
    /// [`Stat`]. The table of `zone_map` is what it converts to.
    stats_table_dtype: DType,
    /// The zone map that the zone table converts to.
    zone_map: ZoneMapSpec,
    /// Converts the zone table to the table of `zone_map`.
    zones_projection: Expression,
}

impl LegacyStatsData {
    /// The data of a layout whose zone table holds `stats` of a `column_dtype` column.
    fn new(column_dtype: &DType, zone_len: usize, stats: Arc<[Stat]>) -> Self {
        let stats_table_dtype = legacy_stats_table_dtype(column_dtype, &stats);
        let (aggregate_fns, zones_projection) =
            legacy_stats_to_aggregates(column_dtype, &stats_table_dtype, &stats);
        Self {
            stats,
            stats_table_dtype,
            zone_map: ZoneMapSpec::new(column_dtype, zone_len, aggregate_fns),
            zones_projection,
        }
    }
}

impl std::fmt::Display for LegacyStatsData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "zone_len: {}, aggregates: [{}]",
            self.zone_map.zone_len(),
            present_aggregates(self.zone_map.aggregate_fns()).join(", ")
        )
    }
}

/// A legacy `vortex.stats` layout annotating a data child with per-zone statistics.
pub type LegacyStatsLayout = Layout<LegacyStats>;

impl VTable for LegacyStats {
    type LayoutData = LegacyStatsData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.stats");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            1 => Ok(layout.stats_table_dtype.clone()),
            _ => vortex_bail!("Invalid child index: {idx}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
            _ => vortex_panic!("Invalid child index: {idx}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        // The zone table names its fields by `Stat`, so the reader prunes with the zone map it
        // converts to, as the scan plan does.
        ZonedReader::new_reader(
            layout,
            std::slice::from_ref(&layout.zone_map),
            &layout.zones_projection,
            name,
            segment_source,
            session,
            ctx,
        )
    }

    /// Unoptimized, the plan reads only its data; the optimizer converts the zone table to the
    /// aggregate schema and rewrites a statistics predicate over it into a pruning plan. Without
    /// zones or statistics it plans the data child directly.
    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        if !layout.zone_map.is_readable() {
            let data = layout
                .slot(0)?
                .ok_or_else(|| vortex_err!("Legacy stats layout has no data child"))?;
            return data.new_plan();
        }
        let slots = slots_from_layout_slots(&layout.to_layout(), [0, 1]);
        Ok(LegacyStatsPlanEncoding::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            u64::try_from(layout.zone_map.zone_len())?,
            Arc::clone(&layout.stats),
        )
        .into_plan())
    }
}

impl LegacyStatsLayout {
    /// Create a legacy `vortex.stats` layout from a data child, a zone-map child, a zone length,
    /// and the stats stored in the zone map.
    ///
    /// Write this layout only for readers that do not know `vortex.zoned`.
    pub(crate) fn try_new(
        data: LayoutRef,
        zones: LayoutRef,
        zone_len: NonZeroUsize,
        stats: Arc<[Stat]>,
    ) -> VortexResult<Self> {
        let layout_data = LegacyStatsData::new(data.dtype(), zone_len.get(), stats);
        if zones.dtype() != &layout_data.stats_table_dtype {
            vortex_bail!(
                "Invalid legacy zone map layout: zones dtype {} does not match expected dtype {}",
                zones.dtype(),
                layout_data.stats_table_dtype
            );
        }

        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        Ok(LayoutParts::new(
            LegacyStats,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![data, zones]),
            layout_data,
        )
        .into_typed())
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }

    /// Returns display names for the aggregates that the zone table of this layout converts to.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        present_aggregates(self.zone_map.aggregate_fns())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_buffer::buffer;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::registry::ReadContext;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::*;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::segments::SegmentId;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;

    /// A zone table none of whose stats converts to an aggregate has nothing to prune with, so
    /// the layout reads and plans its data child directly.
    #[test]
    fn unconvertible_stats_read_data_child() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let stats: Arc<[Stat]> = Arc::new([Stat::IsConstant]);
        let read_ctx = ReadContext::new([]);
        let data = FlatLayout::new(9, dtype.clone(), SegmentId::from(0), read_ctx.clone());
        let zones = FlatLayout::new(
            3,
            legacy_stats_table_dtype(&dtype, &stats),
            SegmentId::from(1),
            read_ctx,
        );
        let layout = LegacyStatsLayout::try_new(
            data.into_layout(),
            zones.into_layout(),
            NonZeroUsize::new(3).vortex_expect("non zero"),
            stats,
        )?
        .into_layout();

        assert!(!layout.new_plan()?.is::<LegacyStatsPlanEncoding>());

        let session = VortexSession::empty().with::<LayoutSession>();
        let reader = layout.new_reader(
            "".into(),
            Arc::new(TestSegments::default()),
            &session,
            &Default::default(),
        )?;
        assert!(!reader.as_any().is::<ZonedReader>());
        Ok(())
    }

    /// A legacy `vortex.stats` layout prunes with its zone table, unless the file records a zero
    /// zone length, as older files may.
    #[rstest]
    #[case::zero_zone_len(0, [true; 9])]
    #[case::zoned_reader(
        3,
        [false, false, false, false, false, false, true, true, true]
    )]
    fn test_legacy_zoned_reader(
        #[case] zone_len: usize,
        #[case] expected: [bool; 9],
    ) -> VortexResult<()> {
        block_on(|handle| async move {
            let session = VortexSession::empty()
                .with::<LayoutSession>()
                .with::<RuntimeSession>()
                .with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let strategy = ZonedStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                FlatLayoutStrategy::default(),
                ZonedLayoutOptions {
                    block_size: NonZeroUsize::new(3).vortex_expect("non zero"),
                    ..Default::default()
                },
            );
            let ctx = LayoutWriterContext::from(ArrayContext::empty())
                .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
            let stream = ChunkedArray::from_iter([
                buffer![1, 2, 3].into_array(),
                buffer![4, 5, 6].into_array(),
                buffer![7, 8, 9].into_array(),
            ])
            .into_array()
            .to_array_stream()
            .sequenced(ptr);
            let written = strategy
                .write_stream(
                    ctx,
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await?;

            // Older files may record a zero zone length, which the plugin reads as it is.
            let legacy = written.as_::<LegacyStats>();
            let layout = LayoutParts::new(
                LegacyStats,
                legacy.dtype().clone(),
                legacy.row_count(),
                vec![],
                Arc::clone(legacy.children()),
                LegacyStatsData::new(legacy.dtype(), zone_len, Arc::clone(&legacy.stats)),
            )
            .into_layout();

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = gt(root(), lit(7)).bind(reader.dtype())?;
            let pruned = reader
                .pruning_evaluation(&(0..9), &expr, Mask::new_true(9))?
                .await?;
            assert_eq!(pruned, Mask::from_iter(expected));

            let projected = reader
                .projection_evaluation(
                    &(0..9),
                    &root().bind(reader.dtype())?,
                    MaskFuture::new_true(9),
                )?
                .await?;
            assert_arrays_eq!(
                projected,
                buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array(),
                &mut session.create_execution_ctx()
            );
            Ok(())
        })
    }
}
