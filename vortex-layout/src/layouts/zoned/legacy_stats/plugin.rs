// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`LegacyStats`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use vortex_array::dtype::TryFromBytes;
use vortex_array::stats::Stat;
use vortex_array::stats::as_stat_bitset_bytes;
use vortex_array::stats::stats_from_bitset_bytes;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::LegacyStats;
use super::LegacyStatsData;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;

/// Serialized metadata for legacy `vortex.stats` layouts.
///
/// `zone_len` is the logical row length of each zone, and `stats` the stats stored in the zone
/// table, written as a bitset.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct LegacyStatsMetadata {
    pub(super) zone_len: u32,
    pub(super) stats: Arc<[Stat]>,
}

impl LegacyStatsMetadata {
    /// Decodes the metadata of a layout node.
    pub(super) fn deserialize(metadata: &[u8]) -> VortexResult<Self> {
        vortex_ensure!(
            metadata.len() >= 4,
            "Legacy zoned metadata must contain at least 4 bytes for zone length, got {}",
            metadata.len()
        );

        // Backward compat: older files may encode `zone_len == 0`. Preserve the raw metadata on
        // read and let the reader disable zoned pruning for those layouts instead of rejecting
        // deserialization outright.
        let zone_len = u32::try_from_le_bytes(&metadata[0..4])?;
        let stats: Arc<[Stat]> = stats_from_bitset_bytes(&metadata[4..]).into();

        Ok(Self { zone_len, stats })
    }

    /// Encodes the metadata of a layout node.
    pub(super) fn serialize(self) -> Vec<u8> {
        let mut metadata = self.zone_len.to_le_bytes().to_vec();
        metadata.extend(as_stat_bitset_bytes(&self.stats));
        metadata
    }
}

impl LayoutPlugin for LegacyStats {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        let zone_len = layout.zone_map.zone_len();
        let metadata = LegacyStatsMetadata {
            zone_len: u32::try_from(zone_len).vortex_expect("Invalid zone length"),
            stats: Arc::clone(&layout.stats),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = LegacyStatsMetadata::deserialize(parts.metadata)?;
        vortex_ensure_eq!(
            parts.children.nchildren(),
            2,
            "LegacyStatsLayout expects exactly 2 children (data, zones)"
        );
        vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
        let data = LegacyStatsData::new(parts.dtype, metadata.zone_len as usize, metadata.stats);
        parts.children.child(0, parts.dtype)?;
        parts.children.child(1, &data.stats_table_dtype)?;
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::build_from_metadata;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::zoned::legacy_stats::schema::legacy_stats_table_dtype;
    use crate::segments::SegmentId;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_deserialize_legacy_stat_bitset_as_legacy_stats() {
        let mut serialized = u32::MAX.to_le_bytes().to_vec();
        serialized.extend(as_stat_bitset_bytes(&[
            Stat::IsStrictSorted,
            Stat::IsSorted,
            Stat::Max,
        ]));
        let deserialized = LegacyStatsMetadata::deserialize(&serialized).unwrap();

        assert!(deserialized.stats.is_sorted());
        assert_eq!(
            deserialized.stats.as_ref(),
            &[Stat::IsSorted, Stat::IsStrictSorted, Stat::Max]
        );
    }

    #[test]
    fn test_deserialize_zero_zone_len_is_allowed_for_backcompat() {
        let metadata = 0u32.to_le_bytes();
        let deserialized = LegacyStatsMetadata::deserialize(&metadata).unwrap();
        assert_eq!(deserialized.zone_len, 0);
        assert!(deserialized.stats.is_empty());
    }

    #[test]
    fn test_build_allows_zero_zone_len_for_backcompat() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let read_ctx = ReadContext::new([]);
        let children = OwnedLayoutChildren::layout_children(vec![
            FlatLayout::new(0, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
            FlatLayout::new(
                0,
                legacy_stats_table_dtype(&dtype, &[]),
                SegmentId::from(1),
                read_ctx,
            )
            .into_layout(),
        ]);
        let build_read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &build_read_ctx,
        };

        let layout = build_from_metadata(
            &LegacyStats,
            &dtype,
            0,
            &LegacyStatsMetadata {
                zone_len: 0,
                stats: Arc::new([]),
            }
            .serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        )?;

        assert_eq!(layout.zone_map.zone_len(), 0);
        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_mismatched_data_row_count() {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let read_ctx = ReadContext::new([]);
        let children = OwnedLayoutChildren::layout_children(vec![
            FlatLayout::new(4, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
            FlatLayout::new(
                2,
                legacy_stats_table_dtype(&dtype, &[]),
                SegmentId::from(1),
                read_ctx,
            )
            .into_layout(),
        ]);
        let build_read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &build_read_ctx,
        };

        let result = build_from_metadata(
            &LegacyStats,
            &dtype,
            5,
            &LegacyStatsMetadata {
                zone_len: 2,
                stats: Arc::new([]),
            }
            .serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        );

        assert!(
            result
                .as_ref()
                .is_err_and(|err| err.to_string().contains("child_row_count(0)")),
            "expected data child row count mismatch error, got {result:?}"
        );
    }
}
