// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Prototype: choosing the zones and the size of Bloom filters from the data.
//!
//! The writer builds one filter for each granule of rows at a generous size. Once the column is
//! written, [`adapt_table`] estimates the distinct values of each filter from its unset bits,
//! merges neighbouring filters that share most of their values, and folds every filter down to
//! the size its distinct values need.

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Arc;

use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use super::BloomFilter;
use super::BloomOptions;
use super::BloomPartial;
use super::HashFn;

/// How the writer chooses the zones and sizes of the Bloom filters of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveBloomOptions {
    /// The filter bits for each distinct value of a zone.
    pub bits_per_value: u32,
    /// Two neighbouring zones merge when the distinct values of their union are at most this
    /// percentage of the sum of theirs. 50 is two zones that hold the same values, and 100 two
    /// that share none.
    pub merge_percent: u32,
    /// The most granules that merge into one zone. Rounded down to a power of two.
    pub max_merged_granules: u32,
    /// Whether each region of the column chooses its own zone length. Otherwise the column has
    /// one zone length.
    ///
    /// The table of a column with zones of several lengths keeps one row for each granule, and a
    /// zone that spans several granules repeats its filter in each of them.
    pub variable: bool,
    /// Write no filter when a zone covers, on average, less than this percentage of the range of
    /// the column, since its min and max then prune an equality already. 0 always writes one.
    pub clustered_percent: u32,
}

impl Default for AdaptiveBloomOptions {
    fn default() -> Self {
        Self {
            bits_per_value: 12,
            merge_percent: 75,
            max_merged_granules: 64,
            variable: false,
            clustered_percent: 10,
        }
    }
}

impl AdaptiveBloomOptions {
    /// The options of the filter the writer builds for each granule of `granule` rows: large
    /// enough for a granule of distinct values, with a block count that has many divisors to
    /// fold by.
    pub fn build_options(&self, granule: NonZeroU32) -> BloomOptions {
        let needed = (u64::from(granule.get()) * u64::from(self.bits_per_value)).div_ceil(256);
        // The next count of the form 2^j or 3 * 2^j.
        let mut blocks = 1u64;
        while blocks < needed {
            blocks = if blocks.is_power_of_two() && blocks > 1 {
                blocks / 2 * 3
            } else if blocks == 1 {
                2
            } else {
                blocks / 3 * 4
            };
        }
        let blocks = u32::try_from(blocks).unwrap_or(u32::MAX);
        BloomOptions::new(
            NonZeroU32::new(blocks).unwrap_or(NonZeroU32::MIN),
            HashFn::XxHash3_64,
        )
    }
}

/// A filter over `granules` whole granules.
struct Zone {
    filter: BloomPartial,
    distinct: f64,
    granules: usize,
}

impl Zone {
    fn new(filter: BloomPartial, granules: usize) -> Self {
        Self {
            distinct: filter.estimated_distinct(),
            filter,
            granules,
        }
    }

    /// The union of two neighbouring zones, if it holds few enough distinct values.
    fn merged(&self, other: &Zone, options: &AdaptiveBloomOptions) -> VortexResult<Option<Zone>> {
        let mut filter = self.filter.thawed_copy();
        filter.union(&other.filter)?;
        let merged = Zone::new(filter, self.granules + other.granules);
        let limit = (self.distinct + other.distinct) * f64::from(options.merge_percent) / 100.0;
        Ok((merged.distinct <= limit).then_some(merged))
    }

    /// The bytes of the filter, folded to the size its distinct values need.
    fn folded(&self, options: &AdaptiveBloomOptions) -> ByteBuffer {
        if !self.distinct.is_finite() {
            return self.filter.serialize();
        }
        let blocks = self.filter.len();
        // The estimate is finite and at most a few blocks per granule, so the cast cannot truncate.
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let needed = ((self.distinct * f64::from(options.bits_per_value) / 256.0).ceil() as usize)
            .clamp(1, blocks);
        let divisor = (1..=blocks / needed)
            .rev()
            .find(|divisor| blocks.is_multiple_of(*divisor))
            .unwrap_or(1);
        self.filter.fold(divisor).serialize()
    }
}

/// One zone length for the whole column: double it while the zones of the column, taken
/// together, keep sharing enough of their values.
fn uniform_zones(mut zones: Vec<Zone>, options: &AdaptiveBloomOptions) -> VortexResult<Vec<Zone>> {
    let mut merged_granules = 1;
    while zones.len() > 1 && merged_granules * 2 <= options.max_merged_granules {
        let mut next = Vec::with_capacity(zones.len().div_ceil(2));
        let (pairs, remainder) = zones.as_chunks::<2>();
        for [first, second] in pairs {
            let mut filter = first.filter.thawed_copy();
            filter.union(&second.filter)?;
            next.push(Zone::new(filter, first.granules + second.granules));
        }
        let before: f64 = zones.iter().map(|zone| zone.distinct).sum();
        let after: f64 = next.iter().map(|zone| zone.distinct).sum::<f64>()
            + remainder.iter().map(|zone| zone.distinct).sum::<f64>();
        if after > before * f64::from(options.merge_percent) / 100.0 {
            break;
        }
        if let [last] = remainder {
            next.push(Zone::new(last.filter.thawed_copy(), last.granules));
        }
        zones = next;
        merged_granules *= 2;
    }
    Ok(zones)
}

/// A zone length for each region of the column: two neighbouring zones of the same length merge
/// when they share enough of their values, level by level.
fn variable_zones(zones: Vec<Zone>, options: &AdaptiveBloomOptions) -> VortexResult<Vec<Zone>> {
    fn build(
        mut zones: Vec<Zone>,
        span: usize,
        options: &AdaptiveBloomOptions,
    ) -> VortexResult<Vec<Zone>> {
        if span == 1 || zones.len() <= span / 2 {
            return if span == 1 {
                Ok(zones)
            } else {
                build(zones, span / 2, options)
            };
        }
        let right = zones.split_off(span / 2);
        let mut left = build(zones, span / 2, options)?;
        let mut right = build(right, span / 2, options)?;
        // Only two whole halves merge, so every zone covers an aligned run of granules.
        if let ([l], [r]) = (left.as_slice(), right.as_slice())
            && l.granules == span / 2
            && r.granules == span / 2
            && let Some(merged) = l.merged(r, options)?
        {
            return Ok(vec![merged]);
        }
        left.append(&mut right);
        Ok(left)
    }

    let span = (options.max_merged_granules.max(1) as usize + 1).next_power_of_two() / 2;
    let mut result = Vec::new();
    let mut rest = zones;
    while !rest.is_empty() {
        let tail = rest.split_off(span.min(rest.len()));
        result.append(&mut build(rest, span, options)?);
        rest = tail;
    }
    Ok(result)
}

/// The average share of the range of a column that one zone covers, from a zone table that
/// stores the min and the max of a primitive column. `None` for any other table.
pub(in crate::layouts::zoned) fn min_max_coverage(
    table: &StructArray,
    aggregate_fns: &[AggregateFnRef],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let column = |wanted: fn(&AggregateFnRef) -> bool| {
        aggregate_fns
            .iter()
            .find(|aggregate_fn| wanted(aggregate_fn))
            .and_then(|aggregate_fn| table.unmasked_field_by_name_opt(aggregate_fn.to_string()))
    };
    let (Some(mins), Some(maxes)) = (
        column(|aggregate_fn| aggregate_fn.is::<Min>()),
        column(|aggregate_fn| aggregate_fn.is::<Max>()),
    ) else {
        return Ok(None);
    };

    let mut ranges = Vec::with_capacity(table.len());
    for zone in 0..table.len() {
        let min = mins.execute_scalar(zone, ctx)?;
        let max = maxes.execute_scalar(zone, ctx)?;
        let (Some(min), Some(max)) = (min.as_primitive_opt(), max.as_primitive_opt()) else {
            return Ok(None);
        };
        if let (Some(min), Some(max)) = (min.as_::<f64>(), max.as_::<f64>()) {
            ranges.push((min, max));
        }
    }
    let lowest = ranges
        .iter()
        .map(|range| range.0)
        .fold(f64::INFINITY, f64::min);
    let highest = ranges
        .iter()
        .map(|range| range.1)
        .fold(f64::NEG_INFINITY, f64::max);
    if ranges.is_empty() || highest <= lowest {
        return Ok(None);
    }
    let covered: f64 = ranges.iter().map(|(min, max)| max - min).sum();
    Ok(Some(covered / (highest - lowest) / ranges.len() as f64))
}

/// Rewrites the table of one Bloom filter for each `granule` rows into the zones and filter
/// sizes that `options` choose. Returns the zone length with the table.
pub(in crate::layouts::zoned) fn adapt_table(
    table: &StructArray,
    aggregate_fns: &Arc<[AggregateFnRef]>,
    granule: NonZeroUsize,
    options: &AdaptiveBloomOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(NonZeroUsize, StructArray)> {
    vortex_ensure_eq!(
        aggregate_fns.len(),
        1,
        "an adaptive zone map stores one filter"
    );
    let build = aggregate_fns[0].as_::<BloomFilter>();
    let stored = table.unmasked_field(0);

    let mut zones = Vec::with_capacity(table.len());
    for granule in 0..table.len() {
        let scalar = stored.execute_scalar(granule, ctx)?;
        let filter = match scalar.as_binary().value() {
            Some(bytes) => BloomPartial::deserialize(bytes.clone())?,
            None => BloomPartial::from(build),
        };
        zones.push(Zone::new(filter, 1));
    }

    let zones = if options.variable {
        variable_zones(zones, options)?
    } else {
        uniform_zones(zones, options)?
    };

    // A column with zones of several lengths keeps one row for each granule.
    let (zone_granules, repeats) = if options.variable {
        (1, true)
    } else {
        (zones.first().map_or(1, |zone| zone.granules), false)
    };
    let folded: Vec<_> = zones
        .iter()
        .map(|zone| Some(zone.folded(options)))
        .collect();
    let filters = VarBinViewArray::from_iter_nullable_bin(folded).into_array();
    let filters = if repeats {
        // A zone of several granules stores its filter once, and each granule refers to it.
        let codes: Buffer<u32> = zones
            .iter()
            .zip(0u32..)
            .flat_map(|(filter, zone)| std::iter::repeat_n(zone, filter.granules))
            .collect();
        DictArray::try_new(codes.into_array(), filters)?.into_array()
    } else {
        filters
    };
    let len = filters.len();
    let table = StructArray::try_new(
        table.names().clone(),
        vec![filters],
        len,
        Validity::NonNullable,
    )?;
    let zone_len = NonZeroUsize::new(granule.get() * zone_granules).unwrap_or(granule);
    Ok((zone_len, table))
}
