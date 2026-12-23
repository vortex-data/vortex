// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use parking_lot::Mutex;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex_utils::aliases::dash_map::DashMap;

use crate::duckdb::ReusableDict;
use crate::duckdb::Vector;

/// A DuckDB vector that the exports of one array share.
type SharedVector = Arc<Mutex<Vector>>;

/// Cache for array conversions from Vortex to DuckDB.
///
/// Uses the memory address of `ArrayRef` pointers as cache keys
/// to avoid redundant conversions of the same array instances.
/// We hold on to the `ArrayRef` to ensure that the key (ptr addr) doesn't get reused.
///
/// A clone shares the cache, so an exporter that builds exporters as it exports can keep one.
#[derive(Clone)]
pub struct ConversionCache {
    pub(crate) dict_cache: Arc<DashMap<usize, (ArrayRef, ReusableDict)>>,
    pub(crate) values_cache: Arc<DashMap<usize, (ArrayRef, SharedVector)>>,
    pub(crate) canonical_cache: Arc<DashMap<usize, (ArrayRef, Canonical)>>,
}

impl Default for ConversionCache {
    fn default() -> Self {
        Self {
            dict_cache: Arc::new(DashMap::with_hasher_and_shard_amount(
                Default::default(),
                64,
            )),
            values_cache: Arc::new(DashMap::with_hasher_and_shard_amount(
                Default::default(),
                64,
            )),
            canonical_cache: Arc::new(DashMap::with_hasher_and_shard_amount(
                Default::default(),
                64,
            )),
        }
    }
}
