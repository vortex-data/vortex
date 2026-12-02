// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use parking_lot::Mutex;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex_utils::aliases::dash_map::DashMap;

use crate::duckdb::ReusableDict;
use crate::duckdb::Vector;

/// Cache for array conversions from Vortex to DuckDB.
///
/// Uses the memory address of `ArrayRef` pointers as cache keys
/// to avoid redundant conversions of the same array instances.
/// We hold on to the `ArrayRef` to ensure that the key (ptr addr) doesn't get reused.
pub struct ConversionCache {
    pub(crate) dict_cache: DashMap<usize, (ArrayRef, ReusableDict)>,
    pub(crate) values_cache: DashMap<usize, (ArrayRef, Arc<Mutex<Vector>>)>,
    pub(crate) canonical_cache: DashMap<usize, (ArrayRef, Canonical)>,
}

impl Default for ConversionCache {
    fn default() -> Self {
        Self {
            dict_cache: DashMap::with_hasher_and_shard_amount(Default::default(), 64),
            values_cache: DashMap::with_hasher_and_shard_amount(Default::default(), 64),
            canonical_cache: DashMap::with_hasher_and_shard_amount(Default::default(), 64),
        }
    }
}

impl ConversionCache {
    /// The conversions the cache holds.
    pub(crate) fn len(&self) -> usize {
        self.dict_cache.len() + self.values_cache.len() + self.canonical_cache.len()
    }

    /// Drops every conversion, and the arrays the cache holds for them.
    pub(crate) fn clear(&self) {
        self.dict_cache.clear();
        self.values_cache.clear();
        self.canonical_cache.clear();
    }
}
