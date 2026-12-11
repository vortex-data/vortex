// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A session-scoped cache of stats rewrites.

use std::fmt;
use std::fmt::Debug;
use std::fmt::Formatter;

use parking_lot::RwLock;
use vortex_array::expr::BoundExpression;
use vortex_array::expr::ExactIdentity;
use vortex_array::expr::ExactKey;
use vortex_array::expr::WeakBoundExprKey;
use vortex_utils::aliases::hash_map::HashMap;

use crate::stats::rewrite::StatsProof;
use crate::stats::session::RewriteLookup;
use crate::stats::session::StatsRewriteRuleSet;

/// The number of hash bits that pick a shard.
const SHARD_BITS: u32 = 6;

/// The number of shards that the cache splits its entries between.
const SHARDS: usize = 1 << SHARD_BITS;

/// Number of inserts into a shard between its dead-key eviction sweeps.
const EVICT_INTERVAL: usize = 64;

/// The maximum number of rewrites that the cache keeps for each proof kind, split evenly between
/// its shards. When the live entries fill a shard, it removes all entries of that kind from the
/// shard before it adds a new entry.
const MAX_ENTRIES: usize = 4096;

/// The share of [`MAX_ENTRIES`] that each shard keeps.
const MAX_SHARD_ENTRIES: usize = MAX_ENTRIES / SHARDS;

#[derive(Default)]
struct ProofCache {
    entries: HashMap<WeakBoundExprKey, Option<BoundExpression>>,
    inserts: usize,
}

impl ProofCache {
    fn contains(&self, expr: &BoundExpression) -> bool {
        self.entries.contains_key(expr as &dyn ExactKey)
    }

    fn get(&self, expr: &BoundExpression) -> Option<Option<BoundExpression>> {
        self.entries.get(expr as &dyn ExactKey).cloned()
    }

    fn insert(&mut self, expr: &BoundExpression, rewrite: Option<BoundExpression>) {
        self.inserts += 1;
        if self.inserts >= EVICT_INTERVAL || self.entries.len() >= MAX_SHARD_ENTRIES {
            self.inserts = 0;
            self.entries.retain(|key, _| key.is_live());
            if self.entries.len() >= MAX_SHARD_ENTRIES {
                self.entries.clear();
            }
        }
        self.entries.insert(WeakBoundExprKey::new(expr), rewrite);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.inserts = 0;
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// The rewrites of the predicates whose identity hashes to one shard.
#[derive(Default)]
struct Shard {
    /// Increments each time that a rule is registered, in every shard at once. A rewrite that
    /// started before can use old rules, so the shard does not keep it.
    revision: u64,
    falsify: ProofCache,
    satisfy: ProofCache,
}

impl Shard {
    fn rewrites(&self, proof: StatsProof) -> &ProofCache {
        match proof {
            StatsProof::Falsify => &self.falsify,
            StatsProof::Satisfy => &self.satisfy,
        }
    }

    fn rewrites_mut(&mut self, proof: StatsProof) -> &mut ProofCache {
        match proof {
            StatsProof::Falsify => &mut self.falsify,
            StatsProof::Satisfy => &mut self.satisfy,
        }
    }

    fn invalidate(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.falsify.clear();
        self.satisfy.clear();
    }
}

/// A shard on cache lines of its own, so that locking one shard does not slow the lookups of its
/// neighbours. 128 bytes covers the cache lines of Apple silicon and the pairs of lines that x86
/// CPUs prefetch together.
#[derive(Default)]
#[repr(align(128))]
struct PaddedShard(RwLock<Shard>);

/// A cache of stats rewrites, keyed by the identity of the predicate tree.
///
/// A scan binds its filter once against the table schema, and gives the same tree to the reader
/// of each file. Thus an identity key gets a hit for each file after the first, and the key
/// comparison does not read the schema.
///
/// The keys hold their predicates weakly. When a scan drops its filter, no lookup can hit its
/// entries again, and periodic eviction sweeps drop them.
///
/// Every scan thread looks up the rewrites of the predicates it prunes with, and each scan that
/// binds its own copy of a filter adds an entry for every node of it. The entries are split into
/// shards by identity, each behind its own lock, so that these lookups and inserts rarely wait
/// for one another.
pub(crate) struct RewriteCache {
    shards: Box<[PaddedShard]>,
}

impl Default for RewriteCache {
    fn default() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| PaddedShard::default()).collect(),
        }
    }
}

impl Debug for RewriteCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let (mut falsify, mut satisfy) = (0, 0);
        for shard in &self.shards {
            let shard = shard.0.read();
            falsify += shard.falsify.len();
            satisfy += shard.satisfy.len();
        }
        f.debug_struct("RewriteCache")
            // Every registration increments the revision of every shard at once.
            .field("revision", &self.shards[0].0.read().revision)
            .field("falsify", &falsify)
            .field("satisfy", &satisfy)
            .finish()
    }
}

impl RewriteCache {
    /// Returns the cached rewrite of `expr`. Otherwise returns the revision to add a new rewrite
    /// with, and the result of `rules`, which runs while no rule can be registered.
    pub(crate) fn lookup(
        &self,
        proof: StatsProof,
        expr: &BoundExpression,
        rules: impl FnOnce() -> Option<StatsRewriteRuleSet>,
    ) -> RewriteLookup {
        let shard = self.shard(expr).read();
        match shard.rewrites(proof).get(expr) {
            Some(rewrite) => RewriteLookup::Cached(rewrite),
            None => RewriteLookup::Uncached {
                revision: shard.revision,
                rules: rules(),
            },
        }
    }

    /// Returns `true` if the cache holds a rewrite for `expr`.
    pub(crate) fn contains(&self, proof: StatsProof, expr: &BoundExpression) -> bool {
        self.shard(expr).read().rewrites(proof).contains(expr)
    }

    /// Adds the rewrite of `expr`, if no rule was registered after `revision` was read.
    /// Periodically removes the entries of predicates that are no longer alive.
    pub(crate) fn insert(
        &self,
        revision: u64,
        proof: StatsProof,
        expr: &BoundExpression,
        rewrite: Option<BoundExpression>,
    ) {
        let mut shard = self.shard(expr).write();
        if shard.revision == revision {
            shard.rewrites_mut(proof).insert(expr, rewrite);
        }
    }

    /// Runs `register` while no lookup runs, then removes all entries, and stops the rewrites that
    /// are in progress from being added.
    pub(crate) fn invalidate(&self, register: impl FnOnce()) {
        let mut shards = self
            .shards
            .iter()
            .map(|shard| shard.0.write())
            .collect::<Vec<_>>();
        register();
        for shard in &mut shards {
            shard.invalidate();
        }
    }

    /// The shard of `expr`, picked by the identity that the entries are keyed by.
    fn shard(&self, expr: &BoundExpression) -> &RwLock<Shard> {
        let address = match expr.identity() {
            ExactIdentity::Scalar { children, .. } => children.addr(),
            ExactIdentity::Root(_) => 0,
        };
        // Fibonacci hashing: the top bits of the product depend on every bit of the address,
        // including the high ones in which allocations differ.
        let hash = (address as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the top SHARD_BITS bits are less than SHARDS"
        )]
        let index = (hash >> (u64::BITS - SHARD_BITS)) as usize;
        &self.shards[index].0
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_error::VortexResult;

    use super::*;
    use crate::lit;
    use crate::not;
    use crate::root;

    fn revision(cache: &RewriteCache, proof: StatsProof, expr: &BoundExpression) -> u64 {
        match cache.lookup(proof, expr, || None) {
            RewriteLookup::Uncached { revision, .. } => revision,
            RewriteLookup::Cached(_) => panic!("the cache already holds the rewrite"),
        }
    }

    #[test]
    fn insert_drops_rewrites_of_dropped_predicates() -> VortexResult<()> {
        let dtype = DType::Bool(Nullability::NonNullable);
        let mut cache = ProofCache::default();

        let finished = not(root()).bind(&dtype)?;
        let proof = Some(lit(true).bind(&dtype)?);
        cache.insert(&finished, proof.clone());
        assert_eq!(cache.get(&finished), Some(proof));
        drop(finished);

        // Inserts before the eviction interval do not sweep dead keys.
        let mut live = Vec::with_capacity(EVICT_INTERVAL - 2);
        for _ in 0..EVICT_INTERVAL - 2 {
            let expr = not(root()).bind(&dtype)?;
            cache.insert(&expr, None);
            live.push(expr);
        }
        assert_eq!(cache.len(), EVICT_INTERVAL - 1);

        // The EVICT_INTERVAL-th insert sweeps the dropped key while keeping live ones.
        let running = not(root()).bind(&dtype)?;
        cache.insert(&running, None);
        assert_eq!(cache.len(), EVICT_INTERVAL - 1);
        assert_eq!(cache.get(&running), Some(None));
        drop(live);
        Ok(())
    }

    #[test]
    fn insert_skips_rewrites_of_an_old_revision() -> VortexResult<()> {
        let dtype = DType::Bool(Nullability::NonNullable);
        let cache = RewriteCache::default();
        let expr = not(root()).bind(&dtype)?;
        let revision = revision(&cache, StatsProof::Satisfy, &expr);
        cache.invalidate(|| {});

        cache.insert(revision, StatsProof::Satisfy, &expr, None);
        assert!(!cache.contains(StatsProof::Satisfy, &expr));
        Ok(())
    }

    #[test]
    fn invalidate_removes_the_rewrites_of_every_shard() -> VortexResult<()> {
        let dtype = DType::Bool(Nullability::NonNullable);
        let cache = RewriteCache::default();
        let exprs = (0..256)
            .map(|_| not(root()).bind(&dtype))
            .collect::<VortexResult<Vec<_>>>()?;
        for expr in &exprs {
            let revision = revision(&cache, StatsProof::Falsify, expr);
            cache.insert(revision, StatsProof::Falsify, expr, None);
        }
        let used_shards = cache
            .shards
            .iter()
            .filter(|shard| !shard.0.read().falsify.entries.is_empty())
            .count();
        assert!(used_shards > 1, "the predicates use {used_shards} shard");
        assert!(
            exprs
                .iter()
                .all(|expr| cache.contains(StatsProof::Falsify, expr))
        );

        let mut registered = false;
        cache.invalidate(|| registered = true);
        assert!(registered);
        assert!(
            !exprs
                .iter()
                .any(|expr| cache.contains(StatsProof::Falsify, expr))
        );
        Ok(())
    }
}
