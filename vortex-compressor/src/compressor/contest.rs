// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Contests: groups of schemes of which a column keeps only one.

use rustc_hash::FxHashMap;

use super::select::Quote;
use crate::scheme::SchemeId;

/// A contest is settled once its entrants compressed this many sampled bytes of valid rows.
///
/// A sample of one chunk of about a megabyte usually holds enough.
const ENOUGH_BYTES: f64 = 32.0 * 1024.0;

/// A contest is settled after this many chunks, however small their samples are.
const MAX_ROUNDS: u32 = 4;

/// What the entrants of a contest achieved on the sample of one chunk.
#[derive(Debug)]
pub(crate) struct ContestRound {
    /// The uncompressed size of the valid rows of the sample.
    bytes: f64,
    /// The estimated ratio of each entrant, in the order of the contest.
    ratios: Vec<(SchemeId, f64)>,
}

impl ContestRound {
    /// Collects the quotes of `entrants` for a sample with `bytes` bytes in valid rows.
    ///
    /// Returns `None` if the chunk says nothing about the contest, because an entrant did not
    /// compete or gave no ratio.
    pub(super) fn new(entrants: &[SchemeId], quotes: &[Quote], bytes: f64) -> Option<Self> {
        let ratios = entrants
            .iter()
            .map(|&entrant| {
                let quote = quotes.iter().find(|quote| quote.scheme == entrant)?;
                Some((entrant, quote.ratio?))
            })
            .collect::<Option<Vec<_>>>()?;
        (bytes > 0.0).then_some(Self { bytes, ratios })
    }
}

/// The state of one contest at one cascade node.
#[derive(Debug, Clone)]
pub(crate) enum Contest {
    /// The entrants still compete.
    Open {
        /// The uncompressed bytes of all rounds.
        bytes: f64,
        /// The number of rounds.
        rounds: u32,
        /// The compressed bytes of each entrant over all rounds.
        compressed: FxHashMap<SchemeId, f64>,
    },
    /// Only this entrant is used for the rest of the column.
    Settled(SchemeId),
}

impl Default for Contest {
    fn default() -> Self {
        Self::Open {
            bytes: 0.0,
            rounds: 0,
            compressed: FxHashMap::default(),
        }
    }
}

impl Contest {
    /// Returns the winner of a settled contest.
    pub(super) fn winner(&self) -> Option<SchemeId> {
        match self {
            Self::Open { .. } => None,
            Self::Settled(winner) => Some(*winner),
        }
    }

    /// Adds `round`, and settles the contest if there is enough evidence. A settled contest does
    /// not change.
    pub(super) fn observe(&mut self, round: &ContestRound) {
        let Self::Open {
            bytes,
            rounds,
            compressed,
        } = self
        else {
            return;
        };

        *bytes += round.bytes;
        *rounds += 1;
        for &(entrant, ratio) in &round.ratios {
            *compressed.entry(entrant).or_default() += round.bytes / ratio;
        }

        if *bytes < ENOUGH_BYTES && *rounds < MAX_ROUNDS {
            return;
        }

        // The first entrant wins a tie.
        let size = |entrant: &SchemeId| compressed.get(entrant).copied().unwrap_or(f64::INFINITY);
        let winner = round
            .ratios
            .iter()
            .map(|(entrant, _)| *entrant)
            .min_by(|a, b| size(a).total_cmp(&size(b)));
        if let Some(winner) = winner {
            tracing::debug!(%winner, rounds = *rounds, "settled a contest between schemes");
            *self = Self::Settled(winner);
        }
    }
}
