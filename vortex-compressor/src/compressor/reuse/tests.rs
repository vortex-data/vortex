// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::PlanReuse;
use super::PlanReuseOptions;
use crate::CascadingCompressor;
use crate::builtins::IntDictScheme;
use crate::scheme::Child;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::Encoded;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::stats::ArrayAndStats;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Serializes the tests, because they share [`ESTIMATES`].
static LOCK: Mutex<()> = Mutex::new(());

/// The number of estimates that [`CompetitorScheme`] made. Only a full scheme selection asks it.
static ESTIMATES: AtomicUsize = AtomicUsize::new(0);

/// A scheme that counts its estimates and never wins.
#[derive(Debug)]
struct CompetitorScheme;

impl Scheme for CompetitorScheme {
    fn scheme_name(&self) -> &'static str {
        "test.competitor"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        ESTIMATES.fetch_add(1, Ordering::SeqCst);
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unreachable!("the competitor never wins")
    }
}

fn compressor() -> CascadingCompressor {
    CascadingCompressor::new(vec![&IntDictScheme, &CompetitorScheme])
}

/// Returns 4,096 integers with 8 distinct values, offset by `seed`.
fn low_cardinality(seed: i64) -> ArrayRef {
    let values: Buffer<i64> = (0..4096i64).map(|i| seed + (i * 7) % 8).collect();
    PrimitiveArray::new(values, Validity::NonNullable).into_array()
}

/// Compresses `array` through `reuse` and returns the result and the number of competitor
/// estimates.
fn compress_counting(
    compressor: &CascadingCompressor,
    array: &ArrayRef,
    reuse: &PlanReuse,
) -> VortexResult<(ArrayRef, usize)> {
    ESTIMATES.store(0, Ordering::SeqCst);
    let mut ctx = SESSION.create_execution_ctx();
    let compressed = compressor.compress_reusing(array, reuse, &mut ctx)?;

    Ok((compressed, ESTIMATES.load(Ordering::SeqCst)))
}

#[test]
fn skipped_challenge_stays_due_until_comparison() -> VortexResult<()> {
    let _lock = LOCK.lock();
    let compressor = compressor();
    let constant =
        PrimitiveArray::new(Buffer::<i64>::full(5, 4096), Validity::NonNullable).into_array();
    for detached in [false, true] {
        let reuse = PlanReuse::try_new(PlanReuseOptions {
            challenge_after: Some(1),
            ..PlanReuseOptions::default()
        })?;
        let selected = |array: &ArrayRef| -> VortexResult<bool> {
            if detached {
                let mut wave = reuse.begin_wave();
                let chunk = wave.next_chunk();
                let (_, estimates) = compress_counting(&compressor, array, &chunk)?;
                wave.commit(&reuse, [chunk]);
                Ok(estimates > 0)
            } else {
                Ok(compress_counting(&compressor, array, &reuse)?.1 > 0)
            }
        };
        assert!(selected(&low_cardinality(0))?);
        assert!(!selected(&low_cardinality(1))?);
        assert!(!selected(&constant)?);
        let all_null =
            PrimitiveArray::new(Buffer::<i64>::full(0, 4096), Validity::AllInvalid).into_array();
        assert!(!selected(&all_null)?);
        assert!(selected(&low_cardinality(2))?);
        assert!(!selected(&low_cardinality(3))?);
        assert!(selected(&low_cardinality(4))?);
    }
    Ok(())
}

#[test]
fn skipped_challenge_stays_due_within_a_wave() -> VortexResult<()> {
    let _lock = LOCK.lock();
    let compressor = compressor();
    let input = low_cardinality(0);
    for validity in [Validity::NonNullable, Validity::AllInvalid] {
        let constant = PrimitiveArray::new(Buffer::<i64>::full(5, 4096), validity).into_array();
        for order in [[0, 1], [1, 0]] {
            let reuse = PlanReuse::try_new(PlanReuseOptions {
                challenge_after: Some(1),
                ..PlanReuseOptions::default()
            })?;
            assert!(compress_counting(&compressor, &input, &reuse)?.1 > 0);
            assert_eq!(compress_counting(&compressor, &input, &reuse)?.1, 0);
            let mut wave = reuse.begin_wave();
            assert_eq!(wave.chunk_limit(16), 1);
            // Even if the caller reserves beyond the recommended limit, the first
            // eligible chunk must compare against the plan.
            let chunks = [wave.next_chunk(), wave.next_chunk()];
            for index in order {
                let array = [&constant, &input][index];
                let (output, estimates) = compress_counting(&compressor, array, &chunks[index])?;
                assert_arrays_eq!(output, array.clone(), &mut SESSION.create_execution_ctx());
                assert_eq!(estimates > 0, index == 1);
            }
            wave.commit(&reuse, chunks);
            assert_eq!(compress_counting(&compressor, &input, &reuse)?.1, 0);
            assert!(compress_counting(&compressor, &input, &reuse)?.1 > 0);
        }
    }
    Ok(())
}

#[test]
fn detached_waves_preserve_challenge_cadence() -> VortexResult<()> {
    let _lock = LOCK.lock();
    let compressor = compressor();
    let reuse = PlanReuse::try_new(PlanReuseOptions {
        challenge_after: Some(8),
        ..PlanReuseOptions::default()
    })?;

    // Establish the initial plan from chunk 0 (as the layout writer does before wave batching).
    let mut wave0 = reuse.begin_wave();
    let chunk0 = wave0.next_chunk();
    let (_, estimates0) = compress_counting(&compressor, &low_cardinality(0), &chunk0)?;
    assert!(estimates0 > 0);
    wave0.commit(&reuse, [chunk0]);

    // Process chunks 1..40 in waves of up to 16 chunks and verify challenges fire every 9 chunks
    // (chunks 9, 18, 27, 36), matching `challenge_after: Some(8)`.
    let mut challenged = Vec::new();
    let mut idx = 1usize;
    while idx < 40 {
        let mut wave_state = reuse.begin_wave();
        let wave_end = (idx + wave_state.chunk_limit(16)).min(40);
        let wave: Vec<_> = (idx..wave_end)
            .map(|i| (i, wave_state.next_chunk()))
            .collect();
        let mut commits = Vec::with_capacity(wave.len());
        for (i, chunk) in wave {
            let (_, estimates) =
                compress_counting(&compressor, &low_cardinality(i as i64), &chunk)?;
            if estimates > 0 {
                challenged.push(i);
            }
            commits.push(chunk);
        }
        wave_state.commit(&reuse, commits);
        idx = wave_end;
    }

    assert_eq!(challenged, vec![9, 18, 27, 36]);

    Ok(())
}

fn tag_of(data: &ArrayAndStats) -> Option<i64> {
    data.array()
        .as_opt::<vortex_array::arrays::Primitive>()
        .and_then(|p| p.as_slice::<i64>().first().map(|&v| v / 8))
}

/// Encodes `i64` values in `0..8` as a `DictArray` with `u8` codes and `values_len` `i64` values,
/// so the output always round-trips identically while its size is controlled by `values_len`.
fn dict_with_padding(array: &ArrayRef, values_len: usize) -> VortexResult<ArrayRef> {
    let prim = array.as_opt::<vortex_array::arrays::Primitive>().unwrap();
    let codes: Buffer<u8> = prim
        .as_slice::<i64>()
        .iter()
        .map(|&v| u8::try_from(v).unwrap())
        .collect();
    let values: Buffer<i64> = (0..values_len as i64).collect();
    Ok(DictArray::try_new(
        PrimitiveArray::new(codes, Validity::NonNullable).into_array(),
        PrimitiveArray::new(values, Validity::NonNullable).into_array(),
    )?
    .into_array())
}

/// The amount of dictionary padding reveals the generation seen by this encoding.
/// The second candidate ties on size but proposes a different state.
#[derive(Debug)]
struct GenerationScheme {
    competitor: bool,
}

impl Scheme for GenerationScheme {
    fn scheme_name(&self) -> &'static str {
        if self.competitor {
            "test.generation.competitor"
        } else {
            "test.generation"
        }
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        IntDictScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Dict.id()]
    }

    fn num_children(&self) -> usize {
        2
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Tag 5 rejects replay and forces an independent selection of the same scheme.
        if tag_of(data) == Some(5) && ctx.previous_state::<usize>().is_some() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let generation = ctx.previous_state::<usize>().copied().unwrap_or_default();
        let array = dict_with_padding(data.array(), 64 - generation)?;
        let dict = array.as_::<Dict>();
        let encoded = Encoded::new(
            Vec::new(),
            vec![
                Child::new(self, 0, dict.values().clone()),
                Child::new(self, 1, dict.codes().clone()),
            ],
            |children, _| {
                let [values, codes] = children.kept()?;
                Ok(DictArray::try_new(codes, values)?.into_array())
            },
        );
        Ok(match tag_of(data).unwrap() {
            _ if self.competitor => encoded.with_state(9usize),
            3 => encoded,
            4 => encoded.clear_state(),
            tag => encoded.with_state(generation + 1 + usize::try_from(tag)?),
        })
    }
}

fn generation_seen(reuse: &PlanReuse, tag: i64) -> VortexResult<usize> {
    let compressor = CascadingCompressor::new(vec![
        &GenerationScheme { competitor: false },
        &GenerationScheme { competitor: true },
    ]);
    // Both estimates encode the entire input, so the winner is never re-encoded.
    let input = low_cardinality(tag * 8).slice(0..512)?;
    let mut ctx = SESSION.create_execution_ctx();
    let output = compressor.compress_reusing(&input, reuse, &mut ctx)?;
    let generation = 64 - output.as_::<Dict>().values().len();
    assert_arrays_eq!(output, input, &mut ctx);
    Ok(generation)
}

#[test]
fn winning_state_advances_survives_challenges_and_clears() -> VortexResult<()> {
    for challenge_after in [None, Some(0)] {
        let reuse = PlanReuse::try_new(PlanReuseOptions {
            challenge_after,
            ..PlanReuseOptions::default()
        })?;
        assert_eq!(generation_seen(&reuse, 0)?, 0);
        assert_eq!(generation_seen(&reuse, 0)?, 1);
        assert_eq!(generation_seen(&reuse, 3)?, 2);
        assert_eq!(generation_seen(&reuse, 4)?, 2);
        assert_eq!(generation_seen(&reuse, 0)?, 0);
    }
    Ok(())
}

#[test]
fn wave_publishes_last_explicit_state_in_stream_order() -> VortexResult<()> {
    for order in [Some([0, 1, 2]), Some([2, 1, 0]), None] {
        let reuse = PlanReuse::default();
        assert_eq!(generation_seen(&reuse, 0)?, 0);
        let mut wave = reuse.begin_wave();
        let chunks = [wave.next_chunk(), wave.next_chunk(), wave.next_chunk()];
        let run = |index: usize| generation_seen(&chunks[index], [1, 2, 3][index]);
        if let Some(order) = order {
            for index in order {
                assert_eq!(run(index)?, 1);
            }
        } else {
            std::thread::scope(|scope| -> VortexResult<()> {
                let workers = [0, 1, 2].map(|index| scope.spawn(move || run(index)));
                for worker in workers {
                    assert_eq!(worker.join().unwrap()?, 1);
                }
                Ok(())
            })?;
        }
        wave.commit(&reuse, chunks);
        // Tag 2 advances from 1 to 4. Tag 3 leaves that update untouched.
        assert_eq!(generation_seen(&reuse, 0)?, 4);
    }
    Ok(())
}

#[test]
fn wave_discards_stale_state_after_fresh_selection() -> VortexResult<()> {
    for order in [[0, 1], [1, 0]] {
        let reuse = PlanReuse::default();
        assert_eq!(generation_seen(&reuse, 0)?, 0);
        let mut wave = reuse.begin_wave();
        let chunks = [wave.next_chunk(), wave.next_chunk()];
        for index in order {
            let seen = generation_seen(&chunks[index], [5, 1][index])?;
            assert_eq!(seen, [0, 1][index]);
        }
        wave.commit(&reuse, chunks);
        assert_eq!(generation_seen(&reuse, 0)?, 6);
    }
    Ok(())
}

#[test]
fn wave_counts_only_replays_after_a_replacement() -> VortexResult<()> {
    let _lock = LOCK.lock();
    let compressor = compressor();
    let input = low_cardinality(0);
    for order in [[0, 1], [1, 0]] {
        let reuse = PlanReuse::try_new(PlanReuseOptions {
            challenge_after: Some(2),
            ..PlanReuseOptions::default()
        })?;
        // Enter the wave one replay short of a challenge.
        assert_eq!(generation_seen(&reuse, 0)?, 0);
        assert_eq!(generation_seen(&reuse, 0)?, 1);
        let mut wave = reuse.begin_wave();
        let chunks = [wave.next_chunk(), wave.next_chunk()];
        for index in order {
            if index == 0 {
                // The old scheme is unavailable, so the first chunk replaces it.
                assert!(compress_counting(&compressor, &input, &chunks[0])?.1 > 0);
            } else {
                // This comparison targets the old plan and cannot refresh the new one.
                assert_eq!(generation_seen(&chunks[1], 0)?, 2);
            }
        }
        wave.commit(&reuse, chunks);
        // Exactly one chunk followed the replacement. The next comparison is due
        // after one more replay, even when the stale comparison finished last.
        assert_eq!(compress_counting(&compressor, &input, &reuse)?.1, 0);
        assert!(compress_counting(&compressor, &input, &reuse)?.1 > 0);
    }
    Ok(())
}
