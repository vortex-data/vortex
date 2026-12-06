// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-leaf-column recipe selection backed by fast stratified sample trials.
//!
//! Both [`CompressionProfile::Fast`] and [`CompressionProfile::Compact`] measure real Parquet
//! encoding + Zstd byte sizes on a stratified sample of each row group rather than guessing by
//! physical type alone:
//! - `Fast` runs `8K`-row `ZSTD(3)` micro-trials on narrow/medium schemas (`<= 64` leaves),
//!   `4K`-row `ZSTD(1)` on `65..=256` leaves, and `2K`-row `ZSTD(1)` on wide schemas (`> 256`
//!   leaves), while strictly preserving query-friendly page bounds (`20,000` rows / `1 MiB`) and
//!   `EnabledStatistics::Page`, emitting `ZSTD(3)` (or `UNCOMPRESSED` on incompressible non-dict
//!   columns when Zstd saves `< 0.5%`).
//! - `Compact` runs 16K-row `ZSTD(3)` trials (4K on wide tables) with relaxed page bounds
//!   (`1M` rows / `64 MiB`), emitting `ZSTD(9)` (or `UNCOMPRESSED` on incompressible non-dict
//!   columns when Zstd saves `< 1%`).

use std::io::sink;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use parquet::arrow::ArrowSchemaConverter;
use parquet::arrow::arrow_writer::ArrowLeafColumn;
use parquet::arrow::arrow_writer::ArrowRowGroupWriterFactory;
use parquet::arrow::arrow_writer::compute_leaves;
use parquet::basic::Compression;
use parquet::basic::Encoding;
use parquet::basic::Type as PhysicalType;
use parquet::basic::ZstdLevel;
use parquet::file::metadata::ColumnChunkMetaData;
use parquet::file::properties::EnabledStatistics;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::TypePtr;
use tokio::runtime::Handle;

use crate::bloom::ColumnCardinality;
use crate::error::Result;
use crate::error::SteelmanError;
use crate::options::COMPACT_DATA_PAGE_ROW_COUNT_LIMIT;
use crate::options::COMPACT_DATA_PAGE_SIZE_LIMIT;
use crate::options::ColumnRecipe;
use crate::options::CompressionProfile;
use crate::options::FAST_DATA_PAGE_ROW_COUNT_LIMIT;
use crate::options::FAST_DATA_PAGE_SIZE_LIMIT;
use crate::options::MIN_DICTIONARY_PAGE_SIZE_LIMIT;
use crate::options::SteelmanOptions;
use crate::profile::ColumnProfile;
use crate::profile::RowGroupSample;
use crate::profile::bits_required;
use crate::profile::profile_leaf_column;
use crate::profile::sample_row_group;
use crate::schema::LeafColumnMeta;
use crate::schema::SchemaPlan;
use crate::schema::TopLevelFieldPlan;
use crate::schema::extract_leaf_arrays;

/// Stratified sample rows for [`CompressionProfile::Fast`] on narrow/medium schemas (`<= 64`
/// leaves), using `ZSTD(3)` trials so cross-byte LZ77 matches are measured accurately.
const FAST_NARROW_SAMPLE_ROWS: usize = 8_192;

/// Leaf count threshold for [`CompressionProfile::Fast`] narrow-table `8K / ZSTD(3)` trials.
const FAST_NARROW_LEAF_THRESHOLD: usize = 64;

/// Stratified sample rows for [`CompressionProfile::Fast`] on medium-wide schemas (`65..=256`).
const FAST_MEDIUM_SAMPLE_ROWS: usize = 4_096;

/// Reduced sample rows for [`CompressionProfile::Fast`] on wide tables (`> 256` leaves).
const FAST_WIDE_SAMPLE_ROWS: usize = 2_048;

/// Minimum adaptive dictionary page size floor (2 MiB) when dictionary encoding wins a trial,
/// preventing mid-row-group spills without costing any bytes on smaller dictionaries.
const WINNING_DICT_MIN_HEADROOM_LIMIT: usize = 2 * 1024 * 1024;

/// Stratified sample rows for [`CompressionProfile::Compact`].
const COMPACT_SAMPLE_ROWS: usize = 16_384;

/// Reduced sample rows for [`CompressionProfile::Compact`] on wide tables (`> 256` leaves).
const COMPACT_WIDE_SAMPLE_ROWS: usize = 4_096;

/// Leaf count threshold above which wide-table sample budgets apply.
const WIDE_TABLE_LEAF_THRESHOLD: usize = 256;

/// Upper bound on NDV ratio above which dictionary encoding is disabled upfront.
/// Phase-1 ablations showed dictionary loses on 534/544 columns when `ndv_ratio >= 0.75`.
const MAX_DICT_NDV_RATIO: f64 = 0.75;

/// Minimum non-decreasing monotonicity required before considering `DELTA_BINARY_PACKED` in `Fast`.
const FAST_DBP_MIN_MONOTONIC: f64 = 0.95;

/// Maximum average miniblock delta bit-width for `DELTA_BINARY_PACKED` in `Fast`.
const FAST_DBP_MAX_MINIBLOCK_BITS: f64 = 10.0;

#[derive(Debug, Clone, Copy)]
struct ProfileParams {
    sample_rows: usize,
    trial_compression: Compression,
    final_compression: Compression,
    page_row_limit: usize,
    page_size_limit: usize,
    uncompressed_ratio_threshold: f64,
    profile: CompressionProfile,
}

#[derive(Debug, Clone, Copy)]
struct TrialCandidate {
    dictionary_enabled: bool,
    encoding: Encoding,
    compression: Compression,
}

#[derive(Debug, Clone, Copy)]
struct TrialOutcome {
    candidate: TrialCandidate,
    projected_bytes: f64,
    sample_compressed_bytes: u64,
    sample_uncompressed_bytes: u64,
}

/// Select per-leaf-column recipes and leaf cardinality profiles for a row group in parallel on
/// the current Tokio runtime.
pub(crate) async fn select_row_group_recipes(
    schema_plan: &Arc<SchemaPlan>,
    batches: &[RecordBatch],
    options: &SteelmanOptions,
) -> Result<(Vec<ColumnRecipe>, Vec<ColumnCardinality>)> {
    let num_leaves = schema_plan.leaves.len();
    let num_fields = schema_plan.top_level_fields.len();
    if num_leaves == 0 || num_fields == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let params = build_profile_params(options, num_leaves)?;
    let sample = Arc::new(sample_row_group(batches, params.sample_rows));

    let num_workers = Handle::current().metrics().num_workers().max(1);
    if num_fields <= 4 || num_workers <= 1 {
        let mut all_recipes = Vec::with_capacity(num_leaves);
        let mut all_cardinalities = Vec::with_capacity(num_leaves);
        for field_plan in &schema_plan.top_level_fields {
            let field_leaves = &schema_plan.leaves[field_plan.leaf_start..field_plan.leaf_end];
            let (mut recipes, mut cardinalities) =
                select_field_recipes(field_plan, field_leaves, &sample, options, params)?;
            all_recipes.append(&mut recipes);
            all_cardinalities.append(&mut cardinalities);
        }
        return Ok((all_recipes, all_cardinalities));
    }

    let target_tasks = num_workers.min(num_fields).max(1);
    let next_field = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(target_tasks);
    for _ in 0..target_tasks {
        let plan = Arc::clone(schema_plan);
        let sample = Arc::clone(&sample);
        let opts = options.clone();
        let next_field = Arc::clone(&next_field);
        handles.push(tokio::spawn(async move {
            let mut worker_results = Vec::new();
            loop {
                let field_idx = next_field.fetch_add(1, Ordering::Relaxed);
                if field_idx >= num_fields {
                    break;
                }
                let field_plan = &plan.top_level_fields[field_idx];
                let field_leaves = &plan.leaves[field_plan.leaf_start..field_plan.leaf_end];
                let field_result =
                    select_field_recipes(field_plan, field_leaves, &sample, &opts, params)?;
                worker_results.push((field_idx, field_result));
            }
            Result::Ok(worker_results)
        }));
    }

    let mut ordered: Vec<Option<(Vec<ColumnRecipe>, Vec<ColumnCardinality>)>> =
        (0..num_fields).map(|_| None).collect();
    for handle in handles {
        let worker_results = handle.await.map_err(SteelmanError::TaskJoin)??;
        for (field_idx, field_result) in worker_results {
            ordered[field_idx] = Some(field_result);
        }
    }

    let mut all_recipes = Vec::with_capacity(num_leaves);
    let mut all_cardinalities = Vec::with_capacity(num_leaves);
    for (field_recipes, field_cardinalities) in ordered.into_iter().flatten() {
        all_recipes.extend(field_recipes);
        all_cardinalities.extend(field_cardinalities);
    }
    Ok((all_recipes, all_cardinalities))
}

fn build_profile_params(options: &SteelmanOptions, num_leaves: usize) -> Result<ProfileParams> {
    let wide = num_leaves > WIDE_TABLE_LEAF_THRESHOLD;
    let final_compression = options.active_zstd_compression()?;
    match options.profile {
        CompressionProfile::Fast => {
            let (sample_rows, trial_level) = if num_leaves <= FAST_NARROW_LEAF_THRESHOLD {
                (FAST_NARROW_SAMPLE_ROWS, options.fast_zstd_level.min(3))
            } else if wide {
                (FAST_WIDE_SAMPLE_ROWS, options.fast_zstd_level.min(1))
            } else {
                (FAST_MEDIUM_SAMPLE_ROWS, options.fast_zstd_level.min(1))
            };
            let trial_compression = Compression::ZSTD(ZstdLevel::try_new(trial_level)?);
            Ok(ProfileParams {
                sample_rows,
                trial_compression,
                final_compression,
                page_row_limit: FAST_DATA_PAGE_ROW_COUNT_LIMIT,
                page_size_limit: FAST_DATA_PAGE_SIZE_LIMIT,
                uncompressed_ratio_threshold: 0.995,
                profile: CompressionProfile::Fast,
            })
        }
        CompressionProfile::Compact => {
            let trial_level = options.compact_zstd_level.min(3);
            let trial_compression = Compression::ZSTD(ZstdLevel::try_new(trial_level)?);
            Ok(ProfileParams {
                sample_rows: if wide {
                    COMPACT_WIDE_SAMPLE_ROWS
                } else {
                    COMPACT_SAMPLE_ROWS
                },
                trial_compression,
                final_compression,
                page_row_limit: COMPACT_DATA_PAGE_ROW_COUNT_LIMIT,
                page_size_limit: COMPACT_DATA_PAGE_SIZE_LIMIT,
                uncompressed_ratio_threshold: 0.99,
                profile: CompressionProfile::Compact,
            })
        }
    }
}

fn select_field_recipes(
    field_plan: &TopLevelFieldPlan,
    field_leaves: &[LeafColumnMeta],
    sample: &RowGroupSample,
    options: &SteelmanOptions,
    params: ProfileParams,
) -> Result<(Vec<ColumnRecipe>, Vec<ColumnCardinality>)> {
    if field_leaves.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let top_level_name = field_plan.field.name();
    if sample.sampled_rows == 0 {
        let recipes = field_leaves
            .iter()
            .map(|meta| default_recipe(meta, params))
            .collect();
        let cardinalities = field_leaves
            .iter()
            .map(|meta| ColumnCardinality {
                column_path: meta.column_path.clone(),
                top_level_name: top_level_name.clone(),
                data_type: meta.arrow_type.clone(),
                non_null_count: 0,
                estimated_ndv: 0,
                is_exact: true,
            })
            .collect();
        return Ok((recipes, cardinalities));
    }

    let single_schema = Arc::new(Schema::new(vec![Arc::clone(&field_plan.field)]));
    let mut leaf_samples: Vec<Vec<(arrow_array::ArrayRef, usize)>> =
        vec![Vec::with_capacity(sample.batches.len()); field_leaves.len()];

    for sb in &sample.batches {
        let single_batch = RecordBatch::try_new(
            Arc::clone(&single_schema),
            vec![Arc::clone(sb.batch.column(field_plan.field_index))],
        )?;
        let arrays = extract_leaf_arrays(&single_batch)?;
        for (leaf_offset, arr) in arrays.into_iter().enumerate() {
            if let Some(slot) = leaf_samples.get_mut(leaf_offset) {
                slot.push((arr, sb.stratum));
            }
        }
    }

    let mut profiles = Vec::with_capacity(field_leaves.len());
    let mut fast_path_recipes: Vec<Option<ColumnRecipe>> = vec![None; field_leaves.len()];
    let mut candidate_lists: Vec<Vec<TrialCandidate>> = vec![Vec::new(); field_leaves.len()];
    let mut needs_any_trial = false;

    for (offset, meta) in field_leaves.iter().enumerate() {
        let profile = profile_leaf_column(
            meta,
            &leaf_samples[offset],
            sample.total_rows,
            sample.sampled_rows,
            sample.num_strata,
        )?;
        if let Some(shortcut) = try_shortcut_recipe(meta, &profile, options, params) {
            fast_path_recipes[offset] = Some(shortcut);
        } else {
            let candidates = build_candidates(meta, &profile, options, params);
            if candidates.len() == 1 {
                fast_path_recipes[offset] = Some(recipe_from_single_candidate(
                    meta,
                    &profile,
                    candidates[0],
                    options,
                    params,
                ));
            } else {
                needs_any_trial = true;
                candidate_lists[offset] = candidates;
            }
        }
        profiles.push(profile);
    }

    let is_exact_sample = sample.sampled_rows == sample.total_rows;
    let cardinalities: Vec<ColumnCardinality> = field_leaves
        .iter()
        .zip(profiles.iter())
        .map(|(meta, profile)| ColumnCardinality {
            column_path: meta.column_path.clone(),
            top_level_name: top_level_name.clone(),
            data_type: meta.arrow_type.clone(),
            non_null_count: u64::try_from(profile.estimated_total_non_null).unwrap_or(u64::MAX),
            estimated_ndv: u64::try_from(profile.estimated_ndv).unwrap_or(u64::MAX),
            is_exact: is_exact_sample,
        })
        .collect();

    if !needs_any_trial {
        let recipes = fast_path_recipes
            .into_iter()
            .zip(field_leaves.iter())
            .map(|(maybe, meta)| maybe.unwrap_or_else(|| default_recipe(meta, params)))
            .collect();
        return Ok((recipes, cardinalities));
    }

    let parquet_schema = ArrowSchemaConverter::new().convert(&single_schema)?;
    let root_schema = parquet_schema.root_schema_ptr();

    // Compute ArrowLeafColumns once across all trial rounds for this top-level field.
    let mut precomputed_leaves: Vec<Vec<ArrowLeafColumn>> =
        Vec::with_capacity(sample.batches.len());
    for sb in &sample.batches {
        let leaves = compute_leaves(
            field_plan.field.as_ref(),
            sb.batch.column(field_plan.field_index),
        )?;
        precomputed_leaves.push(leaves);
    }

    let max_rounds = candidate_lists.iter().map(Vec::len).max().unwrap_or(0);
    let mut outcomes: Vec<Vec<TrialOutcome>> = vec![Vec::new(); field_leaves.len()];

    for round in 0..max_rounds {
        let round_candidates: Vec<Option<TrialCandidate>> = candidate_lists
            .iter()
            .map(|list| list.get(round).copied())
            .collect();
        let round_results = run_trial_round(
            &single_schema,
            &root_schema,
            field_leaves,
            &profiles,
            &precomputed_leaves,
            &round_candidates,
            sample,
            options,
            params,
        )?;
        for (offset, outcome) in round_results.into_iter().enumerate() {
            if let Some(outcome) = outcome {
                outcomes[offset].push(outcome);
            }
        }
    }

    let mut recipes = Vec::with_capacity(field_leaves.len());
    for (offset, meta) in field_leaves.iter().enumerate() {
        if let Some(shortcut) = fast_path_recipes[offset].take() {
            recipes.push(shortcut);
        } else {
            recipes.push(finalize_recipe(
                meta,
                &profiles[offset],
                &outcomes[offset],
                options,
                params,
            ));
        }
    }
    Ok((recipes, cardinalities))
}

/// Fast-path decisions that need zero sample encoding trials.
fn try_shortcut_recipe(
    meta: &LeafColumnMeta,
    profile: &ColumnProfile,
    options: &SteelmanOptions,
    params: ProfileParams,
) -> Option<ColumnRecipe> {
    if profile.non_null_sampled == 0 {
        return Some(default_recipe(meta, params));
    }

    // Constant non-boolean columns compress to ~100 bytes with RLE_DICTIONARY.
    if meta.physical_type != PhysicalType::BOOLEAN && profile.estimated_ndv <= 1 {
        return Some(ColumnRecipe {
            column_path: meta.column_path.clone(),
            physical_type: meta.physical_type,
            dictionary_enabled: true,
            dictionary_page_size_limit: adaptive_dictionary_limit(profile, options),
            encoding: Encoding::PLAIN,
            compression: params.final_compression,
            data_page_row_count_limit: params.page_row_limit,
            data_page_size_limit: params.page_size_limit,
            statistics_enabled: EnabledStatistics::Page,
        });
    }

    // In Fast mode, bypass trials on purely random high-entropy integers (e.g. wide synthetic
    // tables of random i64s) where every byte lane is near-uniform entropy and NDV >= 75%.
    if params.profile == CompressionProfile::Fast
        && matches!(
            meta.physical_type,
            PhysicalType::INT32 | PhysicalType::INT64
        )
        && profile.non_null_sampled >= 512
        && profile.estimated_ndv_ratio() >= MAX_DICT_NDV_RATIO
        && profile.monotonic_fraction < FAST_DBP_MIN_MONOTONIC
        && profile.low_entropy_byte_lanes == 0
        && profile.byte_entropy_bits >= 7.80
    {
        let compression = if profile.byte_entropy_bits >= 7.90 {
            Compression::UNCOMPRESSED
        } else {
            params.final_compression
        };
        return Some(ColumnRecipe {
            column_path: meta.column_path.clone(),
            physical_type: meta.physical_type,
            dictionary_enabled: false,
            dictionary_page_size_limit: MIN_DICTIONARY_PAGE_SIZE_LIMIT,
            encoding: Encoding::PLAIN,
            compression,
            data_page_row_count_limit: params.page_row_limit,
            data_page_size_limit: params.page_size_limit,
            statistics_enabled: EnabledStatistics::Page,
        });
    }

    None
}

fn build_candidates(
    meta: &LeafColumnMeta,
    profile: &ColumnProfile,
    options: &SteelmanOptions,
    params: ProfileParams,
) -> Vec<TrialCandidate> {
    let mut candidates = Vec::with_capacity(4);
    let trial_codec = params.trial_compression;

    let dict_feasible = meta.physical_type != PhysicalType::BOOLEAN
        && profile.estimated_total_non_null > 0
        && profile.estimated_ndv_ratio() < MAX_DICT_NDV_RATIO
        && profile.estimated_dict_page_bytes() <= options.max_dictionary_page_size_limit;

    if dict_feasible {
        candidates.push(TrialCandidate {
            dictionary_enabled: true,
            encoding: Encoding::PLAIN,
            compression: trial_codec,
        });
    }

    match meta.physical_type {
        PhysicalType::INT32 | PhysicalType::INT64 => {
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::BYTE_STREAM_SPLIT,
                compression: trial_codec,
            });
            // Phase-1 ablations: DELTA_BINARY_PACKED only beats BSS/PLAIN/DICT when data is
            // highly monotonic with narrow miniblock deltas (otherwise it regresses +21%..+120%).
            let allow_dbp = match params.profile {
                CompressionProfile::Fast => {
                    profile.monotonic_fraction >= FAST_DBP_MIN_MONOTONIC
                        && profile
                            .avg_delta_bits
                            .is_some_and(|bits| bits <= FAST_DBP_MAX_MINIBLOCK_BITS)
                }
                CompressionProfile::Compact => {
                    profile.monotonic_fraction >= 0.90
                        || profile.avg_delta_bits.is_some_and(|bits| bits <= 14.0)
                }
            };
            if allow_dbp {
                candidates.push(TrialCandidate {
                    dictionary_enabled: false,
                    encoding: Encoding::DELTA_BINARY_PACKED,
                    compression: trial_codec,
                });
            }
        }
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            // Test both BYTE_STREAM_SPLIT and PLAIN: BSS wins big on sensor/scientific floats,
            // while PLAIN avoids +35%..+135% blow-ups on repeated/correlated currency floats.
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::BYTE_STREAM_SPLIT,
                compression: trial_codec,
            });
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
        }
        PhysicalType::BYTE_ARRAY => {
            // Phase-1 ablations: DELTA_LENGTH_BYTE_ARRAY beats PLAIN by -6.8% on high-NDV strings;
            // gate DELTA_BYTE_ARRAY behind measurable shared prefixes so it never blows up.
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::DELTA_LENGTH_BYTE_ARRAY,
                compression: trial_codec,
            });
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
            let allow_dba = match params.profile {
                CompressionProfile::Fast => {
                    profile.prefix_savings_ratio >= 0.10 && profile.avg_prefix_saved_bytes >= 1.5
                }
                CompressionProfile::Compact => {
                    profile.prefix_savings_ratio >= 0.05 && profile.avg_prefix_saved_bytes >= 1.0
                }
            };
            if allow_dba {
                candidates.push(TrialCandidate {
                    dictionary_enabled: false,
                    encoding: Encoding::DELTA_BYTE_ARRAY,
                    compression: trial_codec,
                });
            }
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            if profile.fixed_byte_width > 1 && profile.fixed_byte_width <= 32 {
                candidates.push(TrialCandidate {
                    dictionary_enabled: false,
                    encoding: Encoding::BYTE_STREAM_SPLIT,
                    compression: trial_codec,
                });
            }
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
            if profile.prefix_savings_ratio >= 0.15 && profile.avg_prefix_saved_bytes >= 2.0 {
                candidates.push(TrialCandidate {
                    dictionary_enabled: false,
                    encoding: Encoding::DELTA_BYTE_ARRAY,
                    compression: trial_codec,
                });
            }
        }
        PhysicalType::BOOLEAN => {
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
            if params.profile == CompressionProfile::Compact || profile.run_ratio() < 0.35 {
                candidates.push(TrialCandidate {
                    dictionary_enabled: false,
                    encoding: Encoding::RLE,
                    compression: trial_codec,
                });
            }
        }
        PhysicalType::INT96 => {
            candidates.push(TrialCandidate {
                dictionary_enabled: false,
                encoding: Encoding::PLAIN,
                compression: trial_codec,
            });
        }
    }

    candidates
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal trial runner receives precomputed schema and sample slices directly"
)]
fn run_trial_round(
    single_schema: &Arc<Schema>,
    root_schema: &TypePtr,
    field_leaves: &[LeafColumnMeta],
    profiles: &[ColumnProfile],
    precomputed_leaves: &[Vec<ArrowLeafColumn>],
    candidates: &[Option<TrialCandidate>],
    sample: &RowGroupSample,
    options: &SteelmanOptions,
    params: ProfileParams,
) -> Result<Vec<Option<TrialOutcome>>> {
    let mut builder = WriterProperties::builder()
        .set_writer_version(options.writer_version)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_data_page_row_count_limit(params.page_row_limit)
        .set_data_page_size_limit(params.page_size_limit);

    for (leaf_meta, maybe_cand) in field_leaves.iter().zip(candidates) {
        if let Some(cand) = maybe_cand {
            let path = leaf_meta.column_path.clone();
            builder = builder
                .set_column_dictionary_enabled(path.clone(), cand.dictionary_enabled)
                .set_column_dictionary_page_size_limit(
                    path.clone(),
                    options.max_dictionary_page_size_limit,
                )
                .set_column_encoding(path.clone(), cand.encoding)
                .set_column_compression(path, cand.compression);
        }
    }

    let props = Arc::new(builder.build());
    let temp_file = SerializedFileWriter::new(sink(), Arc::clone(root_schema), props)?;
    let factory = ArrowRowGroupWriterFactory::try_new(&temp_file, Arc::clone(single_schema))?;
    let mut writers = factory.create_column_writers(0)?;

    for batch_leaves in precomputed_leaves {
        for (offset, (writer, leaf)) in writers.iter_mut().zip(batch_leaves.iter()).enumerate() {
            if candidates[offset].is_some() {
                writer.write(leaf)?;
            }
        }
    }

    let mut out = vec![None; field_leaves.len()];
    for (offset, writer) in writers.into_iter().enumerate() {
        let Some(cand) = candidates[offset] else {
            continue;
        };
        let chunk = writer.close()?;
        let meta = chunk.close().metadata.clone();
        let compressed = u64::try_from(meta.compressed_size()).unwrap_or(0);
        let uncompressed = u64::try_from(meta.uncompressed_size()).unwrap_or(0);
        let projected_bytes = project_trial_bytes(&meta, &profiles[offset], cand, sample);
        out[offset] = Some(TrialOutcome {
            candidate: cand,
            projected_bytes,
            sample_compressed_bytes: compressed,
            sample_uncompressed_bytes: uncompressed,
        });
    }
    Ok(out)
}

fn project_trial_bytes(
    meta: &ColumnChunkMetaData,
    profile: &ColumnProfile,
    candidate: TrialCandidate,
    sample: &RowGroupSample,
) -> f64 {
    let total_compressed = meta.compressed_size().max(0) as f64;
    let sample_ratio = sample.total_rows as f64 / sample.sampled_rows.max(1) as f64;
    if sample_ratio <= 1.01 {
        return total_compressed;
    }

    if candidate.dictionary_enabled
        && let Some(dict_offset) = meta.dictionary_page_offset()
    {
        let data_offset = meta.data_page_offset();
        let (dict_bytes, data_bytes) = if dict_offset >= data_offset {
            let data = (dict_offset - data_offset).max(0) as f64;
            let dict = (total_compressed - data).max(0.0);
            (dict, data)
        } else {
            let dict = (data_offset - dict_offset).max(0) as f64;
            let data = (total_compressed - dict).max(0.0);
            (dict, data)
        };
        let ndv_growth =
            (profile.estimated_ndv as f64 / profile.distinct_full.max(1) as f64).max(1.0);
        let bw_sample = bits_required(profile.distinct_full.max(2)) as f64;
        let bw_full = bits_required(profile.estimated_ndv.max(2)) as f64;
        // RLE-dominated dictionary indices grow much more slowly with bit width than dense
        // bitpacked indices.
        let bw_scale = if profile.run_ratio() < 0.25 {
            (2.0 + bw_full / 8.0) / (2.0 + bw_sample / 8.0)
        } else {
            bw_full / bw_sample
        };
        let projected_dict = dict_bytes * ndv_growth;
        let projected_data = data_bytes * sample_ratio * bw_scale;
        return projected_dict + projected_data;
    }

    total_compressed * sample_ratio
}

fn finalize_recipe(
    meta: &LeafColumnMeta,
    profile: &ColumnProfile,
    outcomes: &[TrialOutcome],
    options: &SteelmanOptions,
    params: ProfileParams,
) -> ColumnRecipe {
    let Some(best) = outcomes
        .iter()
        .copied()
        .min_by(|lhs, rhs| lhs.projected_bytes.total_cmp(&rhs.projected_bytes))
    else {
        return default_recipe(meta, params);
    };

    // If dictionary won, keep PLAIN as the fallback unless another non-dictionary encoding beat
    // PLAIN by a clear margin (>= 3%), avoiding a noisy trial flip on rare mid-row-group spills.
    let plain_non_dict_bytes = outcomes
        .iter()
        .find(|outcome| {
            !outcome.candidate.dictionary_enabled && outcome.candidate.encoding == Encoding::PLAIN
        })
        .map(|outcome| outcome.projected_bytes);
    let best_non_dict = outcomes
        .iter()
        .filter(|outcome| !outcome.candidate.dictionary_enabled)
        .min_by(|lhs, rhs| lhs.projected_bytes.total_cmp(&rhs.projected_bytes));
    let best_non_dict_encoding = match (best_non_dict, plain_non_dict_bytes) {
        (Some(winner), Some(plain_bytes))
            if winner.candidate.encoding != Encoding::PLAIN
                && winner.projected_bytes < plain_bytes * 0.97 =>
        {
            winner.candidate.encoding
        }
        (Some(winner), None) => winner.candidate.encoding,
        _ => Encoding::PLAIN,
    };

    let encoding = if best.candidate.dictionary_enabled {
        best_non_dict_encoding
    } else {
        best.candidate.encoding
    };

    // Bypass Zstd only on non-dictionary encodings that are already incompressible. Dictionary
    // trials compress tiny sample dictionaries where Zstd frame overhead can mask large savings
    // on the full row group's dictionary page (e.g. CMSprovider:NPI).
    let compression = if !best.candidate.dictionary_enabled
        && best.sample_uncompressed_bytes >= 1_024
        && (best.sample_compressed_bytes as f64)
            >= (best.sample_uncompressed_bytes as f64) * params.uncompressed_ratio_threshold
    {
        Compression::UNCOMPRESSED
    } else {
        params.final_compression
    };

    let dictionary_page_size_limit = if best.candidate.dictionary_enabled {
        adaptive_dictionary_limit(profile, options)
    } else {
        MIN_DICTIONARY_PAGE_SIZE_LIMIT
    };

    ColumnRecipe {
        column_path: meta.column_path.clone(),
        physical_type: meta.physical_type,
        dictionary_enabled: best.candidate.dictionary_enabled,
        dictionary_page_size_limit,
        encoding,
        compression,
        data_page_row_count_limit: params.page_row_limit,
        data_page_size_limit: params.page_size_limit,
        statistics_enabled: EnabledStatistics::Page,
    }
}

fn recipe_from_single_candidate(
    meta: &LeafColumnMeta,
    profile: &ColumnProfile,
    candidate: TrialCandidate,
    options: &SteelmanOptions,
    params: ProfileParams,
) -> ColumnRecipe {
    let dictionary_page_size_limit = if candidate.dictionary_enabled {
        adaptive_dictionary_limit(profile, options)
    } else {
        MIN_DICTIONARY_PAGE_SIZE_LIMIT
    };

    ColumnRecipe {
        column_path: meta.column_path.clone(),
        physical_type: meta.physical_type,
        dictionary_enabled: candidate.dictionary_enabled,
        dictionary_page_size_limit,
        encoding: candidate.encoding,
        compression: params.final_compression,
        data_page_row_count_limit: params.page_row_limit,
        data_page_size_limit: params.page_size_limit,
        statistics_enabled: EnabledStatistics::Page,
    }
}

/// Compute a generous dictionary page size limit (8x estimated dictionary bytes with a 2 MiB floor,
/// bounded by `options.max_dictionary_page_size_limit`) so winning dictionary columns avoid
/// mid-row-group spills without costing any extra bytes on small dictionaries.
fn adaptive_dictionary_limit(profile: &ColumnProfile, options: &SteelmanOptions) -> usize {
    let max_limit = options.max_dictionary_page_size_limit;
    let floor = WINNING_DICT_MIN_HEADROOM_LIMIT.min(max_limit);
    profile
        .estimated_dict_page_bytes()
        .saturating_mul(8)
        .clamp(floor, max_limit)
}

fn default_recipe(meta: &LeafColumnMeta, params: ProfileParams) -> ColumnRecipe {
    ColumnRecipe {
        column_path: meta.column_path.clone(),
        physical_type: meta.physical_type,
        dictionary_enabled: false,
        dictionary_page_size_limit: MIN_DICTIONARY_PAGE_SIZE_LIMIT,
        encoding: Encoding::PLAIN,
        compression: params.final_compression,
        data_page_row_count_limit: params.page_row_limit,
        data_page_size_limit: params.page_size_limit,
        statistics_enabled: EnabledStatistics::Page,
    }
}
