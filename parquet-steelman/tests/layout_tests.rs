// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Comprehensive unit and Parquet round-trip tests for clustering (Z-order, Hilbert, lexsort),
//! automatic `SortingColumn` detection, NDV-aware Bloom filters, column swizzling, and truncated
//! min/max statistics.

#[cfg(test)]
#[allow(clippy::unwrap_in_result, clippy::cast_possible_truncation)]
mod tests {
    use std::collections::BTreeMap;
    use std::slice;
    use std::sync::Arc;

    use arrow_array::Array;
    use arrow_array::ArrayRef;
    use arrow_array::BooleanArray;
    use arrow_array::Date32Array;
    use arrow_array::Decimal128Array;
    use arrow_array::DictionaryArray;
    use arrow_array::FixedSizeBinaryArray;
    use arrow_array::FixedSizeListArray;
    use arrow_array::Float32Array;
    use arrow_array::Float64Array;
    use arrow_array::Int32Array;
    use arrow_array::Int64Array;
    use arrow_array::ListArray;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use arrow_array::StringViewArray;
    use arrow_array::StructArray;
    use arrow_array::TimestampNanosecondArray;
    use arrow_array::UInt16Array;
    use arrow_array::builder::Int64Builder;
    use arrow_array::builder::ListBuilder;
    use arrow_array::types::Int32Type;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::Schema;
    use arrow_schema::TimeUnit;
    use bytes::Bytes;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ArrowReaderOptions;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::file::metadata::PageIndexPolicy;
    use parquet::file::metadata::ParquetMetaData;
    use parquet::file::metadata::SortingColumn;
    use parquet::file::page_index::column_index::ColumnIndexMetaData;
    use parquet::file::properties::EnabledStatistics;
    use parquet::file::properties::WriterProperties;
    use parquet::file::statistics::Statistics;
    use parquet_steelman::BloomFilterConfig;
    use parquet_steelman::Result;
    use parquet_steelman::RowOrder;
    use parquet_steelman::SortColumnSpec;
    use parquet_steelman::StatisticsConfig;
    use parquet_steelman::SteelmanOptions;
    use parquet_steelman::SteelmanWriter;
    use parquet_steelman::apply_bloom_filters;
    use parquet_steelman::bits_per_dimension;
    use parquet_steelman::cluster_batches_hilbert;
    use parquet_steelman::cluster_batches_zorder;
    use parquet_steelman::common_sorting_columns;
    use parquet_steelman::detect_sorting_columns;
    use parquet_steelman::estimate_column_cardinalities;
    use parquet_steelman::hilbert_decode_grid;
    use parquet_steelman::hilbert_encode;
    use parquet_steelman::hilbert_encode_grid;
    use parquet_steelman::is_bloom_eligible_type;
    use parquet_steelman::morton_decode_grid;
    use parquet_steelman::morton_encode;
    use parquet_steelman::morton_encode_grid;
    use parquet_steelman::plan_bloom_filters_for_batches;
    use parquet_steelman::remap_sort_specs_for_swizzle;
    use parquet_steelman::sort_batches_lex;
    use parquet_steelman::sort_batches_with_spec;
    use parquet_steelman::sorting_columns_for_specs;
    use parquet_steelman::swizzle_columns;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn write_parquet_with_props(batches: &[RecordBatch], props: WriterProperties) -> Result<Bytes> {
        let schema = batches[0].schema();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))?;
        for batch in batches {
            writer.write(batch)?;
        }
        writer.close()?;
        Ok(Bytes::from(buf))
    }

    fn read_parquet_metadata_with_page_index(bytes: Bytes) -> Result<Arc<ParquetMetaData>> {
        let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(bytes, options)?;
        Ok(Arc::clone(builder.metadata()))
    }

    fn count_pruned_i64_pages_2d(
        meta: &ParquetMetaData,
        x_col: usize,
        y_col: usize,
        x_range: Option<(i64, i64)>,
        y_range: Option<(i64, i64)>,
    ) -> (usize, usize) {
        let mut total_pages = 0usize;
        let mut pruned_pages = 0usize;

        for rg_idx in 0..meta.num_row_groups() {
            let rg_pi = meta.page_index_for_row_group(rg_idx);
            let Some(ColumnIndexMetaData::INT64(x_idx)) = rg_pi.column_index(x_col) else {
                panic!("expected INT64 column index for x");
            };
            let Some(ColumnIndexMetaData::INT64(y_idx)) = rg_pi.column_index(y_col) else {
                panic!("expected INT64 column index for y");
            };
            let num_pages = usize::try_from(x_idx.num_pages().min(y_idx.num_pages())).unwrap();
            for page_idx in 0..num_pages {
                total_pages += 1;
                let x_pruned = x_range.is_some_and(|(lo, hi)| {
                    let min_v = x_idx.min_value(page_idx).copied();
                    let max_v = x_idx.max_value(page_idx).copied();
                    match (min_v, max_v) {
                        (Some(pmin), Some(pmax)) => pmax < lo || pmin > hi,
                        _ => true,
                    }
                });
                let y_pruned = y_range.is_some_and(|(lo, hi)| {
                    let min_v = y_idx.min_value(page_idx).copied();
                    let max_v = y_idx.max_value(page_idx).copied();
                    match (min_v, max_v) {
                        (Some(pmin), Some(pmax)) => pmax < lo || pmin > hi,
                        _ => true,
                    }
                });
                if x_pruned || y_pruned {
                    pruned_pages += 1;
                }
            }
        }
        (pruned_pages, total_pages)
    }

    #[test]
    fn test_hilbert_bijection_and_unit_step_continuity() -> Result<()> {
        // Exhaustively verify bijectivity and exact L1 = 1 step continuity across 2D..=5D grids.
        let grids: &[(usize, u32)] = &[(2, 5), (3, 3), (4, 2), (5, 2)];
        for &(dims, bits) in grids {
            let total = 1usize << (dims * usize::try_from(bits).unwrap());
            let mut seen = vec![false; total];
            let mut prev_point: Option<Vec<u64>> = None;

            for idx in 0..total {
                let point = hilbert_decode_grid(idx as u128, dims, bits)?;
                let reencoded = hilbert_encode_grid(&point, bits)?;
                assert_eq!(
                    reencoded, idx as u128,
                    "round-trip failed for dims={dims}, bits={bits}, idx={idx}, point={point:?}"
                );
                let slot = usize::try_from(reencoded).unwrap();
                assert!(!seen[slot], "duplicate Hilbert index {slot}");
                seen[slot] = true;

                if let Some(prev) = &prev_point {
                    let l1: u64 = prev
                        .iter()
                        .zip(point.iter())
                        .map(|(&lhs, &rhs)| lhs.abs_diff(rhs))
                        .sum();
                    assert_eq!(
                        l1, 1,
                        "Hilbert curve violated L1=1 continuity at dims={dims}, bits={bits}, idx={idx}: {prev:?} -> {point:?}"
                    );
                }
                prev_point = Some(point);
            }
            assert!(seen.into_iter().all(|flag| flag));
        }

        // Verify full u128 bit-width round-trip for every dimension 1..=8.
        let mut rng = StdRng::seed_from_u64(42);
        for dims in 1..=8 {
            let bits = bits_per_dimension(dims);
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };

            let zeros = vec![0u64; dims];
            let maxes = vec![mask; dims];
            for corner in [zeros, maxes] {
                let code = hilbert_encode_grid(&corner, bits)?;
                assert_eq!(hilbert_decode_grid(code, dims, bits)?, corner);
            }

            for _ in 0..64 {
                let point: Vec<u64> = (0..dims).map(|_| rng.random::<u64>() & mask).collect();
                let code = hilbert_encode_grid(&point, bits)?;
                let decoded = hilbert_decode_grid(code, dims, bits)?;
                assert_eq!(
                    decoded, point,
                    "full-width Hilbert round-trip failed for dims={dims}"
                );
            }
        }

        assert!(hilbert_encode(&[]).is_err());
        assert!(hilbert_encode(&[0u64; 9]).is_err());
        assert!(hilbert_encode_grid(&[16, 0], 4).is_err());
        Ok(())
    }

    #[test]
    fn test_morton_roundtrip_and_2d_swar_consistency() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(7);
        for dims in 1..=8 {
            let bits = bits_per_dimension(dims);
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            for _ in 0..64 {
                let point: Vec<u64> = (0..dims).map(|_| rng.random::<u64>() & mask).collect();
                let code = morton_encode_grid(&point, bits)?;
                let decoded = morton_decode_grid(code, dims, bits)?;
                assert_eq!(decoded, point, "Morton round-trip failed for dims={dims}");
            }
        }

        // Verify 2D SWAR path matches bit-by-bit interleaving across extreme 64-bit patterns.
        let pairs = [
            (0u64, 0u64),
            (u64::MAX, 0u64),
            (0u64, u64::MAX),
            (u64::MAX, u64::MAX),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
            (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        ];
        for (x_coord, y_coord) in pairs {
            let encoded = morton_encode(&[x_coord, y_coord])?;
            let mut expected = 0u128;
            for bit in (0..64).rev() {
                expected = (expected << 1) | u128::from((x_coord >> bit) & 1);
                expected = (expected << 1) | u128::from((y_coord >> bit) & 1);
            }
            assert_eq!(encoded, expected);
        }

        assert!(morton_encode(&[]).is_err());
        assert!(morton_encode(&[0u64; 9]).is_err());
        Ok(())
    }

    #[test]
    #[allow(clippy::cognitive_complexity)]
    fn test_zorder_and_hilbert_2d_3d_zone_map_pruning() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(1337);
        let num_rows = 24_000usize;
        let x_vals: Vec<i64> = (0..num_rows)
            .map(|_| rng.random_range(0..100_000))
            .collect();
        let y_vals: Vec<i64> = (0..num_rows)
            .map(|_| rng.random_range(0..100_000))
            .collect();
        let z_vals: Vec<String> = (0..num_rows)
            .map(|_| {
                format!(
                    "https://api.example.com/v1/tenant/{:06}",
                    rng.random_range(0..50_000)
                )
            })
            .collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, false),
            Field::new("url", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(x_vals)),
                Arc::new(Int64Array::from(y_vals)),
                Arc::new(StringArray::from(z_vals)),
            ],
        )?;

        let single_sorted =
            sort_batches_lex(slice::from_ref(&batch), &[SortColumnSpec::ascending("x")])?;
        let zorder_2d =
            cluster_batches_zorder(slice::from_ref(&batch), &["x".to_string(), "y".to_string()])?;
        let hilbert_2d =
            cluster_batches_hilbert(slice::from_ref(&batch), &["x".to_string(), "y".to_string()])?;

        let extract_pairs = |batches: &[RecordBatch]| -> Vec<(i64, i64)> {
            let mut pairs = Vec::with_capacity(num_rows);
            for item in batches {
                let xs = item
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let ys = item
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for row in 0..item.num_rows() {
                    pairs.push((xs.value(row), ys.value(row)));
                }
            }
            pairs.sort_unstable();
            pairs
        };
        let expected_pairs = extract_pairs(slice::from_ref(&batch));
        assert_eq!(extract_pairs(&single_sorted), expected_pairs);
        assert_eq!(extract_pairs(&zorder_2d), expected_pairs);
        assert_eq!(extract_pairs(&hilbert_2d), expected_pairs);

        let make_props = || {
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_row_count_limit(500)
                .set_write_batch_size(500)
                .build()
        };
        let meta_unsorted = read_parquet_metadata_with_page_index(write_parquet_with_props(
            slice::from_ref(&batch),
            make_props(),
        )?)?;
        let meta_x_sort = read_parquet_metadata_with_page_index(write_parquet_with_props(
            &single_sorted,
            make_props(),
        )?)?;
        let meta_zorder = read_parquet_metadata_with_page_index(write_parquet_with_props(
            &zorder_2d,
            make_props(),
        )?)?;
        let meta_hilbert = read_parquet_metadata_with_page_index(write_parquet_with_props(
            &hilbert_2d,
            make_props(),
        )?)?;

        let box_queries = [
            ((10_000, 20_000), (10_000, 20_000)),
            ((40_000, 50_000), (70_000, 80_000)),
            ((80_000, 90_000), (20_000, 30_000)),
            ((25_000, 35_000), (55_000, 65_000)),
        ];

        let mut unsorted_y_pruned = 0usize;
        let mut xsort_y_pruned = 0usize;
        let mut zorder_y_pruned = 0usize;
        let mut hilbert_y_pruned = 0usize;
        let mut total_y_pages = 0usize;

        let mut unsorted_2d_pruned = 0usize;
        let mut zorder_2d_pruned = 0usize;
        let mut hilbert_2d_pruned = 0usize;
        let mut total_2d_pages = 0usize;

        for &(xr, yr) in &box_queries {
            let (pu, tu) = count_pruned_i64_pages_2d(&meta_unsorted, 0, 1, None, Some(yr));
            let (px, _) = count_pruned_i64_pages_2d(&meta_x_sort, 0, 1, None, Some(yr));
            let (pz, _) = count_pruned_i64_pages_2d(&meta_zorder, 0, 1, None, Some(yr));
            let (ph, _) = count_pruned_i64_pages_2d(&meta_hilbert, 0, 1, None, Some(yr));
            unsorted_y_pruned += pu;
            xsort_y_pruned += px;
            zorder_y_pruned += pz;
            hilbert_y_pruned += ph;
            total_y_pages += tu;

            let (p2u, t2u) = count_pruned_i64_pages_2d(&meta_unsorted, 0, 1, Some(xr), Some(yr));
            let (p2z, _) = count_pruned_i64_pages_2d(&meta_zorder, 0, 1, Some(xr), Some(yr));
            let (p2h, _) = count_pruned_i64_pages_2d(&meta_hilbert, 0, 1, Some(xr), Some(yr));
            unsorted_2d_pruned += p2u;
            zorder_2d_pruned += p2z;
            hilbert_2d_pruned += p2h;
            total_2d_pages += t2u;
        }

        let rate = |pruned: usize, total: usize| (pruned as f64) / (total as f64);
        assert!(rate(unsorted_y_pruned, total_y_pages) < 0.05);
        assert!(rate(xsort_y_pruned, total_y_pages) < 0.05);
        assert!(
            rate(zorder_y_pruned, total_y_pages) > 0.55,
            "Z-order y-pruning {:.2}%",
            rate(zorder_y_pruned, total_y_pages) * 100.0
        );
        assert!(
            rate(hilbert_y_pruned, total_y_pages) > 0.65,
            "Hilbert y-pruning {:.2}%",
            rate(hilbert_y_pruned, total_y_pages) * 100.0
        );
        assert!(
            hilbert_y_pruned >= zorder_y_pruned,
            "Hilbert ({hilbert_y_pruned}) should prune at least as many pages as Z-order ({zorder_y_pruned}) on y-strip predicates"
        );
        assert!(rate(unsorted_2d_pruned, total_2d_pages) < 0.05);
        assert!(
            rate(zorder_2d_pruned, total_2d_pages) > 0.85,
            "Z-order 2D pruning {:.2}%",
            rate(zorder_2d_pruned, total_2d_pages) * 100.0
        );
        assert!(
            rate(hilbert_2d_pruned, total_2d_pages) > 0.85,
            "Hilbert 2D pruning {:.2}%",
            rate(hilbert_2d_pruned, total_2d_pages) * 100.0
        );

        // Verify row-group-level min/max pruning too when split into 24 row groups of 1,000 rows.
        let rg_props = || {
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_max_row_group_row_count(Some(1_000))
                .build()
        };
        let meta_rg_unsorted = read_parquet_metadata_with_page_index(write_parquet_with_props(
            slice::from_ref(&batch),
            rg_props(),
        )?)?;
        let meta_rg_hilbert = read_parquet_metadata_with_page_index(write_parquet_with_props(
            &hilbert_2d,
            rg_props(),
        )?)?;
        let count_rg_pruned = |meta: &ParquetMetaData, xr: (i64, i64), yr: (i64, i64)| -> usize {
            (0..meta.num_row_groups())
                .filter(|&rg| {
                    let rg_meta = meta.row_group(rg);
                    let px = match rg_meta.column(0).statistics() {
                        Some(Statistics::Int64(st)) => {
                            st.max_opt().is_none_or(|&v| v < xr.0)
                                || st.min_opt().is_none_or(|&v| v > xr.1)
                        }
                        _ => false,
                    };
                    let py = match rg_meta.column(1).statistics() {
                        Some(Statistics::Int64(st)) => {
                            st.max_opt().is_none_or(|&v| v < yr.0)
                                || st.min_opt().is_none_or(|&v| v > yr.1)
                        }
                        _ => false,
                    };
                    px || py
                })
                .count()
        };
        let rg_unsorted_pruned: usize = box_queries
            .iter()
            .map(|&(xr, yr)| count_rg_pruned(&meta_rg_unsorted, xr, yr))
            .sum();
        let rg_hilbert_pruned: usize = box_queries
            .iter()
            .map(|&(xr, yr)| count_rg_pruned(&meta_rg_hilbert, xr, yr))
            .sum();
        let total_rgs = meta_rg_hilbert.num_row_groups() * box_queries.len();
        assert_eq!(rg_unsorted_pruned, 0);
        assert!(
            rate(rg_hilbert_pruned, total_rgs) > 0.75,
            "2D Hilbert row-group pruning {:.2}%",
            rate(rg_hilbert_pruned, total_rgs) * 100.0
        );

        // 3D clustering mixing Int64 + Int64 + long shared-prefix Utf8 strings.
        let cols_3d = vec!["x".to_string(), "y".to_string(), "url".to_string()];
        let hilbert_3d = cluster_batches_hilbert(&[batch], &cols_3d)?;
        let meta_h3 = read_parquet_metadata_with_page_index(write_parquet_with_props(
            &hilbert_3d,
            make_props(),
        )?)?;
        let rg_pi = meta_h3.page_index_for_row_group(0);
        let Some(ColumnIndexMetaData::INT64(x_idx)) = rg_pi.column_index(0) else {
            panic!("expected INT64 index");
        };
        let Some(ColumnIndexMetaData::INT64(y_idx)) = rg_pi.column_index(1) else {
            panic!("expected INT64 index");
        };
        let Some(ColumnIndexMetaData::BYTE_ARRAY(url_idx)) = rg_pi.column_index(2) else {
            panic!("expected BYTE_ARRAY index");
        };
        let url_lo = b"https://api.example.com/v1/tenant/010000".as_slice();
        let url_hi = b"https://api.example.com/v1/tenant/020000".as_slice();
        let n_pages = usize::try_from(
            x_idx
                .num_pages()
                .min(y_idx.num_pages())
                .min(url_idx.num_pages()),
        )
        .unwrap();
        let mut pruned_3d = 0usize;
        for page in 0..n_pages {
            let px = x_idx.max_value(page).is_none_or(|&v| v < 20_000)
                || x_idx.min_value(page).is_none_or(|&v| v > 40_000);
            let py = y_idx.max_value(page).is_none_or(|&v| v < 20_000)
                || y_idx.min_value(page).is_none_or(|&v| v > 40_000);
            let pu = url_idx.max_value(page).is_none_or(|v| v < url_lo)
                || url_idx.min_value(page).is_none_or(|v| v > url_hi);
            if px || py || pu {
                pruned_3d += 1;
            }
        }
        assert!(
            rate(pruned_3d, n_pages) > 0.80,
            "3D Hilbert pruning {:.2}%",
            rate(pruned_3d, n_pages) * 100.0
        );

        Ok(())
    }

    #[test]
    fn test_clustering_diverse_types_outliers_nans_and_nulls() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(99);
        let num_rows = 2_000usize;

        let mut outlier_vals: Vec<Option<i64>> = (0..num_rows)
            .map(|row| {
                if row % 100 == 0 {
                    None
                } else {
                    Some(rng.random_range(-500..500))
                }
            })
            .collect();
        outlier_vals[1] = Some(i64::MAX);
        outlier_vals[2] = Some(i64::MIN);

        let mut float_vals: Vec<Option<f64>> = (0..num_rows)
            .map(|row| match row {
                0 => Some(f64::NEG_INFINITY),
                1 => Some(-0.0),
                2 => Some(0.0),
                3 => Some(f64::INFINITY),
                4 => Some(f64::NAN),
                5 => None,
                _ => Some(rng.random_range(-1000.0..1000.0)),
            })
            .collect();
        float_vals[6] = Some(-42.5);

        let dates: Vec<Option<i32>> = (0..num_rows)
            .map(|row| Some(19_000 + ((row % 365) as i32)))
            .collect();
        let ts: Vec<Option<i64>> = (0..num_rows)
            .map(|_| Some(1_700_000_000_000_000_000 + rng.random_range(0..86_400_000_000_000)))
            .collect();
        let decs: Vec<Option<i128>> = (0..num_rows)
            .map(|_| Some(rng.random_range(-100_000i128..100_000i128)))
            .collect();
        let str_views: Vec<Option<String>> = (0..num_rows)
            .map(|row| (row % 50 != 0).then(|| format!("k_{:04}", rng.random_range(0..500))))
            .collect();
        let fixed_bin: Vec<Option<[u8; 4]>> = (0..num_rows)
            .map(|_| Some(rng.random::<u32>().to_be_bytes()))
            .collect();
        let dict_vals: Vec<Option<&str>> = (0..num_rows)
            .map(|row| match row % 5 {
                0 => None,
                1 => Some("alpha"),
                2 => Some("beta"),
                3 => Some("gamma"),
                _ => Some("delta"),
            })
            .collect();
        let dict_array: DictionaryArray<Int32Type> = dict_vals.into_iter().collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("int_outlier", DataType::Int64, true),
            Field::new("flt", DataType::Float64, true),
            Field::new("dt", DataType::Date32, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
            Field::new("dec", DataType::Decimal128(18, 2), true),
            Field::new("sview", DataType::Utf8View, true),
            Field::new("fbin", DataType::FixedSizeBinary(4), true),
            Field::new(
                "dict_col",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(outlier_vals)),
                Arc::new(Float64Array::from(float_vals)),
                Arc::new(Date32Array::from(dates)),
                Arc::new(TimestampNanosecondArray::from(ts)),
                Arc::new(Decimal128Array::from(decs).with_precision_and_scale(18, 2)?),
                Arc::new(StringViewArray::from(str_views)),
                Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    fixed_bin
                        .iter()
                        .map(|opt| opt.as_ref().map(<[u8; 4]>::as_slice)),
                    4,
                )?),
                Arc::new(dict_array),
            ],
        )?;

        let all_cols: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        let z_out = cluster_batches_zorder(slice::from_ref(&batch), &all_cols)?;
        let h_out = cluster_batches_hilbert(slice::from_ref(&batch), &all_cols)?;
        assert_eq!(z_out[0].num_rows(), num_rows);
        assert_eq!(h_out[0].num_rows(), num_rows);

        let h_2d =
            cluster_batches_hilbert(&[batch], &["int_outlier".to_string(), "flt".to_string()])?;
        let ints = h_2d[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mut min_head = i64::MAX;
        let mut max_head = i64::MIN;
        for row in 0..200 {
            if !ints.is_null(row) && ints.value(row) != i64::MIN && ints.value(row) != i64::MAX {
                min_head = min_head.min(ints.value(row));
                max_head = max_head.max(ints.value(row));
            }
        }
        assert!(
            (max_head - min_head) < 600,
            "outlier-resilient quantile Hilbert should localize head window, got [{min_head}, {max_head}]"
        );

        Ok(())
    }

    #[test]
    fn test_lexsort_and_sorting_column_metadata_with_nested_prefix() -> Result<()> {
        let nested_fields = Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::UInt16, false),
        ]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("meta", DataType::Struct(nested_fields.clone()), false),
            Field::new("ts", DataType::Int64, true),
            Field::new("id", DataType::Int32, true),
        ]));

        let struct_arr = StructArray::try_new(
            nested_fields,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
                Arc::new(UInt16Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
            ],
            None,
        )?;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(struct_arr),
                Arc::new(Int64Array::from(vec![
                    Some(200),
                    None,
                    Some(100),
                    Some(100),
                    Some(200),
                ])),
                Arc::new(Int32Array::from(vec![
                    Some(5),
                    Some(1),
                    Some(30),
                    Some(10),
                    Some(99),
                ])),
            ],
        )?;

        let specs = vec![
            SortColumnSpec::ascending("ts").with_nulls_first(true),
            SortColumnSpec::descending("id").with_nulls_first(false),
        ];
        let sorted = sort_batches_lex(&[batch], &specs)?;
        let ts = sorted[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let ids = sorted[0]
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();

        assert!(ts.is_null(0));
        assert_eq!(ts.value(1), 100);
        assert_eq!(ids.value(1), 30);
        assert_eq!(ts.value(2), 100);
        assert_eq!(ids.value(2), 10);
        assert_eq!(ts.value(3), 200);
        assert_eq!(ids.value(3), 99);
        assert_eq!(ts.value(4), 200);
        assert_eq!(ids.value(4), 5);

        let expected_sorting = vec![
            SortingColumn {
                column_idx: 2,
                descending: false,
                nulls_first: true,
            },
            SortingColumn {
                column_idx: 3,
                descending: true,
                nulls_first: false,
            },
        ];
        assert_eq!(
            sorting_columns_for_specs(&schema, &specs)?,
            Some(expected_sorting.clone())
        );
        assert_eq!(
            detect_sorting_columns(&sorted),
            Some(expected_sorting.clone())
        );

        let props = WriterProperties::builder()
            .set_sorting_columns(Some(expected_sorting.clone()))
            .build();
        let parquet_bytes = write_parquet_with_props(&sorted, props)?;
        let meta = read_parquet_metadata_with_page_index(parquet_bytes)?;
        assert_eq!(meta.row_group(0).sorting_columns(), Some(&expected_sorting));

        Ok(())
    }

    #[test]
    fn test_detect_sorting_columns_edge_cases() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("const_col", DataType::Utf8, false),
            Field::new("unsorted", DataType::Int32, false),
            Field::new("day", DataType::Int32, true),
            Field::new("rank", DataType::Int64, true),
        ]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["US", "US", "US", "US"])),
                Arc::new(Int32Array::from(vec![9, 1, 5, 2])),
                Arc::new(Int32Array::from(vec![Some(1), Some(1), Some(1), Some(2)])),
                Arc::new(Int64Array::from(vec![
                    Some(50),
                    Some(30),
                    Some(10),
                    Some(100),
                ])),
            ],
        )?;
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["US", "US"])),
                Arc::new(Int32Array::from(vec![8, 3])),
                Arc::new(Int32Array::from(vec![Some(2), None])),
                Arc::new(Int64Array::from(vec![Some(20), Some(7)])),
            ],
        )?;

        let detected = detect_sorting_columns(&[b1, b2]);
        assert_eq!(
            detected,
            Some(vec![
                SortingColumn {
                    column_idx: 2,
                    descending: false,
                    nulls_first: false,
                },
                SortingColumn {
                    column_idx: 3,
                    descending: true,
                    nulls_first: false,
                },
            ])
        );

        let bad_null_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let interleaved = RecordBatch::try_new(
            Arc::clone(&bad_null_schema),
            vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(2)]))],
        )?;
        assert_eq!(detect_sorting_columns(&[interleaved]), None);

        let wrapped_nulls = RecordBatch::try_new(
            bad_null_schema,
            vec![Arc::new(Int32Array::from(vec![None, Some(1), None]))],
        )?;
        assert_eq!(detect_sorting_columns(&[wrapped_nulls]), None);

        let nan_schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float32, false)]));
        let nan_batch = RecordBatch::try_new(
            nan_schema,
            vec![Arc::new(Float32Array::from(vec![1.0, 2.0, f32::NAN]))],
        )?;
        assert_eq!(detect_sorting_columns(&[nan_batch]), None);

        let sc0 = SortingColumn {
            column_idx: 0,
            descending: false,
            nulls_first: false,
        };
        let sc1 = SortingColumn {
            column_idx: 1,
            descending: true,
            nulls_first: false,
        };
        let sc2 = SortingColumn {
            column_idx: 2,
            descending: false,
            nulls_first: false,
        };
        assert_eq!(
            common_sorting_columns(&[
                Some(vec![sc0.clone(), sc1.clone()]),
                Some(vec![sc0.clone(), sc2])
            ]),
            Some(vec![sc0.clone()])
        );
        assert_eq!(
            common_sorting_columns(&[Some(vec![sc0.clone()]), Some(vec![sc1])]),
            None
        );
        assert_eq!(common_sorting_columns(&[Some(vec![sc0]), None]), None);

        Ok(())
    }

    fn build_bloom_test_batch(num_rows: usize) -> Result<(Arc<Schema>, RecordBatch)> {
        let user_ids: Vec<i64> = (0..num_rows)
            .map(|row| (row % 500) as i64 * 7 + 1000)
            .collect();
        let emails: Vec<String> = (0..num_rows)
            .map(|row| format!("user_{:05}@example.com", row % 2_000))
            .collect();
        let flags: Vec<bool> = (0..num_rows).map(|row| row % 2 == 0).collect();
        let scores: Vec<f64> = (0..num_rows).map(|row| (row % 500) as f64 * 0.25).collect();
        let statuses: Vec<&str> = (0..num_rows)
            .map(|row| match row % 4 {
                0 => "open",
                1 => "pending",
                2 => "closed",
                _ => "cancelled",
            })
            .collect();
        let unique_uuids: Vec<String> = (0..num_rows)
            .map(|row| format!("00000000-0000-0000-0000-{row:012}"))
            .collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("user_id", DataType::Int64, false),
            Field::new("email", DataType::Utf8, false),
            Field::new("flag", DataType::Boolean, false),
            Field::new("score", DataType::Float64, false),
            Field::new("status", DataType::Utf8, false),
            Field::new("unique_uuid", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(user_ids)),
                Arc::new(StringArray::from(emails)),
                Arc::new(BooleanArray::from(flags)),
                Arc::new(Float64Array::from(scores)),
                Arc::new(StringArray::from(statuses)),
                Arc::new(StringArray::from(unique_uuids)),
            ],
        )?;
        Ok((schema, batch))
    }

    #[test]
    fn test_bloom_filter_ndv_sizing_auto_filtering_and_pruning() -> Result<()> {
        let (schema, batch) = build_bloom_test_batch(20_000)?;

        assert!(!is_bloom_eligible_type(&DataType::Boolean));
        assert!(!is_bloom_eligible_type(&DataType::Float64));
        assert!(is_bloom_eligible_type(&DataType::Int64));
        assert!(is_bloom_eligible_type(&DataType::Utf8));

        let auto_cfg = BloomFilterConfig::Auto {
            fpp: 0.01,
            min_ndv: 64,
            max_ndv_ratio: 0.75,
        };
        let specs = plan_bloom_filters_for_batches(&schema, slice::from_ref(&batch), &auto_cfg)?;

        let enabled_names: Vec<String> = specs.iter().map(|s| s.column_path.string()).collect();
        assert_eq!(enabled_names, vec!["user_id", "email"]);
        assert!(specs[0].ndv >= 400 && specs[0].ndv <= 1_500);
        assert!(specs[1].ndv >= 1_500 && specs[1].ndv <= 5_000);

        let props = apply_bloom_filters(WriterProperties::builder(), &specs).build();
        let parquet_bytes = write_parquet_with_props(slice::from_ref(&batch), props)?;

        let reader_builder = ParquetRecordBatchReaderBuilder::try_new(parquet_bytes)?;
        let rg_meta = reader_builder.metadata().row_group(0);

        let uid_bf_len = rg_meta
            .column(0)
            .bloom_filter_length()
            .expect("user_id bloom filter must exist");
        let email_bf_len = rg_meta
            .column(1)
            .bloom_filter_length()
            .expect("email bloom filter must exist");
        assert!(uid_bf_len <= 4_096, "user_id bloom len {uid_bf_len} B");
        assert!(email_bf_len <= 16_384, "email bloom len {email_bf_len} B");
        for skipped_col in 2..6 {
            assert!(rg_meta.column(skipped_col).bloom_filter_length().is_none());
        }

        // Verify zero false negatives and high missing-key pruning via reader SBBF API.
        let uid_sbbf = reader_builder
            .get_row_group_column_bloom_filter(0, 0)?
            .expect("user_id SBBF readable");
        for idx in 0..500i64 {
            assert!(uid_sbbf.check(&(idx * 7 + 1000)));
        }
        let pruned_uids = (0..1_000i64)
            .filter(|&probe| !uid_sbbf.check(&(9_000_000 + probe)))
            .count();
        assert!(pruned_uids >= 960, "pruned_uids={pruned_uids}/1000");

        let email_sbbf = reader_builder
            .get_row_group_column_bloom_filter(0, 1)?
            .expect("email SBBF readable");
        for idx in 0..2_000usize {
            let present = format!("user_{idx:05}@example.com");
            assert!(email_sbbf.check(&present.as_str()));
        }
        let pruned_emails = (0..1_000usize)
            .filter(|&probe| !email_sbbf.check(&format!("missing_{probe:05}@other.org").as_str()))
            .count();
        assert!(pruned_emails >= 960, "pruned_emails={pruned_emails}/1000");

        Ok(())
    }

    #[test]
    fn test_bloom_filter_explicit_columns_and_validation() -> Result<()> {
        let (schema, batch) = build_bloom_test_batch(512)?;
        let explicit_cfg = BloomFilterConfig::columns(["unique_uuid"], 0.02);
        let explicit_specs =
            plan_bloom_filters_for_batches(&schema, slice::from_ref(&batch), &explicit_cfg)?;
        assert_eq!(explicit_specs.len(), 1);
        assert_eq!(explicit_specs[0].column_path.string(), "unique_uuid");
        assert_eq!(explicit_specs[0].ndv, 512);

        // Nested struct dot-separated leaf path targeting ("meta.trace_id").
        let nested_fields = Fields::from(vec![
            Field::new("trace_id", DataType::Utf8, false),
            Field::new("span_ok", DataType::Boolean, false),
        ]);
        let nested_schema = Arc::new(Schema::new(vec![Field::new(
            "meta",
            DataType::Struct(nested_fields.clone()),
            false,
        )]));
        let trace_ids: Vec<String> = (0..256).map(|idx| format!("trace-{idx:04}")).collect();
        let span_oks: Vec<bool> = (0..256).map(|idx| idx % 2 == 0).collect();
        let struct_arr = StructArray::try_new(
            nested_fields,
            vec![
                Arc::new(StringArray::from(trace_ids)) as ArrayRef,
                Arc::new(BooleanArray::from(span_oks)) as ArrayRef,
            ],
            None,
        )?;
        let nested_batch =
            RecordBatch::try_new(Arc::clone(&nested_schema), vec![Arc::new(struct_arr)])?;
        let nested_specs = plan_bloom_filters_for_batches(
            &nested_schema,
            slice::from_ref(&nested_batch),
            &BloomFilterConfig::columns(["meta.trace_id"], 0.01),
        )?;
        assert_eq!(nested_specs.len(), 1);
        assert_eq!(nested_specs[0].column_path.string(), "meta.trace_id");
        assert_eq!(nested_specs[0].ndv, 256);

        let nested_props = apply_bloom_filters(WriterProperties::builder(), &nested_specs).build();
        let nested_bytes = write_parquet_with_props(&[nested_batch], nested_props)?;
        let nested_reader = ParquetRecordBatchReaderBuilder::try_new(nested_bytes)?;
        let trace_sbbf = nested_reader
            .get_row_group_column_bloom_filter(0, 0)?
            .expect("nested meta.trace_id SBBF must exist");
        assert!(trace_sbbf.check(&"trace-0042"));
        assert!(
            nested_reader
                .get_row_group_column_bloom_filter(0, 1)?
                .is_none()
        );

        assert!(
            plan_bloom_filters_for_batches(
                &schema,
                slice::from_ref(&batch),
                &BloomFilterConfig::columns(["nonexistent"], 0.05)
            )
            .is_err()
        );
        assert!(
            BloomFilterConfig::columns(["user_id"], 0.0)
                .validate()
                .is_err()
        );
        assert!(
            BloomFilterConfig::columns(["user_id"], 1.0)
                .validate()
                .is_err()
        );
        assert!(
            BloomFilterConfig::Auto {
                fpp: 0.01,
                min_ndv: 0,
                max_ndv_ratio: 0.5,
            }
            .validate()
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_swizzle_columns_reorders_schema_and_physical_offsets() -> Result<()> {
        let mut metadata = BTreeMap::new();
        metadata.insert("owner".to_string(), "steelman".to_string());
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("payload_a", DataType::Utf8, false),
                Field::new("payload_b", DataType::Int64, false),
                Field::new("tenant_id", DataType::Int32, false),
                Field::new("payload_c", DataType::Float64, false),
                Field::new("event_ts", DataType::Int64, false),
            ],
            metadata,
        ));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["p1", "p2", "p3"])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
                Arc::new(Int32Array::from(vec![7, 8, 9])),
                Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5])),
                Arc::new(Int64Array::from(vec![1000, 2000, 3000])),
            ],
        )?;

        let priority = vec!["event_ts".to_string(), "tenant_id".to_string()];
        let (swizzled_schema, swizzled_batches) =
            swizzle_columns(&schema, slice::from_ref(&batch), &priority)?;

        let names: Vec<&str> = swizzled_schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "event_ts",
                "tenant_id",
                "payload_a",
                "payload_b",
                "payload_c"
            ]
        );
        assert_eq!(
            swizzled_schema.metadata().get("owner").map(String::as_str),
            Some("steelman")
        );
        assert_eq!(
            swizzled_batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values(),
            &[1000, 2000, 3000]
        );
        assert_eq!(
            swizzled_batches[0]
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values(),
            &[7, 8, 9]
        );

        let bytes =
            write_parquet_with_props(&swizzled_batches, WriterProperties::builder().build())?;
        let meta = read_parquet_metadata_with_page_index(bytes)?;
        let rg = meta.row_group(0);
        assert_eq!(rg.column(0).column_descr().name(), "event_ts");
        assert_eq!(rg.column(1).column_descr().name(), "tenant_id");
        assert!(rg.column(0).data_page_offset() < rg.column(2).data_page_offset());
        assert!(rg.column(1).data_page_offset() < rg.column(2).data_page_offset());

        let index_only = SortColumnSpec::ascending("").with_column_index(4);
        let remapped = remap_sort_specs_for_swizzle(&schema, &swizzled_schema, &[index_only])?;
        assert_eq!(remapped[0].column_name, "event_ts");
        assert_eq!(remapped[0].column_index, 0);

        assert!(
            swizzle_columns(&schema, slice::from_ref(&batch), &["missing".to_string()]).is_err()
        );
        assert!(
            swizzle_columns(
                &schema,
                &[batch],
                &["event_ts".to_string(), "event_ts".to_string()]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_truncated_statistics_and_column_index_bounds() -> Result<()> {
        let num_rows = 5_000usize;
        let long_strings: Vec<String> = (0..num_rows)
            .map(|row| {
                let prefix = format!("doc_{row:06}_");
                let pad_len = 512 - prefix.len();
                format!("{prefix}{}", "x".repeat(pad_len))
            })
            .collect();

        let schema = Arc::new(Schema::new(vec![Field::new("doc", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(long_strings.clone()))],
        )?;

        let trunc_cfg = StatisticsConfig::truncated(64)?;
        let untrunc_cfg = StatisticsConfig::untruncated();

        let trunc_props = trunc_cfg
            .apply(
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .set_data_page_row_count_limit(500)
                    .set_write_batch_size(500),
            )
            .build();
        let untrunc_props = untrunc_cfg
            .apply(
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .set_data_page_row_count_limit(500)
                    .set_write_batch_size(500),
            )
            .build();

        let trunc_bytes = write_parquet_with_props(slice::from_ref(&batch), trunc_props)?;
        let untrunc_bytes = write_parquet_with_props(slice::from_ref(&batch), untrunc_props)?;

        assert!(
            trunc_bytes.len() < untrunc_bytes.len(),
            "truncated ({} B) should be smaller than untruncated ({} B)",
            trunc_bytes.len(),
            untrunc_bytes.len()
        );

        let trunc_meta = read_parquet_metadata_with_page_index(trunc_bytes)?;
        let rg_stats = trunc_meta
            .row_group(0)
            .column(0)
            .statistics()
            .expect("chunk statistics present");
        let Statistics::ByteArray(byte_array_stats) = rg_stats else {
            panic!("expected ByteArray statistics");
        };
        let chunk_min = byte_array_stats.min_bytes_opt().expect("min present");
        let chunk_max = byte_array_stats.max_bytes_opt().expect("max present");
        assert!(chunk_min.len() <= 64);
        assert!(chunk_max.len() <= 64);
        assert!(chunk_min <= long_strings[0].as_bytes());
        assert!(long_strings[num_rows - 1].as_bytes() <= chunk_max);

        let rg_pi = trunc_meta.page_index_for_row_group(0);
        let Some(ColumnIndexMetaData::BYTE_ARRAY(doc_idx)) = rg_pi.column_index(0) else {
            panic!("expected BYTE_ARRAY ColumnIndex");
        };
        let offset_idx = rg_pi.offset_index(0).expect("OffsetIndex must be present");
        let page_locs = offset_idx.page_locations();
        let num_pages = usize::try_from(doc_idx.num_pages()).unwrap();
        assert!(num_pages >= 5);

        for page in 0..num_pages {
            let pmin = doc_idx.min_value(page).expect("page min");
            let pmax = doc_idx.max_value(page).expect("page max");
            assert!(pmin.len() <= 64);
            assert!(pmax.len() <= 64);

            let start_row = usize::try_from(page_locs[page].first_row_index).unwrap();
            let end_row = if page + 1 < page_locs.len() {
                usize::try_from(page_locs[page + 1].first_row_index).unwrap()
            } else {
                num_rows
            };
            for value in &long_strings[start_row..end_row] {
                let bytes = value.as_bytes();
                assert!(
                    pmin <= bytes && bytes <= pmax,
                    "truncated page {page} bounds failed containment invariant"
                );
            }
        }

        assert!(StatisticsConfig::truncated(0).is_err());
        assert!(
            StatisticsConfig::default()
                .with_statistics_truncate_length(Some(0))
                .validate()
                .is_err()
        );
        assert!(
            StatisticsConfig::default()
                .with_column_index_truncate_length(Some(0))
                .validate()
                .is_err()
        );
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_steelman_writer_zorder_and_hilbert_end_to_end() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(2026);
        let num_rows = 12_000usize;
        let x_vals: Vec<i64> = (0..num_rows)
            .map(|_| rng.random_range(0..100_000))
            .collect();
        let y_vals: Vec<i64> = (0..num_rows)
            .map(|_| rng.random_range(0..100_000))
            .collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(x_vals)),
                Arc::new(Int64Array::from(y_vals)),
            ],
        )?;

        let write_with_order = |order: RowOrder| {
            let schema = Arc::clone(&schema);
            let batch = batch.clone();
            async move {
                let opts = SteelmanOptions::fast()
                    .with_max_row_group_row_count(1_000)
                    .with_row_order(order);
                let writer = SteelmanWriter::new(opts)?;
                let mut buf = Vec::new();
                let report = writer.write_to_vec(schema, vec![batch], &mut buf).await?;
                assert_eq!(report.bytes_written, buf.len());
                assert_eq!(report.row_groups.len(), 12);
                Result::Ok(Bytes::from(buf))
            }
        };

        let bytes_unsorted = write_with_order(RowOrder::Preserve).await?;
        let bytes_zorder =
            write_with_order(RowOrder::ZOrder(vec!["x".to_string(), "y".to_string()])).await?;
        let bytes_hilbert =
            write_with_order(RowOrder::Hilbert(vec!["x".to_string(), "y".to_string()])).await?;

        let count_rg_pruned = |bytes: Bytes| -> Result<usize> {
            let reader_builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
            let meta = Arc::clone(reader_builder.metadata());
            let decoded_rows: usize = reader_builder
                .build()?
                .map(|res| res.map(|rb| rb.num_rows()))
                .collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter()
                .sum();
            assert_eq!(decoded_rows, num_rows);

            let queries = [
                ((10_000, 20_000), (10_000, 20_000)),
                ((50_000, 60_000), (70_000, 80_000)),
                ((80_000, 90_000), (20_000, 30_000)),
            ];
            let mut pruned = 0usize;
            for &(xr, yr) in &queries {
                for rg in 0..meta.num_row_groups() {
                    let rg_meta = meta.row_group(rg);
                    let px = match rg_meta.column(0).statistics() {
                        Some(Statistics::Int64(st)) => {
                            st.max_opt().is_none_or(|&v| v < xr.0)
                                || st.min_opt().is_none_or(|&v| v > xr.1)
                        }
                        _ => false,
                    };
                    let py = match rg_meta.column(1).statistics() {
                        Some(Statistics::Int64(st)) => {
                            st.max_opt().is_none_or(|&v| v < yr.0)
                                || st.min_opt().is_none_or(|&v| v > yr.1)
                        }
                        _ => false,
                    };
                    if px || py {
                        pruned += 1;
                    }
                }
            }
            Ok(pruned)
        };

        let pruned_unsorted = count_rg_pruned(bytes_unsorted)?;
        let pruned_zorder = count_rg_pruned(bytes_zorder)?;
        let pruned_hilbert = count_rg_pruned(bytes_hilbert)?;
        assert_eq!(pruned_unsorted, 0);
        assert!(
            pruned_zorder >= 24,
            "expected >=24/36 RGs pruned by Z-order, got {pruned_zorder}"
        );
        assert!(
            pruned_hilbert >= 24,
            "expected >=24/36 RGs pruned by Hilbert, got {pruned_hilbert}"
        );
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_steelman_writer_sorting_columns_and_swizzle_end_to_end() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("payload", DataType::Utf8, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("id", DataType::Int32, false),
        ]));

        // 1. Preserve mode opportunistically detects already-sorted leading/monotone column ("ts").
        let presorted_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["z", "a", "m", "b", "k"])),
                Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
                Arc::new(Int32Array::from(vec![9, 2, 7, 1, 5])),
            ],
        )?;
        let mut preserve_buf = Vec::new();
        let preserve_report = SteelmanWriter::new(SteelmanOptions::fast())?
            .write_to_vec(
                Arc::clone(&schema),
                vec![presorted_batch],
                &mut preserve_buf,
            )
            .await?;
        let preserve_meta = read_parquet_metadata_with_page_index(Bytes::from(preserve_buf))?;
        let expected_preserve_sc = vec![SortingColumn {
            column_idx: 1,
            descending: false,
            nulls_first: false,
        }];
        assert_eq!(
            preserve_meta.row_group(0).sorting_columns(),
            Some(&expected_preserve_sc)
        );
        assert_eq!(
            preserve_report.row_groups[0].sorting_columns,
            Some(expected_preserve_sc)
        );

        // 2. Explicit RowOrder::Sort combined with priority_columns swizzling ("id" -> 0, "ts" -> 1).
        let unsorted_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["p1", "p2", "p3", "p4", "p5"])),
                Arc::new(Int64Array::from(vec![200, 100, 100, 300, 200])),
                Arc::new(Int32Array::from(vec![5, 30, 10, 1, 99])),
            ],
        )?;
        let sort_opts = SteelmanOptions::fast()
            .with_priority_columns(["id", "ts"])
            .with_row_order(RowOrder::Sort(vec![
                SortColumnSpec::ascending("ts"),
                SortColumnSpec::descending("id"),
            ]));
        let mut sort_buf = Vec::new();
        let sort_report = SteelmanWriter::new(sort_opts)?
            .write_to_vec(Arc::clone(&schema), vec![unsorted_batch], &mut sort_buf)
            .await?;
        let sort_meta = read_parquet_metadata_with_page_index(Bytes::from(sort_buf))?;
        let rg = sort_meta.row_group(0);
        assert_eq!(rg.column(0).column_descr().name(), "id");
        assert_eq!(rg.column(1).column_descr().name(), "ts");
        assert_eq!(rg.column(2).column_descr().name(), "payload");
        let expected_swizzled_sc = vec![
            SortingColumn {
                column_idx: 1,
                descending: false,
                nulls_first: false,
            },
            SortingColumn {
                column_idx: 0,
                descending: true,
                nulls_first: false,
            },
        ];
        assert_eq!(rg.sorting_columns(), Some(&expected_swizzled_sc));
        assert_eq!(
            sort_report.row_groups[0].sorting_columns,
            Some(expected_swizzled_sc)
        );

        // 3. LearnedSort automatically populates SortingColumn metadata for the learned sort key.
        let mut rng = StdRng::seed_from_u64(55);
        let learned_rows = 2_000usize;
        let categories: Vec<&str> = (0..learned_rows)
            .map(|_| match rng.random_range(0..4) {
                0 => "north",
                1 => "south",
                2 => "east",
                _ => "west",
            })
            .collect();
        let payloads: Vec<i64> = (0..learned_rows)
            .map(|_| rng.random_range(0..10_000))
            .collect();
        let learned_schema = Arc::new(Schema::new(vec![
            Field::new("region", DataType::Utf8, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let learned_batch = RecordBatch::try_new(
            Arc::clone(&learned_schema),
            vec![
                Arc::new(StringArray::from(categories)),
                Arc::new(Int64Array::from(payloads)),
            ],
        )?;
        let mut learned_buf = Vec::new();
        let learned_report =
            SteelmanWriter::new(SteelmanOptions::fast().with_row_order(RowOrder::LearnedSort))?
                .write_to_vec(learned_schema, vec![learned_batch], &mut learned_buf)
                .await?;
        let learned_meta = read_parquet_metadata_with_page_index(Bytes::from(learned_buf))?;
        assert!(
            learned_meta.row_group(0).sorting_columns().is_some(),
            "LearnedSort must populate SortingColumn metadata when it sorts"
        );
        assert_eq!(
            learned_meta.row_group(0).sorting_columns().cloned(),
            learned_report.row_groups[0].sorting_columns
        );

        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_steelman_writer_ndv_bloom_filters_end_to_end() -> Result<()> {
        let (schema, batch) = build_bloom_test_batch(20_000)?;

        // Default Fast options must have BloomFilterConfig::Off (zero bloom filters written).
        let mut off_buf = Vec::new();
        let off_report = SteelmanWriter::new(SteelmanOptions::fast())?
            .write_to_vec(Arc::clone(&schema), vec![batch.clone()], &mut off_buf)
            .await?;
        assert!(off_report.row_groups[0].bloom_filters.is_empty());
        let off_reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(off_buf))?;
        for col_idx in 0..schema.fields().len() {
            assert!(
                off_reader
                    .metadata()
                    .row_group(0)
                    .column(col_idx)
                    .bloom_filter_length()
                    .is_none()
            );
        }

        // Auto Bloom filters size from profiled NDV, skip booleans/floats/low-NDV/unique cols.
        let auto_opts = SteelmanOptions::fast().with_bloom_filters(BloomFilterConfig::auto());
        let mut auto_buf = Vec::new();
        let auto_report = SteelmanWriter::new(auto_opts)?
            .write_to_vec(Arc::clone(&schema), vec![batch.clone()], &mut auto_buf)
            .await?;
        let bf_paths: Vec<String> = auto_report.row_groups[0]
            .bloom_filters
            .iter()
            .map(|spec| spec.column_path.string())
            .collect();
        assert_eq!(bf_paths, vec!["user_id", "email"]);

        let auto_reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(auto_buf))?;
        let rg_meta = auto_reader.metadata().row_group(0);
        let uid_len = rg_meta
            .column(0)
            .bloom_filter_length()
            .expect("user_id bloom filter present");
        let email_len = rg_meta
            .column(1)
            .bloom_filter_length()
            .expect("email bloom filter present");
        assert!(uid_len <= 4_096, "compact user_id bloom len={uid_len}");
        assert!(email_len <= 16_384, "compact email bloom len={email_len}");
        for skipped in 2..6 {
            assert!(rg_meta.column(skipped).bloom_filter_length().is_none());
        }

        let uid_sbbf = auto_reader
            .get_row_group_column_bloom_filter(0, 0)?
            .expect("user_id SBBF");
        assert!(uid_sbbf.check(&(42i64 * 7 + 1000)));
        let pruned_missing = (0..500i64)
            .filter(|&probe| !uid_sbbf.check(&(5_000_000 + probe)))
            .count();
        assert!(pruned_missing >= 480, "pruned_missing={pruned_missing}/500");

        // Explicit Columns mode + StatisticsConfig::truncated(32) through SteelmanWriter.
        let explicit_opts = SteelmanOptions::fast()
            .with_bloom_filters(BloomFilterConfig::columns(["unique_uuid"], 0.01))
            .with_statistics_config(StatisticsConfig::truncated(32)?);
        let mut explicit_buf = Vec::new();
        let explicit_report = SteelmanWriter::new(explicit_opts)?
            .write_to_vec(Arc::clone(&schema), vec![batch], &mut explicit_buf)
            .await?;
        assert_eq!(explicit_report.row_groups[0].bloom_filters.len(), 1);
        let explicit_reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(explicit_buf))?;
        let uuid_sbbf = explicit_reader
            .get_row_group_column_bloom_filter(0, 5)?
            .expect("unique_uuid SBBF");
        assert!(uuid_sbbf.check(&"00000000-0000-0000-0000-000000000123"));
        if let Some(Statistics::ByteArray(stats)) = explicit_reader
            .metadata()
            .row_group(0)
            .column(5)
            .statistics()
        {
            assert!(stats.min_bytes_opt().unwrap().len() <= 32);
            assert!(stats.max_bytes_opt().unwrap().len() <= 32);
        }

        Ok(())
    }

    #[test]
    fn test_sort_batches_with_spec_resolves_column_name() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("first", DataType::Int64, false),
            Field::new("second", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(Int64Array::from(vec![300, 100, 400, 200])),
            ],
        )?;

        // SortColumnSpec::ascending("second") leaves column_index == 0; sort_batches_with_spec
        // must resolve by column_name ("second", index 1) rather than sorting by column 0.
        let sorted = sort_batches_with_spec(
            slice::from_ref(&batch),
            &[SortColumnSpec::ascending("second")],
        )?;
        let first_vals = sorted[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values();
        let second_vals = sorted[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values();
        assert_eq!(second_vals, &[100, 200, 300, 400]);
        assert_eq!(first_vals, &[20, 40, 10, 30]);

        assert!(
            sort_batches_with_spec(&[batch], &[SortColumnSpec::ascending("does_not_exist")])
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_detect_sorting_columns_signed_zero_and_wide_table() -> Result<()> {
        let two_col_schema = Arc::new(Schema::new(vec![
            Field::new("flt", DataType::Float64, false),
            Field::new("tie", DataType::Int64, false),
        ]));

        // 1. [-0.0, +0.0] and [+0.0, -0.0] alone must NOT be reported as strictly sorted.
        let neg_pos = RecordBatch::try_new(
            Arc::clone(&two_col_schema),
            vec![
                Arc::new(Float64Array::from(vec![-0.0, 0.0])),
                Arc::new(Int64Array::from(vec![100, 5])),
            ],
        )?;
        assert_eq!(
            detect_sorting_columns(&[neg_pos]),
            Some(vec![SortingColumn {
                column_idx: 1,
                descending: true,
                nulls_first: false,
            }])
        );

        let pos_neg_single = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "flt",
                DataType::Float64,
                false,
            )])),
            vec![Arc::new(Float64Array::from(vec![0.0, -0.0]))],
        )?;
        assert_eq!(detect_sorting_columns(&[pos_neg_single]), None);

        // 2. [-1.0, +0.0, -0.0, 1.0] violates Parquet TypeDefinedOrder (-0.0 < +0.0) -> None.
        let bad_zero_order = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "flt",
                DataType::Float64,
                false,
            )])),
            vec![Arc::new(Float64Array::from(vec![-1.0, 0.0, -0.0, 1.0]))],
        )?;
        assert_eq!(detect_sorting_columns(&[bad_zero_order]), None);

        // 3. [-1.0, -0.0, +0.0, 1.0, 1.0] with tie col [1, 100, 5, 1, 2]:
        //    -0.0 and +0.0 must be treated as a SQL tie, so `tie` sees [100, 5] (desc) in the
        //    zero run and [1, 2] (asc) in the 1.0 run -> `tie` is rejected, emitting ONLY col 0.
        let mixed_tie = RecordBatch::try_new(
            Arc::clone(&two_col_schema),
            vec![
                Arc::new(Float64Array::from(vec![-1.0, -0.0, 0.0, 1.0, 1.0])),
                Arc::new(Int64Array::from(vec![1, 100, 5, 1, 2])),
            ],
        )?;
        assert_eq!(
            detect_sorting_columns(&[mixed_tie]),
            Some(vec![SortingColumn {
                column_idx: 0,
                descending: false,
                nulls_first: false,
            }])
        );

        // 4. Wide 64-column table where column 0 has ties and column 12 is sorted: probing is
        //    capped to leading columns so wide tables never scan all columns.
        let mut fields = Vec::with_capacity(64);
        let mut cols: Vec<ArrayRef> = Vec::with_capacity(64);
        let rows = 512usize;
        for col_idx in 0..64usize {
            fields.push(Field::new(format!("c{col_idx}"), DataType::Int64, false));
            let values: Vec<i64> = if col_idx == 0 {
                (0..rows).map(|row| (row / 8) as i64).collect()
            } else if col_idx == 12 {
                (0..rows).map(|row| row as i64).collect()
            } else {
                (0..rows)
                    .map(|row| ((row * 37 + col_idx * 13) % 97) as i64)
                    .collect()
            };
            cols.push(Arc::new(Int64Array::from(values)));
        }
        let wide_batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?;
        assert_eq!(
            detect_sorting_columns(&[wide_batch]),
            Some(vec![SortingColumn {
                column_idx: 0,
                descending: false,
                nulls_first: false,
            }])
        );

        Ok(())
    }

    #[test]
    fn test_bloom_estimate_cardinalities_sliced_nested_lists() -> Result<()> {
        // Build a 100-row batch with a List<Int64> and FixedSizeList<Int32> where rows 0..10 and
        // 20..100 contain 50 distinct values, while sliced rows 10..20 contain ONLY 3 distinct
        // values (1000, 1001, 1002).
        let mut list_builder = ListBuilder::new(Int64Builder::new());
        let mut fsl_values = Vec::with_capacity(200);
        for row in 0..100usize {
            if (10..20).contains(&row) {
                let val = 1000 + (row % 3) as i64;
                list_builder.values().append_value(val);
                list_builder.values().append_value(val);
                list_builder.append(true);
                fsl_values.push(1000 + (row % 3) as i32);
                fsl_values.push(1000 + (row % 3) as i32);
            } else {
                let val = (row % 50) as i64;
                list_builder.values().append_value(val);
                list_builder.values().append_value(val + 100);
                list_builder.append(true);
                fsl_values.push((row % 50) as i32);
                fsl_values.push((row % 50) as i32 + 100);
            }
        }
        let list_arr: ListArray = list_builder.finish();
        let fsl_field = Arc::new(Field::new("item", DataType::Int32, true));
        let fsl_arr = FixedSizeListArray::try_new(
            Arc::clone(&fsl_field),
            2,
            Arc::new(Int32Array::from(fsl_values)),
            None,
        )?;

        let schema = Arc::new(Schema::new(vec![
            Field::new("items", list_arr.data_type().clone(), true),
            Field::new("pair", DataType::FixedSizeList(fsl_field, 2), true),
        ]));
        let full_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(list_arr), Arc::new(fsl_arr)],
        )?;
        let sliced = full_batch.slice(10, 10);

        let cards = estimate_column_cardinalities(&schema, &[sliced])?;
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].non_null_count, 20);
        assert_eq!(cards[0].estimated_ndv, 3);
        assert!(cards[0].is_exact);
        assert_eq!(cards[1].non_null_count, 20);
        assert_eq!(cards[1].estimated_ndv, 3);
        assert!(cards[1].is_exact);
        Ok(())
    }
}
