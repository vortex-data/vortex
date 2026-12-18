// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Synthetic data for the list benchmark.
//!
//! Every table has the same three scalar columns beside its list column `v`:
//!
//! - `id`: the row number, so the table is sorted by it and zone maps prune on it.
//! - `pos`: `id / n_rows`, so a query selects the same fraction of a table at any scale factor.
//! - `k`: uniform in `0..1000` and independent of the row order, so a filter on it selects
//!   scattered rows that no zone map prunes.
//!
//! Rows are generated in fixed batches, each from its own seed, so a table is the same however
//! many threads write it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use arrow_array::ArrayRef;
use arrow_array::Float32Array;
use arrow_array::Float64Array;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::ListArray;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::UInt64Array;
use arrow_buffer::NullBuffer;
use arrow_buffer::OffsetBuffer;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use parquet::arrow::ArrowWriter;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex::utils::parallelism::get_available_parallelism;

use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::parquet_writer_properties;

/// The distinct values of `k`.
pub const K_CARDINALITY: i64 = 1000;

/// A table of the list benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// `list<i64>` of about 8 small integers: tags.
    Short,
    /// `list<i32>` of exactly 4,096 nullable genotype-like values.
    FixedLong,
    /// `list<f32>` of exactly 768 incompressible floats: embeddings.
    Vectors,
    /// `list<i64>` whose lengths are mostly 0 to 3, with one row in 5,000 holding 10,000 to
    /// 100,000.
    HeavyTail,
    /// `list<struct>` of about 30 frames, each holding a nested `list<struct>`: stack traces.
    Structs,
    /// `list<utf8>` of about 5 words.
    Strings,
    /// `list<i64>` where 60% of rows are null and 30% are empty.
    Sparse,
    /// `list<list<list<i32>>>`.
    Deep,
    /// `list<struct>` whose struct holds a struct, a `list<utf8>` and a `list<struct>` that
    /// itself holds a `list<f32>`: sibling lists and lists under structs under lists.
    Events,
    /// `list<utf8>` of about 8 passages of 100 to 700 bytes: heavy elements.
    Docs,
    /// `list<list<f32>>` of about 6 vectors of exactly 256 floats: multi-vector embeddings,
    /// where one element of the outer list is a kilobyte.
    MultiVec,
}

impl Table {
    /// Every table, in the order their queries are numbered.
    pub const ALL: [Table; 11] = [
        Table::Short,
        Table::FixedLong,
        Table::Vectors,
        Table::HeavyTail,
        Table::Structs,
        Table::Strings,
        Table::Sparse,
        Table::Deep,
        Table::Events,
        Table::Docs,
        Table::MultiVec,
    ];

    /// The table's name in SQL and on disk.
    pub fn name(self) -> &'static str {
        match self {
            Table::Short => "short",
            Table::FixedLong => "fixed_long",
            Table::Vectors => "vectors",
            Table::HeavyTail => "heavy_tail",
            Table::Structs => "structs",
            Table::Strings => "strings",
            Table::Sparse => "sparse",
            Table::Deep => "deep",
            Table::Events => "events",
            Table::Docs => "docs",
            Table::MultiVec => "multi_vec",
        }
    }

    /// Rows at scale factor 1, chosen so each table holds roughly 50 to 100 million leaf values.
    pub fn base_rows(self) -> usize {
        match self {
            Table::Short => 10_000_000,
            Table::FixedLong => 25_000,
            Table::Vectors => 100_000,
            Table::HeavyTail => 5_000_000,
            Table::Structs => 1_000_000,
            Table::Strings => 5_000_000,
            Table::Sparse => 10_000_000,
            Table::Deep => 500_000,
            Table::Events => 300_000,
            Table::Docs => 200_000,
            Table::MultiVec => 50_000,
        }
    }

    /// Rows generated together, bounded so a batch stays in the tens of megabytes.
    fn batch_rows(self) -> usize {
        match self {
            Table::FixedLong => 512,
            Table::Vectors | Table::MultiVec => 2_048,
            Table::Docs => 4_096,
            Table::Structs | Table::Deep | Table::Events => 8_192,
            Table::Short | Table::HeavyTail | Table::Strings | Table::Sparse => 65_536,
        }
    }

    /// Whether the elements of `v` are integers that `list_sum` adds up.
    pub fn summable(self) -> bool {
        matches!(
            self,
            Table::Short | Table::FixedLong | Table::HeavyTail | Table::Sparse
        )
    }

    /// The Arrow type of `v`.
    fn list_type(self) -> DataType {
        match self {
            Table::Short | Table::HeavyTail | Table::Sparse => list_of(DataType::Int64),
            Table::FixedLong => list_of(DataType::Int32),
            Table::Vectors => list_of(DataType::Float32),
            Table::Strings | Table::Docs => list_of(DataType::Utf8),
            Table::MultiVec => list_of(list_of(DataType::Float32)),
            Table::Structs => list_of(DataType::Struct(frame_fields())),
            Table::Deep => list_of(list_of(list_of(DataType::Int32))),
            Table::Events => list_of(DataType::Struct(event_fields())),
        }
    }

    /// The Arrow schema of the table.
    pub fn schema(self) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("pos", DataType::Float64, false),
            Field::new("k", DataType::Int64, false),
            Field::new("v", self.list_type(), true),
        ]))
    }
}

fn item(data_type: DataType) -> Arc<Field> {
    Arc::new(Field::new("item", data_type, true))
}

fn list_of(data_type: DataType) -> DataType {
    DataType::List(item(data_type))
}

fn attr_fields() -> Fields {
    vec![
        Field::new("key", DataType::Utf8, true),
        Field::new("val", DataType::Int64, true),
    ]
    .into()
}

fn frame_fields() -> Fields {
    vec![
        Field::new("addr", DataType::UInt64, true),
        Field::new("kind", DataType::Utf8, true),
        Field::new("name", DataType::Utf8, true),
        Field::new("weight", DataType::Float64, true),
        Field::new("attrs", list_of(DataType::Struct(attr_fields())), true),
    ]
    .into()
}

fn point_fields() -> Fields {
    vec![
        Field::new("x", DataType::Float64, true),
        Field::new("y", DataType::Float64, true),
    ]
    .into()
}

fn child_fields() -> Fields {
    vec![
        Field::new("id", DataType::Int64, true),
        Field::new("scores", list_of(DataType::Float32), true),
    ]
    .into()
}

fn event_fields() -> Fields {
    vec![
        Field::new("ts", DataType::Int64, true),
        Field::new("point", DataType::Struct(point_fields()), true),
        Field::new("tags", list_of(DataType::Utf8), true),
        Field::new("children", list_of(DataType::Struct(child_fields())), true),
    ]
    .into()
}

/// A length from a geometric-like distribution with the given mean, at most `cap`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "saturating cast of a positive value"
)]
fn geometric(rng: &mut StdRng, mean: f64, cap: usize) -> usize {
    let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
    ((-u.ln() * mean) as usize).min(cap)
}

/// A word number below 50,000, skewed towards a small popular set by cubing the draw.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the draw is in 0..1, so the product is in 0..50,000"
)]
fn popular_word(rng: &mut StdRng) -> u32 {
    let draw: f64 = rng.random_range(0.0..1.0);
    (draw * draw * draw * 50_000.0) as u32
}

fn list(lengths: &[usize], values: ArrayRef, nulls: Option<NullBuffer>) -> Result<ListArray> {
    Ok(ListArray::try_new(
        item(values.data_type().clone()),
        OffsetBuffer::from_lengths(lengths.iter().copied()),
        values,
        nulls,
    )?)
}

fn int64_list(rng: &mut StdRng, lengths: &[usize], below: i64) -> Result<ListArray> {
    let total: usize = lengths.iter().sum();
    let values = Int64Array::from_iter_values((0..total).map(|_| rng.random_range(0..below)));
    list(lengths, Arc::new(values), None)
}

fn build_list(table: Table, rng: &mut StdRng, rows: usize) -> Result<ListArray> {
    match table {
        Table::Short => {
            let lengths: Vec<usize> = (0..rows).map(|_| geometric(rng, 8.0, 64)).collect();
            int64_list(rng, &lengths, 10_000)
        }
        Table::HeavyTail => {
            let lengths: Vec<usize> = (0..rows)
                .map(|_| {
                    if rng.random_range(0..5_000) == 0 {
                        rng.random_range(10_000..100_000)
                    } else {
                        geometric(rng, 3.0, 64)
                    }
                })
                .collect();
            int64_list(rng, &lengths, 1_000_000)
        }
        Table::Sparse => {
            let mut valid = Vec::with_capacity(rows);
            let lengths: Vec<usize> = (0..rows)
                .map(|_| {
                    let draw = rng.random_range(0..10);
                    valid.push(draw >= 6);
                    if draw >= 9 {
                        geometric(rng, 20.0, 200)
                    } else {
                        0
                    }
                })
                .collect();
            let total: usize = lengths.iter().sum();
            let values =
                Int64Array::from_iter_values((0..total).map(|_| rng.random_range(0..10_000)));
            list(&lengths, Arc::new(values), Some(NullBuffer::from(valid)))
        }
        Table::FixedLong => {
            let lengths = vec![4_096; rows];
            let values =
                Int32Array::from_iter((0..rows * 4_096).map(|_| match rng.random_range(0..100) {
                    0 => None,
                    1..=4 => Some(2),
                    5..=14 => Some(1),
                    _ => Some(0),
                }));
            list(&lengths, Arc::new(values), None)
        }
        Table::Vectors => {
            let lengths = vec![768; rows];
            let values = Float32Array::from_iter_values(
                (0..rows * 768).map(|_| rng.random_range(-1.0f32..1.0)),
            );
            list(&lengths, Arc::new(values), None)
        }
        Table::Strings => {
            let lengths: Vec<usize> = (0..rows).map(|_| geometric(rng, 5.0, 40)).collect();
            let total: usize = lengths.iter().sum();
            let values = StringArray::from_iter_values(
                (0..total).map(|_| format!("word_{}", popular_word(rng))),
            );
            list(&lengths, Arc::new(values), None)
        }
        Table::Structs => {
            let lengths: Vec<usize> = (0..rows).map(|_| 1 + geometric(rng, 30.0, 200)).collect();
            let frames: usize = lengths.iter().sum();
            let attr_lengths: Vec<usize> = (0..frames).map(|_| geometric(rng, 2.0, 16)).collect();
            let attrs: usize = attr_lengths.iter().sum();
            let attr_values = StructArray::try_new(
                attr_fields(),
                vec![
                    Arc::new(StringArray::from_iter_values(
                        (0..attrs).map(|_| format!("key_{}", rng.random_range(0..20))),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        (0..attrs).map(|_| rng.random_range(0..1_000)),
                    )),
                ],
                None,
            )?;
            const KINDS: [&str; 8] = [
                "regular", "kernel", "inline", "native", "jit", "interp", "vdso", "unknown",
            ];
            let values = StructArray::try_new(
                frame_fields(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(
                        (0..frames).map(|_| rng.random_range(0..u64::MAX)),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        (0..frames).map(|_| KINDS[rng.random_range(0..KINDS.len())]),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        (0..frames).map(|_| format!("func_{}", rng.random_range(0..5_000))),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        (0..frames).map(|_| rng.random_range(0.0..1.0)),
                    )),
                    Arc::new(list(&attr_lengths, Arc::new(attr_values), None)?),
                ],
                None,
            )?;
            list(&lengths, Arc::new(values), None)
        }
        Table::Docs => {
            let lengths: Vec<usize> = (0..rows).map(|_| geometric(rng, 8.0, 64)).collect();
            let total: usize = lengths.iter().sum();
            let values = StringArray::from_iter_values((0..total).map(|_| {
                let bytes = rng.random_range(100..700);
                let mut passage = String::with_capacity(bytes + 16);
                while passage.len() < bytes {
                    passage.push_str("word_");
                    passage.push_str(&popular_word(rng).to_string());
                    passage.push(' ');
                }
                passage
            }));
            list(&lengths, Arc::new(values), None)
        }
        Table::MultiVec => {
            let outer: Vec<usize> = (0..rows).map(|_| geometric(rng, 6.0, 48)).collect();
            let vectors: usize = outer.iter().sum();
            let values = Float32Array::from_iter_values(
                (0..vectors * 256).map(|_| rng.random_range(-1.0f32..1.0)),
            );
            let inner = list(&vec![256; vectors], Arc::new(values), None)?;
            list(&outer, Arc::new(inner), None)
        }
        Table::Deep => {
            let outer: Vec<usize> = (0..rows).map(|_| geometric(rng, 4.0, 16)).collect();
            let mids: usize = outer.iter().sum();
            let mid: Vec<usize> = (0..mids).map(|_| geometric(rng, 5.0, 32)).collect();
            let inners: usize = mid.iter().sum();
            let inner: Vec<usize> = (0..inners).map(|_| geometric(rng, 6.0, 32)).collect();
            let leaves: usize = inner.iter().sum();
            let values =
                Int32Array::from_iter_values((0..leaves).map(|_| rng.random_range(0..100)));
            let inner = list(&inner, Arc::new(values), None)?;
            let mid = list(&mid, Arc::new(inner), None)?;
            list(&outer, Arc::new(mid), None)
        }
        Table::Events => {
            let lengths: Vec<usize> = (0..rows).map(|_| geometric(rng, 10.0, 100)).collect();
            let events: usize = lengths.iter().sum();
            let tag_lengths: Vec<usize> = (0..events).map(|_| geometric(rng, 3.0, 16)).collect();
            let tags: usize = tag_lengths.iter().sum();
            let child_lengths: Vec<usize> = (0..events).map(|_| geometric(rng, 4.0, 32)).collect();
            let children: usize = child_lengths.iter().sum();
            let score_lengths: Vec<usize> =
                (0..children).map(|_| geometric(rng, 4.0, 32)).collect();
            let scores: usize = score_lengths.iter().sum();

            let score_values =
                Float32Array::from_iter_values((0..scores).map(|_| rng.random_range(0.0f32..1.0)));
            let child_values = StructArray::try_new(
                child_fields(),
                vec![
                    Arc::new(Int64Array::from_iter_values(
                        (0..children).map(|_| rng.random_range(0..100_000)),
                    )),
                    Arc::new(list(&score_lengths, Arc::new(score_values), None)?),
                ],
                None,
            )?;
            let tag_values = StringArray::from_iter_values(
                (0..tags).map(|_| format!("tag_{}", rng.random_range(0..200))),
            );
            let points = StructArray::try_new(
                point_fields(),
                vec![
                    Arc::new(Float64Array::from_iter_values(
                        (0..events).map(|_| rng.random_range(-180.0..180.0)),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        (0..events).map(|_| rng.random_range(-90.0..90.0)),
                    )),
                ],
                None,
            )?;
            let mut ts = 0i64;
            let values = StructArray::try_new(
                event_fields(),
                vec![
                    Arc::new(Int64Array::from_iter_values((0..events).map(|_| {
                        ts += rng.random_range(1..1_000);
                        ts
                    }))),
                    Arc::new(points),
                    Arc::new(list(&tag_lengths, Arc::new(tag_values), None)?),
                    Arc::new(list(&child_lengths, Arc::new(child_values), None)?),
                ],
                None,
            )?;
            list(&lengths, Arc::new(values), None)
        }
    }
}

fn build_batch(table: Table, start: usize, rows: usize, n_rows: usize) -> Result<RecordBatch> {
    let mut rng = StdRng::seed_from_u64(0x1157_0000 + start as u64);
    let id = Int64Array::from_iter_values((start..start + rows).map(|row| row as i64));
    let pos =
        Float64Array::from_iter_values((start..start + rows).map(|row| row as f64 / n_rows as f64));
    let k = Int64Array::from_iter_values((0..rows).map(|_| rng.random_range(0..K_CARDINALITY)));
    let v = build_list(table, &mut rng, rows)?;
    Ok(RecordBatch::try_new(
        table.schema(),
        vec![Arc::new(id), Arc::new(pos), Arc::new(k), Arc::new(v)],
    )?)
}

/// Writes `n_rows` rows of `table` to a Parquet file at `output_path`.
pub fn generate_parquet(table: Table, n_rows: usize, output_path: &Path) -> Result<()> {
    let file = std::fs::File::create(output_path)?;
    let props = parquet_writer_properties()
        .set_max_row_group_row_count(Some(LOCAL_ROW_GROUP_ROWS))
        .build();
    let mut writer = ArrowWriter::try_new(file, table.schema(), Some(props))?;

    let batch_rows = table.batch_rows();
    let starts: Vec<usize> = (0..n_rows).step_by(batch_rows).collect();
    let threads = get_available_parallelism().unwrap_or(1);
    for group in starts.chunks(threads) {
        let handles: Vec<_> = group
            .iter()
            .map(|&start| {
                let rows = batch_rows.min(n_rows - start);
                std::thread::spawn(move || build_batch(table, start, rows, n_rows))
            })
            .collect();
        for handle in handles {
            let batch = handle
                .join()
                .map_err(|_| anyhow::anyhow!("list benchmark generator thread panicked"))??;
            writer.write(&batch)?;
        }
    }
    writer.close()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;

    use super::*;

    #[test]
    fn batches_are_deterministic_and_match_their_schema() -> Result<()> {
        for table in Table::ALL {
            let first = build_batch(table, 512, 256, 100_000)?;
            let second = build_batch(table, 512, 256, 100_000)?;
            assert_eq!(first, second, "{}", table.name());
            assert_eq!(first.num_rows(), 256);
            assert_eq!(first.schema(), table.schema());
        }
        Ok(())
    }

    #[test]
    fn sparse_lists_are_mostly_null_or_empty() -> Result<()> {
        let batch = build_batch(Table::Sparse, 0, 10_000, 10_000)?;
        let lists = batch.column(3).as_list::<i32>();
        let nulls = lists.null_count();
        let nonempty = (0..lists.len())
            .filter(|&row| lists.value_length(row) > 0)
            .count();
        assert!((5_500..6_500).contains(&nulls), "{nulls} null lists");
        assert!(
            (700..1_300).contains(&nonempty),
            "{nonempty} nonempty lists"
        );
        Ok(())
    }
}
