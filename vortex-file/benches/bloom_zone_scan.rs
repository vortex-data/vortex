// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Prototype: point lookups and range scans over a file whose `id` column stores a Bloom filter
//! per zone, in the same zone table as its min and max or in a zone map of its own.
//!
//! This is an exploratory report, not a CodSpeed benchmark: it prints one table of metadata
//! sizes, bytes read and scan times for each shape of data, each averaged over several lookups.

#![expect(
    clippy::use_debug,
    reason = "the report prints shapes and timings with Debug"
)]
#![expect(clippy::unwrap_used)]

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use futures::FutureExt;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::null_count::NullCount;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBufferMut;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::SegmentSpec;
use vortex_file::VortexFile;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_io::segments::SegmentFuture;
use vortex_io::segments::SegmentId;
use vortex_io::segments::SegmentSource;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::DynLayout;
use vortex_layout::layouts::zoned::Zoned;
use vortex_layout::layouts::zoned::aggregates::bloom_filter;
use vortex_layout::layouts::zoned::aggregates::bloom_filter::AdaptiveBloomOptions;
use vortex_layout::layouts::zoned::aggregates::bloom_filter::BloomFilter;
use vortex_layout::layouts::zoned::aggregates::bloom_filter::BloomOptions;
use vortex_layout::layouts::zoned::aggregates::bloom_filter::HashFn;
use vortex_layout::layouts::zoned::writer::ZoneMapOptions;
use vortex_layout::layouts::zoned::writer::ZonedLayoutOptions;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_set::HashSet;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const ROWS: usize = 1 << 22;
const FINE: u32 = 8_192;
/// Bloom filter bits for each distinct value of the fullest zone.
const BITS_PER_VALUE: usize = 12;
const TIMED_SCANS: usize = 11;
/// The lookups of each kind, whose results are averaged.
const PROBES: usize = 16;

static RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
});

/// A bijection on `u64` that scatters nearby inputs, so the min and max of a zone prune nothing.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// How the values of `id` are spread over the rows.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Every row has its own value, like a UUID.
    Unique,
    /// A value lives for `span` consecutive rows, interleaved with the other live values, like a
    /// session or trace ID in an event log ordered by time. Each value has about 256 rows.
    Local { span: usize },
    /// Each row draws one of `distinct` values at random, like a user ID.
    Scattered { distinct: u64 },
    /// The first half of the rows as `Local`, the second half as `Unique`.
    Mixed { span: usize },
    /// Every row has its own value, in ascending order.
    Sorted,
}

impl Shape {
    fn ids(self) -> Buffer<u64> {
        let mut rng = StdRng::seed_from_u64(7);
        (0..ROWS)
            .map(|row| match self {
                Shape::Unique => mix(row as u64),
                Shape::Local { span } => {
                    const STEP: usize = 256;
                    let live = (span / STEP) as u64;
                    mix((row / STEP) as u64 + rng.random_range(0..live))
                }
                Shape::Scattered { distinct } => mix(rng.random_range(0..distinct)),
                Shape::Mixed { span } if row < ROWS / 2 => {
                    const STEP: usize = 256;
                    let live = (span / STEP) as u64;
                    mix((row / STEP) as u64 + rng.random_range(0..live))
                }
                Shape::Mixed { .. } => mix((ROWS + row) as u64),
                Shape::Sorted => row as u64 * 7,
            })
            .collect()
    }
}

/// The most distinct values that any zone of `zone_len` rows holds.
fn max_distinct(ids: &[u64], zone_len: u32) -> usize {
    ids.chunks(zone_len as usize)
        .map(|zone| zone.iter().collect::<HashSet<_>>().len())
        .max()
        .unwrap()
}

fn bloom_options(ids: &[u64], zone_len: u32) -> BloomOptions {
    let blocks = (max_distinct(ids, zone_len) * BITS_PER_VALUE).div_ceil(256);
    BloomOptions::new(
        NonZeroU32::new(u32::try_from(blocks).unwrap()).unwrap(),
        HashFn::XxHash3_64,
    )
}

/// The zone maps of the `id` column.
#[derive(Clone, Copy, Debug)]
enum Config {
    /// The default: min, max and null count in 8,192-row zones.
    MinMax,
    /// One zone map of 8,192-row zones that also stores a Bloom filter.
    OneTable,
    /// The default zone map, and a second one of Bloom filters in zones of this many rows.
    Split(u32),
    /// The default zone map, and a second one of Bloom filters whose zones and sizes the writer
    /// chooses: one zone length for the column, or one for each region of it.
    Adaptive { variable: bool },
}

impl Config {
    fn bloom_zone_len(self) -> Option<u32> {
        match self {
            Config::MinMax => None,
            Config::OneTable => Some(FINE),
            Config::Split(zone_len) => Some(zone_len),
            Config::Adaptive { .. } => None,
        }
    }

    fn name(self) -> String {
        match self {
            Config::MinMax => "min/max@8192".to_string(),
            Config::OneTable => "min/max+bloom@8192, one table".to_string(),
            Config::Split(zone_len) => format!("min/max@8192 | bloom@{zone_len}"),
            Config::Adaptive { variable: false } => "min/max@8192 | adaptive bloom".to_string(),
            Config::Adaptive { variable: true } => {
                "min/max@8192 | adaptive bloom, variable".to_string()
            }
        }
    }

    fn zone_maps(self, bloom: Option<&BloomOptions>) -> Vec<ZoneMapOptions> {
        let fine = NonZeroU32::new(FINE).unwrap();
        let bloom = bloom.map(|options| BloomFilter.bind(options.clone()));
        match self {
            Config::MinMax => vec![ZoneMapOptions::default_with_zone_len(fine)],
            Config::OneTable => {
                let numerical = NumericalAggregateOpts::skip_nans();
                vec![ZoneMapOptions::new(
                    fine,
                    [
                        Min.bind(numerical),
                        Max.bind(numerical),
                        NullCount.bind(EmptyOptions),
                        bloom.unwrap(),
                    ],
                )]
            }
            Config::Split(zone_len) => vec![
                ZoneMapOptions::default_with_zone_len(fine),
                ZoneMapOptions::new(NonZeroU32::new(zone_len).unwrap(), [bloom.unwrap()]),
            ],
            Config::Adaptive { variable } => vec![
                ZoneMapOptions::default_with_zone_len(fine),
                ZoneMapOptions::adaptive_bloom(
                    fine,
                    AdaptiveBloomOptions {
                        variable,
                        ..Default::default()
                    },
                ),
            ],
        }
    }
}

fn is_id(dtype: &DType) -> bool {
    matches!(dtype, DType::Primitive(PType::U64, _))
}

struct Data {
    ts: Buffer<i64>,
    ids: Buffer<u64>,
    payload: Buffer<i64>,
}

impl Data {
    fn new(shape: Shape) -> Self {
        let mut rng = StdRng::seed_from_u64(1);
        let mut ts = 0i64;
        Self {
            ts: (0..ROWS)
                .map(|_| {
                    ts += rng.random_range(1..=4);
                    ts
                })
                .collect(),
            ids: shape.ids(),
            payload: (0..ROWS).map(|_| rng.random::<i64>()).collect(),
        }
    }
}

/// Counts the bytes of the segments a scan requests, zone tables apart from the rest.
struct CountingSource {
    inner: Arc<dyn SegmentSource>,
    specs: Arc<[SegmentSpec]>,
    zone_segments: HashSet<u32>,
    zone_bytes: Arc<AtomicU64>,
    data_bytes: Arc<AtomicU64>,
}

impl SegmentSource for CountingSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let length = u64::from(self.specs[*id as usize].length);
        let counter = if self.zone_segments.contains(&*id) {
            Arc::clone(&self.zone_bytes)
        } else {
            Arc::clone(&self.data_bytes)
        };
        let request = self.inner.request(id);
        // A reader registers requests that it then drops unpolled, so a request counts once it
        // is polled.
        async move {
            counter.fetch_add(length, Ordering::Relaxed);
            request.await
        }
        .boxed()
    }
}

fn segments_under(layout: &dyn DynLayout, segments: &mut HashSet<u32>) {
    segments.extend(layout.segment_ids().iter().map(|id| **id));
    for child in layout.children().unwrap() {
        segments_under(child.as_ref(), segments);
    }
}

/// The segments of every zone table in the file.
fn zone_segments(layout: &dyn DynLayout, segments: &mut HashSet<u32>) {
    if let Some(zoned) = layout.as_opt::<Zoned>() {
        for zone_map in 0..zoned.zone_maps().len() {
            segments_under(
                layout.slot(zone_map + 1).unwrap().unwrap().as_ref(),
                segments,
            );
        }
        zone_segments(layout.slot(0).unwrap().unwrap().as_ref(), segments);
        return;
    }
    for child in layout.children().unwrap() {
        zone_segments(child.as_ref(), segments);
    }
}

/// The zone length of the zone map that stores a Bloom filter, if the file has one.
fn bloom_zone_len(layout: &dyn DynLayout) -> Option<usize> {
    if let Some(zoned) = layout.as_opt::<Zoned>() {
        let bloom = zoned.zone_maps().iter().find(|zone_map| {
            zone_map
                .aggregate_fns()
                .iter()
                .any(|aggregate_fn| aggregate_fn.is::<BloomFilter>())
        });
        if let Some(zone_map) = bloom {
            return Some(zone_map.zone_len());
        }
    }
    layout
        .children()
        .unwrap()
        .iter()
        .find_map(|child| bloom_zone_len(child.as_ref()))
}

struct Written {
    file: VortexFile,
    file_bytes: usize,
    zone_segments: HashSet<u32>,
}

impl Written {
    fn new(data: &Data, config: Config) -> Self {
        let bloom = config
            .bloom_zone_len()
            .map(|zone_len| bloom_options(&data.ids, zone_len));
        let _guard = RUNTIME.enter();
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_tokio();
        vortex_file::register_default_encodings(&session);
        vortex_functions::initialize(&session);
        if let Some(options) = &bloom {
            bloom_filter::register_pruning(&session, options.clone());
        }
        if matches!(config, Config::Adaptive { .. }) {
            // The probe takes the size of each filter from its bytes.
            bloom_filter::register_pruning(&session, BloomOptions::default());
        }

        let array = StructArray::from_fields(&[
            ("ts", data.ts.clone().into_array()),
            ("id", data.ids.clone().into_array()),
            ("payload", data.payload.clone().into_array()),
        ])
        .unwrap()
        .into_array();
        let zoned = ZonedLayoutOptions::default()
            .with_type_zone_maps(is_id, config.zone_maps(bloom.as_ref()));
        let strategy = WriteStrategyBuilder::from_session(&session)
            .with_zoned(zoned)
            .build();
        let mut buf = ByteBufferMut::empty();
        RUNTIME
            .block_on(
                session
                    .write_options()
                    .disable_editions()
                    .with_strategy(strategy)
                    .write(&mut buf, array.to_array_stream()),
            )
            .unwrap();
        let file_bytes = buf.len();
        let file = session.open_options().open_buffer(buf).unwrap();
        let mut segments = HashSet::new();
        zone_segments(file.footer().layout().as_ref(), &mut segments);
        Self {
            file,
            file_bytes,
            zone_segments: segments,
        }
    }

    fn zone_table_bytes(&self) -> u64 {
        let specs = self.file.footer().segment_map();
        self.zone_segments
            .iter()
            .map(|id| u64::from(specs[*id as usize].length))
            .sum()
    }

    fn scan(file: &VortexFile, filter: &Expression) -> usize {
        let scan = file
            .scan()
            .unwrap()
            .with_projection(get_item("payload", root()).bind(file.dtype()).unwrap())
            .with_filter(filter.bind(file.dtype()).unwrap())
            .into_array_stream()
            .unwrap();
        RUNTIME.block_on(scan.read_all()).unwrap().len()
    }

    /// The rows the scans of `filters` return, and for one scan on average the zone table and
    /// other bytes it reads and its median time.
    fn measure(&self, filters: &[Expression]) -> (usize, u64, u64, Duration) {
        let counting = Arc::new(CountingSource {
            inner: self.file.segment_source(),
            specs: Arc::clone(self.file.footer().segment_map()),
            zone_segments: self.zone_segments.clone(),
            zone_bytes: Arc::new(AtomicU64::new(0)),
            data_bytes: Arc::new(AtomicU64::new(0)),
        });
        let counted = self
            .file
            .clone()
            .with_segment_source(Arc::clone(&counting) as Arc<dyn SegmentSource>);
        let rows: Vec<_> = filters
            .iter()
            .map(|filter| Self::scan(&counted, filter))
            .collect();

        let mut total = Duration::ZERO;
        for (filter, rows) in filters.iter().zip(&rows) {
            let mut times: Vec<_> = (0..TIMED_SCANS)
                .map(|_| {
                    let start = Instant::now();
                    assert_eq!(Self::scan(&self.file, filter), *rows);
                    start.elapsed()
                })
                .collect();
            times.sort();
            total += times[TIMED_SCANS / 2];
        }
        let scans = filters.len() as u64;
        (
            rows.iter().sum(),
            counting.zone_bytes.load(Ordering::Relaxed) / scans,
            counting.data_bytes.load(Ordering::Relaxed) / scans,
            total / u32::try_from(filters.len()).unwrap_or(u32::MAX),
        )
    }
}

fn kib(bytes: u64) -> String {
    format!("{:.0}", bytes as f64 / 1024.0)
}

fn report(shape: Shape, coarse: &[u32]) {
    let data = Data::new(shape);
    let id = || get_item("id", root());
    let ts = || get_item("ts", root());
    // Probes spread over the file, and as many values that no row holds.
    let present: Vec<u64> = (0..PROBES)
        .map(|probe| data.ids[probe * (ROWS / PROBES) + 17])
        .collect();
    let absent: Vec<u64> = (0..PROBES)
        .map(|probe| match shape {
            // Inside the range of the column, between two of its values.
            Shape::Sorted => data.ids[probe * (ROWS / PROBES) + 17] + 3,
            _ => mix(u64::MAX - 12_345 - probe as u64),
        })
        .collect();
    let held: HashSet<u64> = data.ids.iter().copied().collect();
    assert!(absent.iter().all(|id| !held.contains(id)));
    let starts = (0..PROBES).map(|probe| probe * (ROWS / PROBES) + 4_000);
    let queries = [
        (
            "id = present",
            present
                .iter()
                .map(|value| eq(id(), lit(*value)))
                .collect::<Vec<_>>(),
        ),
        (
            "id = absent",
            absent.iter().map(|value| eq(id(), lit(*value))).collect(),
        ),
        (
            "ts range",
            starts
                .map(|start| {
                    and(
                        gt_eq(ts(), lit(data.ts[start])),
                        lt(ts(), lit(data.ts[start + 1000])),
                    )
                })
                .collect(),
        ),
    ];
    let expected = [
        present
            .iter()
            .map(|value| data.ids.iter().filter(|id| *id == value).count())
            .sum::<usize>(),
        0,
        1000 * PROBES,
    ];

    println!("\n### {shape:?}\n");
    println!(
        "distinct ids in the fullest zone: {} of 8,192 rows{}\n",
        max_distinct(&data.ids, FINE),
        coarse
            .iter()
            .map(|zone_len| format!(
                ", {} of {zone_len} rows",
                max_distinct(&data.ids, *zone_len)
            ))
            .collect::<String>()
    );
    println!(
        "| zone maps of `id` | bloom zone | file KiB | zone tables KiB | query | rows | zone KiB read | data KiB read | median |"
    );
    println!("|---|---:|---:|---:|---|---:|---:|---:|---:|");

    let configs = [Config::MinMax, Config::OneTable]
        .into_iter()
        .chain([Config::Split(FINE)])
        .chain(coarse.iter().map(|zone_len| Config::Split(*zone_len)))
        .chain([
            Config::Adaptive { variable: false },
            Config::Adaptive { variable: true },
        ]);
    for config in configs {
        let written = Written::new(&data, config);
        let bloom_zone = bloom_zone_len(written.file.footer().layout().as_ref())
            .map_or_else(|| "none".to_string(), |zone_len| zone_len.to_string());
        for ((query, filters), expected) in queries.iter().zip(expected) {
            let (rows, zone_bytes, data_bytes, median) = written.measure(filters);
            assert_eq!(rows, expected, "{config:?} {query}");
            println!(
                "| {} | {bloom_zone} | {} | {} | {query} | {:.1} | {} | {} | {:.2?} |",
                config.name(),
                kib(written.file_bytes as u64),
                kib(written.zone_table_bytes()),
                rows as f64 / PROBES as f64,
                kib(zone_bytes),
                kib(data_bytes),
                median,
            );
        }
    }
}

fn main() {
    // An exploratory report over 4M-row files, far too slow to run instrumented.
    if cfg!(codspeed) {
        return;
    }
    report(Shape::Local { span: 32_768 }, &[65_536, 262_144]);
    report(Shape::Scattered { distinct: 1 << 16 }, &[65_536, 262_144]);
    report(Shape::Unique, &[65_536]);
    report(Shape::Mixed { span: 32_768 }, &[65_536]);
    report(Shape::Sorted, &[]);
}
