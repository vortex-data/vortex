// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::unwrap_used)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;
use std::sync::LazyLock;

use arrow_array::Int32Array;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use divan::Bencher;
use divan::counter::ItemsCount;
use itertools::iproduct;
use mimalloc::MiMalloc;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::WidenArray;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::scalar::Scalar;
use vortex_array::session::ArraySession;
use vortex_array::session::ArraySessionExt;
use vortex_array::test_harness::mark_decoded;
use vortex_array::test_harness::mark_optimized;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_buffer::Buffer;
use vortex_decimal_byte_parts::DecimalByteParts;
use vortex_error::VortexExpect;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;
use vortex_onpair::DEFAULT_CONFIG;
use vortex_onpair::onpair_compress;
use vortex_session::VortexSession;
use vortex_zstd::Zstd;

#[path = "to_arrow/run_end.rs"]
mod run_end;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<ArraySession>()
        .with::<KernelSession>()
        .with::<AggregateFnSession>()
        .with::<MemorySession>();
    vortex_aggregates::initialize(&session);
    vortex_decimal_byte_parts::initialize(&session);
    vortex_fsst::initialize(&session);
    vortex_onpair::initialize(&session);
    vortex_sparse::initialize(&session);
    session.arrays().register(Zstd);

    // The Arrow session is otherwise created on its first use, which would be inside the first
    // benchmark that exports to Arrow, and so part of its measurement.
    session.arrow();

    session
});

fn schema() -> DType {
    let fields = StructFields::from_iter([
        (
            "primitive",
            DType::Primitive(PType::F32, Nullability::Nullable),
        ),
        (
            "list",
            DType::List(
                Arc::new(DType::Binary(Nullability::NonNullable)),
                Nullability::Nullable,
            ),
        ),
        (
            "decimal",
            DType::Decimal(DecimalDType::new(19, 10), Nullability::Nullable),
        ),
    ]);
    DType::Struct(fields, Nullability::NonNullable)
}

fn array() -> ArrayRef {
    let array = StructArray::from_fields(&[
        (
            "primitive",
            PrimitiveArray::from_iter(0i16..1024).into_array(),
        ),
        (
            "list",
            ListArray::from_iter_slow::<u32, _>(
                (0..1024).map(|_| vec!["a", "b", "c"]).collect::<Vec<_>>(),
                Arc::new(DType::Utf8(Nullability::NonNullable)),
            )
            .unwrap()
            .into_array(),
        ),
        (
            "decimal",
            DecimalArray::from_iter(0i128..1024, DecimalDType::new(19, 2)).into_array(),
        ),
    ])
    .unwrap()
    .into_array();
    mark_optimized(&array, &SESSION).unwrap();

    array
}

#[allow(non_snake_case)]
#[divan::bench]
fn ArrowExportVTable_to_arrow_field(bencher: Bencher) {
    bencher
        .with_inputs(schema)
        .bench_values(|dtype| SESSION.arrow().to_arrow_field("", &dtype).unwrap())
}

#[derive(Clone, Copy)]
enum StringEncoding {
    Offset,
    View,
    Fsst,
    OnPair,
    Zstd,
}

impl Display for StringEncoding {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Offset => "offset",
            Self::View => "view",
            Self::Fsst => "fsst",
            Self::OnPair => "onpair",
            Self::Zstd => "zstd",
        })
    }
}

#[derive(Clone, Copy)]
enum StringStructure {
    Flat,
    Dict,
    Chunked,
}

impl Display for StringStructure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Flat => "flat",
            Self::Dict => "dict",
            Self::Chunked => "chunked",
        })
    }
}

#[derive(Clone, Copy)]
enum StringValidity {
    NonNullable,
    Nullable,
}

impl StringValidity {
    fn nullability(self) -> Nullability {
        match self {
            Self::NonNullable => Nullability::NonNullable,
            Self::Nullable => Nullability::Nullable,
        }
    }
}

impl Display for StringValidity {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NonNullable => "nonnull",
            Self::Nullable => "nullable",
        })
    }
}

#[derive(Clone, Copy)]
struct StringCase {
    encoding: StringEncoding,
    structure: StringStructure,
    validity: StringValidity,
}

impl Display for StringCase {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}", self.encoding, self.structure, self.validity)
    }
}

#[derive(Clone, Copy)]
enum ArrowStringLayout {
    Offset,
    View,
}

impl ArrowStringLayout {
    fn data_type(self) -> DataType {
        match self {
            Self::Offset => DataType::Utf8,
            Self::View => DataType::Utf8View,
        }
    }
}

impl Display for ArrowStringLayout {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Offset => "offset",
            Self::View => "view",
        })
    }
}

#[derive(Clone, Copy)]
struct StringExportCase {
    array: StringCase,
    layout: ArrowStringLayout,
}

impl Display for StringExportCase {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.layout, self.array)
    }
}

const STRING_ENCODINGS: &[StringEncoding] = &[
    StringEncoding::Offset,
    StringEncoding::View,
    StringEncoding::Fsst,
    StringEncoding::OnPair,
    StringEncoding::Zstd,
];
const STRING_STRUCTURES: &[StringStructure] = &[
    StringStructure::Flat,
    StringStructure::Dict,
    StringStructure::Chunked,
];
const STRING_VALIDITIES: &[StringValidity] =
    &[StringValidity::NonNullable, StringValidity::Nullable];
const ARROW_STRING_LAYOUTS: &[ArrowStringLayout] =
    &[ArrowStringLayout::Offset, ArrowStringLayout::View];

const STRING_ROWS: usize = 32_768;
const STRING_CHUNKS: usize = 4;
const DICTIONARY_SIZE: usize = 256;
const DICTIONARY_ROWS: usize = 16 * DICTIONARY_SIZE;
const SPARSE_DICTIONARY_ROWS: usize = 1_024;

fn string_cases() -> Vec<StringCase> {
    iproduct!(
        STRING_ENCODINGS.iter().copied(),
        STRING_STRUCTURES.iter().copied(),
        STRING_VALIDITIES.iter().copied()
    )
    .map(|(encoding, structure, validity)| StringCase {
        encoding,
        structure,
        validity,
    })
    .collect()
}

fn string_export_cases() -> Vec<StringExportCase> {
    iproduct!(string_cases(), ARROW_STRING_LAYOUTS.iter().copied())
        .map(|(array, layout)| StringExportCase { array, layout })
        .collect()
}

fn structured_strings(len: usize, validity: StringValidity) -> VarBinViewArray {
    match validity {
        StringValidity::NonNullable => {
            let values = (0..len)
                .map(|index| format!("https://example.com/common/path/{index:06}/shared-suffix"))
                .collect::<Vec<_>>();
            VarBinViewArray::from_iter_str(values.iter().map(String::as_str))
        }
        StringValidity::Nullable => {
            let values = (0..len)
                .map(|index| {
                    (!index.is_multiple_of(3)).then(|| {
                        format!("https://example.com/common/path/{index:06}/shared-suffix")
                    })
                })
                .collect::<Vec<_>>();
            VarBinViewArray::from_iter(
                values.iter().map(|value| value.as_deref()),
                DType::Utf8(Nullability::Nullable),
            )
        }
    }
}

fn dictionary_codes() -> ArrayRef {
    PrimitiveArray::from_iter(
        (0..DICTIONARY_ROWS).map(|index| u16::try_from(index % DICTIONARY_SIZE).unwrap()),
    )
    .into_array()
}

fn offset(source: VarBinViewArray, ctx: &mut ExecutionCtx) -> ArrayRef {
    let source = source.into_array();
    let mut builder = VarBinBuilder::<i32>::with_capacity_in(
        source.dtype().clone(),
        source.len(),
        ctx.allocator(),
    );
    source.append_to_builder(&mut builder, ctx).unwrap();
    builder.finish_into_varbin().into_array()
}

fn fsst(source: ArrayRef, ctx: &mut ExecutionCtx) -> ArrayRef {
    let compressor = fsst_train_compressor(&source, ctx).unwrap();
    fsst_compress(&source, &compressor, ctx)
        .unwrap()
        .into_array()
}

fn encode_strings(
    source: VarBinViewArray,
    encoding: StringEncoding,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    match encoding {
        StringEncoding::Offset => offset(source, ctx),
        StringEncoding::View => source.into_array(),
        StringEncoding::Fsst => fsst(source.into_array(), ctx),
        StringEncoding::OnPair => {
            onpair_compress(&source.into_array(), DEFAULT_CONFIG, ctx).unwrap()
        }
        StringEncoding::Zstd => Zstd::from_var_bin_view_without_dict(&source, 3, 8_192, ctx)
            .unwrap()
            .into_array(),
    }
}

fn dictionary_strings(
    encoding: StringEncoding,
    validity: StringValidity,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let values = encode_strings(structured_strings(DICTIONARY_SIZE, validity), encoding, ctx);
    DictArray::try_new(dictionary_codes(), values)
        .unwrap()
        .into_array()
}

fn sparse_dictionary_strings(
    encoding: StringEncoding,
    validity: StringValidity,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let values = encode_strings(structured_strings(STRING_ROWS, validity), encoding, ctx);
    let stride = STRING_ROWS / SPARSE_DICTIONARY_ROWS;
    let codes = PrimitiveArray::from_iter(
        (0..SPARSE_DICTIONARY_ROWS).map(|index| u32::try_from(index * stride).unwrap()),
    )
    .into_array();
    DictArray::try_new(codes, values).unwrap().into_array()
}

fn chunked_strings(
    encoding: StringEncoding,
    validity: StringValidity,
    ctx: &mut ExecutionCtx,
) -> ArrayRef {
    let chunk_size = STRING_ROWS / STRING_CHUNKS;
    let chunks = (0..STRING_CHUNKS).map(|chunk_index| {
        let start = chunk_index * chunk_size;
        let end = if chunk_index + 1 == STRING_CHUNKS {
            STRING_ROWS
        } else {
            start + chunk_size
        };
        encode_strings(structured_strings(end - start, validity), encoding, ctx)
    });
    ChunkedArray::try_new(chunks, DType::Utf8(validity.nullability()))
        .unwrap()
        .into_array()
}

fn string_array(case: StringCase) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let array = match case.structure {
        StringStructure::Flat => encode_strings(
            structured_strings(STRING_ROWS, case.validity),
            case.encoding,
            &mut ctx,
        ),
        StringStructure::Dict => dictionary_strings(case.encoding, case.validity, &mut ctx),
        StringStructure::Chunked => chunked_strings(case.encoding, case.validity, &mut ctx),
    };
    mark_optimized(&array, &SESSION).unwrap();

    array
}

/// Measures export to Arrow offset arrays and Arrow view arrays.
#[divan::bench(args = string_export_cases())]
fn string_export(bencher: Bencher, case: StringExportCase) {
    let array = string_array(case.array);
    let field = Field::new(
        "value",
        case.layout.data_type(),
        array.dtype().is_nullable(),
    );
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| array.execute_arrow(Some(&field), &mut ctx).unwrap());
}

/// Measures a direct append to an offset builder.
#[divan::bench(args = string_cases())]
fn append_to_varbin_builder(bencher: Bencher, case: StringCase) {
    let array = string_array(case);

    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| {
            let mut builder = VarBinBuilder::<i32>::with_capacity_in(
                array.dtype().clone(),
                array.len(),
                ctx.allocator(),
            );
            array.append_to_builder(&mut builder, &mut ctx).unwrap();
            builder.finish_into_varbin()
        });
}

/// Value encodings with a take kernel that a sparse dictionary append can reach.
const SPARSE_DICTIONARY_ENCODINGS: &[StringEncoding] = &[
    StringEncoding::Offset,
    StringEncoding::Fsst,
    StringEncoding::OnPair,
];

/// Measures an append to an offset builder of a dictionary that selects far fewer rows than it
/// holds, so the append takes the selected values instead of decoding every value.
#[divan::bench(args = SPARSE_DICTIONARY_ENCODINGS)]
fn append_sparse_dict_to_varbin_builder(bencher: Bencher, encoding: StringEncoding) {
    let mut ctx = SESSION.create_execution_ctx();
    let array = sparse_dictionary_strings(encoding, StringValidity::Nullable, &mut ctx);
    mark_optimized(&array, &SESSION).unwrap();

    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| {
            let mut builder = VarBinBuilder::<i32>::with_capacity_in(
                array.dtype().clone(),
                array.len(),
                ctx.allocator(),
            );
            array.append_to_builder(&mut builder, &mut ctx).unwrap();
            builder.finish_into_varbin()
        });
}

/// Measures a direct append to a view builder.
#[divan::bench(args = string_cases())]
fn append_to_view_builder(bencher: Bencher, case: StringCase) {
    let array = string_array(case);

    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| {
            let mut builder = VarBinViewBuilder::with_capacity_in(
                array.dtype().clone(),
                array.len(),
                ctx.allocator().clone(),
            );
            array.append_to_builder(&mut builder, &mut ctx).unwrap();
            builder.finish_into_varbinview()
        });
}

#[derive(Clone, Copy)]
enum DictStructure {
    Dict,
    Chunked,
    Flat,
    Nested,
    ChunkedWithConstants,
}

impl Display for DictStructure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dict => "dict",
            Self::Chunked => "chunked",
            Self::Flat => "flat",
            Self::Nested => "nested",
            Self::ChunkedWithConstants => "chunked_constants",
        })
    }
}

#[derive(Clone, Copy)]
struct DictExportCase {
    structure: DictStructure,
    validity: StringValidity,
}

impl Display for DictExportCase {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.structure, self.validity)
    }
}

const DICT_EXPORT_CASES: &[DictExportCase] = &[
    DictExportCase {
        structure: DictStructure::Dict,
        validity: StringValidity::NonNullable,
    },
    DictExportCase {
        structure: DictStructure::Chunked,
        validity: StringValidity::NonNullable,
    },
    DictExportCase {
        structure: DictStructure::Chunked,
        validity: StringValidity::Nullable,
    },
    DictExportCase {
        structure: DictStructure::Flat,
        validity: StringValidity::NonNullable,
    },
    DictExportCase {
        structure: DictStructure::Nested,
        validity: StringValidity::NonNullable,
    },
    DictExportCase {
        structure: DictStructure::ChunkedWithConstants,
        validity: StringValidity::NonNullable,
    },
];
const DICT_ROWS: usize = 2048;
const DICT_CHUNKS: usize = 4;
const DICT_VALUES: usize = 64;

fn dict_chunk(len: usize, validity: StringValidity) -> ArrayRef {
    let code = |index: usize| u8::try_from(index % DICT_VALUES).unwrap();
    let codes = match validity {
        StringValidity::NonNullable => PrimitiveArray::from_iter((0..len).map(code)).into_array(),
        StringValidity::Nullable => PrimitiveArray::from_option_iter(
            (0..len).map(|index| (!index.is_multiple_of(7)).then(|| code(index))),
        )
        .into_array(),
    };
    let values = structured_strings(DICT_VALUES, StringValidity::NonNullable);
    DictArray::try_new(codes, values.into_array())
        .unwrap()
        .into_array()
}

fn dict_array(case: DictExportCase) -> ArrayRef {
    let dtype = DType::Utf8(case.validity.nullability());
    // The existing 2,048-row chunked export takes about 1 ms under CodSpeed.
    let rows = match case.structure {
        DictStructure::Nested | DictStructure::ChunkedWithConstants => 1024,
        _ => DICT_ROWS,
    };
    let chunk_len = rows / DICT_CHUNKS;
    let dict_chunks = |count| {
        ChunkedArray::try_new(
            (0..count).map(|_| dict_chunk(chunk_len, case.validity)),
            dtype.clone(),
        )
        .unwrap()
        .into_array()
    };
    let array = match case.structure {
        DictStructure::Dict => dict_chunk(rows, case.validity),
        DictStructure::Chunked => dict_chunks(DICT_CHUNKS),
        DictStructure::Nested => ChunkedArray::try_new(
            [dict_chunks(DICT_CHUNKS / 2), dict_chunks(DICT_CHUNKS / 2)],
            dtype,
        )
        .unwrap()
        .into_array(),
        DictStructure::ChunkedWithConstants => {
            let constant = Scalar::utf8("constant", case.validity.nullability());
            let chunks = (0..DICT_CHUNKS).map(|i| {
                if i.is_multiple_of(2) {
                    dict_chunk(chunk_len, case.validity)
                } else {
                    ConstantArray::new(constant.clone(), chunk_len).into_array()
                }
            });
            ChunkedArray::try_new(chunks, dtype).unwrap().into_array()
        }
        DictStructure::Flat => {
            let mut ctx = SESSION.create_execution_ctx();
            ChunkedArray::try_new(
                (0..DICT_CHUNKS).map(|_| {
                    dict_chunk(chunk_len, case.validity)
                        .execute::<Canonical>(&mut ctx)
                        .unwrap()
                        .into_array()
                }),
                dtype,
            )
            .unwrap()
            .into_array()
        }
    };
    // Marked as a reader marks what it returns, so the export sees the chunks a scan hands it.
    mark_decoded(&array);

    array
}

#[divan::bench(args = DICT_EXPORT_CASES)]
fn dictionary_export(bencher: Bencher, case: DictExportCase) {
    let array = dict_array(case);
    let field = Field::new(
        "value",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        array.dtype().is_nullable(),
    );
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| array.execute_arrow(Some(&field), &mut ctx).unwrap());
}

#[derive(Clone, Copy)]
enum DecimalExportCase {
    CanonicalI64P18,
    /// The values of `CanonicalI64P18` under a dtype whose canonical width is `i128`.
    CanonicalI128P38,
    MspI32P18,
    /// `MspI32P18` with every third row null and zeros in the null slots.
    MspI32P18Nullable,
    /// Every value fits an `i16` but needs precision 5, above the precision 4 that `i16` holds.
    GapMspI16P10,
}

impl DecimalExportCase {
    fn decimal_dtype(self) -> DecimalDType {
        match self {
            Self::CanonicalI64P18 | Self::MspI32P18 | Self::MspI32P18Nullable => {
                DecimalDType::new(18, 2)
            }
            Self::CanonicalI128P38 => DecimalDType::new(38, 2),
            Self::GapMspI16P10 => DecimalDType::new(10, 2),
        }
    }

    fn array(self) -> ArrayRef {
        let decimal_dtype = self.decimal_dtype();
        match self {
            Self::CanonicalI64P18 => DecimalArray::new(
                spread_values::<i64>(-MAX_P18, MAX_P18),
                decimal_dtype,
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
            .into_array(),
            Self::CanonicalI128P38 => DecimalArray::new(
                spread_values::<i128>(-MAX_P18, MAX_P18),
                decimal_dtype,
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
            .into_array(),
            Self::MspI32P18 => decimal_byte_parts(
                PrimitiveArray::new(
                    spread_values::<i32>(-999_999_999, 999_999_999),
                    Validity::NonNullable,
                ),
                decimal_dtype,
            ),
            Self::MspI32P18Nullable => {
                let validity = Validity::from_iter((0..DECIMAL_ROWS).map(|index| index % 3 != 0));
                let values: Buffer<i32> = spread_values::<i32>(-999_999_999, 999_999_999)
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| if index % 3 == 0 { 0 } else { value })
                    .collect();
                decimal_byte_parts(PrimitiveArray::new(values, validity), decimal_dtype)
            }
            Self::GapMspI16P10 => decimal_byte_parts(
                PrimitiveArray::new(
                    spread_values::<i16>(10_000, i64::from(i16::MAX)),
                    Validity::NonNullable,
                ),
                decimal_dtype,
            ),
        }
    }
}

impl Display for DecimalExportCase {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CanonicalI64P18 => "canonical_i64_p18",
            Self::CanonicalI128P38 => "canonical_i128_p38",
            Self::MspI32P18 => "msp_i32_p18",
            Self::MspI32P18Nullable => "msp_i32_p18_nullable",
            Self::GapMspI16P10 => "gap_msp_i16_p10",
        })
    }
}

const DECIMAL_EXPORT_CASES: &[DecimalExportCase] = &[
    DecimalExportCase::CanonicalI64P18,
    DecimalExportCase::CanonicalI128P38,
    DecimalExportCase::MspI32P18,
    DecimalExportCase::MspI32P18Nullable,
    DecimalExportCase::GapMspI16P10,
];

const DECIMAL_ROWS: usize = 100_000;

/// The largest magnitude of a `Decimal(18, _)` value.
const MAX_P18: i64 = 999_999_999_999_999_999;

/// `DECIMAL_ROWS` values spread across `min..=max` in an unsorted, fixed order.
///
/// Row `i` holds `min + (i * STEP) % (max - min + 1)`. `STEP` is the prime `2^61 - 1`, so it is
/// coprime to every range size below it: consecutive rows land far apart, and the values repeat
/// only after every value of the range appears.
fn spread_values<T: TryFrom<i64>>(min: i64, max: i64) -> Buffer<T> {
    const STEP: i128 = (1 << 61) - 1;
    let count = i128::from(max) - i128::from(min) + 1;
    (0..DECIMAL_ROWS)
        .map(|index| {
            let offset = (i128::try_from(index).unwrap() * STEP) % count;
            let value = i64::try_from(i128::from(min) + offset).unwrap();
            T::try_from(value).ok().unwrap()
        })
        .collect()
}

fn decimal_byte_parts(msp: PrimitiveArray, decimal_dtype: DecimalDType) -> ArrayRef {
    let logical_dtype = DType::Primitive(PType::I64, msp.dtype().nullability());
    let msp = WidenArray::try_new(msp.into_array(), logical_dtype)
        .vortex_expect("benchmark MSP is narrower than i64")
        .into_array();
    DecimalByteParts::try_new(msp, decimal_dtype)
        .unwrap()
        .into_array()
}

/// Measures export of one decimal array to an Arrow `Decimal128` array.
#[divan::bench(args = DECIMAL_EXPORT_CASES)]
fn decimal_export(bencher: Bencher, case: DecimalExportCase) {
    let array = case.array();
    mark_optimized(&array, &SESSION).unwrap();

    let decimal_dtype = case.decimal_dtype();
    let field = Field::new(
        "value",
        DataType::Decimal128(decimal_dtype.precision(), decimal_dtype.scale()),
        array.dtype().is_nullable(),
    );
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| array.execute_arrow(Some(&field), &mut ctx).unwrap());
}

/// Filtered rows repeatedly reference the same short lists, with gaps between them.
#[divan::bench]
fn sparse_listview_export(bencher: Bencher) {
    let elements = PrimitiveArray::from_iter(0i32..65_536).into_array();
    let offsets = PrimitiveArray::from_iter((0..256).map(|row| (row % 32) * 256)).into_array();
    let codes = PrimitiveArray::from_iter((0u8..4).cycle().take(256)).into_array();
    let lengths = PrimitiveArray::from_iter(14i32..18).into_array();
    let mut setup = SESSION.create_execution_ctx();
    let mut input = || {
        // A cloned sizes array would share the sum cached by the first export.
        let sizes = DictArray::try_new(codes.clone(), lengths.clone()).unwrap();
        let array = ListViewArray::new(
            elements.clone(),
            offsets.clone(),
            sizes.into_array(),
            Validity::NonNullable,
            &mut setup,
        )
        .into_array();
        mark_decoded(&array);
        array
    };
    let item = Field::new("item", DataType::Int32, false);
    let field = Field::new("value", DataType::ListView(Arc::new(item)), false);
    let mut ctx = SESSION.create_execution_ctx();
    let output = input().execute_arrow(Some(&field), &mut ctx).unwrap();
    assert_eq!(output.len(), 256);
    for (row, list) in (0..256).zip(output.as_list_view::<i32>().iter()) {
        let start = (row % 32) * 256;
        let expected = Int32Array::from_iter_values(start..start + 14 + row % 4);
        assert_eq!(list.unwrap().as_ref(), &expected);
    }

    bencher
        .counter(ItemsCount::new(output.len()))
        .with_inputs(input)
        .bench_local_values(|array| array.execute_arrow(Some(&field), &mut ctx).unwrap());
}

#[allow(non_snake_case)]
#[divan::bench]
fn ArrowExportVTable_execute_arrow(bencher: Bencher) {
    bencher
        .with_inputs(|| (array(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute_arrow(None, &mut ctx).unwrap())
}
