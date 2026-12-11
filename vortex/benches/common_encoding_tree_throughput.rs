// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::unwrap_used)]

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::LazyLock;

use divan::Bencher;
#[cfg(not(codspeed))]
use divan::counter::BytesCount;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::aggregate_fn::session::AggregateFnSession;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::WidenArray;
use vortex::array::arrays::varbin::VarBinArraySlotsExt;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::dtype::Nullability;
use vortex::array::memory::MemorySession;
use vortex::array::optimizer::kernels::KernelSession;
use vortex::array::scalar::Scalar;
use vortex::array::session::ArraySession;
use vortex::dtype::DType;
use vortex::dtype::DecimalDType;
use vortex::dtype::PType;
use vortex::encodings::alp;
use vortex::encodings::alp::ALP;
use vortex::encodings::alp::ALPArrayExt;
use vortex::encodings::alp::ALPArraySlotsExt;
use vortex::encodings::alp::alp_encode;
use vortex::encodings::datetime_parts;
use vortex::encodings::datetime_parts::DateTimeParts;
use vortex::encodings::datetime_parts::split_temporal;
use vortex::encodings::decimal_byte_parts;
use vortex::encodings::decimal_byte_parts::DecimalByteParts;
use vortex::encodings::fastlanes;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArray;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fastlanes::FoRReferences;
use vortex::encodings::fsst;
use vortex::encodings::fsst::FSST;
use vortex::encodings::fsst::FSSTArrayExt;
use vortex::encodings::fsst::FSSTArraySlotsExt;
use vortex::encodings::fsst::fsst_compress;
use vortex::encodings::fsst::fsst_train_compressor;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::error::VortexExpect;
use vortex::error::vortex_panic;
use vortex::extension::datetime::TimeUnit;
use vortex::temporal::arrays::TemporalArray;
use vortex_array::test_harness::mark_optimized;
use vortex_session::VortexSession;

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
    alp::initialize(&session);
    datetime_parts::initialize(&session);
    decimal_byte_parts::initialize(&session);
    fastlanes::initialize(&session);
    fsst::initialize(&session);
    session
});

// Sized so the slowest tree decompression stays well under 1ms on CodSpeed.
const NUM_VALUES: u64 = 2048;

// Helper function to conditionally add counter based on codspeed cfg
fn with_byte_counter<'a, 'b>(bencher: Bencher<'a, 'b>, bytes: u64) -> Bencher<'a, 'b> {
    #[cfg(not(codspeed))]
    return bencher.counter(BytesCount::new(bytes));
    #[cfg(codspeed)]
    {
        _ = bytes; // Consume the bytes value to avoid unused variable warning.
        return bencher;
    }
}

// Encoding tree setup functions

mod setup {
    use rand::rngs::StdRng;
    use vortex_array::VortexSessionExecute;
    use vortex_fsst::FSSTSymbolTable;

    use super::*;

    /// The reference of a FoR array built by [`FoR::encode`], which is always global.
    fn global_reference(array: &FoRArray) -> Scalar {
        match array.references() {
            FoRReferences::Global(reference) => reference.clone(),
            FoRReferences::Blocked(_) => {
                vortex_panic!("FoR::encode uses a global reference")
            }
        }
    }

    fn setup_primitive_arrays() -> (PrimitiveArray, PrimitiveArray, PrimitiveArray) {
        let mut ctx = SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(0);
        let uint_array =
            PrimitiveArray::from_iter((0..NUM_VALUES).map(|_| rng.random_range(42u32..256)));
        let int_array = uint_array
            .clone()
            .into_array()
            .cast(PType::I32.into())
            .unwrap()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let float_array = uint_array
            .clone()
            .into_array()
            .cast(PType::F64.into())
            .unwrap()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        (uint_array, int_array, float_array)
    }

    /// Create FoR <- BitPacked encoding tree for u64
    pub fn for_bp_u64() -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let (uint_array, ..) = setup_primitive_arrays();
        let compressed = FoR::encode(uint_array, &mut ctx).unwrap();
        let inner = compressed.encoded();
        let bp = BitPacked::encode(inner, 8, &mut ctx).unwrap();
        FoR::try_new(bp.into_array(), global_reference(&compressed))
            .unwrap()
            .into_array()
    }

    /// Create ALP <- FoR <- BitPacked encoding tree for f64
    pub fn alp_for_bp_f64() -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let (_, _, float_array) = setup_primitive_arrays();
        let alp_compressed = alp_encode(float_array.as_view(), None, &mut ctx).unwrap();

        // Manually construct ALP <- FoR <- BitPacked tree
        let alp_encoded_prim = alp_compressed
            .encoded()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let for_array = FoR::encode(alp_encoded_prim, &mut ctx).unwrap();
        let inner = for_array.encoded();
        let bp = BitPacked::encode(inner, 8, &mut ctx).unwrap();
        let for_with_bp = FoR::try_new(bp.into_array(), global_reference(&for_array)).unwrap();

        ALP::try_new(
            for_with_bp.into_array(),
            alp_compressed.exponents(),
            alp_compressed.patches(),
        )
        .unwrap()
        .into_array()
    }

    /// Create Dict <- VarBinView encoding tree for strings with BitPacked codes
    #[expect(clippy::cast_possible_truncation)]
    pub fn dict_varbinview_string() -> ArrayRef {
        let mut rng = StdRng::seed_from_u64(42);

        // Create unique values (~5 unique strings)
        let num_unique = ((NUM_VALUES as f64) * 0.0025) as usize;
        let unique_strings: Vec<String> = (0..num_unique)
            .map(|_| {
                (0..8)
                    .map(|_| (rng.random_range(b'a'..=b'z')) as char)
                    .collect()
            })
            .collect();

        // Create codes array (random indices into unique values)
        let codes: Vec<u32> = (0..NUM_VALUES)
            .map(|_| rng.random_range(0..num_unique as u32))
            .collect();
        let codes_prim = PrimitiveArray::from_iter(codes);

        // Compress codes with BitPacked (6 bits should be enough for ~50 unique values)
        let mut ctx = SESSION.create_execution_ctx();
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), 6, &mut ctx)
            .unwrap()
            .into_array();

        // Create values array
        let values_array = VarBinViewArray::from_iter_str(unique_strings).into_array();

        DictArray::try_new(codes_bp, values_array, &mut ctx)
            .unwrap()
            .into_array()
    }

    /// Create RunEnd <- FoR <- BitPacked encoding tree for u32
    #[expect(clippy::cast_possible_truncation)]
    pub fn runend_for_bp_u32() -> ArrayRef {
        let mut rng = StdRng::seed_from_u64(42);
        // Create data with runs of repeated values
        let mut values = Vec::with_capacity(NUM_VALUES as usize);
        let mut current_value = rng.random_range(0u32..100);
        let mut run_length = 0;

        for _ in 0..NUM_VALUES {
            if run_length == 0 {
                current_value = rng.random_range(0u32..100);
                run_length = rng.random_range(1..100);
            }
            values.push(current_value);
            run_length -= 1;
        }

        let mut ctx = SESSION.create_execution_ctx();
        let prim_array = PrimitiveArray::from_iter(values);
        let runend = RunEnd::encode(prim_array.into_array(), &mut ctx).unwrap();

        // Compress the ends with FoR <- BitPacked
        let ends_prim = runend
            .ends()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let ends_for = FoR::encode(ends_prim, &mut ctx).unwrap();
        let ends_inner = ends_for.encoded();
        let ends_bp = BitPacked::encode(ends_inner, 8, &mut ctx).unwrap();
        let compressed_ends = FoR::try_new(ends_bp.into_array(), global_reference(&ends_for))
            .unwrap()
            .into_array();

        // Compress the values with BitPacked
        let values_prim = runend
            .values()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let compressed_values = BitPacked::encode(&values_prim.into_array(), 8, &mut ctx)
            .unwrap()
            .into_array();

        RunEnd::try_new(compressed_ends, compressed_values, &mut ctx)
            .unwrap()
            .into_array()
    }

    /// Create Dict <- FSST <- VarBin encoding tree for strings
    #[expect(clippy::cast_possible_truncation)]
    pub fn dict_fsst_varbin_string() -> ArrayRef {
        let mut rng = StdRng::seed_from_u64(43);

        // Create unique values (1% uniqueness = ~20 unique strings)
        let num_unique = ((NUM_VALUES as f64) * 0.01) as usize;
        let unique_strings: Vec<String> = (0..num_unique)
            .map(|_| {
                (0..8)
                    .map(|_| (rng.random_range(b'a'..=b'z')) as char)
                    .collect()
            })
            .collect();

        // Train and compress unique values with FSST
        let mut ctx = SESSION.create_execution_ctx();
        let unique_varbinview = VarBinViewArray::from_iter_str(unique_strings).into_array();
        let fsst_compressor = fsst_train_compressor(&unique_varbinview, &mut ctx).unwrap();
        let fsst_values = fsst_compress(&unique_varbinview, &fsst_compressor, &mut ctx).unwrap();

        // Create codes array (random indices into unique values)
        let codes: Vec<u32> = (0..NUM_VALUES)
            .map(|_| rng.random_range(0..num_unique as u32))
            .collect();
        let codes_array = PrimitiveArray::from_iter(codes).into_array();

        DictArray::try_new(codes_array, fsst_values.into_array(), &mut ctx)
            .unwrap()
            .into_array()
    }

    /// Create Dict <- FSST <- VarBin <- BitPacked encoding tree for strings
    /// Compress the VarBin offsets inside FSST with BitPacked
    #[expect(clippy::cast_possible_truncation)]
    pub fn dict_fsst_varbin_bp_string() -> ArrayRef {
        let mut rng = StdRng::seed_from_u64(45);

        // Create unique values (1% uniqueness = ~20 unique strings)
        let num_unique = ((NUM_VALUES as f64) * 0.01) as usize;
        let unique_strings: Vec<String> = (0..num_unique)
            .map(|_| {
                (0..8)
                    .map(|_| (rng.random_range(b'a'..=b'z')) as char)
                    .collect()
            })
            .collect();

        // Train and compress unique values with FSST
        let mut ctx = SESSION.create_execution_ctx();
        let unique_varbinview = VarBinViewArray::from_iter_str(unique_strings).into_array();
        let fsst_compressor = fsst_train_compressor(&unique_varbinview, &mut ctx).unwrap();
        let fsst = fsst_compress(&unique_varbinview, &fsst_compressor, &mut ctx).unwrap();

        // Compress the VarBin offsets with BitPacked
        let codes = fsst.codes();
        let offsets_prim = codes
            .offsets()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let offsets_bp = BitPacked::encode(&offsets_prim.into_array(), 20, &mut ctx).unwrap();

        // Rebuild VarBin with compressed offsets
        let compressed_codes = VarBinArray::try_new(
            offsets_bp.into_array(),
            codes.bytes().clone(),
            codes.dtype().clone(),
            codes
                .validity()
                .vortex_expect("FSST code validity should be derivable"),
            &mut ctx,
        )
        .unwrap();

        // Rebuild FSST with compressed codes
        let compressed_fsst = FSST::try_new_with_symbol_table(
            fsst.dtype().clone(),
            Arc::new(
                FSSTSymbolTable::new_padded(
                    fsst.padded_symbols().clone(),
                    fsst.padded_symbol_lengths().clone(),
                    fsst.n_symbols(),
                )
                .unwrap(),
            ),
            compressed_codes,
            fsst.uncompressed_lengths().clone(),
            &mut ctx,
        )
        .unwrap();

        // Create codes array (random indices into unique values)
        let dict_codes: Vec<u32> = (0..NUM_VALUES)
            .map(|_| rng.random_range(0..num_unique as u32))
            .collect();
        let codes_array = PrimitiveArray::from_iter(dict_codes).into_array();

        DictArray::try_new(codes_array, compressed_fsst.into_array(), &mut ctx)
            .unwrap()
            .into_array()
    }

    /// Create DateTimeParts <- FoR <- BitPacked encoding tree
    pub fn datetime_for_bp() -> ArrayRef {
        // Create timestamp data (microseconds since epoch)
        let mut rng = StdRng::seed_from_u64(123);
        let base_timestamp = 1_600_000_000_000_000i64; // Sept 2020 in microseconds
        let timestamps: Vec<i64> = (0..NUM_VALUES)
            .map(|_| base_timestamp + rng.random_range(0..86_400_000_000)) // Random times within a day
            .collect();

        let ts_array = PrimitiveArray::from_iter(timestamps).into_array();

        // Create TemporalArray with microsecond timestamps
        let temporal_array = TemporalArray::new_timestamp(ts_array, TimeUnit::Microseconds, None);

        // Split into days, seconds, subseconds
        let mut ctx = SESSION.create_execution_ctx();
        let parts = split_temporal(temporal_array.clone(), &mut ctx).unwrap();

        // Compress days with FoR <- BitPacked
        let days_prim = parts
            .days
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let days_for = FoR::encode(days_prim, &mut ctx).unwrap();
        let days_inner = days_for.encoded();
        let days_bp = BitPacked::encode(days_inner, 16, &mut ctx).unwrap();
        let compressed_days = FoR::try_new(days_bp.into_array(), global_reference(&days_for))
            .unwrap()
            .into_array();

        // Compress seconds with FoR <- BitPacked
        let seconds_prim = parts
            .seconds
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let seconds_for = FoR::encode(seconds_prim, &mut ctx).unwrap();
        let seconds_inner = seconds_for.encoded();
        let seconds_bp = BitPacked::encode(seconds_inner, 17, &mut ctx).unwrap();
        let compressed_seconds =
            FoR::try_new(seconds_bp.into_array(), global_reference(&seconds_for))
                .unwrap()
                .into_array();

        // Compress subseconds with FoR <- BitPacked
        let subseconds_prim = parts
            .subseconds
            .execute::<PrimitiveArray>(&mut ctx)
            .unwrap();
        let subseconds_for = FoR::encode(subseconds_prim, &mut ctx).unwrap();
        let subseconds_inner = subseconds_for.encoded();
        let subseconds_bp = BitPacked::encode(subseconds_inner, 20, &mut ctx).unwrap();
        let compressed_subseconds = FoR::try_new(
            subseconds_bp.into_array(),
            global_reference(&subseconds_for),
        )
        .unwrap()
        .into_array();

        DateTimeParts::try_new(
            DType::Extension(temporal_array.ext_dtype()),
            compressed_days,
            compressed_seconds,
            compressed_subseconds,
        )
        .unwrap()
        .into_array()
    }

    /// Create the DecimalByteParts <- Widen <- BitPacked encoding tree that the compressor builds
    /// for the golden `decimal_prices` column.
    pub fn dbp_bp_i32() -> ArrayRef {
        let mut rng = StdRng::seed_from_u64(115);
        let msp =
            PrimitiveArray::from_iter((0..NUM_VALUES).map(|_| rng.random_range(0..10_000_000i32)))
                .into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let msp_bp = BitPacked::encode(&msp, 24, &mut ctx).unwrap();

        let msp = WidenArray::try_new(
            msp_bp.into_array(),
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )
        .vortex_expect("benchmark MSP is narrower than i64")
        .into_array();

        DecimalByteParts::try_new(msp, DecimalDType::new(12, 2))
            .unwrap()
            .into_array()
    }
}

// Complex encoding tree benchmarks

#[derive(Copy, Clone)]
struct SetupFn {
    func: fn() -> ArrayRef,
    name: &'static str,
}

impl SetupFn {
    const fn new(func: fn() -> ArrayRef, name: &'static str) -> Self {
        Self { func, name }
    }
}

impl Deref for SetupFn {
    type Target = fn() -> ArrayRef;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl fmt::Display for SetupFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

/// Macro to construct the `SetupFn` wrapper.
macro_rules! setup_fn {
    ($func:path) => {
        // Stringify and split off the function name.
        // E.g.: `setup::for_bp_u64` => "for_bp_u64"
        SetupFn::new($func, stringify!($func).split("::").last().unwrap())
    };
}

/// Benchmark decompression of various encoding trees
#[divan::bench(
    args = [
        setup_fn!(setup::for_bp_u64),
        setup_fn!(setup::alp_for_bp_f64),
        setup_fn!(setup::dict_varbinview_string),
        setup_fn!(setup::runend_for_bp_u32),
        setup_fn!(setup::dict_fsst_varbin_string),
        setup_fn!(setup::dict_fsst_varbin_bp_string),
        setup_fn!(setup::datetime_for_bp),
        setup_fn!(setup::dbp_bp_i32),
    ]
)]
fn decompress(bencher: Bencher, setup_fn: SetupFn) {
    let compressed = setup_fn();
    mark_optimized(&compressed, &SESSION).unwrap();

    let nbytes = compressed.nbytes();

    with_byte_counter(bencher, nbytes)
        .with_inputs(|| (&compressed, SESSION.create_execution_ctx()))
        .bench_refs(|(a, ctx)| (**a).clone().execute::<Canonical>(ctx));
}
