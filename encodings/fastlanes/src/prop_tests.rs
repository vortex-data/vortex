// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use num_traits::Bounded;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::generate::primitive_arrays;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BitPackedData;
use crate::Delta;
use crate::FL_CHUNK_SIZE;
use crate::FoR;
use crate::RLE;
use crate::bitpack_compress::bitpack_encode;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    crate::initialize(&session);
    session
});

pub(crate) const INT_PTYPES: [PType; 8] = [
    PType::U8,
    PType::U16,
    PType::U32,
    PType::U64,
    PType::I8,
    PType::I16,
    PType::I32,
    PType::I64,
];

const RLE_PTYPES: [PType; 10] = [
    PType::U8,
    PType::U16,
    PType::U32,
    PType::U64,
    PType::I8,
    PType::I16,
    PType::I32,
    PType::I64,
    PType::F32,
    PType::F64,
];

const FL_MAX_LEN: usize = FL_CHUNK_SIZE + 56;

pub(crate) fn draw_int_ptype(tc: &TestCase) -> PType {
    tc.draw(gs::sampled_from(&INT_PTYPES))
}

fn clear_sign_bits<T: NativePType + Bounded + BitAnd<Output = T> + Copy>(
    values: &[T],
    validity: Validity,
) -> PrimitiveArray {
    let mask = T::max_value();
    PrimitiveArray::new(
        Buffer::from_iter(values.iter().map(|&v| v & mask)),
        validity,
    )
}

fn check_bitpacked(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = tc.draw(primitive_arrays(&INT_PTYPES, FL_MAX_LEN));
    let ptype = prim.ptype();
    // BitPacked requires non-negative signed values.
    let prim = if ptype.is_signed_int() {
        let validity = prim.validity()?;
        match_each_integer_ptype!(ptype, |T| {
            clear_sign_bits(prim.as_slice::<T>(), validity)
        })
    } else {
        prim
    };
    let len = prim.len();
    let max_valid_bw = (ptype.byte_width() * 8) as u8 - 1;

    let encoded = if len > 0 && tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        let num_blocks = len.div_ceil(FL_CHUNK_SIZE);
        let bws: Vec<u8> = (0..num_blocks)
            .map(|_| tc.draw(gs::integers::<u8>().max_value(max_valid_bw)))
            .collect();
        BitPackedData::encode_blocked(&prim.clone().into_array(), &bws, &mut ctx)?.into_array()
    } else {
        let bw = tc.draw(gs::integers::<u8>().max_value(max_valid_bw));
        bitpack_encode(&prim, bw, None, &mut ctx)?.into_array()
    };

    check_encoding_roundtrip_and_ops(
        tc,
        &encoded,
        &prim.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
}

fn check_delta(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = tc.draw(primitive_arrays(&INT_PTYPES, FL_MAX_LEN));
    let encoded = Delta::try_from_primitive_array(&prim, &mut ctx)?.into_array();

    check_encoding_roundtrip_and_ops(
        tc,
        &encoded,
        &prim.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
}

fn check_for(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = tc.draw(primitive_arrays(&INT_PTYPES, FL_MAX_LEN));
    let ptype = prim.ptype();
    let has_valid = prim
        .validity()?
        .execute_mask(prim.len(), &mut ctx)?
        .true_count()
        > 0;
    let encoded = if !has_valid {
        let zero = Scalar::default_value(&DType::Primitive(ptype, Nullability::NonNullable))
            .cast(prim.dtype())?;
        FoR::try_new(prim.clone().into_array(), zero)?.into_array()
    } else if tc.draw(gs::booleans()) {
        FoR::encode(prim.clone(), &mut ctx)?.into_array()
    } else {
        FoR::encode_chunked(prim.clone(), &mut ctx)?.into_array()
    };

    check_encoding_roundtrip_and_ops(
        tc,
        &encoded,
        &prim.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
}

fn check_rle(tc: &TestCase) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let prim = tc.draw(primitive_arrays(&RLE_PTYPES, FL_MAX_LEN));
    let encoded = RLE::encode(prim.as_view(), &mut ctx)?.into_array();

    check_encoding_roundtrip_and_ops(
        tc,
        &encoded,
        &prim.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
}

#[vortex_hegel::test(test_cases = 30, print_blob = true)]
fn test_bitpacked_hegel_encoding_harness(tc: TestCase) {
    check_bitpacked(&tc).vortex_expect("BitPacked harness check");
}

#[vortex_hegel::test(test_cases = 30, print_blob = true)]
fn test_delta_hegel_encoding_harness(tc: TestCase) {
    check_delta(&tc).vortex_expect("Delta harness check");
}

#[vortex_hegel::test(test_cases = 30, print_blob = true)]
fn test_for_hegel_encoding_harness(tc: TestCase) {
    check_for(&tc).vortex_expect("FoR harness check");
}

#[vortex_hegel::test(test_cases = 30, print_blob = true)]
fn test_rle_hegel_encoding_harness(tc: TestCase) {
    check_rle(&tc).vortex_expect("RLE harness check");
}
