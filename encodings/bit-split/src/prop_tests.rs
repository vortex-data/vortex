// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Property tests for `BitSplit` round-trips, serde, scalar access, and compute ops.

use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::compute::conformance::hegel::draw_validity_for;
use vortex_array::compute::conformance::hegel::serialize_and_decode;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::layout::ptype_bit_width;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

const MAX_LEN: usize = 48;

fn draw_len(tc: &TestCase) -> usize {
    match tc.draw(gs::integers::<u8>().max_value(5)) {
        0 => 0,
        1 => 1,
        _ => tc.draw(gs::integers::<usize>().min_value(1).max_value(MAX_LEN)),
    }
}

fn draw_nullability(tc: &TestCase) -> Nullability {
    if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    }
}

fn draw_primitive(tc: &TestCase) -> PrimitiveArray {
    let len = draw_len(tc);
    let validity = draw_validity_for(tc, draw_nullability(tc), len);

    match tc.draw(gs::integers::<u8>().max_value(10)) {
        0 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<u8>()).min_size(len).max_size(len))),
            validity,
        ),
        1 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<i8>()).min_size(len).max_size(len))),
            validity,
        ),
        2 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<u16>()).min_size(len).max_size(len))),
            validity,
        ),
        3 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<i16>()).min_size(len).max_size(len))),
            validity,
        ),
        4 => {
            let bits = tc.draw(gs::vecs(gs::integers::<u16>()).min_size(len).max_size(len));
            let values: Vec<f16> = bits.into_iter().map(f16::from_bits).collect();
            PrimitiveArray::new(Buffer::from(values), validity)
        }
        5 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<u32>()).min_size(len).max_size(len))),
            validity,
        ),
        6 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<i32>()).min_size(len).max_size(len))),
            validity,
        ),
        7 => {
            let bits = tc.draw(gs::vecs(gs::integers::<u32>()).min_size(len).max_size(len));
            let values: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
            PrimitiveArray::new(Buffer::from(values), validity)
        }
        8 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<u64>()).min_size(len).max_size(len))),
            validity,
        ),
        9 => PrimitiveArray::new(
            Buffer::from(tc.draw(gs::vecs(gs::integers::<i64>()).min_size(len).max_size(len))),
            validity,
        ),
        _ => {
            let bits = tc.draw(gs::vecs(gs::integers::<u64>()).min_size(len).max_size(len));
            let values: Vec<f64> = bits.into_iter().map(f64::from_bits).collect();
            PrimitiveArray::new(Buffer::from(values), validity)
        }
    }
}

fn draw_partition(tc: &TestCase, ptype: PType) -> (u8, Vec<u8>) {
    let total_bits = ptype_bit_width(ptype);
    let rotate_left = tc.draw(gs::integers::<u8>().max_value(total_bits - 1));
    let max_parts = usize::from(total_bits).min(8);
    let part_count = tc.draw(gs::integers::<usize>().min_value(2).max_value(max_parts));

    let mut widths = Vec::with_capacity(part_count);
    let mut remaining = total_bits;
    for idx in 0..part_count - 1 {
        let min_for_rest = u8::try_from(part_count - 1 - idx).vortex_expect("part_count <= 8");
        let max_here = remaining - min_for_rest;
        let w = tc.draw(gs::integers::<u8>().min_value(1).max_value(max_here));
        widths.push(w);
        remaining -= w;
    }
    widths.push(remaining);
    (rotate_left, widths)
}

#[vortex_hegel::test(test_cases = 100, print_blob = true)]
fn test_bit_split_roundtrip_serde_and_ops(tc: TestCase) {
    let mut ctx = SESSION.create_execution_ctx();
    let baseline = draw_primitive(&tc);
    let (rotate_left, widths) = draw_partition(&tc, baseline.ptype());

    let encoded =
        BitSplit::split(&baseline, rotate_left, widths.clone(), &mut ctx).vortex_expect("split");
    let encoded_ref = encoded.into_array();

    let serde_decoded = serialize_and_decode(&encoded_ref, ctx.session()).vortex_expect("serde");
    let decoded_view = serde_decoded
        .as_opt::<BitSplit>()
        .vortex_expect("decoded BitSplit");
    assert_eq!(decoded_view.rotate_left(), rotate_left);
    assert_eq!(decoded_view.part_bit_widths(), widths.as_slice());

    check_encoding_roundtrip_and_ops(
        &tc,
        &encoded_ref,
        &baseline.into_array(),
        &EncodingCheckOptions::default(),
        &mut ctx,
    )
    .vortex_expect("roundtrip and ops");
}
