// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Measures recursive deserialization without serialization, IO or value decompression.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_buffer::ByteBufferMut;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

#[divan::bench]
fn nested_dictionary(bencher: Bencher) {
    let mut ctx = SESSION.create_execution_ctx();
    let codes =
        PrimitiveArray::from_option_iter((0_u32..64).map(|i| (i % 7 != 0).then_some(i % 8)));
    let values = PrimitiveArray::from_option_iter([
        Some(41_i32),
        None,
        Some(-7),
        Some(93),
        Some(41),
        Some(0),
        None,
        Some(12),
    ]);
    let mut array = DictArray::try_new(codes.into_array(), values.into_array(), &mut ctx)
        .unwrap()
        .into_array();
    let sibling = PrimitiveArray::from_iter(100_i64..164).into_array();
    for _ in 0..4 {
        array = StructArray::from_fields(&[("sibling", sibling.clone()), ("nested", array)])
            .unwrap()
            .into_array();
    }

    let write_ctx = ArrayContext::empty();
    let mut blob = ByteBufferMut::empty();
    for buffer in array
        .serialize(&write_ctx, &SESSION, &SerializeOptions::default())
        .unwrap()
    {
        blob.extend_from_slice(buffer.as_ref());
    }
    let serialized = SerializedArray::try_from(blob.freeze()).unwrap();
    let read_ctx = ReadContext::new(write_ctx.to_ids());
    let dtype = array.dtype();
    let len = array.len();
    let decoded = serialized.decode(dtype, len, &read_ctx, &SESSION).unwrap();
    assert_arrays_eq!(decoded, array, &mut SESSION.create_execution_ctx());

    bencher
        .with_inputs(|| &serialized)
        .bench_refs(|serialized| serialized.decode(dtype, len, &read_ctx, &SESSION).unwrap());
}
