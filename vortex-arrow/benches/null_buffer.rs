// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use divan::Bencher;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use vortex_arrow::to_null_buffer;
use vortex_buffer::BitBuffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_mask::Mask;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

#[divan::bench(args = [13, 16_384, 1_048_576])]
fn export_validity(bencher: Bencher, len: usize) {
    let offset = 3;
    // The tiny slice retains an oversized backing; larger masks have no excess backing.
    let backing_len = if len == 13 {
        8192
    } else {
        (offset + len).div_ceil(8)
    };
    let bytes: Vec<u8> = (0..=u8::MAX)
        .cycle()
        .take(backing_len)
        .map(|i| i.wrapping_mul(37).wrapping_add(19))
        .collect();
    let expected: Vec<bool> = (offset..offset + len)
        .map(|i| bytes[i / 8] & (1 << (i % 8)) != 0)
        .collect();
    let expected_nulls = expected.iter().filter(|&&valid| !valid).count();
    let bits = BitBuffer::new(ByteBuffer::from(bytes), backing_len * 8).slice(offset..offset + len);
    let mask = Mask::from_buffer(bits);
    let exported = to_null_buffer(mask.clone()).vortex_expect("fixture contains nulls");
    assert_eq!(exported.null_count(), expected_nulls);
    assert_eq!(exported.iter().collect::<Vec<_>>(), expected);

    bencher
        .with_inputs(|| mask.clone())
        .input_counter(|mask| ItemsCount::new(mask.len()))
        .bench_values(to_null_buffer);
}
