// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub(crate) fn draw(seed: u64, path: &str, range: &str, ordinal: u64) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in path
        .bytes()
        .chain([0])
        .chain(range.bytes())
        .chain(seed.to_le_bytes())
        .chain(ordinal.to_le_bytes())
    {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d049bb133111eb);
    hash ^= hash >> 31;
    hash
}
