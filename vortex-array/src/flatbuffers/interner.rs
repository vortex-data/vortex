// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hash::BuildHasher;
use std::hash::Hasher;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::UOffsetT;
use flatbuffers::UnionWIPOffset;
use flatbuffers::WIPOffset;
use itertools::Itertools;
use vortex_utils::aliases::DefaultHashBuilder;
use vortex_utils::aliases::hash_map::HashTable;

/// Writes each distinct string and vector once per [`FlatBufferBuilder`].
///
/// Serializers that also intern their tables bottom-up, by keying each table on the offsets of
/// its already interned children, get structural sharing of whole subtrees: equal subtrees have
/// equal offsets, and each key hashes in time proportional to its own fan-out.
///
/// Entries are keyed only by their offset and compared against the bytes already in the builder,
/// so the tables hold 4 bytes per entry instead of an owned copy. A hash collision costs one extra
/// comparison: entries are reused only on byte equality, so the output never depends on hash
/// values or the random seed.
///
/// One interner must only ever be used with one builder.
#[derive(Default)]
pub struct FlatBufferInterner {
    hasher: DefaultHashBuilder,
    strings: HashTable<UOffsetT>,
    bytes: HashTable<UOffsetT>,
    u32s: HashTable<UOffsetT>,
    offsets: HashTable<UOffsetT>,
}

impl FlatBufferInterner {
    /// Writes `s` as a string, or returns the offset of an equal string written before.
    pub fn write_string(&mut self, fbb: &mut FlatBufferBuilder<'_>, s: &str) -> UOffsetT {
        let hash = self.hasher.hash_one(s.as_bytes());
        let written = fbb.unfinished_data();
        if let Some(&offset) = self
            .strings
            .find(hash, |&o| written_bytes(written, o) == s.as_bytes())
        {
            return offset;
        }
        let offset = fbb.create_string(s).value();
        let written = fbb.unfinished_data();
        let hasher = &self.hasher;
        self.strings.insert_unique(hash, offset, |&o| {
            hasher.hash_one(written_bytes(written, o))
        });
        offset
    }

    /// Writes `bytes` as a `[ubyte]` vector, or returns the offset of an equal one written before.
    pub fn write_bytes(&mut self, fbb: &mut FlatBufferBuilder<'_>, bytes: &[u8]) -> UOffsetT {
        let hash = self.hasher.hash_one(bytes);
        let written = fbb.unfinished_data();
        if let Some(&offset) = self
            .bytes
            .find(hash, |&o| written_bytes(written, o) == bytes)
        {
            return offset;
        }
        let offset = fbb.create_vector(bytes).value();
        let written = fbb.unfinished_data();
        let hasher = &self.hasher;
        self.bytes.insert_unique(hash, offset, |&o| {
            hasher.hash_one(written_bytes(written, o))
        });
        offset
    }

    /// Writes `values` as a `[uint]` vector, or returns the offset of an equal one written before.
    pub fn write_u32s(&mut self, fbb: &mut FlatBufferBuilder<'_>, values: &[u32]) -> UOffsetT {
        let hash = hash_u32s(&self.hasher, values.iter().copied());
        let written = fbb.unfinished_data();
        if let Some(&offset) = self.u32s.find(hash, |&o| {
            written_u32s(written, o).eq(values.iter().copied())
        }) {
            return offset;
        }
        let offset = fbb.create_vector(values).value();
        let written = fbb.unfinished_data();
        let hasher = &self.hasher;
        self.u32s.insert_unique(hash, offset, |&o| {
            hash_u32s(hasher, written_u32s(written, o))
        });
        offset
    }

    /// Writes a vector of offsets to tables, strings or vectors, given as `WIPOffset::value`s, or
    /// returns the offset of an equal one written before.
    pub fn write_offsets(
        &mut self,
        fbb: &mut FlatBufferBuilder<'_>,
        offsets: &[UOffsetT],
    ) -> UOffsetT {
        let hash = hash_u32s(&self.hasher, offsets.iter().copied());
        let written = fbb.unfinished_data();
        if let Some(&offset) = self.offsets.find(hash, |&o| {
            written_offsets(written, o).eq(offsets.iter().copied())
        }) {
            return offset;
        }
        // The wire format of an offset vector does not depend on the type it points to.
        let typed = offsets
            .iter()
            .map(|&o| WIPOffset::<UnionWIPOffset>::new(o))
            .collect_vec();
        let offset = fbb.create_vector(&typed).value();
        let written = fbb.unfinished_data();
        let hasher = &self.hasher;
        self.offsets.insert_unique(hash, offset, |&o| {
            hash_u32s(hasher, written_offsets(written, o))
        });
        offset
    }
}

fn hash_u32s(hasher: &DefaultHashBuilder, values: impl Iterator<Item = u32>) -> u64 {
    let mut state = hasher.build_hasher();
    let mut len = 0usize;
    for value in values {
        state.write_u32(value);
        len += 1;
    }
    state.write_usize(len);
    state.finish()
}

// The helpers below read what the builder already wrote. They rely on:
// - the FlatBuffers wire format: strings and vectors are a little-endian u32 length followed by
//   the data, and offset vector elements are u32 offsets relative to their own position;
// - `WIPOffset::value` counting back from the end of the in-progress buffer, as documented;
// - `unfinished_data` ending at the end of that buffer (public API, but an implementation detail).
fn read_u32(written: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([
        written[at],
        written[at + 1],
        written[at + 2],
        written[at + 3],
    ])
}

/// The contents of a written string or `[ubyte]` vector. `offset` counts back from the end of the
/// builder, as `WIPOffset::value` does.
fn written_bytes(written: &[u8], offset: UOffsetT) -> &[u8] {
    let at = written.len() - offset as usize;
    let len = read_u32(written, at) as usize;
    &written[at + 4..at + 4 + len]
}

/// The elements of a written `[uint]` vector.
fn written_u32s(written: &[u8], offset: UOffsetT) -> impl Iterator<Item = u32> + '_ {
    let at = written.len() - offset as usize;
    (0..read_u32(written, at) as usize).map(move |i| read_u32(written, at + 4 + 4 * i))
}

/// Yields the targets of a written offset vector as `WIPOffset::value`s.
fn written_offsets(written: &[u8], offset: UOffsetT) -> impl Iterator<Item = UOffsetT> + '_ {
    let at = written.len() - offset as usize;
    (0..read_u32(written, at)).map(move |i| {
        let element = 4 + 4 * i;
        offset - element - read_u32(written, at + element as usize)
    })
}

#[cfg(test)]
mod tests {
    use flatbuffers::FlatBufferBuilder;
    use flatbuffers::ForwardsUOffset;
    use flatbuffers::Vector;
    use flatbuffers::WIPOffset;
    use vortex_error::VortexResult;

    use super::FlatBufferInterner;

    #[test]
    fn equal_values_share_one_offset() -> VortexResult<()> {
        let mut fbb = FlatBufferBuilder::new();
        let mut interner = FlatBufferInterner::default();

        let string = interner.write_string(&mut fbb, "abc");
        let bytes = interner.write_bytes(&mut fbb, b"abc");
        let u32s = interner.write_u32s(&mut fbb, &[1, 2, 3]);
        let offsets = interner.write_offsets(&mut fbb, &[string, bytes]);

        // Strings and byte vectors stay apart: a `[ubyte]` vector lacks the string terminator.
        assert_ne!(string, bytes);
        assert_eq!(interner.write_string(&mut fbb, "abc"), string);
        assert_eq!(interner.write_bytes(&mut fbb, b"abc"), bytes);
        assert_eq!(interner.write_u32s(&mut fbb, &[1, 2, 3]), u32s);
        assert_eq!(interner.write_offsets(&mut fbb, &[string, bytes]), offsets);
        assert_ne!(interner.write_u32s(&mut fbb, &[1, 2]), u32s);
        assert_ne!(interner.write_offsets(&mut fbb, &[bytes, string]), offsets);

        let root = WIPOffset::<Vector<ForwardsUOffset<&str>>>::new(
            interner.write_offsets(&mut fbb, &[string, string]),
        );
        fbb.finish_minimal(root);
        let strings = flatbuffers::root::<Vector<ForwardsUOffset<&str>>>(fbb.finished_data())?;
        assert_eq!(strings.iter().collect::<Vec<_>>(), ["abc", "abc"]);
        Ok(())
    }
}
