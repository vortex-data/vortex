// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::marker::PhantomData;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer;
use serde::de::Visitor;

use crate::Alignment;
use crate::Buffer;
use crate::BufferMut;
use crate::ByteBuffer;
use crate::ByteRepr;

/// Serializing raw storage requires every byte of each element to be initialized.
///
/// ```compile_fail,E0277
/// fn serializable<T: serde::Serialize>() {}
/// serializable::<vortex_buffer::Buffer<bool>>();
/// ```
impl<T> Serialize for Buffer<T>
where
    T: ByteRepr + Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(self.as_bytes())
    }
}

struct BufferVisitor<T> {
    _marker: PhantomData<T>,
}

impl<T> Default for BufferVisitor<T> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<'de, T> Visitor<'de> for BufferVisitor<T>
where
    T: ByteRepr + Deserialize<'de>,
{
    type Value = Buffer<T>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(formatter, "byte buffer")
    }

    fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if !v.len().is_multiple_of(size_of::<T>()) {
            return Err(E::invalid_length(
                v.len(),
                &"a whole number of buffer elements",
            ));
        }
        let bytes = ByteBuffer::copy_from_aligned(v, Alignment::of::<T>());
        Ok(Buffer::from_byte_buffer(bytes))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut buffer = seq
            .size_hint()
            .map(|hint| BufferMut::<T>::with_capacity(hint))
            .unwrap_or_default();

        while let Some(e) = seq.next_element()? {
            buffer.push(e);
        }

        Ok(buffer.freeze())
    }
}

/// Arbitrary bytes cannot be interpreted as a buffer of booleans.
///
/// ```compile_fail,E0277
/// fn deserializable<T: serde::de::DeserializeOwned>() {}
/// deserializable::<vortex_buffer::Buffer<bool>>();
/// ```
impl<'de, T> Deserialize<'de> for Buffer<T>
where
    T: ByteRepr + Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_byte_buf(BufferVisitor::<T>::default())
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde::de::value::BytesDeserializer;
    use serde::de::value::Error;

    use super::Buffer;

    #[test]
    fn reject_partial_buffer_element() {
        let input = BytesDeserializer::<Error>::new(&[1, 2, 3]);
        assert!(Buffer::<u16>::deserialize(input).is_err());
    }
}
