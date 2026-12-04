// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Metadata for the enum extension dtype.
//!
//! Owns [`EnumMetadata`], its uniqueness and `u32`-bound validation, and its protobuf wire
//! encoding. Storage dtype and scalar unpacking live in `vtable`.

use std::fmt;

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_set::HashSet;

/// Protobuf wire representation of [`EnumMetadata`].
#[derive(Clone, prost::Message)]
struct EnumMetadataProto {
    /// The ordered list of unique UTF-8 variant names.
    #[prost(string, repeated, tag = "1")]
    variants: Vec<String>,
}

/// The ordered variant list of an enum dtype.
///
/// A storage code `i` means the `i`-th variant in this list. Variants are unique, so two codes
/// are equal exactly when their variants are equal. An empty list is valid: its dtype holds only
/// nulls.
///
/// On the wire, the metadata is a Protocol Buffers message with a single
/// `repeated string variants = 1` field so new optional fields can be added later without
/// breaking older readers. While `vortex.enum` is in the unstable edition, the wire format may
/// still change.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EnumMetadata {
    /// Declared variant names in code order. Every entry is unique and the length fits in `u32`,
    /// both established at construction by [`validate_variants`].
    variants: Vec<String>,
}

impl EnumMetadata {
    /// Builds enum metadata from `variants` in their declared order.
    ///
    /// # Errors
    ///
    /// Returns an error if a variant repeats or if the variant count exceeds `u32::MAX`.
    pub fn try_new(variants: impl IntoIterator<Item = impl AsRef<str>>) -> VortexResult<Self> {
        let variants: Vec<String> = variants
            .into_iter()
            .map(|variant| variant.as_ref().to_owned())
            .collect();
        validate_variants(&variants)?;

        Ok(Self { variants })
    }

    /// Returns the number of variants.
    pub fn len(&self) -> usize {
        self.variants.len()
    }

    /// Returns `true` if there are no variants.
    pub fn is_empty(&self) -> bool {
        self.variants.is_empty()
    }

    /// Returns the variant at `code`, if it is in bounds.
    pub fn get(&self, code: usize) -> Option<&str> {
        self.variants.get(code).map(String::as_str)
    }

    /// Returns the variants in declared order, so the `i`-th item is the variant of code `i`.
    pub fn variants(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.variants.iter().map(String::as_str)
    }

    /// Encodes the metadata to its protobuf wire bytes.
    pub(crate) fn encode(&self) -> Vec<u8> {
        EnumMetadataProto {
            variants: self.variants.clone(),
        }
        .encode_to_vec()
    }

    /// Decodes protobuf wire bytes and validates the variant list.
    pub(crate) fn decode(bytes: &[u8]) -> VortexResult<Self> {
        let proto = EnumMetadataProto::decode(bytes)
            .map_err(|err| vortex_err!("invalid enum metadata protobuf: {err}"))?;
        validate_variants(&proto.variants)?;

        Ok(Self {
            variants: proto.variants,
        })
    }

    /// Checks that the variant list is valid.
    pub(crate) fn validate(&self) -> VortexResult<()> {
        validate_variants(&self.variants)
    }
}

impl fmt::Display for EnumMetadata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, variant) in self.variants().enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            write!(f, "\"{}\"", variant.escape_debug())?;
        }

        Ok(())
    }
}

/// Checks that `variants` fit in `u32` codes and contain no duplicates.
fn validate_variants(variants: &[String]) -> VortexResult<()> {
    vortex_ensure!(
        u32::try_from(variants.len()).is_ok(),
        "enum variant count must fit in u32, got {}",
        variants.len(),
    );

    let mut seen = HashSet::with_capacity(variants.len());
    for variant in variants {
        vortex_ensure!(
            seen.insert(variant.as_str()),
            "enum variants must be unique, got duplicate {variant:?}",
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hash;
    use std::hash::Hasher;

    use hegel::TestCase;
    use hegel::generators as gs;
    use prost::Message;
    use rstest::rstest;
    use vortex_error::VortexResult;

    use super::EnumMetadataProto;
    use crate::EnumMetadata;

    fn hash_of(value: &impl Hash) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);

        hasher.finish()
    }

    #[vortex_hegel::test(test_cases = 64)]
    fn test_metadata_roundtrip_and_equality(tc: TestCase) {
        let left: Vec<String> = tc
            .draw(gs::hashsets(gs::text()).max_size(16))
            .into_iter()
            .collect();
        let right: Vec<String> = tc
            .draw(gs::hashsets(gs::text()).max_size(16))
            .into_iter()
            .collect();

        let left_metadata = EnumMetadata::try_new(&left).unwrap();
        let right_metadata = EnumMetadata::try_new(&right).unwrap();
        let decoded = EnumMetadata::decode(&left_metadata.encode()).unwrap();

        assert_eq!(decoded, left_metadata);
        assert_eq!(left_metadata.variants().collect::<Vec<_>>(), left);
        assert_eq!(left_metadata == right_metadata, left == right);
        if left == right {
            assert_eq!(hash_of(&left_metadata), hash_of(&right_metadata));
        }
    }

    #[test]
    fn test_empty_variants_roundtrip() -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(Vec::<&str>::new())?;

        assert!(metadata.is_empty());
        assert_eq!(metadata.len(), 0);
        assert_eq!(metadata.variants().len(), 0);

        let bytes = metadata.encode();
        assert!(bytes.is_empty());
        assert_eq!(EnumMetadata::decode(&bytes)?, metadata);

        Ok(())
    }

    #[test]
    fn test_proto_wire_bytes() -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(["lo", "hi"])?;

        // Field 1, wire type 2 (length-delimited) = 0x0a.
        assert_eq!(
            metadata.encode(),
            [0x0a, 0x02, b'l', b'o', 0x0a, 0x02, b'h', b'i'],
        );

        Ok(())
    }

    #[test]
    fn test_decode_ignores_unknown_fields() -> VortexResult<()> {
        let mut bytes = EnumMetadata::try_new(["a", "b"])?.encode();

        // Append unknown field 2, wire type 0 (varint) = (2 << 3) | 0 = 0x10, value 1.
        bytes.extend_from_slice(&[0x10, 0x01]);

        let decoded = EnumMetadata::decode(&bytes)?;
        assert_eq!(decoded.variants().collect::<Vec<_>>(), vec!["a", "b"]);

        Ok(())
    }

    #[test]
    fn test_try_new_rejects_duplicate_variants() {
        let result = EnumMetadata::try_new(["a", "b", "a"]);

        assert!(result.is_err_and(|error| error.to_string().contains("must be unique")));
    }

    #[test]
    fn test_decode_rejects_duplicate_variants() {
        let bytes = EnumMetadataProto {
            variants: vec!["a".to_owned(), "a".to_owned()],
        }
        .encode_to_vec();

        let result = EnumMetadata::decode(&bytes);
        assert!(result.is_err_and(|error| error.to_string().contains("must be unique")));
    }

    #[rstest]
    #[case::truncated_varint(&[0x0a, 0x80],             "invalid enum metadata protobuf")]
    #[case::truncated_string(&[0x0a, 0x04, b'a', b'b'], "invalid enum metadata protobuf")]
    #[case::invalid_utf8(    &[0x0a, 0x02, 0xff, 0xfe], "invalid enum metadata protobuf")]
    fn test_decode_rejects_malformed(#[case] bytes: &[u8], #[case] expected: &str) {
        let result = EnumMetadata::decode(bytes);

        assert!(result.is_err_and(|error| error.to_string().contains(expected)));
    }
}
