// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Metadata for the enum extension dtype.
//!
//! The metadata is the variant list in its serialized form. It is parsed only where the
//! variants themselves are needed, such as validation, display, and scalar unpacking.

use std::fmt;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_set::HashSet;

/// The format version written as the first metadata byte.
const FORMAT_VERSION: u8 = 0;

/// The ordered variant list of an enum dtype, held as its serialized bytes.
///
/// The bytes are one `u8` format version (`0`), then the variant count as a little-endian `u32`,
/// then each variant as a little-endian `u32` byte length followed by that many UTF-8 bytes, with
/// no trailing bytes. A storage code `i` means the `i`-th variant in this list.
///
/// ```text
/// +-------------+-----------+-----------+-----------+-----+-------------+-------------+
/// | version (1) | count (4) | len_0 (4) | bytes_0   | ... | len_n-1 (4) | bytes_n-1   |
/// +-------------+-----------+-----------+-----------+-----+-------------+-------------+
///   u8 = 0        u32 LE      u32 LE      len_0 B           u32 LE        len_n-1 B
/// ```
///
/// For example, the variants `["lo", "hi"]` encode as these 17 bytes:
///
/// ```text
/// 00 | 02 00 00 00 | 02 00 00 00 6c 6f | 02 00 00 00 68 69
/// ```
///
/// This format is a simple default rather than a match for any other system. Polars, for example,
/// writes its enum variants as ASCII `len;bytes` pairs. While `vortex.enum` is in the unstable
/// edition, the format may still change.
///
/// Every variant list has exactly one encoding, so equality and hashing on the bytes mean that
/// two enum dtypes are equal exactly when their variants are identical and in the same order.
/// Variants are unique, so two codes are equal exactly when their variants are equal. An empty
/// list is valid: its dtype holds only nulls.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EnumMetadata(Vec<u8>);

impl EnumMetadata {
    /// Encodes `variants` in their declared order.
    ///
    /// # Errors
    ///
    /// Returns an error if a variant repeats, or if the variant count or a variant's byte length
    /// exceeds `u32::MAX`.
    pub fn try_new(variants: impl IntoIterator<Item = impl AsRef<str>>) -> VortexResult<Self> {
        let mut bytes = vec![FORMAT_VERSION, 0, 0, 0, 0];
        let mut count = 0u32;
        for variant in variants {
            let variant = variant.as_ref().as_bytes();
            let len = u32::try_from(variant.len())?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(variant);
            count = count
                .checked_add(1)
                .ok_or_else(|| vortex_err!("enum variant count must fit in u32"))?;
        }
        bytes[1..5].copy_from_slice(&count.to_le_bytes());

        Self::try_from_bytes(bytes)
    }

    /// Wraps serialized metadata bytes after checking them.
    ///
    /// # Errors
    ///
    /// Returns an error unless the bytes follow the format described on [`EnumMetadata`] exactly,
    /// with valid UTF-8 and unique variants.
    pub fn try_from_bytes(bytes: Vec<u8>) -> VortexResult<Self> {
        validate(&bytes)?;

        Ok(Self(bytes))
    }

    /// Returns the serialized bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Returns the variants in declared order, so the `i`-th item is the variant of code `i`.
    pub fn variants(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        let (count, mut rest) =
            split_header(&self.0).vortex_expect("EnumMetadata bytes are validated at construction");

        (0..count).map(move |_| {
            split_variant(&mut rest)
                .vortex_expect("EnumMetadata bytes are validated at construction")
        })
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

/// Checks that `bytes` encode a list of unique UTF-8 variants with nothing after the last one.
pub(crate) fn validate(bytes: &[u8]) -> VortexResult<()> {
    let (count, mut rest) = split_header(bytes)?;

    // NB: Do not size this set from `count`, which is untrusted input. Each variant needs at
    // least its 4 length bytes, so truncated input fails before the loop runs long.
    let mut seen = HashSet::new();
    for _ in 0..count {
        let variant = split_variant(&mut rest)?;
        vortex_ensure!(
            seen.insert(variant),
            "enum variants must be unique, got {variant:?} more than once"
        );
    }

    vortex_ensure!(
        rest.is_empty(),
        "enum metadata must end after its last variant, got {} trailing bytes",
        rest.len()
    );

    Ok(())
}

/// Splits off the format version and the variant count, returning the count and the variants.
fn split_header(bytes: &[u8]) -> VortexResult<(u32, &[u8])> {
    let Some((&version, rest)) = bytes.split_first() else {
        vortex_bail!("enum metadata must start with a format version byte, got no bytes");
    };
    vortex_ensure_eq!(version, FORMAT_VERSION, "enum metadata format version");

    split_u32(rest)
}

/// Splits one length-prefixed variant off the front of `bytes`.
fn split_variant<'a>(bytes: &mut &'a [u8]) -> VortexResult<&'a str> {
    let (len, rest) = split_u32(bytes)?;
    let Some((variant, rest)) = rest.split_at_checked(usize::try_from(len)?) else {
        vortex_bail!(
            "enum variant must have the {len} bytes its length declares, got {}",
            rest.len()
        );
    };
    let variant = str::from_utf8(variant)
        .map_err(|error| vortex_err!("enum variant must be valid UTF-8, got {error}"))?;

    *bytes = rest;

    Ok(variant)
}

/// Splits a little-endian `u32` off the front of `bytes`.
fn split_u32(bytes: &[u8]) -> VortexResult<(u32, &[u8])> {
    let Some((value, rest)) = bytes.split_first_chunk() else {
        vortex_bail!(
            "enum metadata must have 4 bytes for a u32, got {}",
            bytes.len()
        );
    };

    Ok((u32::from_le_bytes(*value), rest))
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;

    use crate::EnumMetadata;

    /// Up to four unique variants of up to two characters, from an alphabet small enough that
    /// independent draws often share variants or lists.
    fn variants(tc: &TestCase) -> Vec<String> {
        tc.draw(
            gs::vecs(gs::text().alphabet("a雪").max_size(2))
                .max_size(4)
                .unique(true),
        )
    }

    fn check_round_trip(tc: &TestCase) -> VortexResult<()> {
        let left = variants(tc);
        let right = variants(tc);
        let left_metadata = EnumMetadata::try_new(&left)?;
        let right_metadata = EnumMetadata::try_new(&right)?;

        assert_eq!(left_metadata.variants().collect::<Vec<_>>(), left);
        assert_eq!(
            EnumMetadata::try_from_bytes(left_metadata.as_bytes().to_vec())?,
            left_metadata
        );
        assert_eq!(left_metadata == right_metadata, left == right);
        Ok(())
    }

    #[vortex_hegel::test(test_cases = 100, print_blob = true)]
    fn test_try_new_round_trips_variants(tc: TestCase) {
        check_round_trip(&tc).vortex_expect("enum metadata must round-trip its variant list");
    }

    #[rstest]
    #[case::no_variants(&[], &[0, 0, 0, 0, 0])]
    #[case::empty_string(&[""], &[0, 1, 0, 0, 0, 0, 0, 0, 0])]
    #[case::non_ascii(&["雪"], &[0, 1, 0, 0, 0, 3, 0, 0, 0, 0xe9, 0x9b, 0xaa])]
    #[case::doc_example(
        &["lo", "hi"],
        &[0, 2, 0, 0, 0, 2, 0, 0, 0, b'l', b'o', 2, 0, 0, 0, b'h', b'i'],
    )]
    fn test_try_new_writes_format(
        #[case] variants: &[&str],
        #[case] expected: &[u8],
    ) -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(variants)?;
        assert_eq!(metadata.as_bytes(), expected);
        assert_eq!(metadata.variants().collect::<Vec<_>>(), variants);
        Ok(())
    }

    #[test]
    fn test_try_new_rejects_duplicates() {
        let result = EnumMetadata::try_new(["a", "b", "a"]);
        assert!(result.is_err_and(|error| error.to_string().contains("must be unique")));
    }

    #[rstest]
    #[case::empty(&[], "format version byte")]
    #[case::unknown_version(&[1, 0, 0, 0, 0], "format version")]
    #[case::truncated_count(&[0, 0, 0], "4 bytes for a u32")]
    #[case::missing_variant(&[0, 1, 0, 0, 0], "4 bytes for a u32")]
    #[case::truncated_variant(&[0, 1, 0, 0, 0, 2, 0, 0, 0, b'a'], "the 2 bytes")]
    #[case::trailing_byte(&[0, 0, 0, 0, 0, 0], "1 trailing bytes")]
    #[case::invalid_utf8(&[0, 1, 0, 0, 0, 1, 0, 0, 0, 0xff], "valid UTF-8")]
    #[case::duplicate(&[0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "must be unique")]
    fn test_try_from_bytes_rejects_malformed(#[case] bytes: &[u8], #[case] expected: &str) {
        let result = EnumMetadata::try_from_bytes(bytes.to_vec());
        assert!(
            result.is_err_and(|error| error.to_string().contains(expected)),
            "expected an error containing {expected:?}"
        );
    }
}
