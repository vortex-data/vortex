// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Hegel property-test generators for UUID

use hegel::TestCase;
use hegel::generators as gs;
use uuid::Builder;
use uuid::Variant;
use uuid::Version;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_error::VortexExpect;

use crate::Uuid;
use crate::UuidMetadata;
use crate::vtable::UUID_BYTE_LEN;

/// possible UUID options
const VERSIONS: [Version; 10] = [
    Version::Nil,
    Version::Mac,
    Version::Dce,
    Version::Md5,
    Version::Random,
    Version::Sha1,
    Version::SortMac,
    Version::SortRand,
    Version::Custom,
    Version::Max,
];

/// "bytes" with version and variant bits
/// "version" is the UUID version.
pub fn with_version(bytes: [u8; UUID_BYTE_LEN], version: Version) -> [u8; UUID_BYTE_LEN] {
    match version {
        Version::Nil => [0; UUID_BYTE_LEN],
        Version::Max => [0xff; UUID_BYTE_LEN],
        _ => Builder::from_bytes(bytes)
            .with_version(version)
            .with_variant(Variant::RFC4122)
            .into_uuid()
            .into_bytes(),
    }
}

/// Hegel UUID Version
#[hegel::composite]
pub fn uuid_versions(tc: &TestCase) -> Version {
    tc.draw(gs::sampled_from(VERSIONS.as_slice()))
}

/// Hegel UuidMetadata
#[hegel::composite]
pub fn uuid_metadata(tc: &TestCase) -> UuidMetadata {
    let version = tc.draw(gs::optional(uuid_versions()));
    UuidMetadata { version }
}

/// Hegel UUID
#[hegel::composite]
pub fn uuid_dtypes(tc: &TestCase) -> ExtDType<Uuid> {
    let metadata = tc.draw(uuid_metadata());
    let nullability = tc.draw(gs::default::<Nullability>());
    ExtDType::try_new(metadata, nullability).vortex_expect("every UUID metadata value is valid")
}

/// Hegel UUID with a version.
#[hegel::composite]
pub fn uuid_values(tc: &TestCase, version: Option<Version>) -> uuid::Uuid {
    let drawn = tc.draw(gs::binary().min_size(UUID_BYTE_LEN).max_size(UUID_BYTE_LEN));
    let mut bytes = [0; UUID_BYTE_LEN];
    bytes.copy_from_slice(&drawn);
    uuid::Uuid::from_bytes(version.map_or(bytes, |version| with_version(bytes, version)))
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use vortex_error::VortexExpect;

    use super::uuid_dtypes;
    use super::uuid_values;
    use crate::vtable::check_version;

    #[vortex_hegel::test(print_blob = true)]
    fn values_satisfy_dtype_version(tc: TestCase) {
        let dtype = tc.draw(uuid_dtypes());
        let value = tc.draw(uuid_values(dtype.metadata().version));
        check_version(value, dtype.metadata()).vortex_expect("generated UUID");
    }
}
