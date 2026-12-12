// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use uuid::Version;
use vortex::encodings::uuid::Uuid;
use vortex::encodings::uuid::UuidMetadata;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::fixtures::FlatLayoutFixture;

const UUID_BYTE_LEN: u32 = 16;

// Deterministic UUID values across versions (nil, v4, v7, max).
const UUID_NIL: [u8; 16] = [0x00; 16];
const UUID_MAX: [u8; 16] = [0xff; 16];
const UUID_V4_A: [u8; 16] = [
    0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44, 0x00, 0x00,
];
const UUID_V4_B: [u8; 16] = [
    0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x41, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8,
];
const UUID_V4_C: [u8; 16] = [
    0x9b, 0x1d, 0xeb, 0x4d, 0x3b, 0x7d, 0x4b, 0xad, 0x9b, 0xdd, 0x2b, 0x0d, 0x7b, 0x3d, 0xcb, 0x6d,
];
const UUID_V4_D: [u8; 16] = [
    0xf4, 0x7a, 0xc1, 0x0b, 0x58, 0xcc, 0x43, 0x72, 0xa5, 0x67, 0x0e, 0x02, 0xb2, 0xc3, 0xd4, 0x79,
];
const UUID_V7_A: [u8; 16] = [
    0x01, 0x8f, 0x4e, 0x7c, 0x8a, 0x00, 0x70, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
];
const UUID_V7_B: [u8; 16] = [
    0x01, 0x8f, 0x4e, 0x7c, 0x8a, 0x01, 0x70, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
];
const UUID_V7_C: [u8; 16] = [
    0x01, 0x8f, 0x4e, 0x7c, 0x8a, 0x02, 0x70, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
];

pub struct UuidFixture;

impl FlatLayoutFixture for UuidFixture {
    fn name(&self) -> &str {
        "uuid.vortex"
    }

    fn description(&self) -> &str {
        "UUID extension arrays (non-nullable, nullable, and versioned)"
    }

    fn expected_encodings(&self) -> Vec<ArrayId> {
        vec![Extension.id()]
    }

    fn required_dtypes(&self) -> Vec<ExtId> {
        vec![ExtVTable::id(&Uuid)]
    }

    fn build(&self, _ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let non_nullable =
            ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::NonNullable)?.erased();
        let nullable =
            ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::Nullable)?.erased();
        let v4_dtype = ExtDType::<Uuid>::try_new(
            UuidMetadata {
                version: Some(Version::Random),
            },
            Nullability::NonNullable,
        )?
        .erased();
        let v7_nullable_dtype = ExtDType::<Uuid>::try_new(
            UuidMetadata {
                version: Some(Version::SortRand),
            },
            Nullability::Nullable,
        )?
        .erased();

        let uuids = ExtensionArray::try_new(
            non_nullable,
            FixedSizeBinaryArray::from_iter(
                [UUID_NIL, UUID_V4_A, UUID_V7_A, UUID_MAX],
                UUID_BYTE_LEN,
            )
            .into_array(),
        )?
        .into_array();

        let nullable_uuids = ExtensionArray::try_new(
            nullable,
            FixedSizeBinaryArray::from_option_iter(
                [Some(UUID_V4_A), None, Some(UUID_V7_B), Some(UUID_NIL)],
                UUID_BYTE_LEN,
            )
            .into_array(),
        )?
        .into_array();

        let uuids_v4 = ExtensionArray::try_new(
            v4_dtype,
            FixedSizeBinaryArray::from_iter(
                [UUID_V4_A, UUID_V4_B, UUID_V4_C, UUID_V4_D],
                UUID_BYTE_LEN,
            )
            .into_array(),
        )?
        .into_array();

        let nullable_uuids_v7 = ExtensionArray::try_new(
            v7_nullable_dtype,
            FixedSizeBinaryArray::from_option_iter(
                [Some(UUID_V7_A), Some(UUID_V7_B), None, Some(UUID_V7_C)],
                UUID_BYTE_LEN,
            )
            .into_array(),
        )?
        .into_array();

        let arr = StructArray::try_new(
            FieldNames::from(["uuids", "nullable_uuids", "uuids_v4", "nullable_uuids_v7"]),
            vec![uuids, nullable_uuids, uuids_v4, nullable_uuids_v7],
            4,
            Validity::NonNullable,
        )?;
        Ok(arr.into_array())
    }
}
