// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Storage claims and metadata round trips for temporal dtypes.

use hegel::TestCase;
#[cfg(feature = "serde")]
use serde::de::DeserializeSeed;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::proto::dtype as pb;
#[cfg(feature = "serde")]
use vortex_array::dtype::serde::DTypeSerde;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
#[cfg(feature = "serde")]
use vortex_error::vortex_err;

use crate::hegel::temporal_dtypes;
use crate::tests::common::SESSION;

#[vortex_hegel::test]
fn temporal_types_claim_ord(tc: TestCase) {
    let dtype = tc.draw(temporal_dtypes());

    assert!(dtype.holds(Claim::Ord));
    assert!(dtype.holds(Claim::Eq));
}

#[track_caller]
fn assert_temporal_dtype_roundtrip(dtype: &DType) -> VortexResult<()> {
    let flatbuffer_bytes = dtype.write_flatbuffer_bytes()?;
    let from_flatbuffer = DType::from_flatbuffer(FlatBuffer::from(flatbuffer_bytes), &SESSION)?;
    let proto = pb::DType::try_from(dtype)?;
    let from_proto = DType::from_proto(&proto, &SESSION)?;

    assert_eq!(&from_flatbuffer, dtype);
    assert_eq!(&from_proto, dtype);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(dtype)
            .map_err(|err| vortex_err!("serialize temporal DType to JSON: {err}"))?;
        let mut deserializer = serde_json::Deserializer::from_str(&json);
        let from_json = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut deserializer)
            .map_err(|err| vortex_err!("deserialize temporal DType from JSON: {err}"))?;
        assert_eq!(&from_json, dtype);
    }

    Ok(())
}

#[vortex_hegel::test]
fn test_temporal_dtype_serde_roundtrips_registered_metadata(tc: TestCase) {
    let dtype = tc.draw(temporal_dtypes());
    assert_temporal_dtype_roundtrip(&dtype)
        .vortex_expect("registered temporal DTypes must roundtrip across supported formats");
}
