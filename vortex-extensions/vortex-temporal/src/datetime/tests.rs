// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Roundtrip tests for registered temporal DType metadata.
//!
//! These checks keep temporal extension registration covered across supported serializers.

use std::sync::Arc;

use hegel::TestCase;
use hegel::generators as gs;
#[cfg(feature = "serde")]
use serde::de::DeserializeSeed;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::proto::dtype as pb;
#[cfg(feature = "serde")]
use vortex_array::dtype::serde::DTypeSerde;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_array::flatbuffers::WriteFlatBufferExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::tests::common::SESSION;

fn draw_temporal_dtype(tc: &TestCase) -> DType {
    const UNITS: [TimeUnit; 4] = [
        TimeUnit::Nanoseconds,
        TimeUnit::Microseconds,
        TimeUnit::Milliseconds,
        TimeUnit::Seconds,
    ];
    const DATE_UNITS: [TimeUnit; 2] = [TimeUnit::Days, TimeUnit::Milliseconds];

    let nullability = if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };
    match tc.draw(gs::integers::<u8>().max_value(3)) {
        0 => {
            let unit = DATE_UNITS[tc.draw(gs::integers::<usize>().max_value(DATE_UNITS.len() - 1))];
            DType::Extension(Date::new(unit, nullability).erased())
        }
        1 => {
            let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
            DType::Extension(Duration::new(unit, nullability).erased())
        }
        2 => {
            let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
            DType::Extension(Time::new(unit, nullability).erased())
        }
        _ => {
            let unit = UNITS[tc.draw(gs::integers::<usize>().max_value(UNITS.len() - 1))];
            let time_zone: Option<Arc<str>> = match tc.draw(gs::integers::<u8>().max_value(2)) {
                0 => None,
                1 => Some(Arc::from("UTC")),
                _ => Some(Arc::from("America/New_York")),
            };
            DType::Extension(Timestamp::new_with_tz(unit, time_zone, nullability).erased())
        }
    }
}

fn assert_temporal_dtype_roundtrip(dtype: &DType) -> VortexResult<()> {
    let flatbuffer_bytes = dtype.write_flatbuffer_bytes()?;
    let from_flatbuffer = DType::from_flatbuffer(FlatBuffer::from(flatbuffer_bytes), &SESSION)?;
    let proto = pb::DType::try_from(dtype)?;
    let from_proto = DType::from_proto(&proto, &SESSION)?;

    assert_eq!(&from_flatbuffer, dtype);
    assert_eq!(&from_proto, dtype);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(dtype).expect("serialize temporal DType to JSON");
        let mut deserializer = serde_json::Deserializer::from_str(&json);
        let from_json = DTypeSerde::<DType>::new(&SESSION)
            .deserialize(&mut deserializer)
            .expect("deserialize temporal DType from JSON");
        assert_eq!(&from_json, dtype);
    }

    Ok(())
}

#[hegel::test(test_cases = 100)]
fn test_temporal_dtype_serde_roundtrips_registered_metadata(tc: TestCase) {
    let dtype = draw_temporal_dtype(&tc);
    assert_temporal_dtype_roundtrip(&dtype)
        .vortex_expect("registered temporal DTypes must roundtrip across supported formats");
}
