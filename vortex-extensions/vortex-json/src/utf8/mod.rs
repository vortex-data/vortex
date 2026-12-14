// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validated conversions between UTF-8 text and the [`Json`](crate::Json) type.
//!
//! Both directions validate the JSON grammar and keep the original text, including number
//! spelling, key order, and whitespace. A round trip validates the text once.

use prost::Message;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_error::VortexResult;

mod from_utf8;
pub use from_utf8::Utf8ToJson;
pub use from_utf8::utf8_to_json;

mod to_utf8;
pub use to_utf8::JsonToUtf8;
pub use to_utf8::json_to_utf8;

mod validate;
use validate::validate_json_array;
use validate::validate_json_scalar;

/// Decodes protobuf `Empty` so unknown fields can be skipped and malformed bytes fail.
fn deserialize_options(metadata: &[u8]) -> VortexResult<EmptyOptions> {
    <()>::decode(metadata)?;
    Ok(EmptyOptions)
}

#[cfg(test)]
mod tests;
