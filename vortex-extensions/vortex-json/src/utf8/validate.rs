// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! JSON grammar validation for UTF-8 scalars and arrays.
//!
//! Shared by [`Utf8ToJson`](super::Utf8ToJson) and [`JsonToUtf8`](super::JsonToUtf8) to verify
//! RFC 8259 grammar without decoding into semantic values. Validation preserves constants and
//! stops before mutating or normalizing the text; dictionary pushdown is handled by `Dict`.

use serde::de::IgnoredAny;
use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::scalar::Scalar;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

/// The number of bytes of an invalid value that its error message quotes.
///
/// The limit keeps long documents from dominating the error message.
const QUOTED_PREFIX_BYTES: usize = 64;

/// Validates a UTF-8 constant once for all rows.
pub(super) fn validate_json_scalar(text: &Scalar) -> VortexResult<()> {
    if let Some(value) = text.as_utf8().value() {
        validate_json(value.as_bytes())?;
    }

    Ok(())
}

/// Validates the non-null rows of `text` and returns the validated text.
///
/// Constants validate once and stay constant.
pub(super) fn validate_json_array(
    text: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match text.execute::<Columnar>(ctx)? {
        Columnar::Constant(constant) => {
            validate_json_scalar(constant.scalar())?;
            Ok(constant.into_array())
        }
        Columnar::Canonical(canonical) => {
            let text = canonical.into_varbinview();
            validate_varbinview(&text, ctx)?;
            Ok(text.into_array())
        }
    }
}

/// Validates every non-null row of `text`.
fn validate_varbinview(text: &VarBinViewArray, ctx: &mut ExecutionCtx) -> VortexResult<()> {
    vortex_ensure!(
        text.as_array().is_host(),
        "JSON text validation requires host-resident buffers"
    );

    let validity = text.validity()?.execute_mask(text.len(), ctx)?;
    if validity.all_false() {
        return Ok(());
    }

    let views = text.resolved_views();
    let all_views = views.views();

    match validity.values() {
        None => {
            for view in all_views {
                validate_json(views.view_bytes(view))?;
            }
        }
        Some(valid) => {
            for index in valid.bit_buffer().set_indices() {
                validate_json(views.view_bytes(&all_views[index]))?;
            }
        }
    }

    Ok(())
}

/// Validates that `value` holds one complete JSON document.
///
/// [`IgnoredAny`] checks the JSON grammar without decoding the value. The UTF-8 dtype guarantees
/// that the input is valid UTF-8.
///
/// The error identifies the value by its prefix and length. A chunk or dictionary can supply
/// values without their original row positions.
fn validate_json(value: &[u8]) -> VortexResult<()> {
    let Err(error) = serde_json::from_slice::<IgnoredAny>(value) else {
        return Ok(());
    };

    // The first chunk leaves out any character cut by the byte limit.
    let prefix = value[..value.len().min(QUOTED_PREFIX_BYTES)]
        .utf8_chunks()
        .next()
        .map_or("", |chunk| chunk.valid());
    let ellipsis = if prefix.len() < value.len() {
        "..."
    } else {
        ""
    };

    Err(VortexError::external(error).with_context(format!(
        "Expected one JSON document, got {prefix:?}{ellipsis} ({} bytes)",
        value.len()
    )))
}
