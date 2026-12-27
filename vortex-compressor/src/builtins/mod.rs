// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Built-in compression schemes that use only `vortex-array` encodings.
//!
//! These schemes produce arrays using types already in `vortex-array` ([`DictArray`], etc.) and
//! have no external encoding crate dependencies.
//!
//! [`DictArray`]: vortex_array::arrays::DictArray

use std::num::NonZeroU32;

use crate::scheme::EstimateVerdict;

mod dict;

pub use dict::BinaryDictScheme;
pub use dict::DecimalDictScheme;
pub use dict::FloatDictScheme;
pub use dict::IntDictScheme;
pub use dict::StringDictScheme;
pub use dict::float_dictionary_encode;
pub use dict::integer_dictionary_encode;

/// The verdict of a scheme that an exact count of the distinct values ruled out.
///
/// The count takes several times as long as encoding most chunks, and the outcome rarely changes
/// within a column, so the scheme is left out for many chunks.
pub const RULED_OUT_BY_DISTINCT_COUNT: EstimateVerdict = EstimateVerdict::SkipFor {
    chunks: match NonZeroU32::new(32) {
        Some(chunks) => chunks,
        None => unreachable!(),
    },
};
