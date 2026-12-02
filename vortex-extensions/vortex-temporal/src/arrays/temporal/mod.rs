// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Typed wrappers for temporal extension arrays.
//!
//! [`TemporalData`] gives date, time, and timestamp arrays a shared storage interface. The extension
//! dtype retains each type's unit and metadata while the underlying array stores numeric values.

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_error::VortexError;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use crate::datetime::AnyTemporal;
use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::TemporalMetadata;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;

/// An array wrapper for primitive values that have an associated temporal meaning.
///
/// This is a wrapper around extension arrays with numeric storage. The extension dtype records the
/// unit and metadata for timestamps, dates, durations, and times of day. Date values are counts
/// relative to the Unix epoch; time values are counts since midnight.
///
/// ## Arrow compatibility
///
/// TemporalData can be created from Arrow arrays containing the following datatypes:
/// * `Time32`
/// * `Time64`
/// * `Timestamp`
/// * `Date32`
/// * `Date64`
///
/// Anything that can be constructed and held in a `TemporalData` can also be zero-copy converted
/// back to the relevant Arrow datatype.
#[derive(Clone, Debug)]
pub struct TemporalData {
    /// The underlying Vortex extension array holding all the numeric values.
    ext: ExtensionArray,
}

/// Type alias for backward compatibility.
pub type TemporalArray = TemporalData;

impl TemporalData {
    /// Create a new `TemporalData` holding i32 day offsets or i64 millisecond offsets relative to
    /// the Unix epoch.
    ///
    /// Millisecond date values must represent whole days when used as dates. This constructor
    /// validates the unit and storage type, but does not validate day alignment; callers must
    /// ensure millisecond values are divisible by 86,400,000.
    ///
    /// This is equivalent to the data described by either of the `Date32` or `Date64` data types
    /// from Arrow.
    ///
    /// # Panics
    ///
    /// If the time unit is milliseconds, and the array is not of primitive I64 type, it panics.
    ///
    /// If the time unit is days, and the array is not of primitive I32 type, it panics.
    ///
    /// If any other time unit is provided, it panics.
    pub fn new_date(array: ArrayRef, time_unit: TimeUnit) -> Self {
        Self {
            ext: ExtensionArray::new(
                Date::new(time_unit, array.dtype().nullability()).erased(),
                array,
            ),
        }
    }

    /// Create a new `TemporalData` holding one of the following values:
    ///
    /// * `i32` values representing seconds since midnight
    /// * `i32` values representing milliseconds since midnight
    /// * `i64` values representing microseconds since midnight
    /// * `i64` values representing nanoseconds since midnight
    ///
    /// Note, this is equivalent to the set of values represented by the Time32 or Time64 types
    /// from Arrow.
    ///
    /// # Panics
    ///
    /// If the time unit is seconds, and the array is not of primitive I32 type, it panics.
    ///
    /// If the time unit is milliseconds, and the array is not of primitive I32 type, it panics.
    ///
    /// If the time unit is microseconds, and the array is not of primitive I64 type, it panics.
    ///
    /// If the time unit is nanoseconds, and the array is not of primitive I64 type, it panics.
    pub fn new_time(array: ArrayRef, time_unit: TimeUnit) -> Self {
        Self {
            ext: ExtensionArray::new(
                Time::new(time_unit, array.dtype().nullability()).erased(),
                array,
            ),
        }
    }

    /// Creates a timestamp array with the given unit and optional time zone.
    ///
    /// # Panics
    ///
    /// Panics if `array` does not have primitive i64 storage, or if
    /// [`Timestamp::try_new_with_tz`] rejects the unit or time zone.
    pub fn new_timestamp(
        array: ArrayRef,
        time_unit: TimeUnit,
        time_zone: Option<Arc<str>>,
    ) -> Self {
        Self {
            ext: ExtensionArray::new(
                Timestamp::new_with_tz(time_unit, time_zone, array.dtype().nullability()).erased(),
                array,
            ),
        }
    }

    /// Creates a duration array with the given time unit.
    ///
    /// # Panics
    ///
    /// Panics if `array` does not have primitive `i64` storage, or if [`Duration::try_new`]
    /// rejects the unit.
    pub fn new_duration(array: ArrayRef, time_unit: TimeUnit) -> Self {
        Self {
            ext: ExtensionArray::new(
                Duration::new(time_unit, array.dtype().nullability()).erased(),
                array,
            ),
        }
    }
}

impl TemporalData {
    /// Access the underlying temporal values in the underlying ExtensionArray storage.
    ///
    /// These values are to be interpreted based on the time unit and optional time-zone stored
    /// in the TemporalMetadata.
    pub fn temporal_values(&self) -> &ArrayRef {
        self.ext.storage_array()
    }

    /// Retrieve the temporal metadata.
    ///
    /// The metadata is used to provide semantic meaning to the temporal values Array, for example
    /// to understand the granularity of the samples and if they have an associated timezone.
    pub fn temporal_metadata(&self) -> TemporalMetadata<'_> {
        self.ext.dtype().as_extension().metadata::<AnyTemporal>()
    }

    /// Retrieve the extension DType associated with the underlying array.
    pub fn ext_dtype(&self) -> ExtDTypeRef {
        self.ext.ext_dtype().clone()
    }

    /// Retrieve the DType of the array. This will be a `DType::Extension` variant.
    pub fn dtype(&self) -> &DType {
        self.ext.dtype()
    }
}

impl From<TemporalData> for ArrayRef {
    fn from(value: TemporalData) -> Self {
        value.ext.into_array()
    }
}

impl IntoArray for TemporalData {
    fn into_array(self) -> ArrayRef {
        self.into()
    }
}

impl TryFrom<ArrayRef> for TemporalData {
    type Error = VortexError;

    /// Try to specialize a generic Vortex array as a TemporalData.
    ///
    /// # Errors
    ///
    /// If the provided Array does not have `vortex.ext` encoding, an error will be returned.
    ///
    /// If the provided Array does not have recognized ExtMetadata corresponding to one of the known
    /// `TemporalMetadata` variants, an error is returned.
    fn try_from(value: ArrayRef) -> Result<Self, Self::Error> {
        let ext = value
            .as_opt::<Extension>()
            .ok_or_else(|| vortex_err!("array must be an ExtensionArray"))?;
        if !ext.ext_dtype().is::<AnyTemporal>() {
            vortex_bail!(
                "array extension dtype {} is not a temporal type",
                ext.ext_dtype()
            );
        }
        Ok(Self {
            ext: ext.into_owned(),
        })
    }
}

// Conversions to/from ExtensionArray
impl From<&TemporalData> for ExtensionArray {
    fn from(value: &TemporalData) -> Self {
        value.ext.clone()
    }
}

impl From<TemporalData> for ExtensionArray {
    fn from(value: TemporalData) -> Self {
        value.ext
    }
}

impl TryFrom<ExtensionArray> for TemporalData {
    type Error = VortexError;

    fn try_from(ext: ExtensionArray) -> Result<Self, Self::Error> {
        if !ext.ext_dtype().is::<AnyTemporal>() {
            vortex_bail!(
                "array extension dtype {} is not a temporal type",
                ext.ext_dtype()
            );
        }
        Ok(Self { ext })
    }
}

#[cfg(test)]
mod tests;
