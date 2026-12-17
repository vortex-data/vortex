// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Metadata-only hints from the exact single file retained by an owned reader.

use std::ffi::c_char;
use std::mem::size_of;
use std::ptr;
use std::slice;

use vortex::dtype::Field;
use vortex::dtype::FieldMask;
use vortex::dtype::FieldPath;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex::file::SegmentHintPlan;
use vortex::layout::segment_hints::SegmentHintLimits;
use vortex::layout::segment_hints::SegmentHintRefusal;

use super::vx_data_source;
use crate::box_wrapper;
use crate::error::invalid_argument;
use crate::error::try_or;
use crate::error::vx_error;

/// Advisory planning outcome. Refusals always have no ranges.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum vx_segment_hint_status {
    /// Exact metadata ranges are available (possibly empty).
    VX_SEGMENT_HINT_READY,
    /// This constructor did not retain a single file.
    VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
    /// A requested layout does not support metadata hints.
    VX_SEGMENT_HINT_UNSUPPORTED_LAYOUT,
    /// A planning/input budget was exceeded.
    VX_SEGMENT_HINT_BUDGET_EXCEEDED,
}

/// Exact encoded segment. Segment granularity may include unselected rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct vx_segment_hint_range {
    /// Encoded byte offset.
    pub offset: u64,
    /// Encoded byte length; no gap widening.
    pub length: u64,
    /// Required alignment in bytes.
    pub alignment_bytes: u64,
}

/// Literal top-level UTF-8 field name. Dots/asterisks have no special meaning.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_segment_hint_field {
    /// Borrowed UTF-8 bytes; NULL requires zero length.
    pub ptr: *const c_char,
    /// Length in bytes, not NUL-terminated.
    pub len: u64,
}

/// Explicit logical planning bounds. No predicate evaluation or zone-map pruning occurs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct vx_segment_hint_limits {
    /// Maximum input fields, including duplicates.
    pub max_fields: u64,
    /// Maximum native field path components.
    pub max_field_depth: u64,
    /// Maximum reader visits.
    pub max_visits: u64,
    /// Maximum total considered child slots (including name lookups).
    pub max_child_slots: u64,
    /// Maximum simultaneous reader depth.
    pub max_depth: u64,
    /// Maximum unique encoded segments.
    pub max_segments: u64,
    /// Maximum total encoded segment bytes.
    pub max_bytes: u64,
    /// Maximum total input UTF-8 bytes, separate from encoded bytes.
    pub max_field_name_bytes: u64,
}

pub(crate) struct HintPlan {
    status: vx_segment_hint_status,
    ranges: Vec<vx_segment_hint_range>,
}
box_wrapper!(
    /// Owned metadata plan. Ranges remain valid until this result is freed, independently of source.
    HintPlan,
    vx_segment_hint_plan
);

fn checked_usize(value: u64) -> VortexResult<usize> {
    usize::try_from(value)
        .map_err(|_| vortex_err!(External: invalid_argument("hint integer exceeds platform size")))
}
fn checked_span<T>(count: u64) -> VortexResult<usize> {
    let count = checked_usize(count)?;
    vortex_ensure!(count.checked_mul(size_of::<T>()).is_some_and(|bytes| bytes <= isize::MAX as usize), External: invalid_argument("hint span size overflow"));
    Ok(count)
}
fn refused(status: vx_segment_hint_status) -> HintPlan {
    HintPlan {
        status,
        ranges: Vec::new(),
    }
}

/// Plan metadata-only encoded ranges for literal top-level fields and half-open rows.
/// Empty fields select no fields, except required nullable struct validity. A successful
/// result owns its ranges; no read, path open, predicate evaluation or zone-map pruning occurs.
/// Invalid input/metadata is an error, distinct from an advisory refusal.
///
/// # Safety
/// Handles/options must be live or NULL. `fields` must describe `field_count` readable entries,
/// each non-NULL field pointer must describe its declared readable bytes. NULL requires zero
/// count/length. `err`, if non-NULL, must be writable. All input borrows last only for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_data_source_segment_hints(
    ds: *const vx_data_source,
    fields: *const vx_segment_hint_field,
    field_count: u64,
    row_begin: u64,
    row_end: u64,
    limits: *const vx_segment_hint_limits,
    err: *mut *mut vx_error,
) -> *const vx_segment_hint_plan {
    try_or(err, ptr::null(), || {
        vortex_ensure!(!ds.is_null() && !limits.is_null(), External: invalid_argument("missing source or hint limits"));
        vortex_ensure!(!fields.is_null() || field_count == 0, External: invalid_argument("null hint fields with nonzero count"));
        vortex_ensure!(row_begin <= row_end, External: invalid_argument("reversed hint row range"));
        // SAFETY: caller lends a live limits descriptor.
        let limits = unsafe { *limits };
        let count = checked_span::<vx_segment_hint_field>(field_count)?;
        checked_span::<FieldMask>(field_count)?;
        let native = SegmentHintLimits {
            max_fields: checked_usize(limits.max_fields)?,
            max_field_depth: checked_usize(limits.max_field_depth)?,
            max_visits: checked_usize(limits.max_visits)?,
            max_child_slots: checked_usize(limits.max_child_slots)?,
            max_depth: checked_usize(limits.max_depth)?,
            max_segments: checked_span::<vx_segment_hint_range>(limits.max_segments)?,
            max_bytes: limits.max_bytes,
        };
        let ds = vx_data_source::as_ref(ds);
        if let Some(file) = &ds.retained_file {
            vortex_ensure!(row_end <= file.row_count(), External: invalid_argument("hint row range exceeds file"));
        }
        if field_count > limits.max_fields {
            return Ok(vx_segment_hint_plan::new(refused(
                vx_segment_hint_status::VX_SEGMENT_HINT_BUDGET_EXCEEDED,
            )) as *const _);
        }
        let fields = if count == 0 {
            &[]
        } else {
            // SAFETY: span arithmetic and count budget checked before constructing the slice.
            unsafe { slice::from_raw_parts(fields, count) }
        };
        let mut name_bytes = 0u64;
        for field in fields {
            vortex_ensure!(!field.ptr.is_null() || field.len == 0, External: invalid_argument("null hint name with nonzero length"));
            checked_span::<u8>(field.len)?;
            name_bytes = name_bytes.checked_add(field.len).ok_or_else(
                || vortex_err!(External: invalid_argument("hint name byte overflow")),
            )?;
        }
        if name_bytes > limits.max_field_name_bytes {
            return Ok(vx_segment_hint_plan::new(refused(
                vx_segment_hint_status::VX_SEGMENT_HINT_BUDGET_EXCEEDED,
            )) as *const _);
        }
        let mut masks = Vec::with_capacity(count);
        for field in fields {
            let bytes = if field.len == 0 {
                &[]
            } else {
                // SAFETY: the caller supplies this span; bounds checked before allocation/copy.
                unsafe { slice::from_raw_parts(field.ptr.cast::<u8>(), checked_usize(field.len)?) }
            };
            let name = str::from_utf8(bytes)
                .map_err(|e| vortex_err!(External: invalid_argument(format!("invalid hint field UTF-8: {e}"))))?;
            masks.push(FieldMask::Prefix(FieldPath::from(vec![Field::Name(
                name.into(),
            )])));
        }
        let Some(file) = &ds.retained_file else {
            return Ok(vx_segment_hint_plan::new(refused(
                vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
            )) as *const _);
        };
        let plan = match file.segment_hints(&masks, row_begin..row_end, native)? {
            SegmentHintPlan::Ready(ranges) => {
                vortex_ensure!(
                    ranges.len() <= native.max_segments,
                    "native hint result exceeded segment bound"
                );
                checked_span::<vx_segment_hint_range>(u64::try_from(ranges.len())?)?;
                HintPlan {
                    status: vx_segment_hint_status::VX_SEGMENT_HINT_READY,
                    ranges: ranges
                        .into_iter()
                        .map(|range| {
                            Ok(vx_segment_hint_range {
                                offset: range.offset,
                                length: u64::from(range.length),
                                alignment_bytes: u64::try_from(usize::from(range.alignment))?,
                            })
                        })
                        .collect::<VortexResult<_>>()?,
                }
            }
            SegmentHintPlan::Refused(reason) => refused(match reason {
                SegmentHintRefusal::UnsupportedLayout => {
                    vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_LAYOUT
                }
                SegmentHintRefusal::BudgetExceeded => {
                    vx_segment_hint_status::VX_SEGMENT_HINT_BUDGET_EXCEEDED
                }
            }),
        };
        Ok(vx_segment_hint_plan::new(plan) as *const _)
    })
}

/// Read the outcome of a live, non-NULL plan.
/// # Safety
/// `plan` must be a live plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_segment_hint_plan_status(
    plan: *const vx_segment_hint_plan,
) -> vx_segment_hint_status {
    vx_segment_hint_plan::try_as_ref(plan).map_or(
        vx_segment_hint_status::VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
        |plan| plan.status,
    )
}
/// Borrow immutable ranges until plan free. Empty results have length zero.
/// # Safety
/// `plan` must be a live plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_segment_hint_plan_ranges(
    plan: *const vx_segment_hint_plan,
) -> *const vx_segment_hint_range {
    vx_segment_hint_plan::try_as_ref(plan).map_or(ptr::null(), |plan| plan.ranges.as_ptr())
}
/// Read range count of a live plan.
/// # Safety
/// `plan` must be a live plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_segment_hint_plan_len(plan: *const vx_segment_hint_plan) -> u64 {
    vx_segment_hint_plan::try_as_ref(plan).map_or(0, |plan| plan.ranges.len() as u64)
}

#[cfg(test)]
#[cfg(unix)]
mod tests;
