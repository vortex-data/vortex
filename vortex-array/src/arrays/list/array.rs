// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use num_traits::ToPrimitive;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ArraySlots;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::TypedArrayRef;
use crate::array::child_to_validity;
use crate::array::validity_to_child;
use crate::array_slots;
use crate::arrays::ConstantArray;
use crate::arrays::List;
use crate::arrays::ListArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::match_each_integer_ptype;
use crate::optimizer::ArrayOptimizer;
use crate::scalar::NumericOperator;
use crate::scalar::ScalarValue;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProviderExt;
use crate::validity::Validity;

/// Returns the span of nondecreasing integer offsets using resident endpoints or exact cached
/// bounds. A sliced offsets array can cover only part of its backing elements.
pub fn known_offset_span(offsets: &ArrayRef) -> Option<u64> {
    if let Some(offsets) = offsets.as_opt::<Primitive>()
        && offsets.buffer_handle().as_host_opt().is_some()
    {
        return match_each_integer_ptype!(offsets.ptype(), |P| {
            endpoint_span(offsets.as_slice::<P>())
        });
    }
    let stats = offsets.statistics();
    let first = stats.get_as::<u64>(Stat::Min).as_exact()?;
    let last = stats.get_as::<u64>(Stat::Max).as_exact()?;
    last.checked_sub(first)
}

fn endpoint_span<P: ToPrimitive>(offsets: &[P]) -> Option<u64> {
    let first = offsets.first()?.to_u64()?;
    offsets.last()?.to_u64()?.checked_sub(first)
}

#[array_slots(List)]
pub struct ListSlots {
    /// The elements data array containing all list elements concatenated together.
    #[slot(0)]
    pub elements: ArrayRef,
    /// The offsets array defining the start/end of each list within the elements array.
    #[slot(1)]
    pub offsets: ArrayRef,
    /// The validity bitmap indicating which list elements are non-null.
    #[slot(2)]
    pub validity_child: Option<ArrayRef>,
}

/// A list array that stores variable-length lists of elements, similar to `Vec<Vec<T>>`.
///
/// This mirrors the Apache Arrow List array encoding and provides efficient storage
/// for nested data where each row contains a list of elements of the same type.
///
/// ## Data Layout
///
/// The list array uses an offset-based encoding:
/// - **Elements array**: A flat array containing all list elements concatenated together
/// - **Offsets array**: Integer array where `offsets[i]` is an (inclusive) start index into
///   the **elements** and `offsets[i+1]` is the (exclusive) stop index for the `i`th list.
/// - **Validity**: Optional mask indicating which lists are null
///
/// This allows for excellent cascading compression of the elements and offsets, as similar values
/// are clustered together and the offsets have a predictable pattern and small deltas between
/// consecutive elements.
///
/// ## Offset Semantics
///
/// - Offsets must be non-nullable integers (i32, i64, etc.)
/// - Offsets array has length `n+1` where `n` is the number of lists
/// - List `i` contains elements from `elements[offsets[i]..offsets[i+1]]`
/// - Valid offsets are non-negative, monotonically increasing, and bounded by `elements.len()`
///
/// [`ListArray::try_new`] eagerly validates all offset values on host-resident arrays. File readers
/// such as `ListReader` may instead construct a [`ListArray`] with [`ListArray::new_unchecked`]
/// after validating structural invariants (`offsets` dtype and length, validity length) in `O(1)`,
/// leaving offset values untrusted until read. Consumers that read offset values must therefore
/// validate them on consumption and return a [`vortex_error::VortexError`] on negative,
/// non-monotonic, or out-of-bounds offsets rather than assuming they are valid for memory safety.
///
/// # Examples
///
/// ```
/// use vortex_array::arrays::{ListArray, PrimitiveArray};
/// use vortex_array::arrays::list::ListArrayExt;
/// use vortex_array::validity::Validity;
/// use vortex_session::VortexSession;
/// use vortex_array::{IntoArray, VortexSessionExecute};
/// use vortex_buffer::buffer;
/// use std::sync::Arc;
///
/// // Create a list array representing [[1, 2], [3, 4, 5], []]
/// let elements = buffer![1i32, 2, 3, 4, 5].into_array();
/// let offsets = buffer![0u32, 2, 5, 5].into_array(); // 3 lists
///
/// let mut ctx = VortexSession::empty().create_execution_ctx();
/// let list_array = ListArray::try_new(
///     elements.into_array(),
///     offsets.into_array(),
///     Validity::NonNullable,
///     &mut ctx,
/// ).unwrap();
///
/// assert_eq!(list_array.len(), 3);
///
/// // Access individual lists
/// let first_list = list_array.list_elements_at(0, &mut ctx).unwrap();
/// assert_eq!(first_list.len(), 2); // [1, 2]
///
/// let third_list = list_array.list_elements_at(2, &mut ctx).unwrap();
/// assert!(third_list.is_empty()); // []
/// ```
#[derive(Clone, Debug, Default)]
pub struct ListData;

impl Display for ListData {
    fn fmt(&self, _f: &mut Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

pub struct ListDataParts {
    pub elements: ArrayRef,
    pub offsets: ArrayRef,
    pub validity: Validity,
    pub dtype: DType,
}

impl ListData {
    pub(crate) fn make_slots(
        elements: &ArrayRef,
        offsets: &ArrayRef,
        validity: &Validity,
        len: usize,
    ) -> ArraySlots {
        ListSlots {
            elements: elements.clone(),
            offsets: offsets.clone(),
            validity_child: validity_to_child(validity, len),
        }
        .into_slots()
    }

    /// Creates a new `ListArray`.
    ///
    /// # Panics
    ///
    /// Panics if the provided components do not satisfy the invariants documented
    /// in `ListArray::new_unchecked`.
    pub fn build(
        elements: ArrayRef,
        offsets: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        Self::try_build(elements, offsets, validity, ctx).vortex_expect("ListArray new")
    }

    /// Constructs a new `ListArray`.
    ///
    /// See `ListArray::new_unchecked` for more information.
    ///
    /// # Errors
    ///
    /// Returns an error if the provided components do not satisfy the invariants documented in
    /// `ListArray::new_unchecked`.
    pub(crate) fn try_build(
        elements: ArrayRef,
        offsets: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        Self::validate(&elements, &offsets, &validity, ctx)?;

        // SAFETY: validate ensures all invariants are met.
        Ok(unsafe { Self::new_unchecked() })
    }

    /// Creates a new `ListArray` without validation from these components:
    ///
    /// * `elements` is a flat array containing all list elements concatenated.
    /// * `offsets` is an integer array where `offsets[i]` is the start index for list `i`.
    /// * `validity` holds the null values.
    ///
    /// # Safety
    ///
    /// The caller must ensure all structural invariants are satisfied:
    ///
    /// - `offsets` must be a non-nullable integer array.
    /// - `offsets` must have at least one element (even for empty lists, it should contain `[0]`).
    /// - If `validity` is an array, its length must equal `offsets.len() - 1`.
    ///
    /// Offset *values* (`0 <= offsets[i] <= offsets[i + 1] <= elements.len()`) are not required
    /// for memory safety here: file readers may construct a `ListArray` in `O(1)` without scanning
    /// offsets, and every consumer that reads offset values must validate them and return an error
    /// on malformed offsets. Callers constructing in-memory lists from untrusted offsets that want
    /// eager validation should use [`ListArray::try_new`].
    pub unsafe fn new_unchecked() -> Self {
        Self
    }

    /// Validates the components that would be used to create a `ListArray`.
    ///
    /// This function checks all the invariants required by `ListArray::new_unchecked`.
    pub fn validate(
        elements: &ArrayRef,
        offsets: &ArrayRef,
        validity: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        // Offsets must have at least one element
        vortex_ensure!(
            !offsets.is_empty(),
            "Offsets must have at least one element, [0] for an empty list"
        );

        // Offsets must be of integer type, and cannot go lower than 0.
        vortex_ensure!(
            offsets.dtype().is_int() && !offsets.dtype().is_nullable(),
            "offsets have invalid type {}",
            offsets.dtype()
        );

        // Known gap: device-resident offsets cannot be read here, so only host-resident offsets
        // are validated. Device consumers must not assume device offsets were checked.
        if offsets.is_host() {
            // Read the offset values and do not use the statistics of `offsets`. Statistics can
            // come from untrusted input, for example a serialized file.
            // TODO: keep this executed primitive array on the created ListArray to avoid re-decoding.
            let primitive_offsets = offsets.clone().execute::<PrimitiveArray>(ctx)?;
            let elements_len = elements.len();

            match_each_integer_ptype!(primitive_offsets.dtype().as_ptype(), |P| {
                Self::validate_offset_slice(
                    offsets,
                    primitive_offsets.as_slice::<P>(),
                    elements_len,
                )
            })?;
        }

        // If a validity array is present, it must be the same length as the ListArray
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(
                validity_len,
                offsets.len() - 1,
                "validity length does not match array size",
            );
        }

        Ok(())
    }

    fn validate_offset_slice<P>(
        offsets: &ArrayRef,
        offsets_slice: &[P],
        elements_len: usize,
    ) -> VortexResult<()>
    where
        P: IntegerPType + TryFrom<usize> + Into<ScalarValue>,
    {
        validate_offset_slice_values(offsets_slice, elements_len)?;

        // The offsets are sorted, thus the first offset is the minimum and the last
        // offset is the maximum.
        if let (Some(&min), Some(&max)) = (offsets_slice.first(), offsets_slice.last()) {
            // The checked values are exact, so keep them as statistics. This
            // replaces any untrusted statistics on `offsets` and saves later scans.
            let stats = offsets.statistics();
            stats.set(Stat::IsSorted, Precision::exact(true));
            stats.set(Stat::Min, Precision::exact(min));
            stats.set(Stat::Max, Precision::exact(max));
        }

        Ok(())
    }
    // TODO(connor)[ListView]: Create 2 functions `reset_offsets` and `recursive_reset_offsets`,
    // where `reset_offsets` is infallible.
    // Also, `reset_offsets` can be made more efficient by replacing `sub_scalar` with a match on
    // the offset type and manual subtraction.
}

/// Converts a single list offset to `usize`, rejecting negative values and values that do not fit.
#[inline]
pub(crate) fn checked_offset_to_usize<P: IntegerPType>(offset: P) -> VortexResult<usize> {
    offset
        .to_usize()
        .ok_or_else(|| vortex_err!("List offset {offset} must be non-negative and fit in usize"))
}

/// Validates a single list's `[start, end)` offset pair against `elements_len`, returning
/// `(start, end)` guaranteed to satisfy `start <= end <= elements_len`.
#[inline]
pub(crate) fn checked_list_range<P: IntegerPType>(
    start: P,
    end: P,
    elements_len: usize,
) -> VortexResult<(usize, usize)> {
    let start_usize = checked_offset_to_usize(start)?;
    let end_usize = checked_offset_to_usize(end)?;
    vortex_ensure!(
        start_usize <= end_usize,
        "List offsets must be sorted, but start offset {start} exceeds end offset {end}"
    );
    vortex_ensure!(
        end_usize <= elements_len,
        "List offset {end} exceeds elements length {elements_len}"
    );
    Ok((start_usize, end_usize))
}

/// Validates that `offsets_slice` is non-empty, monotonically non-decreasing, non-negative,
/// and bounded by `elements_len`.
pub(crate) fn validate_offset_slice_values<P: IntegerPType>(
    offsets_slice: &[P],
    elements_len: usize,
) -> VortexResult<()> {
    vortex_ensure!(
        !offsets_slice.is_empty(),
        "Offsets must have at least one element, [0] for an empty list"
    );

    // Check sortedness in fixed-size branchless chunks so LLVM auto-vectorizes the scan,
    // and only search for the exact failing index on the cold error path.
    if !is_sorted_chunked(offsets_slice)
        && let Some(idx) = offsets_slice.windows(2).position(|w| w[0] > w[1])
    {
        vortex_bail!(
            "offsets must be sorted, but offset {} at index {idx} is greater than \
             offset {} at index {}",
            offsets_slice[idx],
            offsets_slice[idx + 1],
            idx + 1
        );
    }

    // The offsets are sorted, thus the first offset is the minimum and the last
    // offset is the maximum.
    if let (Some(&min), Some(&max)) = (offsets_slice.first(), offsets_slice.last()) {
        vortex_ensure!(
            min >= P::zero(),
            "offsets minimum {min} outside valid range [0, {max}]"
        );

        let max_usize = checked_offset_to_usize(max)?;
        vortex_ensure!(
            max_usize <= elements_len,
            "Max offset {max} is beyond the length of the elements array {elements_len}"
        );
    }

    Ok(())
}

/// Checks that `slice` is monotonically non-decreasing in fixed-size branchless chunks so LLVM
/// auto-vectorizes the comparison loop.
fn is_sorted_chunked<P: IntegerPType>(slice: &[P]) -> bool {
    const CHUNK: usize = 64;
    if slice.len() < 2 {
        return true;
    }
    let (lhs_chunks, lhs_rem) = slice[..slice.len() - 1].as_chunks::<CHUNK>();
    let (rhs_chunks, rhs_rem) = slice[1..].as_chunks::<CHUNK>();
    for (a, b) in lhs_chunks.iter().zip(rhs_chunks.iter()) {
        let mut sorted = true;
        for i in 0..CHUNK {
            sorted &= a[i] <= b[i];
        }
        if !sorted {
            return false;
        }
    }
    lhs_rem.iter().zip(rhs_rem).all(|(a, b)| a <= b)
}

fn primitive_offset_at<P: IntegerPType>(slice: &[P], index: usize) -> VortexResult<usize> {
    checked_offset_to_usize(slice[index])
}

pub trait ListArrayExt: TypedArrayRef<List> {
    fn nullability(&self) -> crate::dtype::Nullability {
        match self.dtype() {
            DType::List(_, nullability) => *nullability,
            _ => unreachable!("ListArrayExt requires a list dtype"),
        }
    }

    fn list_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.nullability())
    }

    fn offset_at(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        vortex_ensure!(
            index < self.offsets().len(),
            "Index {index} out of bounds 0..{}",
            self.offsets().len()
        );

        if let Some(p) = self.offsets().as_opt::<Primitive>()
            && p.buffer_handle().as_host_opt().is_some()
        {
            match_each_integer_ptype!(p.ptype(), |P| {
                primitive_offset_at(p.as_slice::<P>(), index)
            })
        } else {
            self.offsets()
                .execute_scalar(index, ctx)?
                .as_primitive()
                .as_opt::<usize>()
                .flatten()
                .ok_or_else(|| vortex_err!("List offset must be non-negative and fit in usize"))
        }
    }

    fn list_elements_at(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let start = self.offset_at(index, ctx)?;
        let end = self.offset_at(index + 1, ctx)?;
        vortex_ensure!(
            start <= end,
            "List offsets must be sorted, but start offset {start} exceeds end offset {end} at index {index}"
        );
        vortex_ensure!(
            end <= self.elements().len(),
            "List offset {end} exceeds elements length {}",
            self.elements().len()
        );
        self.elements().slice(start..end)?.optimize_ctx(ctx)
    }

    fn sliced_elements(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let start = self.offset_at(0, ctx)?;
        let end = self.offset_at(self.len(), ctx)?;
        vortex_ensure!(
            start <= end,
            "List offsets must be sorted, but start offset {start} exceeds end offset {end}"
        );
        vortex_ensure!(
            end <= self.elements().len(),
            "List offset {end} exceeds elements length {}",
            self.elements().len()
        );
        self.elements().slice(start..end)?.optimize_ctx(ctx)
    }

    fn element_dtype(&self) -> &DType {
        self.elements().dtype()
    }

    fn reset_offsets(&self, recurse: bool, ctx: &mut ExecutionCtx) -> VortexResult<Array<List>> {
        let mut elements = self.sliced_elements(ctx)?;
        if recurse && elements.is_canonical() {
            let compacted = elements
                .execute::<Canonical>(ctx)?
                .compact(ctx)?
                .into_array();
            elements = compacted;
        } else if recurse && let Some(child_list_array) = elements.as_opt::<List>() {
            elements = child_list_array
                .into_owned()
                .reset_offsets(recurse, ctx)?
                .into_array();
        }

        let offsets = self.offsets();
        let first_offset = offsets.execute_scalar(0, ctx)?;
        let adjusted_offsets = if first_offset.is_zero() == Some(true) {
            offsets.clone()
        } else {
            offsets.clone().numeric(
                ConstantArray::new(first_offset, offsets.len()).into_array(),
                NumericOperator::Sub,
            )?
        };

        // SAFETY: By resetting the offsets we simply "shift" everything left and discard trailing garbage, so all invariants remain the same.
        Ok(unsafe { ListArray::new_unchecked(elements, adjusted_offsets, self.list_validity()) })
    }
}
impl<T: TypedArrayRef<List>> ListArrayExt for T {}

impl Array<List> {
    /// Creates a new `ListArray`.
    pub fn new(
        elements: ArrayRef,
        offsets: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len().saturating_sub(1);
        let slots = ListData::make_slots(&elements, &offsets, &validity, len);
        let data = ListData::build(elements, offsets, validity, ctx);
        unsafe { Array::from_parts_unchecked(ArrayParts::new(List, dtype, len, data, slots)) }
    }

    /// Constructs a new `ListArray`.
    pub fn try_new(
        elements: ArrayRef,
        offsets: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len().saturating_sub(1);
        let slots = ListData::make_slots(&elements, &offsets, &validity, len);
        let data = ListData::try_build(elements, offsets, validity, ctx)?;
        Ok(unsafe { Array::from_parts_unchecked(ArrayParts::new(List, dtype, len, data, slots)) })
    }

    /// Creates a new `ListArray` without validation.
    ///
    /// # Safety
    ///
    /// See [`ListData::new_unchecked`].
    pub unsafe fn new_unchecked(elements: ArrayRef, offsets: ArrayRef, validity: Validity) -> Self {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len().saturating_sub(1);
        let slots = ListData::make_slots(&elements, &offsets, &validity, len);
        let data = unsafe { ListData::new_unchecked() };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(List, dtype, len, data, slots)) }
    }

    pub fn into_data_parts(self) -> ListDataParts {
        let dtype = self.dtype().clone();
        let elements = self.elements().clone();
        let offsets = self.offsets().clone();
        let validity = self.list_validity();
        ListDataParts {
            elements,
            offsets,
            validity,
            dtype,
        }
    }
}
