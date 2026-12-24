// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use num_traits::AsPrimitive;
use num_traits::NumCast;
use num_traits::ToPrimitive;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::ArraySlots;
use crate::ExecutionCtx;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::TypedArrayRef;
use crate::array::child_to_validity;
use crate::array::validity_to_child;
use crate::array_slots;
use crate::arrays::Constant;
use crate::arrays::ListView;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::bool;
use crate::arrays::primitive::PrimitiveArrayExt;
use crate::arrays::primitive::integer_bounds;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::dtype::UnsignedPType;
use crate::match_each_integer_ptype;
use crate::match_each_signed_integer_ptype;
use crate::match_each_unsigned_integer_ptype;
use crate::optimizer::ArrayOptimizer;
use crate::scalar::NumericOperator;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::validity::Validity;

#[array_slots(ListView)]
pub struct ListViewSlots {
    /// The `elements` data array, where each list scalar is a _slice_ of the `elements` array,
    /// and each inner list element is a _scalar_ of the `elements` array.
    #[slot(0)]
    pub elements: ArrayRef,
    /// The `offsets` array indicating the start position of each list in elements.
    ///
    /// Since we also store `sizes`, this `offsets` field is allowed to be stored out-of-order
    /// (which is different from [`ListArray`](crate::arrays::ListArray)).
    #[slot(1)]
    pub offsets: ArrayRef,
    /// The `sizes` array indicating the length of each list.
    ///
    /// This field is intended to be paired with a corresponding offset to determine the list
    /// scalar we want to access.
    #[slot(2)]
    pub sizes: ArrayRef,
    /// The validity bitmap indicating which list elements are non-null.
    #[slot(3)]
    pub validity_child: Option<ArrayRef>,
}

/// The canonical encoding for variable-length list arrays.
///
/// The `ListViewArray` encoding differs from [`ListArray`] in that it stores a child `sizes` array
/// in addition to a child `offsets` array (which is the _only_ child in [`ListArray`]).
///
/// In the past, we used [`ListArray`] as the canonical encoding for [`DType::List`], but we have
/// since migrated to `ListViewArray` for a few reasons:
///
/// - Enables better SIMD vectorization (no sequential dependency when reading `offsets`)
/// - Allows out-of-order offsets for better compression (we can shuffle the buffers)
/// - Supports different integer types for offsets vs sizes
///
/// It is worth mentioning that this encoding mirrors Apache Arrow's `ListView` array type, but does
/// not exactly mirror the similar type found in DuckDB and Velox, which stores the pair of offset
/// and size in a row-major fashion rather than column-major. More specifically, the row-major
/// layout has a single child array with alternating offset and size next to each other.
///
/// We choose the column-major layout as it allows better compressability, as well as using
/// different (logical) integer widths for our `offsets` and `sizes` buffers (note that the
/// compressor will likely compress to a different bit-packed width, but this is speaking strictly
/// about flexibility in the logcial type).
///
/// # Examples
///
/// ```
/// # fn main() -> vortex_error::VortexResult<()> {
/// # use vortex_array::arrays::{ListViewArray, PrimitiveArray};
/// # use vortex_array::arrays::listview::ListViewArrayExt;
/// # use vortex_array::validity::Validity;
/// # use vortex_session::VortexSession;
/// # use vortex_array::{IntoArray, VortexSessionExecute};
/// # use vortex_buffer::buffer;
/// # use std::sync::Arc;
/// #
/// // Create a list view array representing [[3, 4], [1], [2, 3]].
/// // Note: Unlike `ListArray`, offsets don't need to be monotonic.
///
/// let elements = buffer![1i32, 2, 3, 4, 5].into_array();
/// let offsets = buffer![2u32, 0, 1].into_array();  // Out-of-order offsets
/// let sizes = buffer![2u32, 1, 2].into_array();  // The sizes cause overlaps
///
/// let mut ctx = VortexSession::empty().create_execution_ctx();
/// let list_view = ListViewArray::new(
///     elements.into_array(),
///     offsets.into_array(),
///     sizes.into_array(),
///     Validity::NonNullable,
///     &mut ctx,
/// );
///
/// assert_eq!(list_view.len(), 3);
///
/// // Access individual lists
/// let first_list = list_view.list_elements_at(0, &mut ctx)?;
/// assert_eq!(first_list.len(), 2);
/// // First list contains elements[2..4] = [3, 4]
///
/// let first_offset = list_view.offset_at(0, &mut ctx);
/// let first_size = list_view.size_at(0, &mut ctx);
/// assert_eq!(first_offset, 2);
/// assert_eq!(first_size, 2);
/// # Ok(())
/// # }
/// ```
///
/// [`ListArray`]: crate::arrays::ListArray
#[derive(Clone, Debug)]
pub struct ListViewData {
    // TODO(connor)[ListView]: Add the n+1 memory allocation optimization.
    /// A flag denoting if the array is zero-copyable* to a [`ListArray`](crate::arrays::ListArray).
    ///
    /// We use this information to help us more efficiently rebuild / compact our data.
    ///
    /// When this flag is true (indicating sorted offsets with no gaps and no overlaps and all
    /// `offsets[i] + sizes[i]` are in order), conversions can bypass the very expensive rebuild
    /// process which must rebuild the array from scratch.
    is_zero_copy_to_list: bool,
}

impl Display for ListViewData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "is_zero_copy_to_list: {}", self.is_zero_copy_to_list)
    }
}

pub struct ListViewDataParts {
    pub elements_dtype: Arc<DType>,

    /// See `ListViewArray::elements`
    pub elements: ArrayRef,

    /// See `ListViewArray::offsets`
    pub offsets: ArrayRef,

    /// See `ListViewArray::sizes`
    pub sizes: ArrayRef,

    /// See `ListViewArray::validity`
    pub validity: Validity,
}

impl ListViewData {
    pub(crate) fn make_slots(
        elements: &ArrayRef,
        offsets: &ArrayRef,
        sizes: &ArrayRef,
        validity: &Validity,
        len: usize,
    ) -> ArraySlots {
        ListViewSlots {
            elements: elements.clone(),
            offsets: offsets.clone(),
            sizes: sizes.clone(),
            validity_child: validity_to_child(validity, len),
        }
        .into_slots()
    }

    /// Creates a new `ListViewArray`.
    ///
    /// # Panics
    ///
    /// Panics if the provided components do not satisfy the invariants documented
    /// in `ListViewArray::new_unchecked`.
    pub fn new() -> Self {
        Self {
            is_zero_copy_to_list: false,
        }
    }

    /// Constructs a new `ListViewArray`.
    ///
    /// # Errors
    ///
    /// Returns an error if the provided components do not satisfy the invariants documented
    /// in `ListViewArray::new_unchecked`.
    pub fn try_new() -> VortexResult<Self> {
        Ok(Self::new())
    }

    /// Creates a new `ListViewArray` without validation.
    ///
    /// This unsafe function does not check the validity of the data. Prefer calling [`new()`] or
    /// [`try_new()`] over this function, as they will check the validity of the data.
    ///
    /// [`ListArray`]: crate::arrays::ListArray
    /// [`new()`]: Self::new
    /// [`try_new()`]: Self::try_new
    ///
    /// # Safety
    ///
    /// The caller must ensure all of the following invariants are satisfied:
    ///
    /// - `offsets` and `sizes` must be non-nullable integer arrays.
    /// - `offsets` and `sizes` must have the same length.
    /// - Size integer width must be smaller than or equal to offset type (to prevent overflow).
    /// - For each `i`, `offsets[i] + sizes[i]` must not overflow and must be `<= elements.len()`
    ///   (even if the corresponding view is defined as null by the validity array).
    /// - If validity is an array, its length must equal `offsets.len()`.
    pub unsafe fn new_unchecked() -> Self {
        Self::new()
    }

    /// Validates the components that would be used to create a `ListViewArray`.
    pub fn validate(
        elements: &ArrayRef,
        offsets: &ArrayRef,
        sizes: &ArrayRef,
        validity: &Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        // Check that offsets and sizes are integer arrays and non-nullable.
        vortex_ensure!(
            offsets.dtype().is_int() && !offsets.dtype().is_nullable(),
            "offsets must be non-nullable integer array, got {}",
            offsets.dtype()
        );
        vortex_ensure!(
            sizes.dtype().is_int() && !sizes.dtype().is_nullable(),
            "sizes must be non-nullable integer array, got {}",
            sizes.dtype()
        );

        // Check that they have the same length.
        vortex_ensure_eq!(
            offsets.len(),
            sizes.len(),
            "offsets and sizes must have the same length",
        );

        // If a validity array is present, it must be the same length as the `ListViewArray`.
        if let Some(validity_len) = validity.maybe_len() {
            vortex_ensure_eq!(
                validity_len,
                offsets.len(),
                "validity length does not match array size",
            );
        }

        // Skip host-only validation when offsets/sizes are not host-resident.
        if offsets.is_host() && sizes.is_host() {
            let offsets_primitive = offsets.clone().execute::<PrimitiveArray>(ctx)?;
            let sizes_primitive = sizes.clone().execute::<PrimitiveArray>(ctx)?;

            // Reject negative signed values before reinterpreting to unsigned (4x4 dispatch).
            ensure_non_negative_integers(&offsets_primitive)?;
            ensure_non_negative_integers(&sizes_primitive)?;

            let offsets_primitive =
                offsets_primitive.reinterpret_cast(offsets_primitive.ptype().to_unsigned());
            let sizes_primitive =
                sizes_primitive.reinterpret_cast(sizes_primitive.ptype().to_unsigned());

            // Validate the `offsets` and `sizes` arrays and compute verified bounds in one pass.
            let bounds = match_each_unsigned_integer_ptype!(offsets_primitive.ptype(), |O| {
                match_each_unsigned_integer_ptype!(sizes_primitive.ptype(), |S| {
                    let offsets_slice = offsets_primitive.as_slice::<O>();
                    let sizes_slice = sizes_primitive.as_slice::<S>();

                    validate_offsets_and_sizes::<O, S>(
                        offsets_slice,
                        sizes_slice,
                        elements.len() as u64,
                    )
                })
            })?;

            // Overwrite cached Min/Max statistics with the verified bounds so untrusted wire
            // statistics on `offsets` or `sizes` cannot mislead later consumers.
            match bounds {
                Some(bounds) => {
                    set_verified_bounds(offsets, bounds.min_offset, bounds.max_offset);
                    set_verified_bounds(sizes, bounds.min_size, bounds.max_size);
                }
                None => {
                    offsets.statistics().clear(Stat::Min);
                    offsets.statistics().clear(Stat::Max);
                    sizes.statistics().clear(Stat::Min);
                    sizes.statistics().clear(Stat::Max);
                }
            }
        }

        Ok(())
    }

    /// Sets whether this `ListViewArray` is zero-copyable to a [`ListArray`].
    ///
    /// This is an optimization flag that enables more efficient conversion to [`ListArray`] without
    /// needing to copy or reorganize the data.
    ///
    /// [`ListArray`]: crate::arrays::ListArray
    ///
    /// # Safety
    ///
    /// When setting `is_zctl` to `true`, the caller must ensure that the `ListViewArray` is
    /// actually zero-copyable to a [`ListArray`]. This means:
    ///
    /// - Offsets must be sorted (but not strictly sorted, zero-length lists are allowed).
    /// - `offsets[i] + sizes[i] == offsets[i + 1]` for all `i`.
    /// - No gaps in elements between first and last referenced elements.
    /// - No overlapping list views (each element referenced at most once).
    ///
    /// Note that leading and trailing unreferenced elements **ARE** allowed.
    pub unsafe fn with_zero_copy_to_list(mut self, is_zctl: bool) -> Self {
        self.is_zero_copy_to_list = is_zctl;
        self
    }

    /// Returns true if the `ListViewArray` is zero-copyable to a
    /// [`ListArray`](crate::arrays::ListArray).
    pub fn is_zero_copy_to_list(&self) -> bool {
        self.is_zero_copy_to_list
    }
}

impl Default for ListViewData {
    fn default() -> Self {
        Self::new()
    }
}

/// Walks parallel `(offset, size)` slices and sets each range `[offset, offset + size]` in `buf`.
///
/// **Preconditions**
///
/// `offsets` and `sizes` must be the same length (which is always the case in valid `ListViewArray`s).
fn fill_referenced_mask<O: IntegerPType, S: IntegerPType>(
    buf: &mut BitBufferMut,
    offsets: &[O],
    sizes: &[S],
) {
    let len = offsets.len();

    assert_eq!(
        len,
        sizes.len(),
        "offsets and sizes must be the same length"
    );

    for i in 0..len {
        let start: usize = offsets[i].as_();
        let size: usize = sizes[i].as_();
        buf.fill_range(start, start + size, true);
    }
}

pub trait ListViewArrayExt: TypedArrayRef<ListView> {
    fn nullability(&self) -> crate::dtype::Nullability {
        match self.dtype() {
            DType::List(_, nullability) => *nullability,
            _ => unreachable!("ListViewArrayExt requires a list dtype"),
        }
    }

    fn listview_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.nullability())
    }

    fn offset_at(&self, index: usize, ctx: &mut ExecutionCtx) -> usize {
        assert!(
            index < self.len(),
            "Index {index} out of bounds 0..{}",
            self.len()
        );
        self.offsets()
            .as_opt::<Primitive>()
            .map(|p| match_each_integer_ptype!(p.ptype(), |P| { p.as_slice::<P>()[index].as_() }))
            .unwrap_or_else(|| {
                self.offsets()
                    .execute_scalar(index, ctx)
                    .vortex_expect("offsets must support execute_scalar")
                    .as_primitive()
                    .as_::<usize>()
                    .vortex_expect("offset must fit in usize")
            })
    }

    fn size_at(&self, index: usize, ctx: &mut ExecutionCtx) -> usize {
        assert!(
            index < self.len(),
            "Index {} out of bounds 0..{}",
            index,
            self.len()
        );
        self.sizes()
            .as_opt::<Primitive>()
            .map(|p| match_each_integer_ptype!(p.ptype(), |P| { p.as_slice::<P>()[index].as_() }))
            .unwrap_or_else(|| {
                self.sizes()
                    .execute_scalar(index, ctx)
                    .vortex_expect("sizes must support execute_scalar")
                    .as_primitive()
                    .as_::<usize>()
                    .vortex_expect("size must fit in usize")
            })
    }

    fn list_elements_at(&self, index: usize, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let offset = self.offset_at(index, ctx);
        let size = self.size_at(index, ctx);
        self.elements()
            .slice(offset..offset + size)?
            .optimize_ctx(ctx)
    }

    /// Returns a [`Mask`] of length `elements.len()` where each bit is set iff that
    /// position in `elements` is referenced by at least one view. Caller must ensure `elements`
    /// is non-empty.
    ///
    /// Walks every `(offset, size)` pair, canonicalizes both `offsets` and `sizes`,
    /// and allocates a `BitBuffer` of length `elements.len()`, so it is extremely costly.
    ///
    /// **Preconditions**
    ///
    /// `self.elements()` must be non-empty.
    fn compute_referenced_elements_mask(&self, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
        assert!(!self.elements().is_empty());
        let len = self.elements().len();

        let offsets_primitive = self.offsets().clone().execute::<PrimitiveArray>(ctx)?;
        let sizes_primitive = self.sizes().clone().execute::<PrimitiveArray>(ctx)?;

        let mut buf = BitBufferMut::new_unset(len);

        // Offsets/sizes are non-negative; reinterpret to unsigned (4x4 instead of 8x8).
        let offsets_primitive =
            offsets_primitive.reinterpret_cast(offsets_primitive.ptype().to_unsigned());
        let sizes_primitive =
            sizes_primitive.reinterpret_cast(sizes_primitive.ptype().to_unsigned());
        match_each_unsigned_integer_ptype!(offsets_primitive.ptype(), |O| {
            match_each_unsigned_integer_ptype!(sizes_primitive.ptype(), |S| {
                fill_referenced_mask::<O, S>(
                    &mut buf,
                    offsets_primitive.as_slice::<O>(),
                    sizes_primitive.as_slice::<S>(),
                );
            })
        });

        Ok(Mask::from_buffer(buf.freeze()))
    }

    /// Exact fraction of `elements` referenced by some view, in `[0.0, 1.0]`. Extremely costly.
    ///
    /// Returns `Ok(1.0)` when `elements` is empty instead of dividing by 0.
    fn compute_density(&self, ctx: &mut ExecutionCtx) -> VortexResult<f32> {
        if self.elements().is_empty() {
            return Ok(1.0);
        }

        if self.sizes().is_empty() {
            return Ok(0.0);
        }

        let density = match self.compute_referenced_elements_mask(ctx)? {
            Mask::AllTrue(_) => 1.0,
            Mask::AllFalse(_) => 0.0,
            Mask::Values(values) => values.true_count() as f32 / self.elements().len() as f32,
        };

        Ok(density)
    }

    /// Upper-bound estimate of [`compute_density`](Self::compute_density) via
    /// `sum(sizes) / elements.len()`, clamped to `[0.0, 1.0]`.
    ///
    /// Exact for non-overlapping views, but overcounts when multiple views share the same elements.
    ///
    /// Returns `Ok(1.0)` when `elements` is empty instead of dividing by 0.
    fn upper_bound_density(&self, ctx: &mut ExecutionCtx) -> VortexResult<f32> {
        let n_elts = self.elements().len();
        if n_elts == 0 {
            return Ok(1.0);
        }

        let sizes = self.sizes();
        if sizes.is_empty() {
            return Ok(0.0);
        }

        let sizes_sum = match sizes
            .statistics()
            .compute_stat(Stat::Sum, ctx)?
            .and_then(|sum| sum.as_primitive().as_::<u64>())
        {
            Some(sum) => sum,
            // The session registers no `Sum` aggregate, so sum the sizes directly.
            None => {
                let sizes = sizes.clone().execute::<PrimitiveArray>(ctx)?;
                match_each_integer_ptype!(sizes.ptype(), |P| {
                    sizes
                        .as_slice::<P>()
                        .iter()
                        .map(|size| size.to_u64().vortex_expect("sizes are non-negative"))
                        .sum::<u64>()
                })
            }
        };

        // if the same elements are referenced more than once the estimate may be
        // greater than 1.0, so clamp
        let estimate = (sizes_sum as f32 / n_elts as f32).min(1.0);

        debug_assert!(estimate >= 0.0);

        Ok(estimate)
    }

    /// Returns the half-open range `[start, end)` of `elements` indices referenced by any view:
    /// the minimum offset and the maximum `offset + size`. Elements outside this range are
    /// unreferenced leading or trailing slack that a
    /// [`TrimElements`](super::ListViewRebuildMode::TrimElements) rebuild would reclaim.
    ///
    /// For **zero-copy-to-list** arrays this is `O(1)`: views are sorted and non-overlapping with
    /// no interior gaps, so the bounds are exactly `[first_offset, last_offset + last_size)`.
    /// Otherwise it computes min/max statistics over `offsets` and `offsets + sizes`.
    ///
    /// # Preconditions
    ///
    /// The array must contain at least one list (`len() > 0`).
    fn referenced_element_bounds(&self, ctx: &mut ExecutionCtx) -> VortexResult<(usize, usize)> {
        let n_lists = self.len();
        vortex_ensure!(
            n_lists > 0,
            "referenced_element_bounds requires a non-empty array"
        );

        if self.is_zero_copy_to_list() {
            let start = self.offset_at(0, ctx);
            let end = self.offset_at(n_lists - 1, ctx) + self.size_at(n_lists - 1, ctx);
            return Ok((start, end));
        }

        let elements_len = self.elements().len();
        if self.offsets().is_host() && self.sizes().is_host() {
            let offsets_primitive = self.offsets().clone().execute::<PrimitiveArray>(ctx)?;
            ensure_non_negative_integers(&offsets_primitive)?;
            let offsets_unsigned =
                offsets_primitive.reinterpret_cast(offsets_primitive.ptype().to_unsigned());

            if let Some(constant) = self.sizes().as_opt::<Constant>() {
                let (start_u64, max_offset_u64) =
                    match_each_unsigned_integer_ptype!(offsets_unsigned.ptype(), |O| {
                        min_max_unsigned_slice(offsets_unsigned.as_slice::<O>())
                    });
                let start = usize::try_from(start_u64)
                    .map_err(|_| vortex_err!("offset minimum {start_u64} must fit in usize"))?;
                let max_offset = usize::try_from(max_offset_u64).map_err(|_| {
                    vortex_err!("offset maximum {max_offset_u64} must fit in usize")
                })?;
                vortex_ensure!(
                    max_offset <= elements_len,
                    "offset maximum {max_offset} exceeds elements length {elements_len}"
                );
                let size = constant
                    .scalar()
                    .as_primitive()
                    .as_::<usize>()
                    .ok_or_else(|| vortex_err!("constant size must fit in usize"))?;
                let end = max_offset
                    .checked_add(size)
                    .ok_or_else(|| vortex_err!("offset + size overflowed usize"))?;
                vortex_ensure!(
                    end <= elements_len,
                    "offset + size ({end}) exceeds elements length {elements_len}"
                );
                return Ok((start, end));
            }

            let sizes_primitive = self.sizes().clone().execute::<PrimitiveArray>(ctx)?;
            ensure_non_negative_integers(&sizes_primitive)?;
            let sizes_unsigned =
                sizes_primitive.reinterpret_cast(sizes_primitive.ptype().to_unsigned());

            let (start_u64, end_u64) =
                match_each_unsigned_integer_ptype!(offsets_unsigned.ptype(), |O| {
                    match_each_unsigned_integer_ptype!(sizes_unsigned.ptype(), |S| {
                        compute_referenced_bounds::<O, S>(
                            offsets_unsigned.as_slice::<O>(),
                            sizes_unsigned.as_slice::<S>(),
                            elements_len as u64,
                        )
                    })
                })?;
            let start = usize::try_from(start_u64)
                .map_err(|_| vortex_err!("offset minimum {start_u64} must fit in usize"))?;
            let end = usize::try_from(end_u64)
                .map_err(|_| vortex_err!("max `offset + size` must fit in usize"))?;
            return Ok((start, end));
        }

        let offsets_bounds = ctx
            .without_stats(|ctx| integer_bounds(self.offsets(), ctx))?
            .ok_or_else(|| vortex_err!("non-empty offsets have no bounds"))?;
        let start = usize::try_from(offsets_bounds.min)
            .map_err(|_| vortex_err!("offset minimum {} must fit in usize", offsets_bounds.min))?;
        let max_offset = usize::try_from(offsets_bounds.max)
            .map_err(|_| vortex_err!("offset maximum {} must fit in usize", offsets_bounds.max))?;

        vortex_ensure!(
            max_offset <= elements_len,
            "offset maximum {max_offset} exceeds elements length {elements_len}"
        );
        if max_offset == elements_len {
            return Ok((start, elements_len));
        }
        if start == max_offset {
            let max_size = usize::try_from(
                ctx.without_stats(|ctx| integer_bounds(self.sizes(), ctx))?
                    .ok_or_else(|| vortex_err!("non-empty sizes have no bounds"))?
                    .max,
            )
            .map_err(|_| vortex_err!("size maximum must fit in usize"))?;
            let end = start
                .checked_add(max_size)
                .ok_or_else(|| vortex_err!("offset + size overflowed usize"))?;
            vortex_ensure!(
                end <= elements_len,
                "offset + size ({end}) exceeds elements length {elements_len}"
            );
            return Ok((start, end));
        }
        if let Some(constant) = self.sizes().as_opt::<Constant>() {
            let size = constant
                .scalar()
                .as_primitive()
                .as_::<usize>()
                .ok_or_else(|| vortex_err!("constant size must fit in usize"))?;
            let end = max_offset
                .checked_add(size)
                .ok_or_else(|| vortex_err!("offset + size overflowed usize"))?;
            vortex_ensure!(
                end <= elements_len,
                "offset + size ({end}) exceeds elements length {elements_len}"
            );
            return Ok((start, end));
        }

        // Only widen `offsets` / `sizes` when `elements_len` cannot fit in their existing integer
        // type; every valid `offset + size` is bounded by `elements_len`.
        let offsets_ptype = self.offsets().dtype().as_ptype();
        let sizes_ptype = self.sizes().dtype().as_ptype();
        let elements_len_u64 = elements_len as u64;
        let add_ptype = if elements_len_u64 <= offsets_ptype.max_value_as_u64() {
            offsets_ptype
        } else if elements_len_u64 <= sizes_ptype.max_value_as_u64() {
            sizes_ptype
        } else {
            offsets_ptype.widen_for_non_negative(elements_len_u64)
        };
        let add_dtype = DType::from(add_ptype);
        let offsets = self.offsets().cast(add_dtype.clone())?;
        let sizes = self.sizes().cast(add_dtype)?;
        let ends = offsets.numeric(sizes, NumericOperator::Add)?;
        let end = usize::try_from(
            ctx.without_stats(|ctx| integer_bounds(&ends, ctx))?
                .ok_or_else(|| vortex_err!("non-empty array has no bounds"))?
                .max,
        )
        .map_err(|_| vortex_err!("max `offset + size` must fit in usize"))?;
        vortex_ensure!(
            end <= elements_len,
            "max `offset + size` ({end}) exceeds elements length {elements_len}"
        );

        Ok((start, end))
    }
}
impl<T: TypedArrayRef<ListView>> ListViewArrayExt for T {}

impl Array<ListView> {
    /// Creates a new `ListViewArray`.
    pub fn new(
        elements: ArrayRef,
        offsets: ArrayRef,
        sizes: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len();
        let slots = ListViewData::make_slots(&elements, &offsets, &sizes, &validity, len);
        ListViewData::validate(&elements, &offsets, &sizes, &validity, ctx)
            .vortex_expect("`ListViewArray` construction failed");
        let data = ListViewData::new();
        unsafe { Array::from_parts_unchecked(ArrayParts::new(ListView, dtype, len, data, slots)) }
    }

    /// Constructs a new `ListViewArray`.
    pub fn try_new(
        elements: ArrayRef,
        offsets: ArrayRef,
        sizes: ArrayRef,
        validity: Validity,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len();
        let slots = ListViewData::make_slots(&elements, &offsets, &sizes, &validity, len);
        ListViewData::validate(&elements, &offsets, &sizes, &validity, ctx)?;
        let data = ListViewData::try_new()?;
        Ok(unsafe {
            Array::from_parts_unchecked(ArrayParts::new(ListView, dtype, len, data, slots))
        })
    }

    /// Creates a new `ListViewArray` without validation.
    ///
    /// # Safety
    ///
    /// See [`ListViewData::new_unchecked`].
    pub unsafe fn new_unchecked(
        elements: ArrayRef,
        offsets: ArrayRef,
        sizes: ArrayRef,
        validity: Validity,
    ) -> Self {
        let dtype = DType::List(Arc::new(elements.dtype().clone()), validity.nullability());
        let len = offsets.len();
        let slots = ListViewData::make_slots(&elements, &offsets, &sizes, &validity, len);
        let data = unsafe { ListViewData::new_unchecked() };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(ListView, dtype, len, data, slots)) }
    }

    /// Mark whether this list view can be zero-copy converted to a list.
    ///
    /// # Safety
    ///
    /// See [`ListViewData::with_zero_copy_to_list`].
    pub unsafe fn with_zero_copy_to_list(self, is_zctl: bool) -> Self {
        // The flag is only checked when the offsets and sizes are canonical and host-resident,
        // since validation never executes them.
        if cfg!(debug_assertions)
            && is_zctl
            && self.offsets().is_host()
            && self.sizes().is_host()
            && let Some(offsets_primitive) = self.offsets().as_opt::<Primitive>()
            && let Some(sizes_primitive) = self.sizes().as_opt::<Primitive>()
        {
            validate_zctl(
                self.elements(),
                offsets_primitive.into_owned(),
                sizes_primitive.into_owned(),
            )
            .vortex_expect("Failed to validate zero-copy to list flag");
        }
        let dtype = self.dtype().clone();
        let len = self.len();
        let slots: ArraySlots = self.slots().iter().cloned().collect();
        let data = unsafe { self.into_data().with_zero_copy_to_list(is_zctl) };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(ListView, dtype, len, data, slots)) }
    }

    pub fn into_data_parts(self) -> ListViewDataParts {
        let elements = self.elements().clone();
        let offsets = self.offsets().clone();
        let sizes = self.sizes().clone();
        let validity = self.listview_validity();
        ListViewDataParts {
            elements_dtype: Arc::new(elements.dtype().clone()),
            elements,
            offsets,
            sizes,
            validity,
        }
    }
}

fn ensure_non_negative_integers(array: &PrimitiveArray) -> VortexResult<()> {
    if !array.ptype().is_signed_int() {
        return Ok(());
    }

    match_each_signed_integer_ptype!(array.ptype(), |P| {
        let slice = array.as_slice::<P>();
        let mut or_bits: P = 0;
        for &value in slice {
            or_bits |= value;
        }
        vortex_ensure!(or_bits >= 0, "cannot have negative values");
    });

    Ok(())
}

fn min_max_unsigned_slice<O: UnsignedPType + Into<u64>>(slice: &[O]) -> (u64, u64) {
    debug_assert!(!slice.is_empty());
    let mut min_val = slice[0];
    let mut max_val = slice[0];
    for &value in &slice[1..] {
        min_val = min_val.min(value);
        max_val = max_val.max(value);
    }
    (min_val.into(), max_val.into())
}

fn compute_referenced_bounds<O, S>(
    offsets_slice: &[O],
    sizes_slice: &[S],
    elements_len: u64,
) -> VortexResult<(u64, u64)>
where
    O: UnsignedPType + Into<u64>,
    S: UnsignedPType + Into<u64>,
{
    debug_assert_eq!(offsets_slice.len(), sizes_slice.len());
    debug_assert!(!offsets_slice.is_empty());

    let mut min_offset = offsets_slice[0];
    let mut max_end = 0u64;
    let mut overflowed = false;

    if const { size_of::<O>() < 8 && size_of::<S>() < 8 } {
        for (&offset, &size) in offsets_slice.iter().zip(sizes_slice) {
            min_offset = min_offset.min(offset);
            let end = offset.into() + size.into();
            max_end = max_end.max(end);
        }
    } else {
        for (&offset, &size) in offsets_slice.iter().zip(sizes_slice) {
            min_offset = min_offset.min(offset);
            let offset_u64: u64 = offset.into();
            let size_u64: u64 = size.into();
            let end = offset_u64.wrapping_add(size_u64);
            overflowed |= end < offset_u64;
            max_end = max_end.max(end);
        }
    }

    if overflowed || max_end > elements_len {
        return Err(find_invalid_offset_and_size(
            offsets_slice,
            sizes_slice,
            elements_len,
        ));
    }

    Ok((min_offset.into(), max_end))
}

/// Overwrites `Stat::Min` and `Stat::Max` on an integer array with verified bounds.
fn set_verified_bounds(array: &ArrayRef, min: u64, max: u64) {
    let stats = array.statistics();
    match_each_integer_ptype!(array.dtype().as_ptype(), |P| {
        let min = <P as NumCast>::from(min).vortex_expect("verified bound fits in array ptype");
        let max = <P as NumCast>::from(max).vortex_expect("verified bound fits in array ptype");
        stats.set(Stat::Min, Precision::exact(min));
        stats.set(Stat::Max, Precision::exact(max));
    });
}

struct ValidatedListViewBounds {
    min_offset: u64,
    max_offset: u64,
    min_size: u64,
    max_size: u64,
}

/// Helper function to validate `offsets` and `sizes` with specific types, returning verified
/// offset and size bounds when non-empty.
fn validate_offsets_and_sizes<O, S>(
    offsets_slice: &[O],
    sizes_slice: &[S],
    elements_len: u64,
) -> VortexResult<Option<ValidatedListViewBounds>>
where
    O: UnsignedPType + Into<u64>,
    S: UnsignedPType + Into<u64>,
{
    debug_assert_eq!(offsets_slice.len(), sizes_slice.len());

    if offsets_slice.is_empty() {
        return Ok(None);
    }

    let mut min_offset = offsets_slice[0];
    let mut max_offset = offsets_slice[0];
    let mut min_size = sizes_slice[0];
    let mut max_size = sizes_slice[0];
    let mut max_end = 0u64;
    let mut overflowed = false;

    if const { size_of::<O>() < 8 && size_of::<S>() < 8 } {
        for (&offset, &size) in offsets_slice.iter().zip(sizes_slice) {
            min_offset = min_offset.min(offset);
            max_offset = max_offset.max(offset);
            min_size = min_size.min(size);
            max_size = max_size.max(size);
            let end = offset.into() + size.into();
            max_end = max_end.max(end);
        }
    } else {
        for (&offset, &size) in offsets_slice.iter().zip(sizes_slice) {
            min_offset = min_offset.min(offset);
            max_offset = max_offset.max(offset);
            min_size = min_size.min(size);
            max_size = max_size.max(size);
            let offset_u64: u64 = offset.into();
            let size_u64: u64 = size.into();
            let end = offset_u64.wrapping_add(size_u64);
            overflowed |= end < offset_u64;
            max_end = max_end.max(end);
        }
    }

    if overflowed || max_end > elements_len {
        return Err(find_invalid_offset_and_size(
            offsets_slice,
            sizes_slice,
            elements_len,
        ));
    }

    Ok(Some(ValidatedListViewBounds {
        min_offset: min_offset.into(),
        max_offset: max_offset.into(),
        min_size: min_size.into(),
        max_size: max_size.into(),
    }))
}

#[cold]
#[inline(never)]
fn find_invalid_offset_and_size<O, S>(
    offsets_slice: &[O],
    sizes_slice: &[S],
    elements_len: u64,
) -> VortexError
where
    O: UnsignedPType + Into<u64>,
    S: UnsignedPType + Into<u64>,
{
    for (idx, (&offset, &size)) in offsets_slice.iter().zip(sizes_slice).enumerate() {
        let offset_u64: u64 = offset.into();
        let size_u64: u64 = size.into();

        let Some(end) = offset_u64.checked_add(size_u64) else {
            return vortex_err!(
                "offset[{idx}] ({offset_u64}) + size[{idx}] ({size_u64}) would overflow u64"
            );
        };

        if offset_u64 == elements_len && size_u64 != 0 {
            return vortex_err!(
                "views to the end of the elements array (length {elements_len}) must have size 0, \
                 got {size_u64}"
            );
        }

        if end > elements_len {
            return vortex_err!(
                "offset[{idx}] + size[{idx}] = {offset_u64} + {size_u64} = {end} \
                exceeds elements length {elements_len}"
            );
        }
    }

    vortex_err!("offset + size exceeds elements length {elements_len}")
}

/// Helper function to validate if the `ListViewArray` components are actually zero-copyable to
/// [`ListArray`](crate::arrays::ListArray).
fn validate_zctl(
    elements: &ArrayRef,
    offsets_primitive: PrimitiveArray,
    sizes_primitive: PrimitiveArray,
) -> VortexResult<()> {
    // Validate that offset[i] + size[i] == offset[i + 1] for all adjacent views.
    // This ensures views are non-overlapping, ordered, and contiguous without gaps
    // (including around empty lists), while still allowing leading and trailing unreferenced
    // elements.
    fn validate_contiguous_views<O: IntegerPType, S: IntegerPType>(
        offsets_slice: &[O],
        sizes_slice: &[S],
        elements_len: usize,
    ) -> VortexResult<()> {
        let mut prev_end: Option<usize> = None;

        for (i, (&offset, &size)) in offsets_slice.iter().zip(sizes_slice).enumerate() {
            let offset = offset
                .to_usize()
                .ok_or_else(|| vortex_err!("offset[{i}] does not fit in usize"))?;
            let size = size
                .to_usize()
                .ok_or_else(|| vortex_err!("size[{i}] does not fit in usize"))?;

            if let Some(expected_offset) = prev_end {
                vortex_ensure!(
                    offset >= expected_offset,
                    "Zero-copy-to-list requires views to be non-overlapping and ordered: \
                     view[{i}] starts at {offset} but previous views extend to {expected_offset}",
                );
                vortex_ensure_eq!(
                    offset,
                    expected_offset,
                    "Zero-copy-to-list requires contiguous views without gaps at view[{i}]",
                );
            }

            let end = offset.checked_add(size).ok_or_else(|| {
                vortex_err!("view[{i}] offset ({offset}) + size ({size}) overflowed")
            })?;
            vortex_ensure!(
                end <= elements_len,
                "view[{i}] end ({end}) exceeds elements length {elements_len}",
            );
            prev_end = Some(end);
        }

        Ok(())
    }

    ensure_non_negative_integers(&offsets_primitive)?;
    ensure_non_negative_integers(&sizes_primitive)?;

    let offsets_dtype = offsets_primitive.dtype();
    let sizes_dtype = sizes_primitive.dtype();

    // Offsets/sizes are verified non-negative; reinterpret to unsigned (4x4 instead of 8x8).
    let offsets_unsigned =
        offsets_primitive.reinterpret_cast(offsets_dtype.as_ptype().to_unsigned());
    let sizes_unsigned = sizes_primitive.reinterpret_cast(sizes_dtype.as_ptype().to_unsigned());

    match_each_unsigned_integer_ptype!(offsets_unsigned.ptype(), |O| {
        match_each_unsigned_integer_ptype!(sizes_unsigned.ptype(), |S| {
            validate_contiguous_views(
                offsets_unsigned.as_slice::<O>(),
                sizes_unsigned.as_slice::<S>(),
                elements.len(),
            )?;
        })
    });

    Ok(())
}
