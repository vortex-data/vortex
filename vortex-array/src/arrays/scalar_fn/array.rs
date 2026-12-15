// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;

use smallvec::SmallVec;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::ArrayRef;
use crate::ArraySlots;
use crate::ArrayView;
use crate::array::Array;
use crate::array::ArrayData;
use crate::array::ArrayDataRef;
use crate::array::ArrayParts;
use crate::array::TypedArrayRef;
use crate::arrays::ScalarFn;
use crate::dtype::DType;
use crate::scalar_fn::ScalarFnRef;
use crate::scalar_fn::builtin::assert_not_null::AssertNotNull;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::cast_is_infallible_for_values;
use crate::scalar_fn::builtin::literal::Literal;

// ScalarFnArray has a variable number of slots (one per child)

#[derive(Clone, Debug)]
pub struct ScalarFnData {
    pub(super) scalar_fn: ScalarFnRef,
}

impl Display for ScalarFnData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "scalar_fn: {}", self.scalar_fn)
    }
}

impl ScalarFnData {
    /// Get the scalar function bound to this array.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn scalar_fn(&self) -> &ScalarFnRef {
        &self.scalar_fn
    }
}

/// A scalar function as array data: the vtable and data of a `ScalarFnArray` bound to it,
/// without children. Its id is the function's id, under which the function's kernels are
/// registered.
impl From<&ScalarFnRef> for ArrayDataRef {
    fn from(scalar_fn: &ScalarFnRef) -> Self {
        ArrayData::new(
            ScalarFn { id: scalar_fn.id() },
            ScalarFnData {
                scalar_fn: scalar_fn.clone(),
            },
        )
        .erased()
    }
}

pub trait ScalarFnArrayExt: TypedArrayRef<ScalarFn> {
    fn scalar_fn(&self) -> &ScalarFnRef {
        &self.scalar_fn
    }

    fn child_at(&self, idx: usize) -> &ArrayRef {
        self.slots()[idx]
            .as_ref()
            .vortex_expect("ScalarFnArray child slot")
    }

    fn child_count(&self) -> usize {
        self.slots().len()
    }

    fn nchildren(&self) -> usize {
        self.child_count()
    }

    fn get_child(&self, idx: usize) -> &ArrayRef {
        self.child_at(idx)
    }

    fn iter_children(&self) -> impl Iterator<Item = &ArrayRef> + '_ {
        (0..self.child_count()).map(|idx| self.child_at(idx))
    }

    fn children(&self) -> Vec<ArrayRef> {
        self.iter_children().cloned().collect()
    }
}
impl<T: TypedArrayRef<ScalarFn>> ScalarFnArrayExt for T {}

/// Returns whether `array` or any nested child (including array-backed validity) contains a
/// fallible scalar function.
pub(crate) fn contains_fallible_scalar_fn(array: &ArrayRef) -> bool {
    array
        .as_opt::<ScalarFn>()
        .is_some_and(|scalar_fn| !scalar_fn_is_infallible(&scalar_fn))
        || array.children_iter().any(contains_fallible_scalar_fn)
}

/// Also account for casts and assertions proven safe by the input.
pub(crate) fn scalar_fn_is_infallible(array: &ArrayView<'_, ScalarFn>) -> bool {
    let scalar_fn = array.scalar_fn();
    if scalar_fn.signature().is_infallible() {
        return true;
    }

    if scalar_fn.is::<AssertNotNull>() {
        // A dictionary can push the assertion onto all-valid values. Pulling it back above
        // the codes as a fallible function would repeat the same rewrite indefinitely.
        return array
            .get_child(0)
            .validity()
            .is_ok_and(|validity| validity.definitely_no_nulls());
    }

    scalar_fn.is::<Cast>()
        && cast_is_infallible_for_values(array.get_child(0).dtype(), array.dtype())
}

impl Array<ScalarFn> {
    /// Create a new ScalarFnArray from a scalar function and its children.
    pub fn try_new(
        scalar_fn: ScalarFnRef,
        children: impl IntoIterator<Item = ArrayRef>,
    ) -> VortexResult<Self> {
        let slots: ArraySlots = children.into_iter().map(Some).collect();
        let len = Self::infer_len(&slots)?;
        Self::try_new_from_slots(scalar_fn, slots, len)
    }

    /// Create a new ScalarFnArray from a scalar function, children, and an explicit length.
    ///
    /// This is needed for zero-child scalar functions and deserialization paths where there is no
    /// child array to infer the length from.
    pub fn try_new_with_len(
        scalar_fn: ScalarFnRef,
        children: impl IntoIterator<Item = ArrayRef>,
        len: usize,
    ) -> VortexResult<Self> {
        let slots: ArraySlots = children.into_iter().map(Some).collect();
        Self::try_new_from_slots(scalar_fn, slots, len)
    }

    #[inline]
    fn try_new_from_slots(
        scalar_fn: ScalarFnRef,
        slots: ArraySlots,
        len: usize,
    ) -> VortexResult<Self> {
        Self::validate_not_literal(&scalar_fn)?;
        Self::validate_arity(&scalar_fn, slots.len())?;
        Self::validate_children_len(&slots, len)?;

        let arg_dtypes = Self::arg_dtypes(&slots);
        let scalar_fn = scalar_fn.bind_options(&arg_dtypes)?;
        let dtype = scalar_fn.return_dtype(&arg_dtypes)?;

        Ok(unsafe { Self::new_from_validated_slots(scalar_fn, dtype, slots, len) })
    }

    /// # Safety
    /// The caller must ensure arity and child lengths were validated and
    /// "dtype" is scalar function's return dtype.
    ///
    /// This function is not inlined, so crates that construct scalar function arrays do not each
    /// compile the `ScalarFn` array vtable.
    unsafe fn new_from_validated_slots(
        scalar_fn: ScalarFnRef,
        dtype: DType,
        slots: ArraySlots,
        len: usize,
    ) -> Self {
        let vtable = ScalarFn { id: scalar_fn.id() };
        let data = ScalarFnData { scalar_fn };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(vtable, dtype, len, data, slots)) }
    }

    #[inline]
    fn arg_dtypes(slots: &[Option<ArrayRef>]) -> SmallVec<[DType; 4]> {
        let mut arg_dtypes = SmallVec::with_capacity(slots.len());
        for child in slots.iter().flatten() {
            arg_dtypes.push(child.dtype().clone());
        }
        arg_dtypes
    }

    #[inline]
    fn infer_len(slots: &[Option<ArrayRef>]) -> VortexResult<usize> {
        let Some(child) = slots.first().and_then(Option::as_ref) else {
            vortex_bail!("ScalarFnArray length cannot be inferred without children");
        };
        Ok(child.len())
    }

    /// A literal is always a [`ConstantArray`], so a ScalarFnArray must never wrap one.
    ///
    /// This is not a correctness requirement: a ScalarFnArray that wraps a literal executes
    /// correctly. The check finds call sites that make a literal node instead of a constant. You
    /// can relax it if a valid use for a literal ScalarFnArray occurs.
    ///
    /// [`ConstantArray`]: crate::arrays::ConstantArray
    #[inline]
    pub(super) fn validate_not_literal(scalar_fn: &ScalarFnRef) -> VortexResult<()> {
        vortex_ensure!(
            !scalar_fn.is::<Literal>(),
            "ScalarFnArray cannot wrap a literal, use ConstantArray instead"
        );
        Ok(())
    }

    #[inline]
    fn validate_arity(scalar_fn: &ScalarFnRef, child_count: usize) -> VortexResult<()> {
        let arity = scalar_fn.signature().arity();
        vortex_ensure!(
            arity.matches(child_count),
            "ScalarFnArray requires {arity} children, got {child_count}"
        );
        Ok(())
    }

    #[inline]
    fn validate_children_len(slots: &[Option<ArrayRef>], len: usize) -> VortexResult<()> {
        for child in slots.iter().flatten() {
            vortex_ensure!(
                child.len() == len,
                "ScalarFnArray must have children equal to the array length"
            );
        }
        Ok(())
    }
}
